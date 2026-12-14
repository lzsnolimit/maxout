#include "engine/qwen4_cuda_runner.hpp"
#include "exl3_gemv_gemm.cuh"
#include "kernels/qwen4_ops.cuh"
#include "tokenizer/qwen4_tokenizer.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace {

double get_process_rss_mib() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, pmc.cb)) {
        return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x03ffu;
    uint32_t f = 0;
    if (exp == 0) {
        if (frac == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((frac & 0x0400u) == 0) { frac <<= 1; --exp; }
            frac &= 0x03ffu;
            f = sign | ((exp + 112) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (frac << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

bool run_parity_check(qwen4::Qwen4CudaRunner& runner, const std::string& bin_path) {
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "[PARITY] failed to open " << bin_path << "\n";
        return false;
    }
    int32_t n_prompt = 0, n_greedy = 0, vocab = 0;
    ifs.read(reinterpret_cast<char*>(&n_prompt), 4);
    ifs.read(reinterpret_cast<char*>(&n_greedy), 4);
    ifs.read(reinterpret_cast<char*>(&vocab), 4);
    std::vector<int32_t> prompt_ids(static_cast<size_t>(n_prompt));
    std::vector<int32_t> ref_greedy(static_cast<size_t>(n_greedy));
    std::vector<uint16_t> ref_logits(static_cast<size_t>(vocab));
    ifs.read(reinterpret_cast<char*>(prompt_ids.data()), n_prompt * 4);
    ifs.read(reinterpret_cast<char*>(ref_greedy.data()), n_greedy * 4);
    ifs.read(reinterpret_cast<char*>(ref_logits.data()), vocab * 2);

    runner.reset_sequence();
    int32_t tok0 = 0;
    std::vector<uint16_t> our_logits;
    std::string err;
    if (!runner.forward_tokens(prompt_ids.data(), n_prompt, tok0, &our_logits, false, &err)) {
        std::cerr << "[PARITY] prefill failed: " << err << "\n";
        return false;
    }

    // Compute exact cosine similarity, max_abs, KL(ref || ours), and top-1 (ignoring -inf masked vocab pads)
    double dot = 0.0, n_ref = 0.0, n_our = 0.0, max_abs = 0.0;
    float max_r = -1e30f, max_o = -1e30f;
    int top1_r = 0, top1_o = 0;
    std::vector<float> rf(static_cast<size_t>(vocab)), of(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) {
        float r = fp16_bits_to_f32(ref_logits[static_cast<size_t>(i)]);
        float o = fp16_bits_to_f32(our_logits[static_cast<size_t>(i)]);
        rf[static_cast<size_t>(i)] = r;
        of[static_cast<size_t>(i)] = o;
        if (!std::isfinite(r)) continue;
        if (r > max_r) { max_r = r; top1_r = i; }
        if (o > max_o) { max_o = o; top1_o = i; }
        dot += static_cast<double>(r) * o;
        n_ref += static_cast<double>(r) * r;
        n_our += static_cast<double>(o) * o;
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(r - o)));
    }
    double sum_er = 0.0, sum_eo = 0.0;
    for (int i = 0; i < vocab; ++i) {
        if (!std::isfinite(rf[static_cast<size_t>(i)])) continue;
        sum_er += std::exp(static_cast<double>(rf[static_cast<size_t>(i)] - max_r));
        sum_eo += std::exp(static_cast<double>(of[static_cast<size_t>(i)] - max_o));
    }
    double lse_r = max_r + std::log(sum_er);
    double lse_o = max_o + std::log(sum_eo);
    double kl_div = 0.0;
    for (int i = 0; i < vocab; ++i) {
        if (!std::isfinite(rf[static_cast<size_t>(i)])) continue;
        double log_p = static_cast<double>(rf[static_cast<size_t>(i)]) - lse_r;
        double log_q = static_cast<double>(of[static_cast<size_t>(i)]) - lse_o;
        double p = std::exp(log_p);
        if (p > 1e-12) kl_div += p * (log_p - log_q);
    }
    double cos_sim = dot / std::sqrt(std::max(n_ref * n_our, 1e-18));

    // Compare first 32 greedy tokens
    int match = (tok0 == ref_greedy[0]) ? 1 : 0;
    int32_t cur = tok0;
    std::vector<int32_t> our_g = {tok0};
    const int n_cmp = std::min(32, n_greedy);
    for (int i = 1; i < n_cmp; ++i) {
        int32_t nxt = 0;
        if (!runner.forward_tokens(&cur, 1, nxt, nullptr, false, &err)) break;
        our_g.push_back(nxt);
        if (nxt == ref_greedy[static_cast<size_t>(i)]) ++match;
        cur = nxt;
    }

    std::printf("[PARITY vs ExLlamaV3] step0 top1 ref=%d (%.3f) ours=%d (%.3f) %s | cos_sim=%.6f | KL_div=%.6f | max_abs=%.4f | greedy32=%d/%d\n",
                top1_r, max_r, top1_o, max_o, (top1_r == top1_o ? "MATCH" : "DIFF"),
                cos_sim, kl_div, max_abs, match, n_cmp);
    std::printf("  ref[:10] :");
    for (int i = 0; i < std::min(10, n_greedy); ++i) std::printf(" %d", ref_greedy[static_cast<size_t>(i)]);
    std::printf("\n  ours[:10]:");
    for (int i = 0; i < std::min(10, static_cast<int>(our_g.size())); ++i) std::printf(" %d", our_g[static_cast<size_t>(i)]);
    std::printf("\n");
    return true;
}

}  // namespace

// --ple-cold: empty the PLE RAM cache before each timed run. The rows of the generated text are then read from
// the SSD, as for text that the server has not seen before. Without the flag, the reference run that comes first
// puts these rows into the cache, and the timed runs do no SSD reads.
static bool g_ple_cold = false;

static void ple_cold_start(qwen4::Qwen4CudaRunner& runner) {
    if (g_ple_cold) runner.ple_reader_mut().clear_ram_cache();
}

// Prints the PLE reader counters since the last call (cache hits, SSD reads, host time in the reader).
static void ple_report(const qwen4::Qwen4CudaRunner& runner, const char* tag, int rounds) {
    static qwen4::PleNvmeReader::Stats last{};
    static qwen4::Qwen4CudaRunner::PleEarlyStats last_e{};
    const auto st = runner.ple_reader().stats();
    const auto es = runner.ple_early_stats();
    const double io_ms = st.total_io_ms - last.total_io_ms;
    std::printf("    [PLE %s] hits=%llu ssd_reads=%llu reader_ms=%.2f (%.3f ms/round over %d rounds) | draft tokens read early=%llu late=%llu\n", tag,
                static_cast<unsigned long long>(st.total_cache_hits - last.total_cache_hits),
                static_cast<unsigned long long>(st.total_nvme_reads - last.total_nvme_reads),
                io_ms, io_ms / std::max(rounds, 1), rounds,
                static_cast<unsigned long long>(es.early_tokens - last_e.early_tokens),
                static_cast<unsigned long long>(es.late_tokens - last_e.late_tokens));
    last = st;
    last_e = es;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model_dir = "C:\\qwen4\\weights\\Qwen4-35B-A3B-exl3-2.65bpw";
    std::string parity_bin = "";
    int kv_tokens = -1;
    int max_slots = 1;
    int gen_tokens = 128;
    int mtp_k = 0;
    bool profile = true;
    bool debug_layers = false;
    bool run_suite = false;
    bool bench_4way = false;
    bool fork_sweep = false;
    bool node_floor = false;
    int bench_long_ctx = 0;
    int prefill_tokens = 0;
    bool test_prefill_paths = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--parity" && i + 1 < argc) parity_bin = argv[++i];
        else if (a == "--kv-tokens" && i + 1 < argc) kv_tokens = std::atoi(argv[++i]);
        else if (a == "--max-slots" && i + 1 < argc) max_slots = std::atoi(argv[++i]);
        else if (a == "--gen" && i + 1 < argc) gen_tokens = std::atoi(argv[++i]);
        else if (a == "--mtp" && i + 1 < argc) mtp_k = std::atoi(argv[++i]);
        else if (a == "--prefill" && i + 1 < argc) prefill_tokens = std::atoi(argv[++i]);
        else if (a == "--no-profile") profile = false;
        else if (a == "--test-prefill-paths") test_prefill_paths = true;
        else if (a == "--debug-layers") debug_layers = true;
        else if (a == "--suite") run_suite = true;
        else if (a == "--bench-4way") { bench_4way = true; if (max_slots < 4) max_slots = 4; }
        else if (a == "--fork-sweep") fork_sweep = true;
        else if (a == "--node-floor") node_floor = true;
        else if (a == "--bench-long-ctx" && i + 1 < argc) bench_long_ctx = std::atoi(argv[++i]);
        else if (a == "--ple-cold") g_ple_cold = true;
    }
    if (kv_tokens < 0) kv_tokens = 0;  // auto-size: 300,032 (1-slot) or 267,776 (4-slot)

    size_t vram_free0 = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free0, &vram_total);
    std::printf("[INIT] VRAM free=%.1f / %.1f MiB, Host RSS=%.1f MiB\n",
                vram_free0 / (1024.0 * 1024.0), vram_total / (1024.0 * 1024.0), get_process_rss_mib());

    qwen4::Qwen4CudaRunner runner;
    std::string err;
    if (!runner.init(model_dir, kv_tokens, true, 16, &err, max_slots)) {
        std::cerr << "[FAIL] runner.init: " << err << "\n";
        return 1;
    }

    size_t vram_free1 = 0;
    cudaMemGetInfo(&vram_free1, &vram_total);
    const double vram_used_mib = (vram_total - vram_free1) / (1024.0 * 1024.0);
    std::printf("[LOADED] weights=%.1f MiB (%.2fs, skipped vision=%.1f MiB), kv_pool=%d trunk + %d mtp (%.1f MiB), "
                "total_vram_used=%.1f / %.1f MiB, Host RSS=%.1f MiB\n",
                runner.weights().slab_bytes() / (1024.0 * 1024.0),
                runner.weights().load_seconds(),
                runner.weights().skipped_vision_bytes() / (1024.0 * 1024.0),
                runner.kv_pool().capacity_tokens(),
                runner.kv_pool().mtp_capacity_tokens(),
                runner.kv_pool().total_vram_bytes() / (1024.0 * 1024.0),
                vram_used_mib,
                vram_total / (1024.0 * 1024.0),
                get_process_rss_mib());
    std::printf("[FORK] graph_fork=%d\n", runner.graph_fork());

    if (node_floor) {
        // Per-node floor table (M = 1 and M = 5): each node runs on the weights of many layers in one graph, so its
        // weights come from DRAM ("cold"). The same graph with an L2 prefetch of the weights in front of each node,
        // minus the graph of the prefetches alone, gives the node time with the weights in the L2 cache ("hot" =
        // the compute and launch floor of the node). DRAM floor = bytes / the measured read peak.
        const auto& layers = runner.weights().layers();
        // Expert ids of the routed node: below the expert count of the model (256 for the production model).
        const int n_exp = layers.empty() ? 256 : std::max(1, static_cast<int>(layers[0].moe.experts_host.size()));
        cudaStream_t st = nullptr;
        cublasHandle_t cb = nullptr;
        cudaStreamCreate(&st);
        cublasCreate(&cb);
        const int MM = 5;
        half *dx = nullptr, *dx4 = nullptr, *dy = nullptr, *dxh = nullptr, *dyh = nullptr, *dwr = nullptr, *dmid = nullptr;
        half *dhn = nullptr, *dhl = nullptr, *dhu = nullptr, *dhi = nullptr, *dgs = nullptr;
        float *dstr = nullptr, *dpost = nullptr, *dlog = nullptr, *dw8 = nullptr;
        int32_t *dids = nullptr, *dub = nullptr;
        uint32_t* dsink = nullptr;
        cudaMalloc(&dx, MM * 2048 * sizeof(half)); cudaMalloc(&dx4, MM * 4096 * sizeof(half));
        cudaMalloc(&dy, MM * 8192 * sizeof(half)); cudaMalloc(&dxh, 16 * 8 * 2048 * 2 * sizeof(half));
        cudaMalloc(&dyh, 8ULL << 20); cudaMalloc(&dwr, 4096ULL * 128 * sizeof(half));
        cudaMalloc(&dmid, MM * 8 * 2048 * sizeof(half));
        cudaMalloc(&dhn, MM * 8192 * sizeof(half)); cudaMalloc(&dhl, MM * 256 * sizeof(half));
        cudaMalloc(&dhu, 16 * 8192 * sizeof(half)); cudaMalloc(&dhi, MM * 16 * sizeof(float));
        cudaMalloc(&dgs, MM * sizeof(half));
        cudaMalloc(&dstr, MM * 8192 * sizeof(float)); cudaMalloc(&dpost, MM * 4 * sizeof(float));
        cudaMalloc(&dlog, 4 * MM * 256 * sizeof(float)); cudaMalloc(&dw8, MM * 8 * sizeof(float));
        cudaMalloc(&dids, MM * 8 * sizeof(int32_t)); cudaMalloc(&dub, 5 * MM * 8 * sizeof(int32_t));
        cudaMalloc(&dsink, sizeof(uint32_t));
        {
            std::vector<half> hx(MM * 4096);
            std::vector<float> hs(MM * 8192), hw(MM * 8, 0.125f);
            std::vector<int32_t> hid(MM * 8);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half_rn(0.2f * std::sin(static_cast<float>(i) * 0.013f));
            for (size_t i = 0; i < hs.size(); ++i) hs[i] = 0.25f * std::sin(static_cast<float>(i) * 0.031f);
            for (int m = 0; m < MM; ++m) for (int j = 0; j < 8; ++j) hid[m * 8 + j] = (m * 37 + j * 29 + 3) % n_exp;
            cudaMemcpy(dx, hx.data(), MM * 2048 * sizeof(half), cudaMemcpyHostToDevice);
            cudaMemcpy(dx4, hx.data(), MM * 4096 * sizeof(half), cudaMemcpyHostToDevice);
            cudaMemcpy(dstr, hs.data(), hs.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dw8, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dids, hid.data(), hid.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        }
        auto exl3_reg = [](const qwen4::Exl3Matrix& w) {
            return qwen4::L2Region{w.trellis, static_cast<size_t>(w.in_features >> 4) * static_cast<size_t>(w.out_features >> 4) *
                                                  static_cast<size_t>(w.tile_words_u16()) * sizeof(uint16_t)};
        };
        auto dense_reg = [](const qwen4::DenseF16Weight& w) {
            return qwen4::L2Region{w.ptr, static_cast<size_t>(w.rows) * static_cast<size_t>(w.cols) * sizeof(uint16_t)};
        };
        struct Node {
            const char* name;
            std::function<bool(const qwen4::Qwen4LayerWeights&)> has;
            std::function<std::vector<qwen4::L2Region>(const qwen4::Qwen4LayerWeights&, int)> regions;
            std::function<void(const qwen4::Qwen4LayerWeights&, int)> launch;
        };
        const float eps = runner.config().rms_norm_eps;
        auto expert_regions = [&](const qwen4::Qwen4LayerWeights& lw, int M) {
            std::vector<qwen4::L2Region> r;
            const size_t tb = (2048 / 16) * (512 / 16) * static_cast<size_t>(lw.moe.expert_k_x2) * 8 * sizeof(uint16_t);
            std::vector<int> seen;
            for (int m = 0; m < M; ++m) for (int j = 0; j < 8; ++j) {
                const int e = (m * 37 + j * 29 + 3) % n_exp;
                if (std::find(seen.begin(), seen.end(), e) != seen.end()) continue;
                seen.push_back(e);
                const auto& ee = lw.moe.experts_host[static_cast<size_t>(e)];
                r.push_back({ee.gate_trellis, tb}); r.push_back({ee.up_trellis, tb}); r.push_back({ee.down_trellis, tb});
            }
            return r;
        };
        const std::vector<Node> nodes = {
            {"gdn in_proj_qkv 2048->8192 K6", [](const qwen4::Qwen4LayerWeights& lw) { return lw.is_linear; },
             [&](const qwen4::Qwen4LayerWeights& lw, int) { return std::vector<qwen4::L2Region>{exl3_reg(lw.gdn.in_proj_qkv)}; },
             [&](const qwen4::Qwen4LayerWeights& lw, int M) { qwen4::launch_exl3_linear_f16(cb, lw.gdn.in_proj_qkv, dx, dy, dxh, dyh, dwr, M, st); }},
            {"gdn in_proj_z 2048->4096 K6", [](const qwen4::Qwen4LayerWeights& lw) { return lw.is_linear; },
             [&](const qwen4::Qwen4LayerWeights& lw, int) { return std::vector<qwen4::L2Region>{exl3_reg(lw.gdn.in_proj_z)}; },
             [&](const qwen4::Qwen4LayerWeights& lw, int M) { qwen4::launch_exl3_linear_f16(cb, lw.gdn.in_proj_z, dx, dy, dxh, dyh, dwr, M, st); }},
            {"gdn out_proj 4096->2048 K6", [](const qwen4::Qwen4LayerWeights& lw) { return lw.is_linear; },
             [&](const qwen4::Qwen4LayerWeights& lw, int) { return std::vector<qwen4::L2Region>{exl3_reg(lw.gdn.out_proj)}; },
             [&](const qwen4::Qwen4LayerWeights& lw, int M) { qwen4::launch_exl3_linear_f16(cb, lw.gdn.out_proj, dx4, dy, dxh, dyh, dwr, M, st); }},
            {"qsa k_proj 2048->512 K6", [](const qwen4::Qwen4LayerWeights& lw) { return !lw.is_linear; },
             [&](const qwen4::Qwen4LayerWeights& lw, int) { return std::vector<qwen4::L2Region>{exl3_reg(lw.qsa.k_proj)}; },
             [&](const qwen4::Qwen4LayerWeights& lw, int M) { qwen4::launch_exl3_linear_f16(cb, lw.qsa.k_proj, dx, dy, dxh, dyh, dwr, M, st); }},
            {"hc mixer (norm,inj,down,silu,up)", [](const qwen4::Qwen4LayerWeights&) { return true; },
             [&](const qwen4::Qwen4LayerWeights& lw, int) { return std::vector<qwen4::L2Region>{dense_reg(lw.attn_hc.input_mix_down), dense_reg(lw.attn_hc.input_mix_up)}; },
             [&](const qwen4::Qwen4LayerWeights& lw, int M) { qwen4::launch_hc_mix_f16(cb, lw.attn_hc, dstr, dy, dpost, dhn, dhl, dhu, dhi, M, eps, st); }},
            {"moe router + top8", [](const qwen4::Qwen4LayerWeights&) { return true; },
             [&](const qwen4::Qwen4LayerWeights& lw, int) { return std::vector<qwen4::L2Region>{dense_reg(lw.moe.router_gate)}; },
             [&](const qwen4::Qwen4LayerWeights& lw, int M) { qwen4::launch_moe_router_m_fast(dx, reinterpret_cast<const half*>(lw.moe.router_gate.ptr), dlog, dub, dw8 + 0, M, true, st); }},
            {"moe shared expert K6", [](const qwen4::Qwen4LayerWeights&) { return true; },
             [&](const qwen4::Qwen4LayerWeights& lw, int) { return std::vector<qwen4::L2Region>{exl3_reg(lw.moe.shared_gate), exl3_reg(lw.moe.shared_up), exl3_reg(lw.moe.shared_down)}; },
             [&](const qwen4::Qwen4LayerWeights& lw, int M) { qwen4::launch_moe_shared_m_fast(lw.moe, dx, dy, dxh, dyh, dgs, M, st); }},
            {"moe routed experts K2.5", [](const qwen4::Qwen4LayerWeights&) { return true; },
             expert_regions,
             [&](const qwen4::Qwen4LayerWeights& lw, int M) { qwen4::launch_moe_top8_exl3_gemv(lw.moe, dx, dids, dw8, dy, dmid, dxh, dyh, M, st, dub + MM * 8); }},
        };
        // The router node writes its ids to dub[0..] and its weights to dw8: restore dw8 behind it is not needed, the
        // routed node reads dids (fixed) and dw8 (any finite values).
        auto time_graph = [&](const std::function<void()>& body, int reps) -> double {
            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
            body();
            if (cudaStreamEndCapture(st, &g) != cudaSuccess || !g) return -1.0;
            if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) != cudaSuccess) return -1.0;
            for (int i = 0; i < 3; ++i) cudaGraphLaunch(ge, st);
            cudaStreamSynchronize(st);
            double best = 1e30;
            for (int r = 0; r < 5; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) cudaGraphLaunch(ge, st);
                cudaStreamSynchronize(st);
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
            }
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
            return best;
        };
        auto prefetch = [&](const std::vector<qwen4::L2Region>& r) {
            for (size_t i = 0; i < r.size(); i += 4) {
                qwen4::launch_l2_prefetch(r.data() + i, static_cast<int>(std::min<size_t>(4, r.size() - i)), dsink, st);
            }
        };
        std::printf("\n=== NODE FLOOR TABLE (us for each node launch; cold = weights from DRAM, hot = weights in L2) ===\n");
        std::printf("%-34s %2s %3s %9s %8s %8s %8s %9s %9s\n", "node", "M", "L", "bytes", "cold", "hot", "prefetch", "dram@304", "cold/hot");
        for (int M : {1, MM}) {
            for (const Node& nd : nodes) {
                std::vector<const qwen4::Qwen4LayerWeights*> ls;
                for (const auto& lw : layers) if (nd.has(lw)) ls.push_back(&lw);
                if (ls.empty()) continue;
                size_t bytes = 0;
                for (const auto& r : nd.regions(*ls[0], M)) bytes += r.bytes;
                const double t_cold = time_graph([&] { for (auto* lw : ls) nd.launch(*lw, M); }, 10);
                const double t_pf = time_graph([&] { for (auto* lw : ls) prefetch(nd.regions(*lw, M)); }, 10);
                const double t_both = time_graph([&] { for (auto* lw : ls) { prefetch(nd.regions(*lw, M)); nd.launch(*lw, M); } }, 10);
                const double L = static_cast<double>(ls.size());
                const double cold = t_cold / L, pf = t_pf / L, hot = (t_both - t_pf) / L;
                std::printf("%-34s %2d %3d %9zu %8.2f %8.2f %8.2f %9.2f %9.2f\n", nd.name, M, static_cast<int>(ls.size()), bytes,
                            cold, hot, pf, bytes / 304e9 * 1e6, cold / std::max(hot, 1e-3));
            }
        }
        std::fflush(stdout);
        return 0;
    }

    if (fork_sweep) {
        // One process, one prompt: plain 1-stream decode time and output hash for each setting of the graph branches.
        qwen4::Qwen4Tokenizer tk;
        if (!tk.load(model_dir, &err)) { std::cerr << "[FAIL] tokenizer: " << err << "\n"; return 1; }
        const std::string prompt = "<|im_start|>user\nWrite a concise thread-safe C++20 SPSC ring buffer using acquire/release "
                                   "atomics and power-of-two masking.<|im_end|>\n<|im_start|>assistant\n";
        auto pids = tk.encode(prompt, true);
        struct Cfg { const char* name; int mask; };
        const Cfg cfgs[] = {
            {"reference chain", 0}, {"all parts (default)", 23},
            {"1: input projections", 1}, {"2: shared expert", 2}, {"4: HC inject reduce", 4},
            {"16: fused residual apply", 16},
            {"reference chain (again)", 0}, {"all parts (again)", 23},
            {"1: input projections (again)", 1}, {"2: shared expert (again)", 2}, {"4: HC inject reduce (again)", 4},
            {"16: fused residual apply (again)", 16},
            {"reference chain (3)", 0}, {"all parts (3)", 23},
        };
        std::printf("\n=== FORK SWEEP (plain 1W, %d tokens, prompt %zu tokens) ===\n", gen_tokens, pids.size());
        for (const Cfg& c : cfgs) {
            if (!runner.set_graph_fork(c.mask)) { std::cerr << "[FAIL] fork mask " << c.mask << " is not in force\n"; return 1; }
            const uint64_t cap_n0 = ink4060::DecodeCudaGraph::total_captures();
            const double cap_ms0 = ink4060::DecodeCudaGraph::total_capture_ms();
            runner.reset_sequence();
            int32_t nt = 0;
            runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err);
            for (int w = 0; w < 3; ++w) runner.forward_tokens(&nt, 1, nt, nullptr, false, &err);
            runner.reset_sequence();
            runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err);
            std::vector<int32_t> out = {nt};
            double best = 1e30;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < gen_tokens; ++i) {
                int32_t cur = out.back();
                auto s0 = std::chrono::steady_clock::now();
                if (!runner.forward_tokens(&cur, 1, nt, nullptr, false, &err)) { std::cerr << "[FAIL] " << err << "\n"; return 1; }
                best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count());
                out.push_back(nt);
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / gen_tokens;
            std::printf("  [SWEEP %-32s mask=%2d] %.3f ms/tok (best step %.3f) tokens=%016llx | %d captures, %.2f ms\n",
                        c.name, runner.graph_fork(), ms, best,
                        static_cast<unsigned long long>(qwen4::Qwen4CudaRunner::hash_tokens_fnv1a(out.data(), out.size())),
                        static_cast<int>(ink4060::DecodeCudaGraph::total_captures() - cap_n0),
                        ink4060::DecodeCudaGraph::total_capture_ms() - cap_ms0);
            std::fflush(stdout);
        }
        return 0;
    }

    if (debug_layers) {
        int32_t dbg_ids[4] = {248045, 8948, 198, 2610};
        runner.debug_dump_layers(dbg_ids, 4, &err);
        const auto& cnt = qwen4::exl3_counters();
        std::printf("\n[COUNTERS] gemv_fast=%llu gemm_recon_cublas=%llu moe_fused=%llu ref_fallbacks=%llu\n",
                    static_cast<unsigned long long>(cnt.gemv_fast),
                    static_cast<unsigned long long>(cnt.gemm_recon_cublas),
                    static_cast<unsigned long long>(cnt.moe_fused),
                    static_cast<unsigned long long>(cnt.ref_fallbacks));
        return 0;
    }

    if (!parity_bin.empty()) {
        run_parity_check(runner, parity_bin);
    }

    if (test_prefill_paths) {
        // Self-test of the two prefill serving paths: MTP tail fill and PLE lookahead across calls.
        // Each path must give the same next token, the same greedy MTP decode and the same accepted-draft counts
        // as the reference (one call, every MTP position filled).
        const int ring = runner.mtp_ring_tokens();
        const int N = ring + 1500;
        std::vector<int32_t> ids(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) ids[static_cast<size_t>(i)] = 2610 + ((i * 131 + (i / 97) * 17) % 3000);
        struct PathResult { int32_t next = -1; std::vector<int32_t> seq; std::vector<int> acc; std::vector<uint16_t> logits; bool ok = false; };
        auto decode_some = [&](PathResult& r) {
            r.seq.push_back(r.next);
            for (int round = 0; round < 24; ++round) {
                std::vector<int32_t> em;
                int acc = 0;
                if (!runner.decode_mtp_round(r.seq.back(), 4, em, acc, &err)) return false;
                r.seq.insert(r.seq.end(), em.begin(), em.end());
                r.acc.push_back(acc);
            }
            return true;
        };
        auto run_path = [&](int mode) {
            PathResult r;
            runner.reset_sequence();
            runner.set_mtp_fill_from(mode == 1 ? (N - ring - 16) : 0);
            if (mode <= 1) {
                r.ok = runner.forward_tokens(ids.data(), N, r.next, &r.logits, false, &err, true);
            } else {
                // mode 2: calls of 1024 tokens with the correct lookahead. mode 3: the second call is shorter
                // than the lookahead (512), so the lookahead result does not match and is not used.
                // mode 4 (wide prefill only): calls of 2048 tokens with the correct lookahead, as the server
                // does with --prefill-wide. Modes 2 and 3 use 1024-token chunks also on a wide runner, so
                // "same" for them compares 1024-token chunks with the wide reference run.
                const int call_len = (mode == 4) ? runner.prefill_chunk_cap() : 1024;
                int off = 0;
                int call = 0;
                r.ok = true;
                while (off < N && r.ok) {
                    int len = std::min(call_len, N - off);
                    if (mode == 3 && call == 1) len = std::min(512, N - off);
                    const int next_len = std::min(call_len, N - off - len);
                    r.ok = runner.forward_tokens(ids.data() + off, len, r.next, (off + len == N) ? &r.logits : nullptr, false, &err, true, next_len);
                    off += len;
                    ++call;
                }
            }
            runner.set_mtp_fill_from(0);
            if (r.ok) r.ok = decode_some(r);
            return r;
        };
        const uint64_t skip0 = runner.mtp_fill_skipped_tokens();
        const PathResult ref = run_path(0);
        const PathResult tail = run_path(1);
        const uint64_t skipped = runner.mtp_fill_skipped_tokens() - skip0;
        const uint64_t h0 = runner.ple_lookahead_hits(), m0 = runner.ple_lookahead_misses();
        const PathResult la = run_path(2);
        const uint64_t h1 = runner.ple_lookahead_hits(), m1 = runner.ple_lookahead_misses();
        const PathResult mis = run_path(3);
        const uint64_t h2 = runner.ple_lookahead_hits(), m2 = runner.ple_lookahead_misses();
        auto same = [&](const PathResult& r) { return r.ok && ref.ok && r.next == ref.next && r.seq == ref.seq && r.acc == ref.acc; };
        const int n_calls = (N + 1023) / 1024;
        const bool tail_ok = same(tail) && skipped > 0;
        const bool la_ok = same(la) && (h1 - h0) == static_cast<uint64_t>(n_calls - 1) && (m1 - m0) == 0;
        const bool mis_ok = same(mis) && (m2 - m1) >= 1;
        std::printf("[PREFILL-PATHS] N=%d ring=%d ref_ok=%d next=%d decoded=%zu\n", N, ring, ref.ok ? 1 : 0, ref.next, ref.seq.size());
        std::printf("[PREFILL-PATHS] mtp_tail_fill: same=%d skipped_tokens=%llu -> %s\n", same(tail) ? 1 : 0,
                    static_cast<unsigned long long>(skipped), tail_ok ? "OK" : "FAIL");
        std::printf("[PREFILL-PATHS] ple_lookahead: same=%d hits=%llu (expect %d) misses=%llu -> %s\n", same(la) ? 1 : 0,
                    static_cast<unsigned long long>(h1 - h0), n_calls - 1, static_cast<unsigned long long>(m1 - m0), la_ok ? "OK" : "FAIL");
        std::printf("[PREFILL-PATHS] ple_lookahead_mismatch: same=%d hits=%llu misses=%llu -> %s\n", same(mis) ? 1 : 0,
                    static_cast<unsigned long long>(h2 - h1), static_cast<unsigned long long>(m2 - m1), mis_ok ? "OK" : "FAIL");
        // Run-to-run variation of one path: the reference path a second time. The routed MoE adds its 8 expert
        // terms with atomicAdd in an order that is not fixed, so two runs of the same path can differ.
        auto logit_diff = [&](const PathResult& x, const PathResult& y) {
            if (x.logits.size() != y.logits.size() || x.logits.empty()) return -1.f;
            float d = 0.f;
            for (size_t i = 0; i < x.logits.size(); ++i) {
                d = std::max(d, std::fabs(fp16_bits_to_f32(x.logits[i]) - fp16_bits_to_f32(y.logits[i])));
            }
            return d;
        };
        const PathResult ref2 = run_path(0);
        const float noise = logit_diff(ref, ref2);
        std::printf("[PREFILL-PATHS] run_to_run (reference path twice): same=%d logits_max_abs=%.4f\n", same(ref2) ? 1 : 0, noise);
        std::printf("[PREFILL-PATHS] logits_max_abs vs reference: mtp_tail_fill=%.4f ple_lookahead=%.4f mismatch=%.4f\n",
                    logit_diff(ref, tail), logit_diff(ref, la), logit_diff(ref, mis));
        bool wide_ok = true;
        if (runner.prefill_wide()) {
            // On this runner the reference (one call) uses 2,048-token chunks and modes 2 and 3 use 1,024-token
            // chunks, so the lines above compare wide chunks with 1,024-token chunks. Mode 4 is the server form of
            // the wide path (calls of 2,048 tokens with lookahead). Pass: same next token, lookahead hits as
            // expected, and logits inside 2.0 of the reference (the decoded sequence is printed, not required:
            // see the run-to-run line).
            const PathResult wide = run_path(4);
            const uint64_t h3 = runner.ple_lookahead_hits(), m3 = runner.ple_lookahead_misses();
            const int w_calls = (N + runner.prefill_chunk_cap() - 1) / runner.prefill_chunk_cap();
            const float d_wide = logit_diff(ref, wide);
            const float d_narrow = logit_diff(ref, la);
            wide_ok = wide.ok && wide.next == ref.next && (h3 - h2) == static_cast<uint64_t>(w_calls - 1) && (m3 - m2) == 0 &&
                      d_wide >= 0.f && d_wide < 2.0f && d_narrow >= 0.f && d_narrow < 2.0f;
            std::printf("[PREFILL-PATHS] wide_chunks(%d): next_same=%d decoded_same=%d hits=%llu (expect %d) misses=%llu "
                        "logits_max_abs: wide_calls_vs_ref=%.4f chunks_1024_vs_ref=%.4f (< 2.0) -> %s\n",
                        runner.prefill_chunk_cap(), wide.next == ref.next ? 1 : 0, same(wide) ? 1 : 0,
                        static_cast<unsigned long long>(h3 - h2), w_calls - 1,
                        static_cast<unsigned long long>(m3 - m2), d_wide, d_narrow, wide_ok ? "OK" : "FAIL");
        } else {
            std::printf("[PREFILL-PATHS] wide_chunks: not tested (runner without wide prefill; set QWEN4_PREFILL_WIDE=1)\n");
        }
        const bool all_ok = tail_ok && la_ok && mis_ok && wide_ok;
        std::printf("%s\n", all_ok ? "[PASS] prefill paths" : "[FAIL] prefill paths");
        return all_ok ? 0 : 1;
    }

    if (prefill_tokens > 0) {
        std::vector<int32_t> pp_ids(static_cast<size_t>(prefill_tokens));
        for (int i = 0; i < prefill_tokens; ++i) pp_ids[static_cast<size_t>(i)] = 2610 + (i % 500);
        // Warmup once on 256 tokens so CUDA context & cuBLAS handles are warm
        {
            runner.reset_sequence();
            int32_t wtok = 0;
            int wlen = std::min(prefill_tokens, 256);
            if (!runner.forward_tokens(pp_ids.data(), wlen, wtok, nullptr, false, &err)) {
                std::cerr << "[FAIL] prefill warmup: " << err << "\n";
                return 1;
            }
        }
        runner.reset_sequence();
        int32_t ptok = 0;
        // Diagnosis: QWEN4_BENCH_FILL_MTP=1 fills the MTP KV as the server does (2 = only the last ring of tokens).
        int bench_fill_mtp = 0;
        if (const char* e = std::getenv("QWEN4_BENCH_FILL_MTP")) bench_fill_mtp = std::atoi(e);
        if (bench_fill_mtp == 2) runner.set_mtp_fill_from(prefill_tokens - runner.mtp_ring_tokens() - 16);
        auto tp0 = std::chrono::steady_clock::now();
        if (!runner.forward_tokens(pp_ids.data(), prefill_tokens, ptok, nullptr, false, &err, bench_fill_mtp != 0)) {
            std::cerr << "[FAIL] prefill: " << err << "\n";
            return 1;
        }
        auto tp1 = std::chrono::steady_clock::now();
        double ps = std::chrono::duration<double>(tp1 - tp0).count();
        const auto& ps_ple = runner.ple_reader().stats();
        std::printf("[PREFILL pp%d] %d tok in %.3f s -> %.2f tok/s (next_tok=%d, Host RSS=%.1f MiB | PLE-RAM=%.0f MiB hits=%llu nvme=%llu)\n",
                    prefill_tokens, prefill_tokens, ps, prefill_tokens / std::max(ps, 1e-6), ptok, get_process_rss_mib(),
                    runner.ple_reader().ram_cache_bytes() / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(ps_ple.total_cache_hits),
                    static_cast<unsigned long long>(ps_ple.total_nvme_reads));
        if (bench_fill_mtp != 0) {
            std::printf("[PREFILL-MTP] fill_mode=%d skipped_tokens=%llu mtp_pos=%d\n", bench_fill_mtp,
                        static_cast<unsigned long long>(runner.mtp_fill_skipped_tokens()), runner.slot_mtp_seq_pos(0));
        }

        if (profile) {
            runner.reset_sequence();
            runner.reset_node_timing();
            qwen4::kprof_reset();
            int32_t ptok2 = 0;
            if (runner.forward_tokens(pp_ids.data(), prefill_tokens, ptok2, nullptr, true, &err, bench_fill_mtp != 0)) {
                const auto& nt = runner.node_timing();
                std::printf("\n=== Per-Node Prefill Profile (pp%d) ===\n", prefill_tokens);
                std::printf("  embed      : %7.2f ms\n", nt.embed);
                std::printf("  ple_nvme   : %7.2f ms (wait)\n", nt.ple_nvme);
                std::printf("  ple_gpu    : %7.2f ms\n", nt.ple_gpu);
                std::printf("  hc         : %7.2f ms\n", nt.hc);
                std::printf("  gdn_proj   : %7.2f ms\n", nt.gdn_proj);
                std::printf("  gdn_rec    : %7.2f ms\n", nt.gdn_rec);
                std::printf("  qsa_proj   : %7.2f ms\n", nt.qsa_proj);
                std::printf("  qsa_attn   : %7.2f ms\n", nt.qsa_attn);
                std::printf("    of which qsa_idx : %7.2f ms\n", nt.qsa_idx);
                std::printf("  moe_router : %7.2f ms\n", nt.moe_router);
                std::printf("  moe_routed : %7.2f ms\n", nt.moe_routed);
                std::printf("  moe_shared : %7.2f ms\n", nt.moe_shared);
                std::printf("  lm_head    : %7.2f ms\n", nt.lm_head);
                std::printf("  TOTAL      : %7.2f ms (%.2f tok/s)\n", nt.total(),
                            1000.0 * prefill_tokens / std::max(nt.total(), 1e-6));
            }
        }
        qwen4::kprof_dump();
        const auto& cnt = qwen4::exl3_counters();
        std::printf("[COUNTERS] gemv_fast=%llu gemm_recon_cublas=%llu moe_fused=%llu ref_fallbacks=%llu\n",
                    static_cast<unsigned long long>(cnt.gemv_fast),
                    static_cast<unsigned long long>(cnt.gemm_recon_cublas),
                    static_cast<unsigned long long>(cnt.moe_fused),
                    static_cast<unsigned long long>(cnt.ref_fallbacks));
        if (!run_suite && gen_tokens <= 0) return 0;
    }

    qwen4::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, &err)) {
        std::cerr << "[FAIL] tokenizer.load: " << err << "\n";
        return 1;
    }

    if (bench_4way) {
        const std::vector<std::pair<std::string, std::string>> prompts = {
            {"code_edit",
             "<|im_start|>system\nYou are an expert C++20 and CUDA systems engineer.<|im_end|>\n"
             "<|im_start|>user\nRefactor this C++ ring buffer class to add thread-safe SPSC lock-free push/pop "
             "with acquire/release atomics and power-of-two masking, then write a complete unit test:\n"
             "```cpp\n"
             "template <typename T, size_t N>\n"
             "class RingBuffer {\n"
             "  T buf_[N];\n"
             "  size_t head_ = 0, tail_ = 0;\n"
             "public:\n"
             "  bool push(const T& v) { if ((head_ + 1) % N == tail_) return false; buf_[head_] = v; head_ = (head_ + 1) % N; return true; }\n"
             "  bool pop(T& out) { if (tail_ == head_) return false; out = buf_[tail_]; tail_ = (tail_ + 1) % N; return true; }\n"
             "};\n"
             "```<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
            {"json_tool",
             "<|im_start|>system\nRespond strictly with valid JSON tool calls matching the schema.<|im_end|>\n"
             "<|im_start|>user\nConvert the following deployment checklist into a JSON array of tool invocations "
             "with fields `step_id`, `tool`, `host`, `args`, `rollback_cmd`, and `timeout_sec`:\n"
             "1. Lock GPU on west.\n2. Pause Ink4060Server on 100.98.114.39.\n"
             "3. Run benchmark bench_exl3_baseline.py.\n4. Restore Ink4060Server and verify /api/status.\n"
             "5. Release GPU lock.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
            {"prose_tech",
             "<|im_start|>system\nYou are a concise technical writer.<|im_end|>\n"
             "<|im_start|>user\nExplain how QSA block-sparse attention and Gated DeltaNet hybrid layers "
             "work together to reduce KV cache memory bandwidth at 300K context length on a 16 GB GPU."
             "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
            {"algo_sql",
             "<|im_start|>system\nYou are a principal database systems architect.<|im_end|>\n"
             "<|im_start|>user\nDesign a lock-free concurrent B+Tree latch crabbing protocol with optimistic "
             "version validation and write concise C++ pseudocode for lookup and leaf split."
             "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
        };

        std::vector<std::vector<int32_t>> pids(4);
        for (int i = 0; i < 4; ++i) pids[i] = tok.encode(prompts[i].second, true);

        // 1. Reference 1-way Plain on slot 0
        std::vector<std::vector<int32_t>> ref(4);
        runner.bind_slot(0);
        std::printf("\n=== 4-WAY PARITY & THROUGHPUT BENCHMARK (max_slots=%d, gen=%d) ===\n",
                    runner.max_slots(), gen_tokens);
        for (int i = 0; i < 4; ++i) {
            runner.reset_slot(0);
            runner.bind_slot(0);
            int32_t nt = 0;
            if (!runner.forward_tokens(pids[i].data(), static_cast<int>(pids[i].size()), nt, nullptr, false, &err)) {
                std::cerr << "[FAIL] ref prefill " << i << ": " << err << "\n";
                return 1;
            }
            ref[i].push_back(nt);
            for (int t = 0; t < gen_tokens; ++t) {
                int32_t cur = ref[i].back();
                if (!runner.forward_tokens(&cur, 1, nt, nullptr, false, &err)) {
                    std::cerr << "[FAIL] ref decode " << i << ": " << err << "\n";
                    return 1;
                }
                ref[i].push_back(nt);
            }
        }
        std::printf("[REF 1W] Generated %d reference tokens for all 4 streams.\n", gen_tokens);

        // 2. W-way Fused Plain (W = 2, 4)
        for (int W : {2, 4}) {
            if (W > runner.max_slots()) continue;
            const int sids[4] = {0, 1, 2, 3};
            // Warmup capture (2 steps)
            {
                int32_t cur[4] = {}, nxt[4] = {};
                for (int w = 0; w < W; ++w) {
                    runner.reset_slot(w);
                    runner.bind_slot(w);
                    runner.forward_tokens(pids[w].data(), static_cast<int>(pids[w].size()), cur[w], nullptr, false, &err);
                }
                for (int t = 0; t < 2; ++t) {
                    if (!runner.forward_batch_plain_w(sids, cur, W, nxt, nullptr, &err)) {
                        std::cerr << "[FAIL] warmup plain W=" << W << ": " << err << "\n";
                        return 1;
                    }
                    for (int w = 0; w < W; ++w) cur[w] = nxt[w];
                }
            }
            // Timed run
            std::vector<std::vector<int32_t>> out(static_cast<size_t>(W));
            int32_t cur[4] = {}, nxt[4] = {};
            ple_cold_start(runner);
            for (int w = 0; w < W; ++w) {
                runner.reset_slot(w);
                runner.bind_slot(w);
                runner.forward_tokens(pids[w].data(), static_cast<int>(pids[w].size()), cur[w], nullptr, false, &err);
                out[w].push_back(cur[w]);
            }
            auto t0 = std::chrono::steady_clock::now();
            for (int t = 0; t < gen_tokens; ++t) {
                if (!runner.forward_batch_plain_w(sids, cur, W, nxt, nullptr, &err)) {
                    std::cerr << "[FAIL] plain W=" << W << " step " << t << ": " << err << "\n";
                    return 1;
                }
                for (int w = 0; w < W; ++w) { cur[w] = nxt[w]; out[w].push_back(nxt[w]); }
            }
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            int total_toks = W * gen_tokens;
            double agg_tps = total_toks / std::max(sec, 1e-6);
            int all_eq = 0, all_tot = 0;
            for (int w = 0; w < W; ++w) {
                int eq = 0;
                for (size_t i = 0; i < ref[w].size(); ++i) {
                    if (out[w][i] == ref[w][i]) ++eq;
                    else break;
                }
                all_eq += eq;
                all_tot += static_cast<int>(ref[w].size());
            }
            std::printf("[PLAIN W=%d] %d tok in %.3f s -> %.2f agg tok/s (%.2f/stream, %.2f ms/step) | exact=%d/%d\n",
                        W, total_toks, sec, agg_tps, agg_tps / W, 1000.0 * sec / gen_tokens, all_eq, all_tot);
        }

        // 3. W-way Fused Lossless Dynamic 1207 MTP + Suffix (W*(K+1)<=16: W=1->K4, W=2->K5, W=3->K4, W=4->K3)
        static constexpr int kDynK[5] = {0, 4, 5, 4, 3};
        for (int W : {1, 2, 3, 4}) {
            if (W > runner.max_slots()) continue;
            const int k_for_w = kDynK[W];
            const int sids[4] = {0, 1, 2, 3};
            // Warmup capture (2 rounds)
            {
                int32_t cur[4] = {};
                for (int w = 0; w < W; ++w) {
                    runner.reset_slot(w);
                    runner.bind_slot(w);
                    runner.forward_tokens(pids[w].data(), static_cast<int>(pids[w].size()), cur[w], nullptr, false, &err, true);
                }
                std::vector<int32_t> em[4];
                int acc[4] = {};
                for (int r = 0; r < 2; ++r) {
                    if (!runner.decode_mtp_batch_w_round(sids, cur, W, em, acc, &err)) {
                        std::cerr << "[FAIL] warmup mtp W=" << W << ": " << err << "\n";
                        return 1;
                    }
                    for (int w = 0; w < W; ++w) cur[w] = em[w].back();
                }
            }
            // Timed run until all W streams reach gen_tokens + 1
            std::vector<std::vector<int32_t>> out(static_cast<size_t>(W));
            int32_t cur[4] = {};
            ple_cold_start(runner);
            for (int w = 0; w < W; ++w) {
                runner.reset_slot(w);
                runner.bind_slot(w);
                runner.forward_tokens(pids[w].data(), static_cast<int>(pids[w].size()), cur[w], nullptr, false, &err, true);
                out[w].push_back(cur[w]);
            }
            ple_report(runner, "skip", 0);
            std::vector<int32_t> em[4];
            int acc[4] = {};
            int tot_emitted = 0, tot_acc = 0, tot_prop = 0, rounds = 0;
            auto t0 = std::chrono::steady_clock::now();
            while (true) {
                bool done = true;
                for (int w = 0; w < W; ++w) {
                    if (static_cast<int>(out[w].size()) < gen_tokens + 1) { done = false; break; }
                }
                if (done) break;
                if (!runner.decode_mtp_batch_w_round(sids, cur, W, em, acc, &err)) {
                    std::cerr << "[FAIL] mtp W=" << W << " round " << rounds << ": " << err << "\n";
                    return 1;
                }
                for (int w = 0; w < W; ++w) {
                    for (int32_t x : em[w]) out[w].push_back(x);
                    cur[w] = out[w].back();
                    tot_emitted += static_cast<int>(em[w].size());
                    tot_acc += acc[w];
                    tot_prop += k_for_w;
                }
                ++rounds;
            }
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            double agg_tps = tot_emitted / std::max(sec, 1e-6);
            int all_eq = 0, all_tot = 0;
            for (int w = 0; w < W; ++w) {
                int cmp = std::min(static_cast<int>(ref[w].size()), static_cast<int>(out[w].size()));
                int eq = 0;
                for (int i = 0; i < cmp; ++i) {
                    if (out[w][i] == ref[w][i]) ++eq;
                    else break;
                }
                all_eq += eq;
                all_tot += cmp;
            }
            std::printf("[MTP-DYN W=%d K=%d] %d tok in %.3f s -> %.2f agg tok/s (%.2f/stream) | acc=%.1f%% | %.2f tok/rd/stream | exact=%d/%d\n",
                        W, k_for_w, tot_emitted, sec, agg_tps, agg_tps / W,
                        100.0 * tot_acc / std::max(tot_prop, 1),
                        static_cast<double>(tot_emitted) / std::max(rounds * W, 1),
                        all_eq, all_tot);
            std::printf("    [ROUND] %.3f ms/round over %d rounds\n", 1000.0 * sec / std::max(rounds, 1), rounds);
            ple_report(runner, "mtp-dyn", rounds);
        }

        // 4. CoW Prefix Checkpoint Export + Restore Exactness & Latency Test
        {
            const std::string sys_prefix =
                "<|im_start|>system\nYou are an expert C++20 and CUDA systems engineer specializing in "
                "RTX 4060 Ti Ada sm_89 tensor core GEMM, WDDM CUDA Graph optimization, paged k4v4 KV caches, "
                "and lossless speculative decoding.<|im_end|>\n";
            const std::string user_turn =
                "<|im_start|>user\nWrite a 5-line summary of why shared memory bank conflicts hurt GEMV.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n</think>\n";
            auto pref_ids = tok.encode(sys_prefix, true);
            auto full_ids = tok.encode(sys_prefix + user_turn, true);
            std::vector<int32_t> suf_ids(full_ids.begin() + static_cast<ptrdiff_t>(pref_ids.size()), full_ids.end());

            // Reference on slot 2: exact 2-step prefill (prefix + suffix) without checkpointing!
            runner.reset_slot(2);
            runner.bind_slot(2);
            int32_t cold_t = 0;
            runner.forward_tokens(pref_ids.data(), static_cast<int>(pref_ids.size()), cold_t, nullptr, false, &err);
            runner.forward_tokens(suf_ids.data(), static_cast<int>(suf_ids.size()), cold_t, nullptr, false, &err);
            std::vector<int32_t> cold_seq = {cold_t};
            for (int t = 0; t < 48; ++t) {
                int32_t nxt = 0;
                runner.forward_tokens(&cold_seq.back(), 1, nxt, nullptr, false, &err);
                cold_seq.push_back(nxt);
            }

            // Export warm-MTP prefix on slot 0 -> restore on slot 1 -> decode suffix with warm MTP!
            runner.reset_slot(0);
            runner.bind_slot(0);
            int32_t dummy = 0;
            runner.forward_tokens(pref_ids.data(), static_cast<int>(pref_ids.size()), dummy, nullptr, false, &err, true);
            qwen4::Qwen4CudaRunner::SlotCheckpoint ckpt;
            auto te0 = std::chrono::steady_clock::now();
            if (!runner.export_slot_checkpoint(0, ckpt, &err)) {
                std::cerr << "[FAIL] export_slot_checkpoint: " << err << "\n";
                return 1;
            }
            auto te1 = std::chrono::steady_clock::now();
            runner.reset_slot(0);  // prove CoW pages survive slot 0 reset!

            auto tr0 = std::chrono::steady_clock::now();
            if (!runner.restore_slot_checkpoint(1, ckpt, &err)) {
                std::cerr << "[FAIL] restore_slot_checkpoint: " << err << "\n";
                return 1;
            }
            auto tr1 = std::chrono::steady_clock::now();
            const int restored_mtp_pos = runner.slot_mtp_seq_pos(1);
            runner.seed_slot_suffix(1, pref_ids.data(), static_cast<int>(pref_ids.size()));
            runner.bind_slot(1);
            int32_t warm_t = 0;
            runner.forward_tokens(suf_ids.data(), static_cast<int>(suf_ids.size()), warm_t, nullptr, false, &err, true);
            std::vector<int32_t> warm_seq = {warm_t};
            while (static_cast<int>(warm_seq.size()) < static_cast<int>(cold_seq.size())) {
                std::vector<int32_t> em;
                int acc = 0;
                if (!runner.decode_mtp_adapt_tree_round(warm_seq.back(), em, acc, &err)) {
                    std::cerr << "[FAIL] warm-ckpt adapt decode: " << err << "\n";
                    return 1;
                }
                for (int32_t t : em) warm_seq.push_back(t);
            }
            int ceq = 0;
            for (size_t i = 0; i < cold_seq.size(); ++i) {
                if (warm_seq[i] == cold_seq[i]) ++ceq;
                else break;
            }
            const double ckpt_mib = ckpt.host_bytes() / (1024.0 * 1024.0);

            // Wave S3: Persistent SSD Checkpoint round-trip + CRC32 tamper rejection test!
            {
                const std::string ssd_path = (std::filesystem::temp_directory_path() / "qwen4_s3_ckpt_test.bin").string();
                qwen4::Qwen4CudaRunner::SsdCheckpointPayload snap;
                auto ts0 = std::chrono::steady_clock::now();
                size_t file_bytes = 0;
                if (!runner.snapshot_checkpoint_for_ssd(ckpt, pref_ids, snap, &err) ||
                    !qwen4::Qwen4CudaRunner::write_ssd_checkpoint_file(snap, ssd_path, &file_bytes, &err)) {
                    std::cerr << "[FAIL] SSD checkpoint write: " << err << "\n";
                    return 1;
                }
                auto ts1 = std::chrono::steady_clock::now();

                // Wipe ALL RAM + VRAM state before reloading strictly from SSD!
                runner.release_checkpoint(ckpt);
                for (int s = 0; s < runner.max_slots(); ++s) runner.reset_slot(s);

                std::vector<int32_t> peek_toks;
                uint64_t peek_bytes = 0;
                if (!qwen4::Qwen4CudaRunner::peek_ssd_checkpoint_file(
                        ssd_path, runner.model_fingerprint(), peek_toks, peek_bytes, &err) ||
                    peek_toks != pref_ids) {
                    std::cerr << "[FAIL] SSD checkpoint peek mismatch: " << err << "\n";
                    return 1;
                }

                auto tl0 = std::chrono::steady_clock::now();
                if (!runner.load_ssd_checkpoint_to_slot(2, ssd_path, nullptr, &err)) {
                    std::cerr << "[FAIL] SSD checkpoint load: " << err << "\n";
                    return 1;
                }
                auto tl1 = std::chrono::steady_clock::now();
                const int ssd_mtp_pos = runner.slot_mtp_seq_pos(2);
                runner.seed_slot_suffix(2, pref_ids.data(), static_cast<int>(pref_ids.size()));
                runner.bind_slot(2);
                int32_t ssd_t = 0;
                runner.forward_tokens(suf_ids.data(), static_cast<int>(suf_ids.size()), ssd_t, nullptr, false, &err, true);
                std::vector<int32_t> ssd_seq = {ssd_t};
                while (static_cast<int>(ssd_seq.size()) < static_cast<int>(cold_seq.size())) {
                    std::vector<int32_t> em;
                    int acc = 0;
                    if (!runner.decode_mtp_adapt_tree_round(ssd_seq.back(), em, acc, &err)) {
                        std::cerr << "[FAIL] SSD adapt decode: " << err << "\n";
                        return 1;
                    }
                    for (int32_t t : em) ssd_seq.push_back(t);
                }
                int seq_eq = 0;
                for (size_t i = 0; i < cold_seq.size(); ++i) {
                    if (ssd_seq[i] == cold_seq[i]) ++seq_eq;
                    else break;
                }

                // Flip 1 byte in payload -> CRC32 MUST reject!
                {
                    std::fstream fs(ssd_path, std::ios::in | std::ios::out | std::ios::binary);
                    fs.seekg(200);
                    char b = 0;
                    fs.read(&b, 1);
                    b ^= 0x55;
                    fs.seekp(200);
                    fs.write(&b, 1);
                    fs.flush();
                }
                std::string crc_err;
                const bool rejected = !runner.load_ssd_checkpoint_to_slot(3, ssd_path, nullptr, &crc_err);
                std::error_code rm_ec;
                std::filesystem::remove(ssd_path, rm_ec);
                for (int s = 0; s < runner.max_slots(); ++s) runner.reset_slot(s);
                std::printf("[SSD-CKPT] file=%.2f MiB | write=%.2f ms | load=%.2f ms | mtp_pos=%d | exact=%d/%zu | crc_reject=%s | free_pages=%d/%d\n",
                            file_bytes / (1024.0 * 1024.0),
                            std::chrono::duration<double, std::milli>(ts1 - ts0).count(),
                            std::chrono::duration<double, std::milli>(tl1 - tl0).count(),
                            ssd_mtp_pos, seq_eq, cold_seq.size(),
                            rejected ? "PASS" : "FAIL",
                            runner.kv_pool().free_page_count(), runner.kv_pool().num_pages());
                if (seq_eq != static_cast<int>(cold_seq.size()) || !rejected) {
                    std::cerr << "[FAIL] SSD checkpoint parity or CRC32 check failed!\n";
                    return 1;
                }
            }

            size_t vf_end = 0, vt_end = 0;
            cudaMemGetInfo(&vf_end, &vt_end);
            std::printf("[PREFIX-CKPT WARM-MTP] prefix=%zu tok | mtp_pos=%d | ckpt=%.2f MiB | export=%.2f ms | restore=%.2f ms | exact=%d/%zu | free_pages=%d/%d | VRAM=%.1f MiB | RSS=%.1f MiB\n",
                        pref_ids.size(), restored_mtp_pos, ckpt_mib,
                        std::chrono::duration<double, std::milli>(te1 - te0).count(),
                        std::chrono::duration<double, std::milli>(tr1 - tr0).count(),
                        ceq, cold_seq.size(),
                        runner.kv_pool().free_page_count(), runner.kv_pool().num_pages(),
                        (vt_end - vf_end) / (1024.0 * 1024.0), get_process_rss_mib());
        }

        // 5. Long-Context (> 2,048 tokens) Sparse QSA Exactness Parity Test:
        //    Verifies multi_w maintains pk_pool_layer / qsa_raw_k_tail_ across the 2,048 boundary
        //    and matches single-stream sparse QSA top-512-block attention bit-for-bit!
        {
            std::string long_text = "<|im_start|>system\nYou are an expert C++20 and CUDA engineer.<|im_end|>\n<|im_start|>user\n";
            for (int sec = 0; sec < 85; ++sec) {
                long_text += "Section " + std::to_string(sec) + ": kernel tile " + std::to_string(sec * 17 + 3)
                    + " processes warp group " + std::to_string(sec % 8)
                    + " with stride " + std::to_string(128 + sec * 4)
                    + " and L2 budget " + std::to_string(32 - (sec % 15)) + " MiB.\n";
            }
            long_text += "Summarize the primary GPU memory bottleneck in 3 concise bullet points.<|im_end|>\n"
                         "<|im_start|>assistant\n<think>\n</think>\n";
            std::vector<int32_t> long_p = tok.encode(long_text, true);
            const int n_gen_long = 24;

            // Prefill long_p ONCE and export a shared SlotCheckpoint so all decode modes start from
            // 100% bit-identical prefilled KV/GDN/PLE state (isolating decode parity from T=1024 prefill atomics).
            runner.reset_slot(0);
            runner.bind_slot(0);
            int32_t r0 = 0;
            if (!runner.forward_tokens(long_p.data(), static_cast<int>(long_p.size()), r0, nullptr, false, &err, true)) {
                std::cerr << "[FAIL] long-ctx ref prefill: " << err << "\n";
                return 1;
            }
            qwen4::Qwen4CudaRunner::SlotCheckpoint long_ckpt;
            if (!runner.export_slot_checkpoint(0, long_ckpt, &err)) {
                std::cerr << "[FAIL] long-ctx export ckpt: " << err << "\n";
                return 1;
            }

            // Single-stream sparse QSA reference on slot 0
            std::vector<int32_t> lref = {r0};
            for (int t = 0; t < n_gen_long; ++t) {
                int32_t nxt = 0;
                if (!runner.forward_tokens(&lref.back(), 1, nxt, nullptr, false, &err)) {
                    std::cerr << "[FAIL] long-ctx ref decode: " << err << "\n";
                    return 1;
                }
                lref.push_back(nxt);
            }

            // Mixed 2-way batch: slot 0 at >2,048 tokens (sparse QSA) + slot 1 at short prompt (<2,048)!
            runner.reset_slot(0);
            runner.reset_slot(1);
            int32_t cur2[2] = {r0, 0}, nxt2[2] = {};
            if (!runner.restore_slot_checkpoint(0, long_ckpt, &err)) {
                std::cerr << "[FAIL] long-ctx restore plain_w2: " << err << "\n";
                return 1;
            }
            runner.seed_slot_suffix(0, long_p.data(), static_cast<int>(long_p.size()));
            runner.bind_slot(1);
            runner.forward_tokens(pids[1].data(), static_cast<int>(pids[1].size()), cur2[1], nullptr, false, &err, true);
            const int sids2[2] = {0, 1};
            std::vector<int32_t> lplain = {cur2[0]};
            for (int t = 0; t < n_gen_long; ++t) {
                if (!runner.forward_batch_plain_w(sids2, cur2, 2, nxt2, nullptr, &err)) {
                    std::cerr << "[FAIL] long-ctx plain_w: " << err << "\n";
                    return 1;
                }
                cur2[0] = nxt2[0];
                cur2[1] = nxt2[1];
                lplain.push_back(nxt2[0]);
            }
            int eq_lp = 0;
            for (size_t i = 0; i < lref.size(); ++i) { if (lplain[i] == lref[i]) ++eq_lp; else break; }

            // Mixed 2-way Fused MTP K=3 at >2,048 tokens!
            runner.reset_slot(0);
            runner.reset_slot(1);
            cur2[0] = r0;
            if (!runner.restore_slot_checkpoint(0, long_ckpt, &err)) {
                std::cerr << "[FAIL] long-ctx restore mtp_w2: " << err << "\n";
                return 1;
            }
            runner.seed_slot_suffix(0, long_p.data(), static_cast<int>(long_p.size()));
            runner.bind_slot(1);
            runner.forward_tokens(pids[1].data(), static_cast<int>(pids[1].size()), cur2[1], nullptr, false, &err, true);
            std::vector<int32_t> lmtp = {cur2[0]};
            std::vector<int32_t> em2[2];
            int acc2[2] = {};
            while (static_cast<int>(lmtp.size()) < n_gen_long + 1) {
                if (!runner.decode_mtp_batch_w_round(sids2, cur2, 2, em2, acc2, &err)) {
                    std::cerr << "[FAIL] long-ctx mtp_w: " << err << "\n";
                    return 1;
                }
                for (int32_t x : em2[0]) lmtp.push_back(x);
                cur2[0] = lmtp.back();
                cur2[1] = em2[1].back();
            }
            int eq_lm = 0;
            const int cmp_lm = std::min(static_cast<int>(lref.size()), static_cast<int>(lmtp.size()));
            for (int i = 0; i < cmp_lm; ++i) { if (lmtp[i] == lref[i]) ++eq_lm; else break; }

            // C=1 ADAPT-TREE at >2,048 tokens (Wave S4: full CUDA Graph + deterministic Top-512!)
            runner.reset_slot(0);
            if (!runner.restore_slot_checkpoint(0, long_ckpt, &err)) {
                std::cerr << "[FAIL] long-ctx restore adapt: " << err << "\n";
                return 1;
            }
            runner.seed_slot_suffix(0, long_p.data(), static_cast<int>(long_p.size()));
            runner.bind_slot(0);
            std::vector<int32_t> ladapt = {r0};
            while (static_cast<int>(ladapt.size()) < n_gen_long + 1) {
                std::vector<int32_t> em; int acc = 0;
                if (!runner.decode_mtp_adapt_tree_round(ladapt.back(), em, acc, &err)) {
                    std::cerr << "[FAIL] long-ctx adapt_tree: " << err << "\n";
                    return 1;
                }
                for (int32_t x : em) ladapt.push_back(x);
            }
            int eq_la = 0;
            const int cmp_la = std::min(static_cast<int>(lref.size()), static_cast<int>(ladapt.size()));
            for (int i = 0; i < cmp_la; ++i) { if (ladapt[i] == lref[i]) ++eq_la; else break; }

            runner.release_checkpoint(long_ckpt);
            for (int s = 0; s < runner.max_slots(); ++s) runner.reset_slot(s);
            std::printf("[LONG-CTX >2K SPARSE QSA] pos=%zu | plain_w2 exact=%d/%zu | mtp_w2 exact=%d/%d | adapt_c1 exact=%d/%d | free_pages=%d/%d\n",
                        long_p.size(), eq_lp, lref.size(), eq_lm, cmp_lm, eq_la, cmp_la,
                        runner.kv_pool().free_page_count(), runner.kv_pool().num_pages());
            if (eq_lp < static_cast<int>(lref.size()) || eq_lm < cmp_lm || eq_la < cmp_la) {
                std::printf("  ref[:6]: %d %d %d %d %d %d | plain[:6]: %d %d %d %d %d %d | mtp[:6]: %d %d %d %d %d %d | adapt[:6]: %d %d %d %d %d %d\n",
                            lref[0], lref[1], lref[2], lref[3], lref[4], lref[5],
                            lplain[0], lplain[1], lplain[2], lplain[3], lplain[4], lplain[5],
                            lmtp[0], lmtp[1], lmtp[2], lmtp[3], lmtp[4], lmtp[5],
                            ladapt[0], ladapt[1], ladapt[2], ladapt[3], ladapt[4], ladapt[5]);
                return 1;
            }
        }

        // 6. Wave S4: Exact Lossless Stochastic Rejection-Sampling MTP Benchmark (temp=0.7, top_p=0.95) for W=1 & W=4!
        for (int W : {1, 4}) {
            maxout::SamplingParams sps[4]{};
            for (int w = 0; w < W; ++w) {
                sps[w].temperature = 0.7f;
                sps[w].top_p = 0.95f;
                sps[w].seed = 42ULL + static_cast<uint64_t>(w) * 997ULL;
            }
            // Warmup 1 round so CUDA graphs are hot
            {
                int sids[4] = {0, 1, 2, 3};
                int32_t ctoks[4] = {};
                uint64_t salts[4] = {16, 32, 48, 64};
                for (int w = 0; w < W; ++w) {
                    runner.reset_slot(w);
                    runner.bind_slot(w);
                    runner.forward_tokens(pids[w].data(), static_cast<int>(pids[w].size()), ctoks[w], nullptr, false, &err, true);
                }
                std::vector<int32_t> em[4]; int acc[4] = {};
                runner.decode_mtp_batch_w_sampled_round(sids, ctoks, sps, salts, nullptr, W, em, acc, &err);
            }
            int sids[4] = {0, 1, 2, 3};
            int32_t ctoks[4] = {};
            for (int w = 0; w < W; ++w) {
                runner.reset_slot(w);
                runner.bind_slot(w);
                runner.forward_tokens(pids[w].data(), static_cast<int>(pids[w].size()), ctoks[w], nullptr, false, &err, true);
            }
            int gen_cnt[4] = {};
            int tot_acc = 0, tot_emitted = 0, rounds = 0;
            auto ts0 = std::chrono::steady_clock::now();
            while (true) {
                bool done_all = true;
                for (int w = 0; w < W; ++w) if (gen_cnt[w] < gen_tokens) done_all = false;
                if (done_all) break;
                uint64_t salts[4] = {};
                for (int w = 0; w < W; ++w) salts[w] = static_cast<uint64_t>(rounds + 1) * 16ULL + static_cast<uint64_t>(w) * 1000003ULL;
                std::vector<int32_t> em[4]; int acc[4] = {};
                if (!runner.decode_mtp_batch_w_sampled_round(sids, ctoks, sps, salts, nullptr, W, em, acc, &err)) {
                    std::cerr << "[FAIL] sampled MTP W=" << W << ": " << err << "\n";
                    return 1;
                }
                for (int w = 0; w < W; ++w) {
                    gen_cnt[w] += static_cast<int>(em[w].size());
                    tot_emitted += static_cast<int>(em[w].size());
                    tot_acc += acc[w];
                    ctoks[w] = em[w].back();
                }
                ++rounds;
            }
            auto ts1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(ts1 - ts0).count();
            for (int w = 0; w < W; ++w) runner.reset_slot(w);
            std::printf("[4WAY SAMPLED-MTP W=%d temp=0.7] %d tok in %.3f s -> %.2f agg tok/s (%.2f/stream) | %.2f tok/rd/stream | free_pages=%d/%d\n",
                        W, tot_emitted, sec, tot_emitted / std::max(sec, 1e-6),
                        (tot_emitted / std::max(sec, 1e-6)) / W,
                        static_cast<double>(tot_emitted) / std::max(rounds * W, 1),
                        runner.kv_pool().free_page_count(), runner.kv_pool().num_pages());
        }

        // 6b. Wave S4: >4096 Distinct Penalized Token IDs Exact Full-Map Fallback Parity Test!
        {
            maxout::SamplingParams sp_pen{};
            sp_pen.temperature = 0.7f;
            sp_pen.top_p = 0.95f;
            sp_pen.repetition_penalty = 1.35f;
            sp_pen.presence_penalty = 0.5f;
            sp_pen.frequency_penalty = 0.25f;
            sp_pen.seed = 12345ULL;

            // Build >4096 distinct penalized token IDs (5,000 IDs covering 0..4999 + prompt tokens)
            std::unordered_map<int32_t, int> big_counts;
            big_counts.reserve(5200);
            for (int32_t tid = 0; tid < 5000; ++tid) big_counts[tid] = 1 + (tid % 4);
            for (int32_t tid : pids[0]) big_counts[tid] += 2;
            const int n_steps = 8;

            // Reference: forward_batch_plain_w + exact host maxout::sample_logits_host on full map
            runner.reset_slot(0);
            runner.bind_slot(0);
            int32_t ref_cur = 0;
            runner.forward_tokens(pids[0].data(), static_cast<int>(pids[0].size()), ref_cur, nullptr, false, &err, true);
            std::unordered_map<int32_t, int> ref_tc = big_counts;
            std::vector<int32_t> ref_out;
            int sid0 = 0;
            for (int st = 0; st < n_steps; ++st) {
                int32_t dummy = 0;
                std::vector<uint16_t> lg16[1];
                if (!runner.forward_batch_plain_w(&sid0, &ref_cur, 1, &dummy, lg16, &err)) {
                    std::cerr << "[FAIL] pen>4096 ref plain: " << err << "\n";
                    return 1;
                }
                std::vector<float> lg32(lg16[0].size());
                for (size_t i = 0; i < lg16[0].size(); ++i) {
                    uint16_t h = lg16[0][i];
                    uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
                    uint32_t e = (h >> 10) & 0x1fu;
                    uint32_t m = h & 0x3ffu;
                    uint32_t f = (e == 0) ? (m == 0 ? s : 0u) : (e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13)));
                    if (e == 0 && m != 0) {
                        int sh = 0; while ((m & 0x400u) == 0) { m <<= 1; ++sh; }
                        f = s | (static_cast<uint32_t>(113 - sh) << 23) | ((m & 0x3ffu) << 13);
                    }
                    std::memcpy(&lg32[i], &f, sizeof(float));
                }
                const uint64_t salt = static_cast<uint64_t>(st + 1) * 16ULL;
                const int32_t tok = maxout::sample_logits_host(lg32.data(), static_cast<int>(lg32.size()), sp_pen, salt, &ref_tc);
                ref_tc[tok] += 1;
                ref_out.push_back(tok);
                ref_cur = tok;
            }

            // Candidate: decode_mtp_batch_w_sampled_round with exact same >4096-ID map
            runner.reset_slot(0);
            runner.bind_slot(0);
            int32_t tst_cur = 0;
            runner.forward_tokens(pids[0].data(), static_cast<int>(pids[0].size()), tst_cur, nullptr, false, &err, true);
            std::unordered_map<int32_t, int> tst_tc = big_counts;
            std::vector<int32_t> tst_out;
            int tot_acc_pen = 0;
            for (int st = 0; st < n_steps; ++st) {
                const uint64_t salt = static_cast<uint64_t>(st + 1) * 16ULL;
                const std::unordered_map<int32_t, int>* tcs[1] = {&tst_tc};
                std::vector<int32_t> em[1]; int acc[1] = {};
                if (!runner.decode_mtp_batch_w_sampled_round(&sid0, &tst_cur, &sp_pen, &salt, tcs, 1, em, acc, &err)) {
                    std::cerr << "[FAIL] pen>4096 sampled round: " << err << "\n";
                    return 1;
                }
                tot_acc_pen += acc[0];
                for (int32_t tok : em[0]) {
                    tst_tc[tok] += 1;
                    tst_out.push_back(tok);
                    tst_cur = tok;
                }
            }
            runner.reset_slot(0);
            int eq_pen = 0;
            const int cmp_pen = std::min(static_cast<int>(ref_out.size()), static_cast<int>(tst_out.size()));
            for (int i = 0; i < cmp_pen; ++i) { if (ref_out[i] == tst_out[i]) ++eq_pen; else break; }
            std::printf("[4WAY PENALTY >4096 EXACT FALLBACK] distinct_ids=%zu | exact=%d/%d | fallback_acc=%d | free_pages=%d/%d\n",
                        big_counts.size(), eq_pen, n_steps, tot_acc_pen,
                        runner.kv_pool().free_page_count(), runner.kv_pool().num_pages());
            if (eq_pen != n_steps || tot_acc_pen != 0) {
                std::cerr << "[FAIL] >4096 distinct penalized IDs parity mismatch!\n";
                return 1;
            }
        }
        return 0;
    }

    if (bench_long_ctx > 0) {
        qwen4::Qwen4Tokenizer tok;
        if (!tok.load(model_dir, &err)) {
            std::cerr << "[FAIL] tokenizer.load: " << err << "\n";
            return 1;
        }
        // Construct realistic structured prompt with >= bench_long_ctx tokens
        std::string text = "<|im_start|>system\nYou are an expert C++20 and CUDA systems engineer.<|im_end|>\n<|im_start|>user\n";
        std::vector<int32_t> long_p = tok.encode(text, true);
        std::string suffix = "Summarize the key kernel optimization and memory bottlenecks in 4 concise technical bullet points.<|im_end|>\n"
                             "<|im_start|>assistant\n<think>\n</think>\n";
        std::vector<int32_t> suf_ids = tok.encode(suffix, true);
        int sec = 0;
        while (static_cast<int>(long_p.size() + suf_ids.size()) < bench_long_ctx) {
            std::string line = "Module " + std::to_string(sec) + ": CUDA tile " + std::to_string(sec * 17 + 3)
                + " executes warp group " + std::to_string(sec % 8)
                + " with EXL3 K=2.5 stride " + std::to_string(128 + (sec % 32) * 4)
                + " and L2 budget " + std::to_string(32 - (sec % 15)) + " MiB on sm_89.\n";
            auto ltoks = tok.encode(line, true);
            long_p.insert(long_p.end(), ltoks.begin(), ltoks.end());
            ++sec;
        }
        if (static_cast<int>(long_p.size() + suf_ids.size()) > bench_long_ctx) {
            long_p.resize(static_cast<size_t>(std::max(1, bench_long_ctx - static_cast<int>(suf_ids.size()))));
        }
        long_p.insert(long_p.end(), suf_ids.begin(), suf_ids.end());

        const bool graph_on = !(std::getenv("QWEN4_CUDA_GRAPH") && std::getenv("QWEN4_CUDA_GRAPH")[0] == '0');
        std::printf("\n=== WAVE S4 LONG-CONTEXT DECODE BENCH (ctx=%zu tok, gen=%d, graph=%s, max_slots=%d) ===\n",
                    long_p.size(), gen_tokens,
                    graph_on ? "ON(graph)" : "OFF(eager)",
                    runner.max_slots());

        // Prefill ONCE and export a CoW SlotCheckpoint so all modes start from 100% bit-identical state!
        runner.reset_slot(0);
        runner.bind_slot(0);
        int32_t p0 = 0;
        if (!runner.forward_tokens(long_p.data(), static_cast<int>(long_p.size()), p0, nullptr, false, &err, true)) {
            std::cerr << "[FAIL] long-ctx prefill: " << err << "\n";
            return 1;
        }
        qwen4::Qwen4CudaRunner::SlotCheckpoint base_ckpt;
        if (!runner.export_slot_checkpoint(0, base_ckpt, &err)) {
            std::cerr << "[FAIL] long-ctx export base_ckpt: " << err << "\n";
            return 1;
        }
        auto restore_base = [&](int slot_id) -> bool {
            runner.reset_slot(slot_id);
            if (!runner.restore_slot_checkpoint(slot_id, base_ckpt, &err)) {
                std::cerr << "[FAIL] long-ctx restore slot " << slot_id << ": " << err << "\n";
                return false;
            }
            runner.seed_slot_suffix(slot_id, long_p.data(), static_cast<int>(long_p.size()));
            ple_cold_start(runner);
            return true;
        };

        // 1. Plain 1W (warmup 1 step, then restore & time full gen_tokens)
        {
            int32_t wt = p0, wn = 0;
            runner.forward_tokens(&wt, 1, wn, nullptr, false, &err);
        }
        if (!restore_base(0)) return 1;
        runner.bind_slot(0);
        std::vector<int32_t> plain_seq = {p0};
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < gen_tokens; ++i) {
            int32_t nxt = 0;
            if (!runner.forward_tokens(&plain_seq.back(), 1, nxt, nullptr, false, &err)) {
                std::cerr << "[FAIL] long-ctx plain step: " << err << "\n";
                return 1;
            }
            plain_seq.push_back(nxt);
        }
        auto t1 = std::chrono::steady_clock::now();
        double s_plain = std::chrono::duration<double>(t1 - t0).count();
        std::printf("  [PLAIN 1W   ctx=%zu] %d tok in %.3f s -> %.2f tok/s (%.2f ms/tok)\n",
                    long_p.size(), gen_tokens, s_plain, gen_tokens / std::max(s_plain, 1e-6),
                    1000.0 * s_plain / std::max(gen_tokens, 1));
        std::printf("  [PLAIN-HASH ctx=%zu] tokens=%016llx\n", long_p.size(),
                    static_cast<unsigned long long>(qwen4::Qwen4CudaRunner::hash_tokens_fnv1a(plain_seq.data(), plain_seq.size())));

        // 2. Linear 1207 MTP K=4
        {
            if (!restore_base(0)) return 1;
            runner.bind_slot(0);
            std::vector<int32_t> we; int wa = 0;
            runner.decode_mtp_round(p0, 4, we, wa, &err);

            if (!restore_base(0)) return 1;
            runner.bind_slot(0);
            std::vector<int32_t> mseq = {p0};
            int rounds = 0;
            auto tm0 = std::chrono::steady_clock::now();
            while (static_cast<int>(mseq.size()) < gen_tokens + 1) {
                std::vector<int32_t> em; int acc = 0;
                if (!runner.decode_mtp_round(mseq.back(), 4, em, acc, &err)) return 1;
                for (int32_t x : em) mseq.push_back(x);
                ++rounds;
            }
            auto tm1 = std::chrono::steady_clock::now();
            double sm = std::chrono::duration<double>(tm1 - tm0).count();
            int n_new = static_cast<int>(mseq.size()) - 1;
            int cmp = std::min(static_cast<int>(plain_seq.size()), static_cast<int>(mseq.size()));
            int eq = 0; for (int i = 0; i < cmp; ++i) { if (plain_seq[i] == mseq[i]) ++eq; else break; }
            std::printf("  [MTP K=4    ctx=%zu] %d tok in %.3f s -> %.2f tok/s | %.2f tok/rd | exact=%d/%d\n",
                        long_p.size(), n_new, sm, n_new / std::max(sm, 1e-6),
                        static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp);
            if (eq != cmp && graph_on) {
                std::cerr << "[FAIL] long-ctx MTP K=4 parity mismatch!\n";
                return 1;
            }
        }

        // 3. C=1 ADAPT-TREE (2 runs: verifies exact parity vs Plain 1W AND 100% run-to-run determinism!)
        {
            if (!restore_base(0)) return 1;
            runner.bind_slot(0);
            std::vector<int32_t> wseq = {p0};
            for (int r = 0; r < 8; ++r) {
                std::vector<int32_t> em; int acc = 0;
                if (!runner.decode_mtp_adapt_tree_round(wseq.back(), em, acc, &err)) break;
                for (int32_t x : em) wseq.push_back(x);
            }

            std::vector<int32_t> aseq1, aseq2;
            for (int run = 0; run < 2; ++run) {
                if (!restore_base(0)) return 1;
                runner.bind_slot(0);
                std::vector<int32_t> aseq = {p0};
                int rounds = 0;
                auto ta0 = std::chrono::steady_clock::now();
                while (static_cast<int>(aseq.size()) < gen_tokens + 1) {
                    std::vector<int32_t> em; int acc = 0;
                    if (!runner.decode_mtp_adapt_tree_round(aseq.back(), em, acc, &err)) return 1;
                    for (int32_t x : em) aseq.push_back(x);
                    ++rounds;
                }
                auto ta1 = std::chrono::steady_clock::now();
                double sa = std::chrono::duration<double>(ta1 - ta0).count();
                int n_new = static_cast<int>(aseq.size()) - 1;
                int cmp = std::min(static_cast<int>(plain_seq.size()), static_cast<int>(aseq.size()));
                int eq = 0; for (int i = 0; i < cmp; ++i) { if (plain_seq[i] == aseq[i]) ++eq; else break; }
                std::printf("  [ADAPT-TREE ctx=%zu run%d] %d tok in %.3f s -> %.2f tok/s | %.2f tok/rd | exact=%d/%d | %.3f ms/round\n",
                            long_p.size(), run + 1, n_new, sa, n_new / std::max(sa, 1e-6),
                            static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp, 1000.0 * sa / std::max(rounds, 1));
                ple_report(runner, "adapt", rounds);
                if (eq != cmp && graph_on) {
                    std::cerr << "[FAIL] long-ctx ADAPT-TREE parity mismatch!\n";
                    return 1;
                }
                if (run == 0) aseq1 = std::move(aseq); else aseq2 = std::move(aseq);
            }
            if (aseq1 != aseq2) { std::cerr << "[FAIL] long-ctx ADAPT-TREE non-deterministic across runs!\n"; return 1; }
            std::printf("  [ADAPT-TREE DET CHECK] run1 == run2 (%zu/%zu tokens, 100%% deterministic!)\n",
                        aseq1.size(), aseq2.size());
        }

        // 4. C=1 Stochastic Rejection-Sampling MTP (temp=0.7, top_p=0.95) at long context!
        {
            maxout::SamplingParams sp1{};
            sp1.temperature = 0.7f; sp1.top_p = 0.95f; sp1.seed = 42ULL;
            int sid0 = 0;
            if (!restore_base(0)) return 1;
            { uint64_t slt = 16; std::vector<int32_t> em; int acc = 0; int32_t s0 = p0;
              runner.decode_mtp_batch_w_sampled_round(&sid0, &s0, &sp1, &slt, nullptr, 1, &em, &acc, &err); }

            if (!restore_base(0)) return 1;
            int32_t cur = p0;
            int tot_em = 0, rounds = 0;
            auto ts0 = std::chrono::steady_clock::now();
            while (tot_em < gen_tokens) {
                uint64_t slt = static_cast<uint64_t>(rounds + 1) * 16ULL;
                std::vector<int32_t> em; int acc = 0;
                if (!runner.decode_mtp_batch_w_sampled_round(&sid0, &cur, &sp1, &slt, nullptr, 1, &em, &acc, &err)) return 1;
                tot_em += static_cast<int>(em.size());
                cur = em.back();
                ++rounds;
            }
            auto ts1 = std::chrono::steady_clock::now();
            double ss = std::chrono::duration<double>(ts1 - ts0).count();
            std::printf("  [SAMPLED C1 ctx=%zu temp=0.7] %d tok in %.3f s -> %.2f tok/s | %.2f tok/rd\n",
                        long_p.size(), tot_em, ss, tot_em / std::max(ss, 1e-6),
                        static_cast<double>(tot_em) / std::max(rounds, 1));
        }

        // 5. If max_slots >= 4, also benchmark W=4 Greedy MTP K=3 & W=4 Sampled temp=0.7 at long context!
        if (runner.max_slots() >= 4) {
            int sids4[4] = {0, 1, 2, 3};
            // Warmup & measure W=4 greedy MTP K=3
            for (int pass = 0; pass < 2; ++pass) {
                int32_t ctoks[4] = {p0, p0, p0, p0};
                for (int w = 0; w < 4; ++w) {
                    if (!restore_base(w)) return 1;
                }
                int target_n = (pass == 0) ? 4 : gen_tokens;
                std::vector<int32_t> seq0 = {ctoks[0]};
                int tot_em = 0, rounds = 0;
                auto tw0 = std::chrono::steady_clock::now();
                while (static_cast<int>(seq0.size()) < target_n + 1) {
                    std::vector<int32_t> em[4]; int acc[4] = {};
                    if (!runner.decode_mtp_batch_w_round(sids4, ctoks, 4, em, acc, &err)) return 1;
                    for (int32_t x : em[0]) seq0.push_back(x);
                    for (int w = 0; w < 4; ++w) { tot_em += static_cast<int>(em[w].size()); ctoks[w] = em[w].back(); }
                    ++rounds;
                }
                auto tw1 = std::chrono::steady_clock::now();
                if (pass == 1) {
                    double sw = std::chrono::duration<double>(tw1 - tw0).count();
                    int cmp = std::min(static_cast<int>(plain_seq.size()), static_cast<int>(seq0.size()));
                    int eq = 0; for (int i = 0; i < cmp; ++i) { if (plain_seq[i] == seq0[i]) ++eq; else break; }
                    std::printf("  [MTP W=4    ctx=%zu] %d tok in %.3f s -> %.2f agg tok/s (%.2f/s) | %.2f tok/rd/s | exact_s0=%d/%d | %.3f ms/round\n",
                                long_p.size(), tot_em, sw, tot_em / std::max(sw, 1e-6),
                                (tot_em / std::max(sw, 1e-6)) / 4.0,
                                static_cast<double>(tot_em) / std::max(rounds * 4, 1), eq, cmp, 1000.0 * sw / std::max(rounds, 1));
                    ple_report(runner, "mtp-w4", rounds);
                    if (eq != cmp && graph_on) { std::cerr << "[FAIL] long-ctx MTP W=4 parity mismatch!\n"; return 1; }
                }
            }
            // W=4 Sampled temp=0.7
            maxout::SamplingParams sps4[4]{};
            for (int w = 0; w < 4; ++w) { sps4[w].temperature = 0.7f; sps4[w].top_p = 0.95f; sps4[w].seed = 100ULL + w; }
            for (int pass = 0; pass < 2; ++pass) {
                int32_t ctoks[4] = {p0, p0, p0, p0};
                for (int w = 0; w < 4; ++w) {
                    if (!restore_base(w)) return 1;
                }
                int target_n = (pass == 0) ? 4 : gen_tokens;
                int gen0 = 0, tot_em = 0, rounds = 0;
                auto tw0 = std::chrono::steady_clock::now();
                while (gen0 < target_n) {
                    uint64_t salts[4] = {};
                    for (int w = 0; w < 4; ++w) salts[w] = static_cast<uint64_t>(rounds + 1) * 16ULL + static_cast<uint64_t>(w) * 1000003ULL;
                    std::vector<int32_t> em[4]; int acc[4] = {};
                    if (!runner.decode_mtp_batch_w_sampled_round(sids4, ctoks, sps4, salts, nullptr, 4, em, acc, &err)) return 1;
                    gen0 += static_cast<int>(em[0].size());
                    for (int w = 0; w < 4; ++w) { tot_em += static_cast<int>(em[w].size()); ctoks[w] = em[w].back(); }
                    ++rounds;
                }
                auto tw1 = std::chrono::steady_clock::now();
                if (pass == 1) {
                    double sw = std::chrono::duration<double>(tw1 - tw0).count();
                    std::printf("  [SAMPLED W4 ctx=%zu temp=0.7] %d tok in %.3f s -> %.2f agg tok/s (%.2f/s) | %.2f tok/rd/s | %.3f ms/round\n",
                                long_p.size(), tot_em, sw, tot_em / std::max(sw, 1e-6),
                                (tot_em / std::max(sw, 1e-6)) / 4.0,
                                static_cast<double>(tot_em) / std::max(rounds * 4, 1), 1000.0 * sw / std::max(rounds, 1));
                    ple_report(runner, "sampled-w4", rounds);
                }
            }
        }

        runner.release_checkpoint(base_ckpt);
        for (int s = 0; s < runner.max_slots(); ++s) runner.reset_slot(s);
        size_t vf_lc = 0, vt_lc = 0;
        cudaMemGetInfo(&vf_lc, &vt_lc);
        std::printf("  [LONG-CTX MEMORY] free_pages=%d/%d | VRAM=%.1f MiB | RSS=%.1f MiB\n",
                    runner.kv_pool().free_page_count(), runner.kv_pool().num_pages(),
                    (vt_lc - vf_lc) / (1024.0 * 1024.0), get_process_rss_mib());
        return 0;
    }

    if (run_suite) {
        const std::vector<std::pair<std::string, std::string>> suite = {
            {"code_edit",
             "<|im_start|>system\nYou are an expert C++20 and CUDA systems engineer.<|im_end|>\n"
             "<|im_start|>user\nRefactor this C++ ring buffer class to add thread-safe SPSC lock-free push/pop "
             "with acquire/release atomics and power-of-two masking, then write a complete unit test:\n"
             "```cpp\n"
             "template <typename T, size_t N>\n"
             "class RingBuffer {\n"
             "  T buf_[N];\n"
             "  size_t head_ = 0, tail_ = 0;\n"
             "public:\n"
             "  bool push(const T& v) { if ((head_ + 1) % N == tail_) return false; buf_[head_] = v; head_ = (head_ + 1) % N; return true; }\n"
             "  bool pop(T& out) { if (tail_ == head_) return false; out = buf_[tail_]; tail_ = (tail_ + 1) % N; return true; }\n"
             "};\n"
             "```<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
            {"json_tool",
             "<|im_start|>system\nRespond strictly with valid JSON tool calls matching the schema.<|im_end|>\n"
             "<|im_start|>user\nConvert the following deployment checklist into a JSON array of tool invocations "
             "with fields `step_id`, `tool`, `host`, `args`, `rollback_cmd`, and `timeout_sec`:\n"
             "1. Lock GPU on west.\n2. Pause Ink4060Server on 100.98.114.39.\n"
             "3. Run benchmark bench_exl3_baseline.py.\n4. Restore Ink4060Server and verify /api/status.\n"
             "5. Release GPU lock.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
            {"prose_tech",
             "<|im_start|>system\nYou are a concise technical writer.<|im_end|>\n"
             "<|im_start|>user\nExplain how QSA block-sparse attention and Gated DeltaNet hybrid layers "
             "work together to reduce KV cache memory bandwidth at 300K context length on a 16 GB GPU."
             "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
        };

        std::vector<std::vector<int32_t>> plain_outs(suite.size());
        double plain_sum = 0.0;
        std::printf("\n=== SUITE PLAIN 1W CUDA-GRAPH (tg%d) ===\n", gen_tokens);
        for (size_t si = 0; si < suite.size(); ++si) {
            auto pids = tok.encode(suite[si].second, true);
            // Warmup once on first prompt
            if (si == 0) {
                runner.reset_sequence();
                int32_t wt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), wt, nullptr, false, &err);
                for (int w = 0; w < 3; ++w) runner.forward_tokens(&wt, 1, wt, nullptr, false, &err);
            }
            ple_cold_start(runner);
            runner.reset_sequence();
            int32_t nt = 0;
            runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err);
            plain_outs[si].push_back(nt);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < gen_tokens; ++i) {
                int32_t cur = plain_outs[si].back();
                runner.forward_tokens(&cur, 1, nt, nullptr, false, &err);
                plain_outs[si].push_back(nt);
            }
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            double tps = gen_tokens / std::max(sec, 1e-6);
            plain_sum += tps;
            std::printf("  [PLAIN %-10s] %d tok in %.3f s -> %.2f tok/s (%.2f ms/tok)\n",
                        suite[si].first.c_str(), gen_tokens, sec, tps, 1000.0 / tps);
            // Bit check between builds and switches (outside the timed loop): FNV-1a of the plain tokens, and of the
            // full FP16 logits of 8 more plain steps.
            {
                uint64_t lh = 1469598103934665603ULL;
                std::vector<uint16_t> lg;
                int32_t cur = plain_outs[si].back(), nx = 0;
                for (int i = 0; i < 8; ++i) {
                    runner.forward_tokens(&cur, 1, nx, &lg, false, &err);
                    for (uint16_t v : lg) { lh ^= v; lh *= 1099511628211ULL; }
                    cur = nx;
                }
                std::printf("  [PLAIN-HASH %-10s] tokens=%016llx logits8=%016llx\n", suite[si].first.c_str(),
                            static_cast<unsigned long long>(qwen4::Qwen4CudaRunner::hash_tokens_fnv1a(
                                plain_outs[si].data(), plain_outs[si].size())),
                            static_cast<unsigned long long>(lh));
            }
        }
        std::printf("  [PLAIN AVG       ] %.2f tok/s\n", plain_sum / suite.size());

        for (int k_cfg : {4, 5, 6, 8}) {
            double mtp_sum = 0.0;
            std::printf("\n=== SUITE HYBRID 1207 MTP+SUFFIX K=%d CUDA-GRAPH (tg%d) ===\n", k_cfg, gen_tokens);
            for (size_t si = 0; si < suite.size(); ++si) {
                auto pids = tok.encode(suite[si].second, true);
                if (si == 0) {
                    runner.reset_sequence();
                    int32_t wt = 0;
                    runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), wt, nullptr, false, &err, true);
                    std::vector<int32_t> we; int wa = 0;
                    runner.decode_mtp_round(wt, k_cfg, we, wa, &err);
                }
                ple_cold_start(runner);
                ple_report(runner, "skip", 0);
                runner.reset_sequence();
                int32_t nt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err, true);
                std::vector<int32_t> mgen = {nt};
                int tot_acc = 0, tot_prop = 0, rounds = 0;
                auto t0 = std::chrono::steady_clock::now();
                while (static_cast<int>(mgen.size()) < gen_tokens + 1) {
                    std::vector<int32_t> em; int acc = 0;
                    if (!runner.decode_mtp_round(mgen.back(), k_cfg, em, acc, &err)) break;
                    for (int32_t x : em) mgen.push_back(x);
                    tot_acc += acc; tot_prop += k_cfg; ++rounds;
                }
                auto t1 = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(t1 - t0).count();
                int n_new = static_cast<int>(mgen.size()) - 1;
                double tps = n_new / std::max(sec, 1e-6);
                mtp_sum += tps;
                ple_report(runner, suite[si].first.c_str(), rounds);
                int cmp = std::min(static_cast<int>(plain_outs[si].size()), static_cast<int>(mgen.size()));
                int eq = 0;
                for (int i = 0; i < cmp; ++i) { if (plain_outs[si][i] == mgen[i]) ++eq; else break; }
                if (eq < cmp) {
                    std::printf("  [MTP K=%d %-10s] %d tok in %.3f s -> %.2f tok/s | acc=%.1f%% | %.2f tok/rd | exact=%d/%d (plain=%d vs mtp=%d)\n",
                                k_cfg, suite[si].first.c_str(), n_new, sec, tps,
                                100.0 * tot_acc / std::max(tot_prop, 1),
                                static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp,
                                plain_outs[si][eq], mgen[eq]);
                } else {
                    std::printf("  [MTP K=%d %-10s] %d tok in %.3f s -> %.2f tok/s | acc=%.1f%% | %.2f tok/rd | exact=%d/%d\n",
                                k_cfg, suite[si].first.c_str(), n_new, sec, tps,
                                100.0 * tot_acc / std::max(tot_prop, 1),
                                static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp);
                }
            }
            std::printf("  [MTP K=%d AVG       ] %.2f tok/s\n", k_cfg, mtp_sum / suite.size());
        }

        // Wave D7b: 100% Lossless Adaptive 1-Fork / 2-Fork Speculative Tree Verify (T=9, 0 extra VRAM!)
        {
            double adapt_sum = 0.0;
            std::printf("\n=== SUITE HYBRID 1207 ADAPT-TREE (T in {5,7,9}, 100%% LOSSLESS) CUDA-GRAPH (tg%d) ===\n", gen_tokens);
            // Warmup all 3 tiers (T=5, 7, 9) across suite[0] and suite[1] outside timed runs!
            for (size_t wi = 0; wi < std::min<size_t>(2, suite.size()); ++wi) {
                auto wpids = tok.encode(suite[wi].second, true);
                runner.reset_sequence();
                int32_t wt = 0;
                runner.forward_tokens(wpids.data(), static_cast<int>(wpids.size()), wt, nullptr, false, &err, true);
                std::vector<int32_t> wgen = {wt};
                for (int r = 0; r < 12; ++r) {
                    std::vector<int32_t> we; int wa = 0;
                    if (!runner.decode_mtp_adapt_tree_round(wgen.back(), we, wa, &err)) break;
                    for (int32_t x : we) wgen.push_back(x);
                }
            }
            for (size_t si = 0; si < suite.size(); ++si) {
                auto pids = tok.encode(suite[si].second, true);
                ple_cold_start(runner);
                ple_report(runner, "skip", 0);
                runner.reset_sequence();
                int32_t nt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err, true);
                std::vector<int32_t> mgen = {nt};
                int tot_acc = 0, rounds = 0;
                auto t0 = std::chrono::steady_clock::now();
                while (static_cast<int>(mgen.size()) < gen_tokens + 1) {
                    std::vector<int32_t> em; int acc = 0;
                    if (!runner.decode_mtp_adapt_tree_round(mgen.back(), em, acc, &err)) break;
                    for (int32_t x : em) mgen.push_back(x);
                    tot_acc += acc; ++rounds;
                }
                auto t1 = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(t1 - t0).count();
                int n_new = static_cast<int>(mgen.size()) - 1;
                double tps = n_new / std::max(sec, 1e-6);
                adapt_sum += tps;
                ple_report(runner, suite[si].first.c_str(), rounds);
                int cmp = std::min(static_cast<int>(plain_outs[si].size()), static_cast<int>(mgen.size()));
                int eq = 0;
                for (int i = 0; i < cmp; ++i) { if (plain_outs[si][i] == mgen[i]) ++eq; else break; }
                if (eq < cmp) {
                    std::printf("  [ADAPT     %-10s] %d tok in %.3f s -> %.2f tok/s | %.2f tok/rd | exact=%d/%d (plain=%d vs adapt=%d)\n",
                                suite[si].first.c_str(), n_new, sec, tps,
                                static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp,
                                plain_outs[si][eq], mgen[eq]);
                } else {
                    std::printf("  [ADAPT     %-10s] %d tok in %.3f s -> %.2f tok/s | %.2f tok/rd | exact=%d/%d\n",
                                suite[si].first.c_str(), n_new, sec, tps,
                                static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp);
                }
            }
            std::printf("  [ADAPT     AVG       ] %.2f tok/s\n", adapt_sum / suite.size());
        }
        for (int tree_t : {9}) {
            double tree_sum = 0.0;
            std::printf("\n=== SUITE HYBRID 1207 MTP+SUFFIX+TREE (T=%d, 100%% LOSSLESS) CUDA-GRAPH (tg%d) ===\n", tree_t, gen_tokens);
            // Warmup all graph variants (branching + high-confidence) outside timed runs!
            for (size_t wi = 0; wi < std::min<size_t>(2, suite.size()); ++wi) {
                auto wpids = tok.encode(suite[wi].second, true);
                runner.reset_sequence();
                int32_t wt = 0;
                runner.forward_tokens(wpids.data(), static_cast<int>(wpids.size()), wt, nullptr, false, &err, true);
                std::vector<int32_t> wgen = {wt};
                for (int r = 0; r < 4; ++r) {
                    std::vector<int32_t> we; int wa = 0;
                    if (!runner.decode_mtp_tree_round(wgen.back(), we, wa, &err, tree_t)) break;
                    for (int32_t x : we) wgen.push_back(x);
                }
            }
            for (size_t si = 0; si < suite.size(); ++si) {
                auto pids = tok.encode(suite[si].second, true);
                ple_cold_start(runner);
                ple_report(runner, "skip", 0);
                runner.reset_sequence();
                int32_t nt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err, true);
                std::vector<int32_t> mgen = {nt};
                int tot_acc = 0, rounds = 0;
                auto t0 = std::chrono::steady_clock::now();
                while (static_cast<int>(mgen.size()) < gen_tokens + 1) {
                    std::vector<int32_t> em; int acc = 0;
                    if (!runner.decode_mtp_tree_round(mgen.back(), em, acc, &err, tree_t)) break;
                    for (int32_t x : em) mgen.push_back(x);
                    tot_acc += acc; ++rounds;
                }
                auto t1 = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(t1 - t0).count();
                int n_new = static_cast<int>(mgen.size()) - 1;
                double tps = n_new / std::max(sec, 1e-6);
                tree_sum += tps;
                ple_report(runner, suite[si].first.c_str(), rounds);
                int cmp = std::min(static_cast<int>(plain_outs[si].size()), static_cast<int>(mgen.size()));
                int eq = 0;
                for (int i = 0; i < cmp; ++i) { if (plain_outs[si][i] == mgen[i]) ++eq; else break; }
                if (eq < cmp) {
                    std::printf("  [TREE T=%-2d %-10s] %d tok in %.3f s -> %.2f tok/s | %.2f tok/rd | exact=%d/%d (plain=%d vs tree=%d)\n",
                                tree_t, suite[si].first.c_str(), n_new, sec, tps,
                                static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp,
                                plain_outs[si][eq], mgen[eq]);
                } else {
                    std::printf("  [TREE T=%-2d %-10s] %d tok in %.3f s -> %.2f tok/s | %.2f tok/rd | exact=%d/%d\n",
                                tree_t, suite[si].first.c_str(), n_new, sec, tps,
                                static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp);
                }
            }
            std::printf("  [TREE T=%-2d AVG       ] %.2f tok/s\n", tree_t, tree_sum / suite.size());
        }
        if (profile) {
            auto pids = tok.encode(suite[0].second, true);
            {
                runner.reset_sequence();
                runner.reset_mtp_timing();
                runner.set_profile_mtp(true);
                int32_t nt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err, true);
                std::vector<int32_t> mgen = {nt};
                for (int r = 0; r < 16; ++r) {
                    std::vector<int32_t> em; int acc = 0;
                    if (!runner.decode_mtp_adapt_tree_round(mgen.back(), em, acc, &err)) break;
                    for (int32_t x : em) mgen.push_back(x);
                }
                runner.set_profile_mtp(false);
                const auto& mp = runner.mtp_timing();
                if (mp.rounds > 0) {
                    const double inv = 1.0 / mp.rounds;
                    const double tot = (mp.draft + mp.verify + mp.mtp_kv + mp.commit) * inv;
                    std::printf("\n=== HYBRID ADAPT-TREE T={5,7,9} Phase Breakdown (avg over %d rounds, %d suffix-skips, %.2f tok/rd) ===\n",
                                mp.rounds, mp.suffix_rounds, static_cast<double>(mp.emitted) * inv);
                    std::printf("  draft  (adapt MTP): %6.3f ms\n", mp.draft * inv);
                    std::printf("  verify (T=5/7/9)  : %6.3f ms\n", mp.verify * inv);
                    std::printf("  mtp_kv refresh    : %6.3f ms\n", mp.mtp_kv * inv);
                    std::printf("  commit (GDN+PLE)  : %6.3f ms\n", mp.commit * inv);
                    std::printf("  TOTAL / round     : %6.3f ms (%.2f tok/s)\n",
                                tot, 1000.0 * (static_cast<double>(mp.emitted) * inv) / std::max(tot, 1e-6));
                }
            }
            for (int tree_t : {9}) {
                runner.reset_sequence();
                runner.reset_mtp_timing();
                runner.set_profile_mtp(true);
                int32_t nt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err, true);
                std::vector<int32_t> mgen = {nt};
                for (int r = 0; r < 16; ++r) {
                    std::vector<int32_t> em; int acc = 0;
                    if (!runner.decode_mtp_tree_round(mgen.back(), em, acc, &err, tree_t)) break;
                    for (int32_t x : em) mgen.push_back(x);
                }
                runner.set_profile_mtp(false);
                const auto& mp = runner.mtp_timing();
                if (mp.rounds > 0) {
                    const double inv = 1.0 / mp.rounds;
                    const double tot = (mp.draft + mp.verify + mp.mtp_kv + mp.commit) * inv;
                    std::printf("\n=== HYBRID TREE T=%d Phase Breakdown (avg over %d rounds, %d suffix-skips, %.2f tok/rd) ===\n",
                                tree_t, mp.rounds, mp.suffix_rounds, static_cast<double>(mp.emitted) * inv);
                    std::printf("  draft  (tree MTP): %6.3f ms\n", mp.draft * inv);
                    std::printf("  verify (T=%-2d)    : %6.3f ms\n", tree_t, mp.verify * inv);
                    std::printf("  mtp_kv refresh   : %6.3f ms\n", mp.mtp_kv * inv);
                    std::printf("  commit (GDN+PLE) : %6.3f ms\n", mp.commit * inv);
                    std::printf("  TOTAL / round    : %6.3f ms (%.2f tok/s)\n",
                                tot, 1000.0 * (static_cast<double>(mp.emitted) * inv) / std::max(tot, 1e-6));
                }
            }
            std::vector<int32_t> mgen_last;
            for (int k_prof : {4, 6}) {
                runner.reset_sequence();
                runner.reset_mtp_timing();
                runner.set_profile_mtp(true);
                int32_t nt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err, true);
                std::vector<int32_t> mgen = {nt};
                for (int r = 0; r < 16; ++r) {
                    std::vector<int32_t> em; int acc = 0;
                    if (!runner.decode_mtp_round(mgen.back(), k_prof, em, acc, &err)) break;
                    for (int32_t x : em) mgen.push_back(x);
                }
                runner.set_profile_mtp(false);
                if (k_prof == 4) mgen_last = mgen;
                const auto& mp = runner.mtp_timing();
                if (mp.rounds > 0) {
                    const double inv = 1.0 / mp.rounds;
                    const double tot = (mp.draft + mp.verify + mp.mtp_kv + mp.commit) * inv;
                    std::printf("\n=== HYBRID MTP K=%d Phase Breakdown (avg over %d rounds, %d suffix-skips, %.2f tok/rd) ===\n",
                                k_prof, mp.rounds, mp.suffix_rounds, static_cast<double>(mp.emitted) * inv);
                    std::printf("  draft  (%dx MTP) : %6.3f ms\n", k_prof, mp.draft * inv);
                    std::printf("  verify (T=%d)    : %6.3f ms\n", k_prof + 1, mp.verify * inv);
                    std::printf("  mtp_kv refresh  : %6.3f ms\n", mp.mtp_kv * inv);
                    std::printf("  commit (GDN+PLE): %6.3f ms\n", mp.commit * inv);
                    std::printf("  TOTAL / round   : %6.3f ms (%.2f tok/s)\n",
                                tot, 1000.0 * (static_cast<double>(mp.emitted) * inv) / std::max(tot, 1e-6));
                }
            }
            const auto& mgen = mgen_last;
            // Per-node T=5 forward breakdown (eager events)
            runner.reset_sequence();
            runner.reset_node_timing();
            int32_t dt = 0;
            runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), dt, nullptr, false, &err);
            std::vector<int32_t> t5(5, dt);
            for (int r = 0; r < 8; ++r) {
                for (int j = 0; j < 5; ++j) {
                    size_t idx = static_cast<size_t>((r * 5 + j) % std::max<size_t>(mgen.size(), 1));
                    t5[j] = mgen.empty() ? dt : mgen[idx];
                }
                runner.forward_tokens(t5.data(), 5, dt, nullptr, true, &err);
            }
            const auto& nt5 = runner.node_timing();
            if (nt5.steps > 0) {
                const double inv = 1.0 / nt5.steps;
                std::printf("\n=== Per-Node T=5 Verify Profile (avg over %d steps) ===\n", nt5.steps);
                std::printf("  embed      : %6.3f ms\n", nt5.embed * inv);
                std::printf("  ple_nvme   : %6.3f ms\n", nt5.ple_nvme * inv);
                std::printf("  ple_gpu    : %6.3f ms\n", nt5.ple_gpu * inv);
                std::printf("  hc         : %6.3f ms\n", nt5.hc * inv);
                std::printf("  gdn_proj   : %6.3f ms\n", nt5.gdn_proj * inv);
                std::printf("  gdn_rec    : %6.3f ms\n", nt5.gdn_rec * inv);
                std::printf("  qsa_proj   : %6.3f ms\n", nt5.qsa_proj * inv);
                std::printf("  qsa_attn   : %6.3f ms\n", nt5.qsa_attn * inv);
                std::printf("  moe_router : %6.3f ms\n", nt5.moe_router * inv);
                std::printf("  moe_routed : %6.3f ms\n", nt5.moe_routed * inv);
                std::printf("  moe_shared : %6.3f ms\n", nt5.moe_shared * inv);
                std::printf("  lm_head    : %6.3f ms\n", nt5.lm_head * inv);
                std::printf("  TOTAL (T=5): %6.3f ms\n", nt5.total() * inv);
            }
        }
        const auto& cnt = qwen4::exl3_counters();
        std::printf("\n[COUNTERS] gemv_fast=%llu gemm_recon_cublas=%llu moe_fused=%llu ref_fallbacks=%llu\n",
                    static_cast<unsigned long long>(cnt.gemv_fast),
                    static_cast<unsigned long long>(cnt.gemm_recon_cublas),
                    static_cast<unsigned long long>(cnt.moe_fused),
                    static_cast<unsigned long long>(cnt.ref_fallbacks));
        return 0;
    }

    const std::string prompt =
        "<|im_start|>system\nYou are an expert C++20 and CUDA systems engineer.<|im_end|>\n"
        "<|im_start|>user\nExplain how QSA block-sparse attention and Gated DeltaNet reduce KV bandwidth.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n";
    auto prompt_ids = tok.encode(prompt, true);

    // 1. Real WDDM CUDA Graph 1-way decode speed (warmup 4 steps, then time gen_tokens steps!)
    runner.reset_sequence();
    int32_t next_tok = 0;
    if (!runner.forward_tokens(prompt_ids.data(), static_cast<int>(prompt_ids.size()), next_tok, nullptr, false, &err)) {
        std::cerr << "[FAIL] prefill: " << err << "\n";
        return 1;
    }
    std::vector<int32_t> generated = {next_tok};
    for (int w = 0; w < 4; ++w) {
        int32_t cur = generated.back();
        if (!runner.forward_tokens(&cur, 1, next_tok, nullptr, false, &err)) {
            std::cerr << "[FAIL] warmup step " << w << ": " << err << "\n";
            return 1;
        }
        generated.push_back(next_tok);
    }

    auto t_tg0 = std::chrono::steady_clock::now();
    for (int i = 0; i < gen_tokens; ++i) {
        int32_t cur = generated.back();
        if (!runner.forward_tokens(&cur, 1, next_tok, nullptr, false, &err)) {
            std::cerr << "[FAIL] decode step " << i << ": " << err << "\n";
            return 1;
        }
        generated.push_back(next_tok);
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();
    double tps = gen_tokens / std::max(tg_s, 1e-6);
    std::printf("[DECODE 1W CUDA-GRAPH] %d tok in %.3f s (%.2f tok/s, %.2f ms/tok), Host RSS=%.1f MiB\n",
                gen_tokens, tg_s, tps, 1000.0 / std::max(tps, 1e-6), get_process_rss_mib());

    // 1b. Optional Native 1207 MTP K-draft speculative decoding bench (with full MTP prompt KV prefill + 1-round graph warmup!)
    if (mtp_k > 0) {
        // Warmup 1 round so CUDA Graph capture is excluded from steady-state tok/s (same as Plain 1W warmup!)
        {
            runner.reset_sequence();
            int32_t wtok = 0;
            if (runner.forward_tokens(prompt_ids.data(), static_cast<int>(prompt_ids.size()), wtok, nullptr, false, &err, true)) {
                std::vector<int32_t> w_emit;
                int w_acc = 0;
                runner.decode_mtp_round(wtok, mtp_k, w_emit, w_acc, &err);
            }
        }
        runner.reset_sequence();
        int32_t mtok = 0;
        if (runner.forward_tokens(prompt_ids.data(), static_cast<int>(prompt_ids.size()), mtok, nullptr, false, &err, true)) {
            std::vector<int32_t> mtp_gen = {mtok};
            int total_acc = 0, total_prop = 0, rounds = 0;
            auto tm0 = std::chrono::steady_clock::now();
            while (static_cast<int>(mtp_gen.size()) < gen_tokens + 1) {
                std::vector<int32_t> emitted;
                int acc = 0;
                if (!runner.decode_mtp_round(mtp_gen.back(), mtp_k, emitted, acc, &err)) {
                    std::cerr << "[FAIL] MTP round: " << err << "\n";
                    break;
                }
                for (int32_t t : emitted) mtp_gen.push_back(t);
                total_acc += acc;
                total_prop += mtp_k;
                ++rounds;
            }
            auto tm1 = std::chrono::steady_clock::now();
            double mtp_s = std::chrono::duration<double>(tm1 - tm0).count();
            int n_new = static_cast<int>(mtp_gen.size()) - 1;
            double mtp_tps = n_new / std::max(mtp_s, 1e-6);
            int cmp_len = std::min(static_cast<int>(generated.size()), static_cast<int>(mtp_gen.size()));
            int mtp_match = 0;
            for (int i = 0; i < cmp_len; ++i) {
                if (generated[static_cast<size_t>(i)] == mtp_gen[static_cast<size_t>(i)]) ++mtp_match;
                else break;
            }
            std::printf("[DECODE 1W MTP K=%d] %d tok in %.3f s (%.2f tok/s, %.2f ms/tok) | accept=%d/%d (%.1f%%) | %.2f tok/round | exact_prefix=%d/%d\n",
                        mtp_k, n_new, mtp_s, mtp_tps, 1000.0 / std::max(mtp_tps, 1e-6),
                        total_acc, total_prop, 100.0 * total_acc / std::max(total_prop, 1),
                        static_cast<double>(n_new) / std::max(rounds, 1),
                        mtp_match, cmp_len);
        }
    }

    // 2. Per-node CUDA event profile (16 steps, eager path to expose exact per-node GPU ms!)
    if (profile) {
        runner.reset_node_timing();
        for (int i = 0; i < 16; ++i) {
            int32_t cur = generated.back();
            if (!runner.forward_tokens(&cur, 1, next_tok, nullptr, true, &err)) break;
            generated.push_back(next_tok);
        }
        const auto& nt = runner.node_timing();
        if (nt.steps > 0) {
            const double inv = 1.0 / nt.steps;
            std::printf("\n=== Per-Node Decode Profile (avg over %d steps) ===\n", nt.steps);
            std::printf("  embed      : %6.3f ms\n", nt.embed * inv);
            std::printf("  ple_nvme   : %6.3f ms\n", nt.ple_nvme * inv);
            std::printf("  ple_gpu    : %6.3f ms\n", nt.ple_gpu * inv);
            std::printf("  hc         : %6.3f ms\n", nt.hc * inv);
            std::printf("  gdn_proj   : %6.3f ms\n", nt.gdn_proj * inv);
            std::printf("  gdn_rec    : %6.3f ms\n", nt.gdn_rec * inv);
            std::printf("  qsa_proj   : %6.3f ms\n", nt.qsa_proj * inv);
            std::printf("  qsa_attn   : %6.3f ms\n", nt.qsa_attn * inv);
            std::printf("  moe_router : %6.3f ms\n", nt.moe_router * inv);
            std::printf("  moe_routed : %6.3f ms\n", nt.moe_routed * inv);
            std::printf("  moe_shared : %6.3f ms\n", nt.moe_shared * inv);
            std::printf("  lm_head    : %6.3f ms\n", nt.lm_head * inv);
            std::printf("  TOTAL      : %6.3f ms (%.2f tok/s)\n", nt.total() * inv, 1000.0 / (nt.total() * inv));
        }
    }

    return 0;
}
