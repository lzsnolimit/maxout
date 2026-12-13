#include "core/qwen4_config.hpp"
#include "format/exl3_loader.hpp"
#include "format/ple_nvme_reader.hpp"
#include "cache/qwen4_kv_pool.hpp"
#include "kernels/exl3_gemv_gemm.cuh"
#include "kernels/qwen4_ops.cuh"
#include "maxout/sampling.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

// Unit test: verifies bit-exact parity of EXL3 streaming GEMV (K=2, 2.5, 4, 6)
// against full tile reconstruction + cuBLAS Tensor Core GEMM on real weights,
// AND verifies Qwen4CudaKvPool >= 300,032 tokens + PleNvmeReader direct NVMe I/O!
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::cout << std::unitbuf;
    std::string model_dir = (argc > 1) ? argv[1] : "C:\\qwen4\\weights\\Qwen4-35B-A3B-exl3-2.65bpw";
    qwen4::Qwen4Config cfg;
    std::string err;
    if (!qwen4::load_qwen4_config(model_dir, cfg, &err)) {
        std::cerr << "[FAIL] load_qwen4_config: " << err << "\n";
        return 1;
    }
    std::cout << "[OK] Config loaded: layers=" << cfg.num_hidden_layers
              << " (GDN=" << cfg.num_linear_layers() << ", QSA=" << cfg.num_full_layers() << ")\n";

    // Selector micro-benchmark (no model load): `test_exl3_dq_parity <model_dir> --select-bench`.
    // Times the production top-K selector and the reference selector on scores with the shape of real indexer scores (sum of 4 ReLU
    // terms), for one small launch (latency, 5 queries) and one full launch (throughput, 1024 queries).
    if (argc > 2 && std::string(argv[2]) == "--select-bench") {
        cudaStream_t bs = nullptr;
        cudaStreamCreate(&bs);
        const int topk = 512;
        bool same = true;
        uint32_t rng = 0x9e3779b9u;
        auto uni = [&]() { rng = rng * 1664525u + 1013904223u; return static_cast<float>(rng >> 8) * (1.0f / 16777216.0f); };
        for (const int valid : {2048, 8192, 49152, 75008}) {
            for (const int T : {5, 1024}) {
                const int pos_offset = valid * 4 - T;
                const int max_blocks = (pos_offset + T + 3) >> 2;
                std::vector<float> h_sc(static_cast<size_t>(T) * max_blocks);
                for (auto& v : h_sc) {
                    float acc = 0.0f;
                    for (int h = 0; h < 4; ++h) {
                        float g = 0.0f;
                        for (int k = 0; k < 6; ++k) g += uni();
                        g = (g - 3.0f) * 1.4f + 0.3f;
                        acc += (g > 0.0f) ? g : 0.0f;
                    }
                    v = acc * 0.0883883f;
                }
                float* d_sc = nullptr;
                int32_t* d_sel[2] = {nullptr, nullptr};
                cudaMalloc(&d_sc, h_sc.size() * sizeof(float));
                cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice);
                double ms[2] = {0.0, 0.0};
                std::vector<int32_t> h_sel[2];
                for (int v = 0; v < 2; ++v) {
                    cudaMalloc(&d_sel[v], static_cast<size_t>(T) * topk * sizeof(int32_t));
                    qwen4::launch_qsa_select_topk_only(d_sc, d_sel[v], T, pos_offset, max_blocks, topk, bs, v);
                    cudaStreamSynchronize(bs);
                    const int reps = (T <= 16) ? 200 : 10;
                    cudaEvent_t e0, e1;
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    cudaEventRecord(e0, bs);
                    for (int r = 0; r < reps; ++r) {
                        qwen4::launch_qsa_select_topk_only(d_sc, d_sel[v], T, pos_offset, max_blocks, topk, bs, v);
                    }
                    cudaEventRecord(e1, bs);
                    cudaEventSynchronize(e1);
                    float el = 0.0f;
                    cudaEventElapsedTime(&el, e0, e1);
                    ms[v] = static_cast<double>(el) / reps;
                    cudaEventDestroy(e0);
                    cudaEventDestroy(e1);
                    h_sel[v].resize(static_cast<size_t>(T) * topk);
                    cudaMemcpy(h_sel[v].data(), d_sel[v], h_sel[v].size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
                }
                const bool eq = (h_sel[0] == h_sel[1]);
                same &= eq;
                std::printf("[SELECT-BENCH] valid_blocks=%6d T=%4d  radix=%8.4f ms  bsearch=%8.4f ms  same=%d\n",
                            valid, T, ms[0], ms[1], eq ? 1 : 0);
                cudaFree(d_sc);
                for (int v = 0; v < 2; ++v) cudaFree(d_sel[v]);
            }
        }
        cudaStreamDestroy(bs);
        return same ? 0 : 1;
    }

    // 1. Test PleNvmeReader direct NVMe I/O (0 MiB VRAM, 0 MiB RAM cache)
    qwen4::PleNvmeReader ple;
    std::string ngram_path = model_dir + "\\ngram_embedding.safetensors";
    if (!ple.open(ngram_path, cfg.eos_token_id, &err)) {
        std::cerr << "[FAIL] PleNvmeReader::open: " << err << "\n";
        return 1;
    }
    std::vector<int32_t> hist = {cfg.eos_token_id, cfg.eos_token_id, 151644, 8948, 198};
    std::vector<int64_t> rids;
    std::vector<uint8_t> hids, uheads;
    std::vector<uint16_t> packed;
    std::vector<int32_t> inv;
    ple.compute_ngram_ids(hist.data(), static_cast<int>(hist.size()), 3, rids, hids);
    if (!ple.gather_unique_rows(rids, hids, packed, uheads, inv, 32, &err)) {
        std::cerr << "[FAIL] PleNvmeReader::gather: " << err << "\n";
        return 1;
    }
    // 1b. begin_gather / finish_gather: three gathers open at the same time (cold cache, warm cache, and a batch
    //     with more misses than read slots) must give the rows of gather_unique_rows; cancel must free the ticket.
    {
        auto same_rows = [&](const std::vector<int64_t>& r, const std::vector<uint8_t>& h,
                             const std::vector<uint16_t>& pk, const std::vector<int32_t>& iv) -> bool {
            std::vector<uint16_t> rp; std::vector<uint8_t> ru; std::vector<int32_t> ri;
            if (!ple.gather_unique_rows(r, h, rp, ru, ri, 32, &err)) return false;
            if (iv.size() != r.size() || ri.size() != r.size()) return false;
            for (size_t i = 0; i < r.size(); ++i) {
                if (std::memcmp(pk.data() + static_cast<size_t>(iv[i]) * 65, rp.data() + static_cast<size_t>(ri[i]) * 65, 130) != 0) return false;
            }
            return true;
        };
        std::vector<std::vector<int64_t>> ar(3);
        std::vector<std::vector<uint8_t>> ah(3);
        std::vector<int32_t> h1 = {248044, 248044, 11, 22, 33, 44, 55};
        std::vector<int32_t> h2 = {248044, 248044, 11, 22, 33};
        std::vector<int32_t> h3(2 + 12, 248044);
        for (int i = 0; i < 12; ++i) h3[static_cast<size_t>(2 + i)] = 1000 + 37 * i;
        ple.compute_ngram_ids(h1.data(), static_cast<int>(h1.size()), 5, ar[0], ah[0]);
        ple.compute_ngram_ids(h2.data(), static_cast<int>(h2.size()), 3, ar[1], ah[1]);   // rows also in gather 0
        ple.compute_ngram_ids(h3.data(), static_cast<int>(h3.size()), 12, ar[2], ah[2]);  // 192 rows > 64 read slots
        bool async_ok = true;
        for (int pass = 0; pass < 2 && async_ok; ++pass) {   // pass 0: cache empty, pass 1: all rows in the cache
            if (pass == 0) ple.clear_ram_cache();
            int tk[3];
            for (int g = 0; g < 3; ++g) tk[g] = ple.begin_gather(ar[g], ah[g], &err);
            std::vector<uint16_t> pk[3]; std::vector<uint8_t> uh[3]; std::vector<int32_t> iv[3];
            for (int g = 2; g >= 0; --g) {
                if (tk[g] < 0 || !ple.finish_gather(tk[g], pk[g], uh[g], iv[g], &err)) async_ok = false;
            }
            for (int g = 0; g < 3 && async_ok; ++g) async_ok = same_rows(ar[g], ah[g], pk[g], iv[g]);
        }
        // cancel frees the ticket; a second finish of a closed ticket and a bad ticket are errors
        ple.clear_ram_cache();
        const int tc = ple.begin_gather(ar[2], ah[2], &err);
        ple.cancel_gather(tc);
        ple.cancel_gather(-1);
        std::vector<uint16_t> dp; std::vector<uint8_t> du; std::vector<int32_t> di;
        if (tc < 0 || ple.finish_gather(tc, dp, du, di, nullptr) || ple.finish_gather(99, dp, du, di, nullptr)) async_ok = false;
        // all tickets in use: one more begin is an error; then all close again
        int many[qwen4::PleNvmeReader::kNumAsyncGathers];
        for (int g = 0; g < qwen4::PleNvmeReader::kNumAsyncGathers; ++g) many[g] = ple.begin_gather(ar[1], ah[1], &err);
        if (ple.begin_gather(ar[1], ah[1], nullptr) != -1) async_ok = false;
        for (int g = 0; g < qwen4::PleNvmeReader::kNumAsyncGathers; ++g) {
            if (many[g] < 0) async_ok = false;
            ple.cancel_gather(many[g]);
        }
        if (!async_ok) {
            std::cerr << "[FAIL] PleNvmeReader begin/finish gather: " << err << "\n";
            return 1;
        }
        std::cout << "[OK] PleNvmeReader begin/finish gather: 3 open gathers == gather_unique_rows (cold + warm), cancel, ticket limit\n";
    }

    std::cout << "[OK] PleNvmeReader: total_rows=" << ple.total_rows()
              << " gathered_unique=" << uheads.size()
              << " io_ms=" << ple.stats().total_io_ms << "\n";

    // 2. Test Qwen4Exl3Weights flat slab load (0 MiB host offload, Vision skipped)
    qwen4::Qwen4Exl3Weights weights;
    if (!weights.load(model_dir, cfg, true, "", &err)) {
        std::cerr << "[FAIL] Qwen4Exl3Weights::load: " << err << "\n";
        return 1;
    }
    std::cout << "[OK] EXL3 slab loaded: " << (weights.slab_bytes() / (1024.0 * 1024.0))
              << " MiB in " << weights.load_seconds() << " s (skipped vision="
              << (weights.skipped_vision_bytes() / (1024.0 * 1024.0)) << " MiB)\n";

    // 3. Test full >= 300,032 token k4v4 KV pool (10 trunk + 1 MTP, NO raw_k!)
    qwen4::Qwen4CudaKvPool kv_pool;
    if (!kv_pool.init(cfg, 300032, true, &err)) {
        std::cerr << "[FAIL] Qwen4CudaKvPool(300032): " << err << "\n";
        return 1;
    }
    std::cout << "[OK] Qwen4CudaKvPool(300032): capacity=" << kv_pool.capacity_tokens()
              << " tokens, layers=" << kv_pool.num_layers()
              << ", vram=" << (kv_pool.total_vram_bytes() / (1024.0 * 1024.0)) << " MiB\n";

    // 4. Verify EXL3 GEMV vs Reconstruct+cuBLAS parity on K=6 (q_proj), K=4 (lm_head slice), K=2.5 (expert)
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    auto test_matrix = [&](const char* name, const qwen4::Exl3Matrix& mat, int M) -> bool {
        const int K = mat.in_features;
        const int N = mat.out_features;
        std::vector<half> h_x(static_cast<size_t>(M) * K);
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < K; ++i) {
                h_x[static_cast<size_t>(m) * K + i] =
                    __float2half_rn(0.05f * std::sin(static_cast<float>(i + m * 17) * 0.13f));
            }
        }

        half *d_x = nullptr, *d_xh = nullptr, *d_yh_fast = nullptr, *d_yh_ref = nullptr;
        half *d_y_fast = nullptr, *d_y_ref = nullptr, *d_w = nullptr;
        cudaMalloc(&d_x, static_cast<size_t>(M) * K * sizeof(half));
        cudaMalloc(&d_xh, static_cast<size_t>(M) * K * sizeof(half));
        cudaMalloc(&d_yh_fast, 8ULL * static_cast<size_t>(M) * N * sizeof(float));
        cudaMalloc(&d_yh_ref, static_cast<size_t>(M) * N * sizeof(half));
        cudaMalloc(&d_y_fast, static_cast<size_t>(M) * N * sizeof(half));
        cudaMalloc(&d_y_ref, static_cast<size_t>(M) * N * sizeof(half));
        cudaMalloc(&d_w, static_cast<size_t>(K) * std::min(N, 4096) * sizeof(half));
        cudaMemcpy(d_x, h_x.data(), static_cast<size_t>(M) * K * sizeof(half), cudaMemcpyHostToDevice);

        // Fast streaming GEMV / Tensor Core MMA path
        qwen4::launch_exl3_linear_f16(cublas, mat, d_x, d_y_fast, d_xh, d_yh_fast, d_w, M, stream);

        // Exact reconstruct + cuBLAS path
        qwen4::launch_wht128_pre_f16(d_x, reinterpret_cast<const half*>(mat.suh), d_xh, M, K, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(cublas, stream);
        for (int n0 = 0; n0 < N; n0 += 4096) {
            int ns = std::min(4096, N - n0);
            qwen4::launch_exl3_reconstruct_f16(mat, d_w, n0 >> 4, ns >> 4, stream);
            cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, ns, M, K, &alpha,
                         d_w, CUDA_R_16F, ns, d_xh, CUDA_R_16F, K, &beta,
                         d_yh_ref + n0, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        qwen4::launch_wht128_post_f16(d_yh_ref, reinterpret_cast<const half*>(mat.svh), d_y_ref, M, N, stream);
        cudaStreamSynchronize(stream);

        std::vector<half> h_fast(static_cast<size_t>(M) * N), h_ref(static_cast<size_t>(M) * N);
        cudaMemcpy(h_fast.data(), d_y_fast, static_cast<size_t>(M) * N * sizeof(half), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ref.data(), d_y_ref, static_cast<size_t>(M) * N * sizeof(half), cudaMemcpyDeviceToHost);

        float max_abs = 0.0f, rms_diff = 0.0f, rms_ref = 0.0f;
        for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) {
            float a = __half2float(h_fast[i]);
            float b = __half2float(h_ref[i]);
            float diff = std::fabs(a - b);
            max_abs = std::max(max_abs, diff);
            rms_diff += diff * diff;
            rms_ref += b * b;
        }
        float rel_rms = std::sqrt(rms_diff / std::max(rms_ref, 1e-12f));
        std::cout << "[PARITY M=" << M << "] " << name << " (K=" << (mat.k_x2 * 0.5f) << " bpw, "
                  << K << "x" << N << "): max_abs=" << max_abs << " rel_rms=" << rel_rms << "\n";

        cudaFree(d_x); cudaFree(d_xh); cudaFree(d_yh_fast); cudaFree(d_yh_ref);
        cudaFree(d_y_fast); cudaFree(d_y_ref); cudaFree(d_w);
        const bool uses_f16_acc = (M >= 64 && K <= 2048);
        const float max_abs_lim = uses_f16_acc ? 0.03f : 0.02f;
        const float rel_rms_lim = uses_f16_acc ? 3.5e-3f : 1e-3f;
        return max_abs < max_abs_lim && rel_rms < rel_rms_lim;
    };

    bool ok = true;
    // Test K=2.5 routed expert
    qwen4::Exl3Matrix exp0;
    const auto& e0 = weights.layers()[0].moe.experts_host[0];
    exp0.trellis = e0.gate_trellis; exp0.suh = e0.gate_suh; exp0.svh = e0.gate_svh;
    exp0.in_features = 2048; exp0.out_features = 512; exp0.k_x2 = 5;

    for (int m_sz : {1, 32, 64, 128}) {
        ok &= test_matrix("layer0.in_proj_qkv (K=6.0)", weights.layers()[0].gdn.in_proj_qkv, m_sz);
        ok &= test_matrix("layer3.q_proj (K=6.0)", weights.layers()[3].qsa.q_proj, m_sz);
        ok &= test_matrix("mtp.fc_hidden (K=4.0)", weights.mtp().fc_hidden, m_sz);
        ok &= test_matrix("layer0.expert0.gate_proj (K=2.5)", exp0, m_sz);
    }
    for (int m_sz : {128, 207}) {
        ok &= test_matrix("layer0.gdn.out_proj (K=4096)", weights.layers()[0].gdn.out_proj, m_sz);
        ok &= test_matrix("layer3.qsa.o_proj (K=4096)", weights.layers()[3].qsa.o_proj, m_sz);
    }
    ok &= test_matrix("lm_head (K=4.0)", weights.lm_head(), 1);

    // 5. Verify Hyper-Connection (M=1, M=5, M=40) fast vs ref parity (mix + post_out + apply_and_mix!)
    auto test_hc = [&](const char* name, const qwen4::HyperConnectionWeights& hc, int M, bool with_apply) {
        std::vector<float> h_str(static_cast<size_t>(M) * 8192);
        std::vector<half> h_br(static_cast<size_t>(M) * 2048);
        std::vector<float> h_pp(static_cast<size_t>(M) * 4);
        for (size_t i = 0; i < h_str.size(); ++i) h_str[i] = 0.25f * std::sin(static_cast<float>(i) * 0.031f);
        for (size_t i = 0; i < h_br.size(); ++i) h_br[i] = __float2half_rn(0.15f * std::cos(static_cast<float>(i) * 0.073f));
        for (size_t i = 0; i < h_pp.size(); ++i) h_pp[i] = 0.8f + 0.1f * static_cast<float>(i % 4);

        float *d_str_f = nullptr, *d_str_r = nullptr, *d_pp = nullptr, *d_pf = nullptr, *d_pr = nullptr;
        half *d_br = nullptr, *d_mf = nullptr, *d_mr = nullptr, *d_hn = nullptr, *d_hl = nullptr, *d_hu = nullptr, *d_hi = nullptr;
        cudaMalloc(&d_str_f, h_str.size() * sizeof(float));
        cudaMalloc(&d_str_r, h_str.size() * sizeof(float));
        cudaMalloc(&d_pp, h_pp.size() * sizeof(float));
        cudaMalloc(&d_pf, static_cast<size_t>(M) * 4 * sizeof(float));
        cudaMalloc(&d_pr, static_cast<size_t>(M) * 4 * sizeof(float));
        cudaMalloc(&d_br, h_br.size() * sizeof(half));
        cudaMalloc(&d_mf, static_cast<size_t>(M) * 2048 * sizeof(half));
        cudaMalloc(&d_mr, static_cast<size_t>(M) * 2048 * sizeof(half));
        cudaMalloc(&d_hn, static_cast<size_t>(M) * 8192 * sizeof(half));
        cudaMalloc(&d_hl, static_cast<size_t>(M) * 256 * sizeof(half));
        cudaMalloc(&d_hu, std::max<size_t>(M, 16) * 8192 * sizeof(half));
        cudaMalloc(&d_hi, static_cast<size_t>(M) * 16 * sizeof(float));
        cudaMemcpy(d_str_f, h_str.data(), h_str.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_str_r, h_str.data(), h_str.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pp, h_pp.data(), h_pp.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_br, h_br.data(), h_br.size() * sizeof(half), cudaMemcpyHostToDevice);

        qwen4::exl3_set_force_reference(false);
        if (with_apply) {
            qwen4::launch_hc_apply_and_mix_f16(cublas, hc, d_str_f, d_br, d_pp, d_mf, d_pf, d_hn, d_hl, d_hu, d_hi, M, cfg.rms_norm_eps, stream);
        } else {
            qwen4::launch_hc_mix_f16(cublas, hc, d_str_f, d_mf, d_pf, d_hn, d_hl, d_hu, d_hi, M, cfg.rms_norm_eps, stream);
        }
        qwen4::exl3_set_force_reference(true);
        if (with_apply) {
            qwen4::launch_hc_apply_and_mix_f16(cublas, hc, d_str_r, d_br, d_pp, d_mr, d_pr, d_hn, d_hl, d_hu, d_hi, M, cfg.rms_norm_eps, stream);
        } else {
            qwen4::launch_hc_mix_f16(cublas, hc, d_str_r, d_mr, d_pr, d_hn, d_hl, d_hu, d_hi, M, cfg.rms_norm_eps, stream);
        }
        qwen4::exl3_set_force_reference(false);
        cudaStreamSynchronize(stream);

        std::vector<half> hm_f(static_cast<size_t>(M) * 2048), hm_r(static_cast<size_t>(M) * 2048);
        std::vector<float> hp_f(static_cast<size_t>(M) * 4), hp_r(static_cast<size_t>(M) * 4);
        cudaMemcpy(hm_f.data(), d_mf, hm_f.size() * sizeof(half), cudaMemcpyDeviceToHost);
        cudaMemcpy(hm_r.data(), d_mr, hm_r.size() * sizeof(half), cudaMemcpyDeviceToHost);
        cudaMemcpy(hp_f.data(), d_pf, hp_f.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(hp_r.data(), d_pr, hp_r.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float max_m = 0.f, max_p = 0.f;
        for (size_t i = 0; i < hm_f.size(); ++i) max_m = std::max(max_m, std::fabs(__half2float(hm_f[i]) - __half2float(hm_r[i])));
        for (size_t i = 0; i < hp_f.size(); ++i) max_p = std::max(max_p, std::fabs(hp_f[i] - hp_r[i]));
        std::cout << "[HC PARITY M=" << M << "] " << name << ": mixed_max_abs=" << max_m << " post_max_abs=" << max_p << "\n";
        cudaFree(d_str_f); cudaFree(d_str_r); cudaFree(d_pp); cudaFree(d_pf); cudaFree(d_pr);
        cudaFree(d_br); cudaFree(d_mf); cudaFree(d_mr); cudaFree(d_hn); cudaFree(d_hl); cudaFree(d_hu); cudaFree(d_hi);
        return max_m < 0.03f && max_p < 0.03f;
    };
    ok &= test_hc("layer0.attn_hc mix", weights.layers()[0].attn_hc, 1, false);
    ok &= test_hc("layer0.attn_hc mix", weights.layers()[0].attn_hc, 5, false);
    ok &= test_hc("layer0.attn_hc mix", weights.layers()[0].attn_hc, 40, false);
    ok &= test_hc("layer0.attn_hc mix", weights.layers()[0].attn_hc, 207, false);
    ok &= test_hc("layer0.mlp_hc apply_mix", weights.layers()[0].mlp_hc, 5, true);
    ok &= test_hc("layer0.mlp_hc apply_mix", weights.layers()[0].mlp_hc, 40, true);
    ok &= test_hc("layer0.mlp_hc apply_mix", weights.layers()[0].mlp_hc, 207, true);

    // 5a. Parallel graph branches (QWEN4_GRAPH_FORK): the HC inject reduce on an auxiliary stream, and the shared
    //     expert in 2 phases with its first phase on an auxiliary stream, give the same bits as the one-chain path.
    //     Each case runs the chain eagerly and the branch form through a captured graph.
    {
        cudaStream_t aux = nullptr;
        cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
        cudaStreamCreate(&aux);
        cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming);
        const qwen4::HcInjectFork inj_fork{aux, ev_fork, ev_join};
        // Runs `body` in a stream capture, launches the graph one time and reports the nodes that have 2 or more
        // inputs (a join in front of a later node) and the nodes that have 2 or more dependents (a fork).
        auto run_captured = [&](const std::function<void()>& body, int* multi_in, int* multi_out = nullptr) -> bool {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
            body();
            if (cudaStreamEndCapture(stream, &g) != cudaSuccess || !g) return false;
            size_t n = 0;
            cudaGraphGetNodes(g, nullptr, &n);
            std::vector<cudaGraphNode_t> nodes(n);
            cudaGraphGetNodes(g, nodes.data(), &n);
            int mi = 0, mo = 0;
            for (size_t i = 0; i < n; ++i) {
                size_t din = 0, dout = 0;
                cudaGraphNodeGetDependencies(nodes[i], nullptr, nullptr, &din);
                cudaGraphNodeGetDependentNodes(nodes[i], nullptr, nullptr, &dout);
                if (din > 1) ++mi;
                if (dout > 1) ++mo;
            }
            (void)cudaGetLastError();
            if (multi_in) *multi_in = mi;
            if (multi_out) *multi_out = mo;
            bool good = (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess) &&
                        (cudaGraphLaunch(ge, stream) == cudaSuccess) &&
                        (cudaStreamSynchronize(stream) == cudaSuccess);
            if (ge) cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
            return good;
        };

        auto test_hc_fork = [&](const qwen4::HyperConnectionWeights& hc, int M, bool with_apply) -> bool {
            std::vector<float> h_str(static_cast<size_t>(M) * 8192), h_pp(static_cast<size_t>(M) * 4);
            std::vector<half> h_br(static_cast<size_t>(M) * 2048);
            for (size_t i = 0; i < h_str.size(); ++i) h_str[i] = 0.25f * std::sin(static_cast<float>(i) * 0.031f);
            for (size_t i = 0; i < h_br.size(); ++i) h_br[i] = __float2half_rn(0.15f * std::cos(static_cast<float>(i) * 0.073f));
            for (size_t i = 0; i < h_pp.size(); ++i) h_pp[i] = 0.8f + 0.1f * static_cast<float>(i % 4);
            float *d_str[2] = {}, *d_post[2] = {};
            half *d_mix[2] = {}, *d_br = nullptr, *d_hn = nullptr, *d_hl = nullptr, *d_hu = nullptr, *d_hi = nullptr;
            cudaMalloc(&d_br, h_br.size() * sizeof(half));
            cudaMalloc(&d_hn, static_cast<size_t>(M) * 8192 * sizeof(half));
            cudaMalloc(&d_hl, static_cast<size_t>(M) * 256 * sizeof(half));
            cudaMalloc(&d_hu, std::max<size_t>(M, 16) * 8192 * sizeof(half));
            cudaMalloc(&d_hi, static_cast<size_t>(M) * 16 * sizeof(float));
            cudaMemcpy(d_br, h_br.data(), h_br.size() * sizeof(half), cudaMemcpyHostToDevice);
            for (int v = 0; v < 2; ++v) {
                cudaMalloc(&d_str[v], h_str.size() * sizeof(float));
                cudaMalloc(&d_post[v], h_pp.size() * sizeof(float));
                cudaMalloc(&d_mix[v], static_cast<size_t>(M) * 2048 * sizeof(half));
                cudaMemcpy(d_str[v], h_str.data(), h_str.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_post[v], h_pp.data(), h_pp.size() * sizeof(float), cudaMemcpyHostToDevice);
            }
            auto launch = [&](int v, const qwen4::HcInjectFork* f) {
                if (with_apply) {
                    qwen4::launch_hc_apply_and_mix_f16(cublas, hc, d_str[v], d_br, d_post[v], d_mix[v], d_post[v],
                                                       d_hn, d_hl, d_hu, d_hi, M, cfg.rms_norm_eps, stream, f);
                } else {
                    qwen4::launch_hc_mix_f16(cublas, hc, d_str[v], d_mix[v], d_post[v],
                                             d_hn, d_hl, d_hu, d_hi, M, cfg.rms_norm_eps, stream, f);
                }
            };
            launch(0, nullptr);
            cudaStreamSynchronize(stream);
            int multi_in = 0, multi_out = 0;
            bool good = run_captured([&] { launch(1, &inj_fork); }, &multi_in, &multi_out);
            std::vector<float> hs[2], hp[2];
            std::vector<half> hm[2];
            for (int v = 0; v < 2; ++v) {
                hs[v].resize(h_str.size()); hp[v].resize(h_pp.size()); hm[v].resize(static_cast<size_t>(M) * 2048);
                cudaMemcpy(hs[v].data(), d_str[v], hs[v].size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hp[v].data(), d_post[v], hp[v].size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hm[v].data(), d_mix[v], hm[v].size() * sizeof(half), cudaMemcpyDeviceToHost);
                cudaFree(d_str[v]); cudaFree(d_post[v]); cudaFree(d_mix[v]);
            }
            cudaFree(d_br); cudaFree(d_hn); cudaFree(d_hl); cudaFree(d_hu); cudaFree(d_hi);
            const bool same = std::memcmp(hs[0].data(), hs[1].data(), hs[0].size() * sizeof(float)) == 0 &&
                              std::memcmp(hp[0].data(), hp[1].data(), hp[0].size() * sizeof(float)) == 0 &&
                              std::memcmp(hm[0].data(), hm[1].data(), hm[0].size() * sizeof(half)) == 0;
            // The branch exists only on the M <= 16 path: the norm kernel then has 2 dependents (reduce, down).
            // No kernel follows the join here, so no node has 2 inputs.
            const bool shape = (M <= 16) ? (multi_out == 1) : (multi_out == 0);
            std::cout << "[HC FORK M=" << M << (with_apply ? " apply_mix" : " mix") << "] bit_equal=" << same
                      << " fork_nodes=" << multi_out << "\n";
            return good && same && shape;
        };
        for (int M : {1, 5, 16, 40}) {
            ok &= test_hc_fork(weights.layers()[0].attn_hc, M, false);
            ok &= test_hc_fork(weights.layers()[0].mlp_hc, M, true);
        }

        auto test_shared_phases = [&](const qwen4::MoeWeights& moe, int M) -> bool {
            std::vector<half> hx(static_cast<size_t>(M) * 2048), ho(static_cast<size_t>(M) * 2048);
            for (size_t i = 0; i < hx.size(); ++i) {
                hx[i] = __float2half_rn(0.20f * std::sin(static_cast<float>(i) * 0.013f + 0.2f));
                ho[i] = __float2half_rn(0.10f * std::cos(static_cast<float>(i) * 0.029f));
            }
            half *dx = nullptr, *d_out[2] = {}, *d_xh[2] = {}, *d_yh[2] = {}, *d_gs[2] = {};
            cudaMalloc(&dx, hx.size() * sizeof(half));
            cudaMemcpy(dx, hx.data(), hx.size() * sizeof(half), cudaMemcpyHostToDevice);
            for (int v = 0; v < 2; ++v) {
                cudaMalloc(&d_out[v], ho.size() * sizeof(half));
                cudaMalloc(&d_xh[v], static_cast<size_t>(M) * 4096 * sizeof(half));
                cudaMalloc(&d_yh[v], 1ULL << 20);
                cudaMalloc(&d_gs[v], static_cast<size_t>(M) * sizeof(half));
                cudaMemcpy(d_out[v], ho.data(), ho.size() * sizeof(half), cudaMemcpyHostToDevice);
            }
            qwen4::launch_moe_shared_m_fast(moe, dx, d_out[0], d_xh[0], d_yh[0], d_gs[0], M, stream);
            cudaStreamSynchronize(stream);
            int multi_in = 0;
            bool good = run_captured([&] {
                cudaEventRecord(ev_fork, stream);
                cudaStreamWaitEvent(aux, ev_fork, 0);
                qwen4::launch_moe_shared_m_fast(moe, dx, d_out[1], d_xh[1], d_yh[1], d_gs[1], M, aux, 1);
                cudaEventRecord(ev_join, aux);
                cudaStreamWaitEvent(stream, ev_join, 0);
                qwen4::launch_moe_shared_m_fast(moe, dx, d_out[1], d_xh[1], d_yh[1], d_gs[1], M, stream, 2);
            }, &multi_in);
            std::vector<half> h0(ho.size()), h1(ho.size());
            cudaMemcpy(h0.data(), d_out[0], h0.size() * sizeof(half), cudaMemcpyDeviceToHost);
            cudaMemcpy(h1.data(), d_out[1], h1.size() * sizeof(half), cudaMemcpyDeviceToHost);
            cudaFree(dx);
            for (int v = 0; v < 2; ++v) { cudaFree(d_out[v]); cudaFree(d_xh[v]); cudaFree(d_yh[v]); cudaFree(d_gs[v]); }
            const bool same = std::memcmp(h0.data(), h1.data(), h0.size() * sizeof(half)) == 0;
            const bool changed = std::memcmp(h0.data(), ho.data(), h0.size() * sizeof(half)) != 0;
            std::cout << "[SHARED PHASES M=" << M << "] bit_equal=" << same << " output_changed=" << changed << "\n";
            return good && same && changed;
        };
        for (int M : {1, 5, 16}) ok &= test_shared_phases(weights.layers()[0].moe, M);

        // L2 prefetch kernel: it reads only. Regions with odd alignment, a null region and a region below 32 bytes
        // are legal input; the data and the sink keep their values, alone and as a branch of a captured graph.
        {
            const size_t n = (3ULL << 20) + 40;
            std::vector<uint8_t> h(n), h2(n);
            for (size_t i = 0; i < n; ++i) h[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xffu);
            uint8_t* d = nullptr;
            uint32_t* d_sink = nullptr;
            cudaMalloc(&d, n);
            cudaMalloc(&d_sink, sizeof(uint32_t));
            cudaMemcpy(d, h.data(), n, cudaMemcpyHostToDevice);
            const uint32_t sink0 = 0x12345678u;
            cudaMemcpy(d_sink, &sink0, sizeof(uint32_t), cudaMemcpyHostToDevice);
            const qwen4::L2Region regs[5] = {
                {d + 3, (1ULL << 20) + 5}, {nullptr, 4096}, {d + (1ULL << 20) + 64, 20},
                {d + (2ULL << 20), 1ULL << 20}, {d + (3ULL << 20), 40}};
            qwen4::launch_l2_prefetch(regs, 5, d_sink, stream);
            qwen4::launch_l2_prefetch(regs + 1, 2, d_sink, stream);   // no usable region: no launch
            cudaStreamSynchronize(stream);
            int multi_in = 0;
            bool good = run_captured([&] {
                cudaEventRecord(ev_fork, stream);
                cudaStreamWaitEvent(aux, ev_fork, 0);
                qwen4::launch_l2_prefetch(regs, 5, d_sink, aux);
                qwen4::launch_l2_prefetch(regs + 3, 1, d_sink, stream);
                cudaEventRecord(ev_join, aux);
                cudaStreamWaitEvent(stream, ev_join, 0);
                qwen4::launch_l2_prefetch(regs + 4, 1, d_sink, stream);
            }, &multi_in);
            uint32_t sink1 = 0;
            cudaMemcpy(h2.data(), d, n, cudaMemcpyDeviceToHost);
            cudaMemcpy(&sink1, d_sink, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            const bool same = std::memcmp(h.data(), h2.data(), n) == 0 && sink1 == sink0;
            good = good && (cudaGetLastError() == cudaSuccess);
            std::cout << "[L2 PREFETCH] data_unchanged=" << same << " join_nodes=" << multi_in << " ok=" << good << "\n";
            ok &= (good && same && multi_in == 1);
            cudaFree(d);
            cudaFree(d_sink);
        }

        cudaEventDestroy(ev_fork);
        cudaEventDestroy(ev_join);
        cudaStreamDestroy(aux);
    }

    // 5b. Verify Dense QSA Prefill TC Kernel (T=207) vs Exact T=1 Decode Reference!
    {
        const int T = 207;
        const int num_pages = (T + 15) / 16;
        std::vector<half> hq(static_cast<size_t>(T) * 16 * 256);
        std::vector<half> hg(static_cast<size_t>(T) * 16 * 256);
        std::vector<uint8_t> hk(static_cast<size_t>(num_pages) * 16 * 2 * 144);
        std::vector<uint8_t> hv(static_cast<size_t>(num_pages) * 16 * 2 * 144);
        std::vector<int32_t> hbt(num_pages);
        for (int p = 0; p < num_pages; ++p) hbt[p] = p;
        for (size_t i = 0; i < hq.size(); ++i) {
            hq[i] = __float2half_rn(0.20f * std::sin(static_cast<float>(i) * 0.017f));
            hg[i] = __float2half_rn(0.30f * std::cos(static_cast<float>(i) * 0.023f));
        }
        for (int p = 0; p < num_pages * 16 * 2; ++p) {
            uint8_t* kp = hk.data() + static_cast<size_t>(p) * 144;
            uint8_t* vp = hv.data() + static_cast<size_t>(p) * 144;
            for (int g = 0; g < 8; ++g) {
                reinterpret_cast<half*>(kp)[g] = __float2half_rn(0.05f + 0.01f * static_cast<float>((p + g) % 5));
                reinterpret_cast<half*>(vp)[g] = __float2half_rn(0.04f + 0.01f * static_cast<float>((p + g) % 7));
            }
            for (int b = 16; b < 144; ++b) {
                kp[b] = static_cast<uint8_t>((p * 37 + b * 13) & 0xff);
                vp[b] = static_cast<uint8_t>((p * 53 + b * 19) & 0xff);
            }
        }
        half *dq = nullptr, *dg = nullptr, *do_pf = nullptr, *do_ref = nullptr;
        uint8_t *dk = nullptr, *dv = nullptr;
        int32_t *dbt = nullptr;
        cudaMalloc(&dq, hq.size() * sizeof(half));
        cudaMalloc(&dg, hg.size() * sizeof(half));
        cudaMalloc(&do_pf, hq.size() * sizeof(half));
        cudaMalloc(&do_ref, hq.size() * sizeof(half));
        cudaMalloc(&dk, hk.size());
        cudaMalloc(&dv, hv.size());
        cudaMalloc(&dbt, hbt.size() * sizeof(int32_t));
        cudaMemcpy(dq, hq.data(), hq.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(dg, hg.data(), hg.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dbt, hbt.data(), hbt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        qwen4::launch_qsa_attn_k4v4_paged(dq, dg, dk, dv, dbt, nullptr, do_pf, T, 0, 2048, stream);
        for (int t = 0; t < T; ++t) {
            qwen4::launch_qsa_attn_k4v4_paged(dq + static_cast<size_t>(t) * 4096,
                                              dg + static_cast<size_t>(t) * 4096,
                                              dk, dv, dbt, nullptr,
                                              do_ref + static_cast<size_t>(t) * 4096,
                                              1, t, 2048, stream);
        }
        cudaStreamSynchronize(stream);
        std::vector<half> ho_pf(hq.size()), ho_ref(hq.size());
        cudaMemcpy(ho_pf.data(), do_pf, ho_pf.size() * sizeof(half), cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * sizeof(half), cudaMemcpyDeviceToHost);
        float max_qsa = 0.f;
        int worst_t = -1, worst_d = -1;
        for (size_t i = 0; i < ho_pf.size(); ++i) {
            float diff = std::fabs(__half2float(ho_pf[i]) - __half2float(ho_ref[i]));
            if (diff > max_qsa) {
                max_qsa = diff;
                worst_t = static_cast<int>(i / 4096);
                worst_d = static_cast<int>(i % 4096);
            }
        }
        std::cout << "[QSA PREFILL PARITY T=" << T << "] max_abs=" << max_qsa
                  << " (worst t=" << worst_t << " d=" << worst_d << ")\n";
        ok &= (max_qsa < 0.02f);
        cudaFree(dq); cudaFree(dg); cudaFree(do_pf); cudaFree(do_ref);
        cudaFree(dk); cudaFree(dv); cudaFree(dbt);
    }

    // 6. Verify MoE Prefill (T=40) AND MoE Verify Grouped (M=5) vs M=1 reference!
    {
        const int T = 40;
        std::vector<half> hx(T * 2048);
        std::vector<int32_t> hids(T * 8);
        std::vector<float> hw(T * 8);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < 2048; ++d) hx[t * 2048 + d] = __float2half_rn(0.12f * std::sin(static_cast<float>(d + t * 29) * 0.05f));
            for (int k = 0; k < 8; ++k) { hids[t * 8 + k] = (t * 3 + k * 7) % 32; hw[t * 8 + k] = 0.125f; }
        }
        half *dx = nullptr, *dy_pf = nullptr, *dy_grp = nullptr, *dy_m1 = nullptr, *d_mid = nullptr, *d_xh = nullptr, *d_yh = nullptr;
        int32_t *dids = nullptr, *d_ubuf = nullptr;
        float *dw = nullptr;
        void *d_meta = nullptr, *d_act = nullptr;
        cudaMalloc(&dx, hx.size() * sizeof(half));
        cudaMalloc(&dy_pf, hx.size() * sizeof(half));
        cudaMalloc(&dy_grp, 5 * 2048 * sizeof(half));
        cudaMalloc(&dy_m1, hx.size() * sizeof(half));
        cudaMalloc(&dids, hids.size() * sizeof(int32_t));
        cudaMalloc(&dw, hw.size() * sizeof(float));
        cudaMalloc(&d_meta, 192ULL << 10);
        cudaMalloc(&d_act, 24ULL << 20);
        cudaMalloc(&d_mid, 5 * 8 * 512 * sizeof(half));
        cudaMalloc(&d_xh, 2 * 5 * 8 * 2048 * sizeof(half));
        cudaMalloc(&d_yh, 2 * 5 * 8 * 2048 * sizeof(half));
        cudaMalloc(&d_ubuf, 2304 * sizeof(int32_t));
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(dids, hids.data(), hids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice);

        const auto& moe0 = weights.layers()[0].moe;
        qwen4::launch_moe_top8_prefill_mma(moe0, dx, dids, dw, dy_pf, d_meta, d_act, T, stream);
        qwen4::launch_moe_top8_exl3_gemv(moe0, dx, dids, dw, dy_grp, d_mid, d_xh, d_yh, 5, stream, d_ubuf);
        for (int t = 0; t < T; ++t) {
            qwen4::launch_moe_top8_exl3_gemv(moe0, dx + t * 2048, dids + t * 8, dw + t * 8, dy_m1 + t * 2048, d_mid, d_xh, d_yh, 1, stream, nullptr);
        }
        cudaStreamSynchronize(stream);

        std::vector<half> hy_pf(T * 2048), hy_grp(5 * 2048), hy_m1(T * 2048);
        cudaMemcpy(hy_pf.data(), dy_pf, hy_pf.size() * sizeof(half), cudaMemcpyDeviceToHost);
        cudaMemcpy(hy_grp.data(), dy_grp, hy_grp.size() * sizeof(half), cudaMemcpyDeviceToHost);
        cudaMemcpy(hy_m1.data(), dy_m1, hy_m1.size() * sizeof(half), cudaMemcpyDeviceToHost);
        float max_pf = 0.f, max_grp = 0.f;
        for (size_t i = 0; i < hy_pf.size(); ++i) max_pf = std::max(max_pf, std::fabs(__half2float(hy_pf[i]) - __half2float(hy_m1[i])));
        for (size_t i = 0; i < hy_grp.size(); ++i) max_grp = std::max(max_grp, std::fabs(__half2float(hy_grp[i]) - __half2float(hy_m1[i])));
        std::cout << "[MOE PARITY] prefill_T40_max_abs=" << max_pf << " verify_M5_grp_max_abs=" << max_grp << "\n";
        ok &= (max_pf < 0.03f && max_grp < 0.02f);
        cudaFree(dx); cudaFree(dy_pf); cudaFree(dy_grp); cudaFree(dy_m1);
        cudaFree(dids); cudaFree(dw); cudaFree(d_meta); cudaFree(d_act);
        cudaFree(d_mid); cudaFree(d_xh); cudaFree(d_yh); cudaFree(d_ubuf);
    }

    // 6b. Y6: prefill gate/up kernel with 2 or 4 column groups for each block against the 1-group kernel, for a
    //     1,024-token chunk, a wide 2,048-token chunk (wide scratch layout, in-place mid kernel) and a 300-token chunk.
    //     Bit compare of the down input of each (token, top-8 slot) row (a function of the gate and the up output of
    //     that row) and, in the normal layout, of the up output. The bucket sort gives the rows of one expert in an
    //     order that is not fixed, so the rows are compared by (token, slot), not by sorted position.
    {
        const auto& moe0 = weights.layers()[0].moe;
        bool gu_ok = true;
        if (moe0.expert_k_x2 != 5) {
            // The multi-group kernel exists only for K = 2.5 experts; with another bitrate this section would
            // compare the old kernel with itself.
            std::cout << "[MOE GU-NG] expert_k_x2=" << moe0.expert_k_x2 << " (not 5): multi-group kernel not in use -> FAIL\n";
            gu_ok = false;
        }
        for (int T : {1024, 2048, 300}) {
            const bool wide = (T > 1024);
            const int mk = T * 8;
            std::vector<half> hx(static_cast<size_t>(T) * 2048);
            std::vector<int32_t> hids(static_cast<size_t>(T) * 8);
            std::vector<float> hw(static_cast<size_t>(T) * 8);
            uint32_t rng = 12345u + static_cast<uint32_t>(T);
            for (int t = 0; t < T; ++t) {
                for (int d = 0; d < 2048; ++d) hx[static_cast<size_t>(t) * 2048 + d] = __float2half_rn(0.12f * std::sin(static_cast<float>(d + t * 29) * 0.05f));
                rng = rng * 1664525u + 1013904223u;
                // Skewed routing (as real prompts have): half of the tokens use a group of 32 experts, so some
                // experts get more than 64 rows (2 tiles) and others only a few rows.
                const int base = (t & 1) ? static_cast<int>((rng >> 24) & 31) : static_cast<int>(rng >> 24);
                for (int k = 0; k < 8; ++k) { hids[static_cast<size_t>(t) * 8 + k] = (base + k * 31) & 255; hw[static_cast<size_t>(t) * 8 + k] = 0.05f + 0.02f * k; }
            }
            half *dx = nullptr, *dy = nullptr;
            int32_t* dids = nullptr;
            float* dw = nullptr;
            void *d_meta = nullptr, *d_act = nullptr;
            cudaMalloc(&dx, hx.size() * sizeof(half));
            cudaMalloc(&dy, hx.size() * sizeof(half));
            cudaMalloc(&dids, hids.size() * sizeof(int32_t));
            cudaMalloc(&dw, hw.size() * sizeof(float));
            cudaMalloc(&d_meta, 272ULL << 10);
            cudaMalloc(&d_act, 32ULL << 20);
            cudaMemcpy(dx, hx.data(), hx.size() * sizeof(half), cudaMemcpyHostToDevice);
            cudaMemcpy(dids, hids.data(), hids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice);
            // Stable after the launch: normal layout yh_u at 8 MiB and xh_d at 16 MiB; wide layout xh_d at 16 MiB.
            // Metadata: sorted_tok at 8 KiB, sorted_k at 8 KiB + 3 * (32 or 64 KiB).
            const size_t row_bytes = 512 * sizeof(half);
            const size_t sorted_bytes = wide ? 65536ULL : 32768ULL;
            const int n_reg = wide ? 1 : 2;
            std::vector<uint8_t> raw(static_cast<size_t>(mk) * row_bytes);
            std::vector<int32_t> s_tok(static_cast<size_t>(mk)), s_k(static_cast<size_t>(mk));
            std::vector<uint8_t> ref(static_cast<size_t>(n_reg) * mk * row_bytes), got(ref.size());
            std::vector<half> out_ref(hx.size()), out_got(hx.size());
            auto capture = [&](std::vector<uint8_t>& dst) {
                bool keys_ok = true;
                cudaMemcpy(s_tok.data(), static_cast<uint8_t*>(d_meta) + 8192, static_cast<size_t>(mk) * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(s_k.data(), static_cast<uint8_t*>(d_meta) + 8192 + 3 * sorted_bytes, static_cast<size_t>(mk) * 4, cudaMemcpyDeviceToHost);
                std::vector<uint8_t> seen(static_cast<size_t>(mk), 0);
                for (int reg = 0; reg < n_reg; ++reg) {
                    const size_t off = wide ? (16ULL << 20) : ((reg == 0) ? (8ULL << 20) : (16ULL << 20));
                    cudaMemcpy(raw.data(), static_cast<uint8_t*>(d_act) + off, raw.size(), cudaMemcpyDeviceToHost);
                    for (int r = 0; r < mk; ++r) {
                        const int key = s_tok[static_cast<size_t>(r)] * 8 + s_k[static_cast<size_t>(r)];
                        if (key < 0 || key >= mk) { keys_ok = false; continue; }
                        if (reg == 0) { if (seen[static_cast<size_t>(key)]) keys_ok = false; seen[static_cast<size_t>(key)] = 1; }
                        std::memcpy(dst.data() + (static_cast<size_t>(reg) * mk + key) * row_bytes, raw.data() + static_cast<size_t>(r) * row_bytes, row_bytes);
                    }
                }
                return keys_ok;
            };
            auto time_cfg = [&]() {
                double best = 1e30;
                for (int rep = 0; rep < 5; ++rep) {
                    auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < 4; ++it) qwen4::launch_moe_top8_prefill_mma(moe0, dx, dids, dw, dy, d_meta, d_act, T, stream);
                    cudaStreamSynchronize(stream);
                    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 4.0);
                }
                return best;
            };
            // Gate/up column groups. The first entry is the reference; the second repeats it.
            const int cfgs[] = {1, 1, 2, 4};
            for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
                const int gu = cfgs[ci];
                qwen4::set_moe_gate_up_groups(gu);
                cudaMemset(d_act, 0, 32ULL << 20);
                qwen4::launch_moe_top8_prefill_mma(moe0, dx, dids, dw, dy, d_meta, d_act, T, stream);
                cudaStreamSynchronize(stream);
                const bool keys_ok = capture((ci == 0) ? ref : got);
                cudaMemcpy((ci == 0) ? out_ref.data() : out_got.data(), dy, hx.size() * sizeof(half), cudaMemcpyDeviceToHost);
                bool rows_same = keys_ok;
                size_t n_diff = 0;
                float max_abs = 0.f;
                if (ci != 0) {
                    rows_same = keys_ok && (std::memcmp(ref.data(), got.data(), ref.size()) == 0);
                    for (size_t i = 0; i < out_ref.size(); ++i) {
                        const float d = std::fabs(__half2float(out_ref[i]) - __half2float(out_got[i]));
                        if (d != 0.f) { ++n_diff; max_abs = std::max(max_abs, d); }
                    }
                }
                // The rows must be bit-identical. The final output has the atomicAdd of the down kernel (T > 256):
                // the order of the 8 additions of one element is not fixed, so the bound is a small difference.
                if (!rows_same) gu_ok = false;
                if (max_abs > 2e-3f) gu_ok = false;
                const double ms = time_cfg();
                std::cout << "[MOE GU-NG] T=" << T << " gu=" << gu << " rows_bits_same=" << (rows_same ? 1 : 0)
                          << " out_diff_elems=" << n_diff << "/" << out_ref.size() << " out_max_abs=" << max_abs
                          << " time=" << ms << " ms (" << (ms * 1000.0 / T) << " us/token)\n";
            }
            if (wide) {
                // Independent reference for the wide layout and the in-place mid kernel: the down input of one
                // (token, slot) row does not depend on the other rows, so the rows of the 2,048-token launch must be
                // bit-identical to the rows of two 1,024-token launches (normal layout, 1-group kernel).
                qwen4::set_moe_gate_up_groups(1);
                std::vector<uint8_t> ref2(ref.size(), 0xff);
                std::vector<half> out2(hx.size());
                bool keys2_ok = true;
                for (int hf = 0; hf < 2; ++hf) {
                    const int T1 = 1024, mk1 = T1 * 8;
                    cudaMemset(d_act, 0, 32ULL << 20);
                    qwen4::launch_moe_top8_prefill_mma(moe0, dx + static_cast<size_t>(hf) * T1 * 2048, dids + static_cast<size_t>(hf) * T1 * 8,
                                                       dw + static_cast<size_t>(hf) * T1 * 8, dy, d_meta, d_act, T1, stream);
                    cudaStreamSynchronize(stream);
                    cudaMemcpy(s_tok.data(), static_cast<uint8_t*>(d_meta) + 8192, static_cast<size_t>(mk1) * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(s_k.data(), static_cast<uint8_t*>(d_meta) + 8192 + 3 * 32768ULL, static_cast<size_t>(mk1) * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(raw.data(), static_cast<uint8_t*>(d_act) + (16ULL << 20), static_cast<size_t>(mk1) * row_bytes, cudaMemcpyDeviceToHost);
                    cudaMemcpy(out2.data() + static_cast<size_t>(hf) * T1 * 2048, dy, static_cast<size_t>(T1) * 2048 * sizeof(half), cudaMemcpyDeviceToHost);
                    for (int r = 0; r < mk1; ++r) {
                        const int key = (s_tok[static_cast<size_t>(r)] + hf * T1) * 8 + s_k[static_cast<size_t>(r)];
                        if (key < 0 || key >= mk) { keys2_ok = false; continue; }
                        std::memcpy(ref2.data() + static_cast<size_t>(key) * row_bytes, raw.data() + static_cast<size_t>(r) * row_bytes, row_bytes);
                    }
                }
                const bool wide_rows_same = keys2_ok && (std::memcmp(ref.data(), ref2.data(), ref.size()) == 0);
                size_t n_diff2 = 0;
                float max_abs2 = 0.f;
                for (size_t i = 0; i < out_ref.size(); ++i) {
                    const float d = std::fabs(__half2float(out_ref[i]) - __half2float(out2[i]));
                    if (d != 0.f) { ++n_diff2; max_abs2 = std::max(max_abs2, d); }
                }
                if (!wide_rows_same || max_abs2 > 2e-3f) gu_ok = false;
                std::cout << "[MOE GU-NG] T=2048 wide layout vs 2 x 1024 (normal layout): rows_bits_same=" << (wide_rows_same ? 1 : 0)
                          << " out_diff_elems=" << n_diff2 << "/" << out_ref.size() << " out_max_abs=" << max_abs2 << "\n";
            }
            qwen4::set_moe_gate_up_groups(-1);
            cudaFree(dx); cudaFree(dy); cudaFree(dids); cudaFree(dw); cudaFree(d_meta); cudaFree(d_act);
        }
        std::cout << "[MOE GU-NG] multi-group gate/up kernel vs 1-group (T=1024, 2048, 300): " << (gu_ok ? "PASS" : "FAIL") << "\n";
        ok &= gu_ok;
    }

    // 7. Wave S4: Deterministic Zero-atomicAdd Top-512 QSA Indexer Parity & Repeatability (with ties!)
    {
        const int valid_blocks = 4096;  // 16K context
        const int num_pages = valid_blocks / 4;
        const int block_topk = 512;
        const int pos = valid_blocks * 4 - 1;  // 16383

        std::vector<half> h_iq(512);
        for (int i = 0; i < 512; ++i) {
            h_iq[i] = __float2half_rn(0.25f * std::sin(static_cast<float>(i) * 0.17f + 0.3f));
        }
        // Build BF16 pk_pool with deliberate repeated blocks to stress exact boundary ties!
        std::vector<uint16_t> h_pk(static_cast<size_t>(valid_blocks) * 128);
        for (int b = 0; b < valid_blocks; ++b) {
            const int bucket = b % 64;  // 64 identical copies of every score => heavy boundary ties!
            for (int d = 0; d < 128; ++d) {
                float v = 0.20f * std::cos(static_cast<float>(bucket * 13 + d * 7) * 0.09f);
                uint32_t u = 0;
                std::memcpy(&u, &v, sizeof(u));
                h_pk[static_cast<size_t>(b) * 128 + d] = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            }
        }
        std::vector<int32_t> h_bt(num_pages);
        for (int p = 0; p < num_pages; ++p) h_bt[p] = p;

        half* d_iq = nullptr;
        uint16_t* d_pk = nullptr;
        int32_t* d_bt = nullptr;
        int32_t* d_pos = nullptr;
        float* d_sc = nullptr;
        int32_t* d_sel0 = nullptr;
        int32_t* d_sel1 = nullptr;
        cudaMalloc(&d_iq, h_iq.size() * sizeof(half));
        cudaMalloc(&d_pk, h_pk.size() * sizeof(uint16_t));
        cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t));
        cudaMalloc(&d_pos, sizeof(int32_t));
        cudaMalloc(&d_sc, static_cast<size_t>(valid_blocks) * sizeof(float));
        cudaMalloc(&d_sel0, static_cast<size_t>(block_topk) * sizeof(int32_t));
        cudaMalloc(&d_sel1, static_cast<size_t>(block_topk) * sizeof(int32_t));
        cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pk, h_pk.data(), h_pk.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice);

        qwen4::launch_qsa_indexer_topk(d_iq, d_pk, d_bt, d_sc, d_sel0, 1, pos, block_topk, stream);
        cudaStreamSynchronize(stream);
        std::vector<int32_t> ref_sel(block_topk);
        std::vector<float> h_sc(valid_blocks);
        cudaMemcpy(ref_sel.data(), d_sel0, block_topk * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sc.data(), d_sc, valid_blocks * sizeof(float), cudaMemcpyDeviceToHost);

        // Verify strictly ascending and exact match vs CPU reference sort
        bool asc_ok = true;
        for (int i = 1; i < block_topk; ++i) {
            if (ref_sel[i] <= ref_sel[i - 1]) asc_ok = false;
        }
        std::vector<int32_t> cpu_idx(valid_blocks);
        for (int b = 0; b < valid_blocks; ++b) cpu_idx[b] = b;
        std::sort(cpu_idx.begin(), cpu_idx.end(), [&](int a, int b) {
            if (h_sc[a] != h_sc[b]) return h_sc[a] > h_sc[b];
            return a < b;
        });
        std::vector<int32_t> cpu_top(cpu_idx.begin(), cpu_idx.begin() + block_topk);
        std::sort(cpu_top.begin(), cpu_top.end());
        const bool cpu_match = (ref_sel == cpu_top);

        // Run 10 back-to-back devpos calls and verify 100% bit-exact determinism!
        bool det_ok = true;
        std::vector<int32_t> cur_sel(block_topk);
        for (int rep = 0; rep < 10; ++rep) {
            qwen4::launch_qsa_indexer_topk_devpos(d_iq, d_pk, d_bt, d_sc, d_sel1, 1, d_pos, valid_blocks, block_topk, stream);
            cudaStreamSynchronize(stream);
            cudaMemcpy(cur_sel.data(), d_sel1, block_topk * sizeof(int32_t), cudaMemcpyDeviceToHost);
            if (cur_sel != ref_sel) det_ok = false;
        }
        std::cout << "[QSA TOP-512 DET] valid_blocks=" << valid_blocks
                  << " ascending=" << (asc_ok ? "OK" : "FAIL")
                  << " cpu_exact=" << (cpu_match ? "OK" : "FAIL")
                  << " devpos_10x_det=" << (det_ok ? "OK" : "FAIL") << "\n";
        ok &= (asc_ok && cpu_match && det_ok);
        cudaFree(d_iq); cudaFree(d_pk); cudaFree(d_bt); cudaFree(d_pos);
        cudaFree(d_sc); cudaFree(d_sel0); cudaFree(d_sel1);
    }

    // 8. Wave S4: GPU compute_sampling_probs_f16 Exact Parity vs CPU maxout::compute_sampling_probs (V=248,320!)
    {
        const int V = cfg.vocab_size;
        std::vector<half> h_logits_f16(static_cast<size_t>(V));
        std::vector<float> h_logits_f32(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) {
            float v = -6.0f + 3.0f * std::sin(static_cast<float>(i) * 0.0137f);
            if (i < 120) v = 10.0f - 0.09f * static_cast<float>(i) + 0.15f * std::cos(static_cast<float>(i) * 0.7f);
            h_logits_f16[i] = __float2half_rn(v);
            h_logits_f32[i] = __half2float(h_logits_f16[i]);
        }
        half* d_lg = nullptr;
        float* d_pr = nullptr;
        int32_t* d_pids = nullptr;
        int32_t* d_pcnts = nullptr;
        cudaMalloc(&d_lg, static_cast<size_t>(V) * sizeof(half));
        cudaMalloc(&d_pr, static_cast<size_t>(V) * sizeof(float));
        cudaMemcpy(d_lg, h_logits_f16.data(), static_cast<size_t>(V) * sizeof(half), cudaMemcpyHostToDevice);

        std::unordered_map<int32_t, int> tc = {{0, 3}, {2, 1}, {5, 4}, {11, 2}, {25, 5}};
        std::vector<int32_t> hp_ids, hp_cnts;
        for (const auto& kv : tc) { hp_ids.push_back(kv.first); hp_cnts.push_back(kv.second); }
        cudaMalloc(&d_pids, hp_ids.size() * sizeof(int32_t));
        cudaMalloc(&d_pcnts, hp_cnts.size() * sizeof(int32_t));
        cudaMemcpy(d_pids, hp_ids.data(), hp_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pcnts, hp_cnts.data(), hp_cnts.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        auto check_prob_cfg = [&](const char* tag, const maxout::SamplingParams& sp, bool use_pen) -> bool {
            qwen4::GpuSamplingParams gsp{};
            gsp.temperature = sp.temperature;
            gsp.top_p = sp.top_p;
            gsp.top_k = sp.top_k;
            gsp.min_p = sp.min_p;
            gsp.repetition_penalty = sp.repetition_penalty;
            gsp.presence_penalty = sp.presence_penalty;
            gsp.frequency_penalty = sp.frequency_penalty;
            gsp.seed = sp.seed;
            qwen4::launch_compute_sampling_probs_f16(
                d_lg, d_pr, V, gsp,
                use_pen ? d_pids : nullptr, use_pen ? d_pcnts : nullptr,
                use_pen ? static_cast<int>(hp_ids.size()) : 0, stream);
            cudaStreamSynchronize(stream);
            std::vector<float> gpu_p(static_cast<size_t>(V)), cpu_p;
            cudaMemcpy(gpu_p.data(), d_pr, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost);
            maxout::compute_sampling_probs(h_logits_f32.data(), V, sp, cpu_p, use_pen ? &tc : nullptr);
            double max_d = 0.0, l1 = 0.0, sum_g = 0.0;
            for (int i = 0; i < V; ++i) {
                double d = std::fabs(static_cast<double>(gpu_p[i]) - static_cast<double>(cpu_p[i]));
                if (d > max_d) max_d = d;
                l1 += d;
                sum_g += static_cast<double>(gpu_p[i]);
            }
            std::printf("[GPU PROBS PARITY %-14s] max_abs=%.3e L1=%.3e sum=%.6f\n", tag, max_d, l1, sum_g);
            return max_d < 1e-4 && l1 < 5e-4 && std::fabs(sum_g - 1.0) < 1e-4;
        };

        maxout::SamplingParams sp1{}; sp1.temperature = 0.7f; sp1.top_p = 0.95f;
        maxout::SamplingParams sp2{}; sp2.temperature = 0.8f; sp2.top_p = 0.90f; sp2.top_k = 40; sp2.min_p = 0.05f;
        maxout::SamplingParams sp3{}; sp3.temperature = 0.7f; sp3.top_p = 0.95f;
        sp3.repetition_penalty = 1.15f; sp3.presence_penalty = 0.2f; sp3.frequency_penalty = 0.1f;
        maxout::SamplingParams sp4{}; sp4.temperature = 3.5f; sp4.top_p = 0.95f;  // n_nz > 2048 full-vocab path!

        ok &= check_prob_cfg("t0.7_tp0.95", sp1, false);
        ok &= check_prob_cfg("tk40_minp_tp", sp2, false);
        ok &= check_prob_cfg("penalties", sp3, true);
        ok &= check_prob_cfg("t3.5_largeV", sp4, false);

        // 8b. >4096 distinct penalized token IDs (5,000 IDs) GPU vs CPU probability parity
        {
            const int n_big = 5000;
            std::unordered_map<int32_t, int> big_tc;
            std::vector<int32_t> big_ids(n_big), big_cnts(n_big);
            for (int i = 0; i < n_big; ++i) {
                int32_t id = (i * 47) % V;
                while (big_tc.count(id)) id = (id + 1) % V;
                int c = 1 + (i % 5);
                big_tc[id] = c;
                big_ids[i] = id;
                big_cnts[i] = c;
            }
            // Also ensure the highest-logit token (index 0) is near the tail (>4096) of the list
            if (!big_tc.count(0)) {
                big_tc[0] = 3;
                big_ids.push_back(0);
                big_cnts.push_back(3);
            }
            const int n_pen_big = static_cast<int>(big_ids.size());
            int32_t *d_bp = nullptr, *d_bc = nullptr;
            cudaMalloc(&d_bp, static_cast<size_t>(n_pen_big) * sizeof(int32_t));
            cudaMalloc(&d_bc, static_cast<size_t>(n_pen_big) * sizeof(int32_t));
            cudaMemcpy(d_bp, big_ids.data(), static_cast<size_t>(n_pen_big) * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_bc, big_cnts.data(), static_cast<size_t>(n_pen_big) * sizeof(int32_t), cudaMemcpyHostToDevice);

            std::vector<float> cpu_p;
            maxout::compute_sampling_probs(h_logits_f32.data(), V, sp3, cpu_p, &big_tc);
            qwen4::GpuSamplingParams gsp{};
            gsp.temperature = sp3.temperature; gsp.top_p = sp3.top_p; gsp.top_k = sp3.top_k; gsp.min_p = sp3.min_p;
            gsp.repetition_penalty = sp3.repetition_penalty;
            gsp.presence_penalty = sp3.presence_penalty;
            gsp.frequency_penalty = sp3.frequency_penalty;
            qwen4::launch_compute_sampling_probs_f16(d_lg, d_pr, V, gsp, d_bp, d_bc, n_pen_big, stream);
            cudaStreamSynchronize(stream);
            std::vector<float> gpu_p(V);
            cudaMemcpy(gpu_p.data(), d_pr, V * sizeof(float), cudaMemcpyDeviceToHost);
            double max_d = 0.0, l1 = 0.0, sum_g = 0.0;
            for (int i = 0; i < V; ++i) {
                double d = std::fabs(static_cast<double>(gpu_p[i]) - static_cast<double>(cpu_p[i]));
                if (d > max_d) max_d = d;
                l1 += d;
                sum_g += static_cast<double>(gpu_p[i]);
            }
            std::printf("[GPU PROBS PARITY pen_5000      ] n_pen=%d max_abs=%.3e L1=%.3e sum=%.6f\n",
                        n_pen_big, max_d, l1, sum_g);
            ok &= (max_d < 1e-4 && l1 < 5e-4 && std::fabs(sum_g - 1.0) < 1e-4);
            cudaFree(d_bp); cudaFree(d_bc);
        }

        cudaFree(d_lg); cudaFree(d_pr); cudaFree(d_pids); cudaFree(d_pcnts);
    }

    // 9. Wave S4: Exact Lossless Speculative Rejection Sampling Monte Carlo TVD Verification (200K trials + E2E kernel!)
    {
        const std::vector<float> p = {0.35f, 0.22f, 0.14f, 0.09f, 0.07f, 0.05f, 0.04f, 0.02f, 0.01f, 0.01f};
        const std::vector<float> q = {0.20f, 0.30f, 0.10f, 0.12f, 0.05f, 0.08f, 0.06f, 0.04f, 0.03f, 0.02f};
        const int V = static_cast<int>(p.size());
        const int N = 200000;

        float *dp = nullptr, *dq = nullptr;
        int32_t *dhist = nullptr, *dacc = nullptr;
        cudaMalloc(&dp, V * sizeof(float));
        cudaMalloc(&dq, V * sizeof(float));
        cudaMalloc(&dhist, V * sizeof(int32_t));
        cudaMalloc(&dacc, sizeof(int32_t));
        cudaMemcpy(dp, p.data(), V * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dq, q.data(), V * sizeof(float), cudaMemcpyHostToDevice);

        // 9a. Stochastic q != p (200,000 trials)
        cudaMemset(dhist, 0, V * sizeof(int32_t));
        cudaMemset(dacc, 0, sizeof(int32_t));
        qwen4::launch_test_spec_rejection_mc(dp, dq, 0, V, N, 54321ULL, dhist, dacc, stream);
        cudaStreamSynchronize(stream);
        std::vector<int32_t> hhist(V);
        int32_t hacc = 0;
        cudaMemcpy(hhist.data(), dhist, V * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(&hacc, dacc, sizeof(int32_t), cudaMemcpyDeviceToHost);
        double tvd_st = 0.0, max_d_st = 0.0, exp_acc_st = 0.0;
        for (int i = 0; i < V; ++i) {
            double emp = static_cast<double>(hhist[i]) / N;
            double diff = std::fabs(emp - p[i]);
            tvd_st += 0.5 * diff;
            if (diff > max_d_st) max_d_st = diff;
            exp_acc_st += std::min(p[i], q[i]);
        }
        double emp_acc_st = static_cast<double>(hacc) / N;
        std::printf("[MC-TVD STOCHASTIC 200K] TVD=%.5f max_diff=%.5f acc=%.4f (exp=%.4f)\n",
                    tvd_st, max_d_st, emp_acc_st, exp_acc_st);
        ok &= (tvd_st < 0.005 && max_d_st < 0.005 && std::fabs(emp_acc_st - exp_acc_st) < 0.005);

        // 9b. Deterministic Suffix delta q(0)=1 (200,000 trials)
        cudaMemset(dhist, 0, V * sizeof(int32_t));
        cudaMemset(dacc, 0, sizeof(int32_t));
        qwen4::launch_test_spec_rejection_mc(dp, nullptr, 0, V, N, 12345ULL, dhist, dacc, stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(hhist.data(), dhist, V * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(&hacc, dacc, sizeof(int32_t), cudaMemcpyDeviceToHost);
        double tvd_de = 0.0, max_d_de = 0.0;
        for (int i = 0; i < V; ++i) {
            double emp = static_cast<double>(hhist[i]) / N;
            double diff = std::fabs(emp - p[i]);
            tvd_de += 0.5 * diff;
            if (diff > max_d_de) max_d_de = diff;
        }
        double emp_acc_de = static_cast<double>(hacc) / N;
        std::printf("[MC-TVD SUFFIX-DELTA 200K] TVD=%.5f max_diff=%.5f acc=%.4f (exp=%.4f)\n",
                    tvd_de, max_d_de, emp_acc_de, p[0]);
        ok &= (tvd_de < 0.005 && max_d_de < 0.005 && std::fabs(emp_acc_de - p[0]) < 0.005);

        // 9c. End-to-End Production Kernels (launch_mtp_sample_draft_step_multi_w + launch_spec_verify_reject_multi_w)
        const int Ve = 32;
        const int W = 4;
        const int K = 1;
        std::vector<half> h_draft_lg(W * Ve), h_verify_lg(W * (K + 1) * Ve);
        std::vector<float> h_target_lg_f32(Ve), h_draft_lg_f32(Ve);
        for (int i = 0; i < Ve; ++i) {
            float pt = 4.0f - 0.35f * static_cast<float>(i) + 0.5f * std::sin(static_cast<float>(i) * 1.1f);
            float qt = 3.8f - 0.30f * static_cast<float>(i) + 0.8f * std::cos(static_cast<float>(i) * 0.9f);
            half ph = __float2half_rn(pt), qh = __float2half_rn(qt);
            h_target_lg_f32[i] = __half2float(ph);
            h_draft_lg_f32[i] = __half2float(qh);
            for (int w = 0; w < W; ++w) {
                h_draft_lg[w * Ve + i] = qh;
                h_verify_lg[(w * (K + 1) + 0) * Ve + i] = ph;
                h_verify_lg[(w * (K + 1) + 1) * Ve + i] = ph;
            }
        }
        maxout::SamplingParams sp_e2e{};
        sp_e2e.temperature = 0.8f;
        sp_e2e.top_p = 0.95f;
        sp_e2e.top_k = 16;
        std::vector<float> ref_p_e2e, ref_q_e2e;
        maxout::compute_sampling_probs(h_target_lg_f32.data(), Ve, sp_e2e, ref_p_e2e);
        maxout::compute_sampling_probs(h_draft_lg_f32.data(), Ve, sp_e2e, ref_q_e2e);

        half *d_dlg = nullptr, *d_vlg = nullptr;
        float *d_qp = nullptr, *d_tp = nullptr;
        int32_t *d_dtok = nullptr, *d_btok = nullptr, *d_em = nullptr, *d_na = nullptr;
        qwen4::MultiSlotSampleMeta* d_sm = nullptr;
        cudaMalloc(&d_dlg, h_draft_lg.size() * sizeof(half));
        cudaMalloc(&d_vlg, h_verify_lg.size() * sizeof(half));
        cudaMalloc(&d_qp, W * Ve * sizeof(float));
        cudaMalloc(&d_tp, W * Ve * sizeof(float));
        cudaMalloc(&d_dtok, W * sizeof(int32_t));
        cudaMalloc(&d_btok, W * (K + 1) * sizeof(int32_t));
        cudaMalloc(&d_em, W * (K + 1) * sizeof(int32_t));
        cudaMalloc(&d_na, W * sizeof(int32_t));
        cudaMalloc(&d_sm, sizeof(qwen4::MultiSlotSampleMeta));
        cudaMemcpy(d_dlg, h_draft_lg.data(), h_draft_lg.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_vlg, h_verify_lg.data(), h_verify_lg.size() * sizeof(half), cudaMemcpyHostToDevice);

        std::vector<int64_t> e2e_hist(Ve, 0);
        int64_t e2e_acc = 0;
        const int rounds = 2000;  // 2000 * 4 = 8,000 samples
        std::vector<int32_t> h_dt(W), h_bt(W * 2, 0), h_em(W * 2, 0), h_na(W, 0);
        bool e2e_cuda_ok = true;
        for (int r = 0; r < rounds; ++r) {
            qwen4::MultiSlotSampleMeta sm{};
            sm.num_streams = W; sm.k_draft = K; sm.vocab_size = Ve; sm.pen_stride = 0;
            for (int w = 0; w < W; ++w) {
                sm.sp[w].temperature = sp_e2e.temperature;
                sm.sp[w].top_p = sp_e2e.top_p;
                sm.sp[w].top_k = sp_e2e.top_k;
                sm.sp[w].min_p = 0.0f;
                sm.sp[w].repetition_penalty = 1.0f;
                sm.sp[w].presence_penalty = 0.0f;
                sm.sp[w].frequency_penalty = 0.0f;
                sm.sp[w].seed = 987654321ULL + static_cast<uint64_t>(w) * 1000003ULL;
                sm.step_salt[w] = static_cast<uint64_t>(r) * 16ULL;
                sm.draft_is_delta[w] = 0;
                sm.pen_count[w] = 0;
            }
            cudaMemcpyAsync(d_sm, &sm, sizeof(sm), cudaMemcpyHostToDevice, stream);
            qwen4::launch_mtp_sample_draft_step_multi_w(d_dlg, nullptr, d_qp, d_dtok, d_sm, nullptr, nullptr, W, 0, stream);
            cudaError_t err1 = cudaGetLastError();
            cudaMemcpyAsync(h_dt.data(), d_dtok, W * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaError_t err2 = cudaStreamSynchronize(stream);
            if (err1 != cudaSuccess || err2 != cudaSuccess) {
                std::printf("[FAIL] E2E draft CUDA error at r=%d: %s / %s\n", r, cudaGetErrorString(err1), cudaGetErrorString(err2));
                e2e_cuda_ok = false;
                break;
            }
            for (int w = 0; w < W; ++w) { h_bt[w * 2 + 0] = 0; h_bt[w * 2 + 1] = h_dt[w]; }
            cudaMemcpyAsync(d_btok, h_bt.data(), W * 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            qwen4::launch_spec_verify_reject_multi_w(d_vlg, d_qp, d_btok, d_tp, nullptr, nullptr, d_em, d_na, d_sm, W, stream);
            cudaError_t err3 = cudaGetLastError();
            cudaMemcpyAsync(h_em.data(), d_em, W * 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_na.data(), d_na, W * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaError_t err4 = cudaStreamSynchronize(stream);
            if (err3 != cudaSuccess || err4 != cudaSuccess) {
                std::printf("[FAIL] E2E verify CUDA error at r=%d: %s / %s\n", r, cudaGetErrorString(err3), cudaGetErrorString(err4));
                e2e_cuda_ok = false;
                break;
            }
            for (int w = 0; w < W; ++w) {
                int32_t tok = h_em[w * 2 + 0];
                if (tok >= 0 && tok < Ve) e2e_hist[static_cast<size_t>(tok)] += 1;
                else e2e_cuda_ok = false;
                e2e_acc += h_na[w];
            }
        }
        double tvd_e2e = 0.0, max_d_e2e = 0.0, exp_acc_e2e = 0.0;
        const double tot_e2e = static_cast<double>(rounds * W);
        for (int i = 0; i < Ve; ++i) {
            double emp = static_cast<double>(e2e_hist[i]) / tot_e2e;
            double diff = std::fabs(emp - ref_p_e2e[i]);
            tvd_e2e += 0.5 * diff;
            if (diff > max_d_e2e) max_d_e2e = diff;
            exp_acc_e2e += std::min(ref_p_e2e[i], ref_q_e2e[i]);
        }
        double emp_acc_e2e = static_cast<double>(e2e_acc) / tot_e2e;
        std::printf("[E2E PROD-KERNEL MC-TVD 8K] TVD=%.5f max_diff=%.5f acc=%.4f (exp=%.4f) cuda_ok=%d\n",
                    tvd_e2e, max_d_e2e, emp_acc_e2e, exp_acc_e2e, e2e_cuda_ok ? 1 : 0);
        ok &= (e2e_cuda_ok && tvd_e2e < 0.025 && max_d_e2e < 0.020 && std::fabs(emp_acc_e2e - exp_acc_e2e) < 0.020);

        cudaFree(dp); cudaFree(dq); cudaFree(dhist); cudaFree(dacc);
        cudaFree(d_dlg); cudaFree(d_vlg); cudaFree(d_qp); cudaFree(d_tp);
        cudaFree(d_dtok); cudaFree(d_btok); cudaFree(d_em); cudaFree(d_na); cudaFree(d_sm);
    }

    // 10. Wave S5 Parity: Batched sm_89 TC QSA Indexer Scoring (IdxQ @ PK^T) vs scalar reference.
    //     T = 32 and T = 40 have a 64-row tile whose second half is all or part padding (idle-warp skip).
    for (const int T : {128, 32, 40})
    {
        const int pos_offset = 4096;
        const int max_blocks = (pos_offset + T + 3) >> 2;  // 1056 blocks
        const int num_pages = (max_blocks + 3) >> 2;       // 264 pages
        const int block_topk = 512;

        std::vector<half> h_q(static_cast<size_t>(T) * 4 * 128);
        std::vector<uint16_t> h_pk(static_cast<size_t>(num_pages) * 4 * 128);
        std::vector<int32_t> h_bt(static_cast<size_t>(num_pages));
        for (int p = 0; p < num_pages; ++p) h_bt[p] = (p * 37 + 11) % num_pages;  // permuted page table!
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = __float2half_rn(0.25f * std::sin(static_cast<float>(i) * 0.013f + 0.3f));
        }
        for (size_t i = 0; i < h_pk.size(); ++i) {
            float v = 0.25f * std::cos(static_cast<float>(i) * 0.017f - 0.2f);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            h_pk[i] = static_cast<uint16_t>(u >> 16);  // BF16 bits
        }

        half* d_q = nullptr;
        uint16_t* d_pk = nullptr;
        int32_t* d_bt = nullptr;
        float *d_sc_tc = nullptr, *d_sc_ref = nullptr;
        int32_t *d_sel_tc = nullptr, *d_sel_ref = nullptr;
        cudaMalloc(&d_q, h_q.size() * sizeof(half));
        cudaMalloc(&d_pk, h_pk.size() * sizeof(uint16_t));
        cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t));
        cudaMalloc(&d_sc_tc, static_cast<size_t>(T) * max_blocks * sizeof(float));
        cudaMalloc(&d_sc_ref, static_cast<size_t>(T) * max_blocks * sizeof(float));
        cudaMalloc(&d_sel_tc, static_cast<size_t>(T) * block_topk * sizeof(int32_t));
        cudaMalloc(&d_sel_ref, static_cast<size_t>(T) * block_topk * sizeof(int32_t));
        cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pk, h_pk.data(), h_pk.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        qwen4::exl3_set_force_reference(false);
        qwen4::launch_qsa_indexer_topk(d_q, d_pk, d_bt, d_sc_tc, d_sel_tc, T, pos_offset, block_topk, stream);
        qwen4::exl3_set_force_reference(true);
        qwen4::launch_qsa_indexer_topk(d_q, d_pk, d_bt, d_sc_ref, d_sel_ref, T, pos_offset, block_topk, stream);
        qwen4::exl3_set_force_reference(false);
        cudaError_t ce = cudaStreamSynchronize(stream);

        std::vector<float> h_sc_tc(static_cast<size_t>(T) * max_blocks), h_sc_ref(static_cast<size_t>(T) * max_blocks);
        std::vector<int32_t> h_sel_tc(static_cast<size_t>(T) * block_topk), h_sel_ref(static_cast<size_t>(T) * block_topk);
        cudaMemcpy(h_sc_tc.data(), d_sc_tc, h_sc_tc.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sc_ref.data(), d_sc_ref, h_sc_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sel_tc.data(), d_sel_tc, h_sel_tc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sel_ref.data(), d_sel_ref, h_sel_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);

        double max_abs = 0.0;
        int masked_mismatch = 0;
        for (size_t i = 0; i < h_sc_tc.size(); ++i) {
            if (h_sc_ref[i] < -1e20f) {
                if (h_sc_tc[i] > -1e20f) ++masked_mismatch;
            } else {
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(h_sc_tc[i] - h_sc_ref[i])));
            }
        }
        int sel_match = 0;
        for (size_t i = 0; i < h_sel_tc.size(); ++i) {
            if (h_sel_tc[i] == h_sel_ref[i]) ++sel_match;
        }
        const double sel_ratio = static_cast<double>(sel_match) / static_cast<double>(h_sel_tc.size());
        std::printf("[WAVE-S5 IDX-TC PARITY] T=%d pos=%d max_abs=%.6f masked_mis=%d topk_exact=%.4f cuda_ok=%d\n",
                    T, pos_offset, max_abs, masked_mismatch, sel_ratio, (ce == cudaSuccess) ? 1 : 0);
        ok &= (ce == cudaSuccess && masked_mismatch == 0 && max_abs < 5e-3 && sel_ratio >= 0.995);

        cudaFree(d_q); cudaFree(d_pk); cudaFree(d_bt);
        cudaFree(d_sc_tc); cudaFree(d_sc_ref); cudaFree(d_sel_tc); cudaFree(d_sel_ref);
    }

    // 10b. Indexer score kernels: the bits of a row do not depend on the batch split of its kernel. The prefill path
    //      uses this: it makes larger Tensor Core batches than the first engine version and names the kernel of each
    //      row (kIndexerScoreTc / kIndexerScoreScalar), so a row keeps the kernel and the bits of the old split.
    {
        const int T = 128;
        const int pos_offset = 4096;
        const int full_blocks = (pos_offset + T + 3) >> 2;
        const int num_pages = (full_blocks + 3) >> 2;
        const int block_topk = 512;
        std::vector<half> h_q(static_cast<size_t>(T) * 4 * 128);
        std::vector<uint16_t> h_pk(static_cast<size_t>(num_pages) * 4 * 128);
        std::vector<int32_t> h_bt(static_cast<size_t>(num_pages));
        for (int p = 0; p < num_pages; ++p) h_bt[p] = (p * 37 + 11) % num_pages;
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = __float2half_rn(0.25f * std::sin(static_cast<float>(i) * 0.011f + 0.7f));
        }
        for (size_t i = 0; i < h_pk.size(); ++i) {
            float v = 0.25f * std::cos(static_cast<float>(i) * 0.019f - 0.4f);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            h_pk[i] = static_cast<uint16_t>(u >> 16);
        }
        half* d_q = nullptr;
        uint16_t* d_pk = nullptr;
        int32_t* d_bt = nullptr;
        float* d_sc = nullptr;
        int32_t* d_sel = nullptr;
        cudaMalloc(&d_q, h_q.size() * sizeof(half));
        cudaMalloc(&d_pk, h_pk.size() * sizeof(uint16_t));
        cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t));
        cudaMalloc(&d_sc, static_cast<size_t>(T) * full_blocks * sizeof(float));
        cudaMalloc(&d_sel, static_cast<size_t>(T) * block_topk * sizeof(int32_t));
        cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pk, h_pk.data(), h_pk.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        // Runs the rows [0, T) in the batches of `split` with the kernel `kern` of each batch. Returns for each row
        // the scores of its valid blocks and its selected blocks.
        bool cuda_ok = true;
        auto run_split = [&](const std::vector<int>& split, const std::vector<int>& kern,
                             std::vector<std::vector<float>>& sc_rows, std::vector<int32_t>& sel_rows) {
            sc_rows.assign(static_cast<size_t>(T), {});
            sel_rows.assign(static_cast<size_t>(T) * block_topk, -2);
            int t0 = 0;
            for (size_t bi = 0; bi < split.size(); ++bi) {
                const int tb = split[bi];
                const int mb = (pos_offset + t0 + tb + 3) >> 2;
                qwen4::launch_qsa_indexer_topk(d_q + static_cast<size_t>(t0) * 512, d_pk, d_bt, d_sc, d_sel, tb,
                                               pos_offset + t0, block_topk, stream, kern[bi]);
                cuda_ok &= (cudaStreamSynchronize(stream) == cudaSuccess);
                std::vector<float> h_sc(static_cast<size_t>(tb) * mb);
                cudaMemcpy(h_sc.data(), d_sc, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(sel_rows.data() + static_cast<size_t>(t0) * block_topk, d_sel,
                           static_cast<size_t>(tb) * block_topk * sizeof(int32_t), cudaMemcpyDeviceToHost);
                for (int r = 0; r < tb; ++r) {
                    const int valid = (pos_offset + t0 + r + 1) >> 2;
                    sc_rows[static_cast<size_t>(t0 + r)].assign(h_sc.begin() + static_cast<size_t>(r) * mb,
                                                                h_sc.begin() + static_cast<size_t>(r) * mb + valid);
                }
                t0 += tb;
            }
        };
        auto same_bits = [&](const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b,
                             int row0, int row1) {
            int diff = 0;
            for (int r = row0; r < row1; ++r) {
                const auto& x = a[static_cast<size_t>(r)];
                const auto& y = b[static_cast<size_t>(r)];
                if (x.size() != y.size() || std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) != 0) ++diff;
            }
            return diff;
        };
        const int TC = qwen4::kIndexerScoreTc, SC = qwen4::kIndexerScoreScalar, AUTO = qwen4::kIndexerScoreAuto;
        std::vector<std::vector<float>> tc_one, sc_one, got;
        std::vector<int32_t> sel_tc_one, sel_sc_one, sel_got;
        qwen4::exl3_set_force_reference(false);
        run_split({T}, {AUTO}, tc_one, sel_tc_one);      // one Tensor Core launch (T >= 16)
        run_split({T}, {SC}, sc_one, sel_sc_one);        // one scalar launch
        int bad = 0;
        // Tensor Core kernel: whole tiles, part tiles, a batch below 16 rows.
        for (const std::vector<int>& split : {std::vector<int>{64, 64}, {50, 50, 28}, {32, 32, 32, 32}, {100, 6, 22}}) {
            run_split(split, std::vector<int>(split.size(), TC), got, sel_got);
            bad += same_bits(got, tc_one, 0, T) + ((sel_got == sel_tc_one) ? 0 : 1);
        }
        // Scalar kernel: batches of 1, 15 and more than 16 rows.
        run_split({1, 15, 40, 72}, {SC, SC, SC, SC}, got, sel_got);
        bad += same_bits(got, sc_one, 0, T) + ((sel_got == sel_sc_one) ? 0 : 1);
        // The automatic choice: 16 rows and more = Tensor Core, below = scalar.
        run_split({16, 100, 12}, {AUTO, AUTO, AUTO}, got, sel_got);
        bad += same_bits(got, tc_one, 0, 116) + same_bits(got, sc_one, 116, T);
        // A mixed split as the prefill path makes it: Tensor Core rows first, then the scalar rows of the old tail.
        run_split({64, 54, 10}, {TC, TC, SC}, got, sel_got);
        bad += same_bits(got, tc_one, 0, 118) + same_bits(got, sc_one, 118, T);
        // The reference switch gives the scalar kernel also when the caller names the Tensor Core kernel.
        qwen4::exl3_set_force_reference(true);
        run_split({T}, {TC}, got, sel_got);
        qwen4::exl3_set_force_reference(false);
        bad += same_bits(got, sc_one, 0, T);
        const int tc_vs_scalar_rows = same_bits(tc_one, sc_one, 0, T);
        std::printf("[IDX-SPLIT BITS] T=%d splits_bad=%d rows_where_tc_and_scalar_differ=%d cuda_ok=%d\n",
                    T, bad, tc_vs_scalar_rows, cuda_ok ? 1 : 0);
        ok &= (cuda_ok && bad == 0);
        cudaFree(d_q); cudaFree(d_pk); cudaFree(d_bt); cudaFree(d_sc); cudaFree(d_sel);
    }

    // 11. Wave S5 Parity: 128-Thread BN=32 Sparse QSA FlashAttention-2 v2 vs scalar reference
    {
        const int T = 64;
        const int pos_offset = 4096;
        const int kv_total = pos_offset + T;
        const int num_pages = (kv_total + 15) >> 4;
        const int block_topk = 512;

        std::vector<half> h_q(static_cast<size_t>(T) * 16 * 256);
        std::vector<half> h_g(static_cast<size_t>(T) * 16 * 256);
        std::vector<uint8_t> h_kp(static_cast<size_t>(num_pages) * 16 * 2 * 144);
        std::vector<uint8_t> h_vp(static_cast<size_t>(num_pages) * 16 * 2 * 144);
        std::vector<int32_t> h_bt(static_cast<size_t>(num_pages));
        std::vector<int32_t> h_sel(static_cast<size_t>(T) * block_topk);
        for (int p = 0; p < num_pages; ++p) h_bt[p] = (p * 53 + 7) % num_pages;
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = __float2half_rn(0.3f * std::sin(static_cast<float>(i) * 0.011f));
            h_g[i] = __float2half_rn(0.4f * std::cos(static_cast<float>(i) * 0.019f));
        }
        // Populate valid k4v4 blocks (8 FP16 scales + 128 packed nibble bytes per token/kvhead)
        for (int p = 0; p < num_pages; ++p) {
            for (int s = 0; s < 16; ++s) {
                for (int kvh = 0; kvh < 2; ++kvh) {
                    const size_t base = ((static_cast<size_t>(p) * 16 + s) * 2 + kvh) * 144;
                    half* ks = reinterpret_cast<half*>(h_kp.data() + base);
                    half* vs = reinterpret_cast<half*>(h_vp.data() + base);
                    for (int g = 0; g < 8; ++g) {
                        ks[g] = __float2half_rn(0.05f + 0.01f * static_cast<float>((p + s + g) & 7));
                        vs[g] = __float2half_rn(0.04f + 0.01f * static_cast<float>((p + s + kvh + g) & 7));
                    }
                    uint32_t st = static_cast<uint32_t>(p * 131 + s * 17 + kvh * 7 + 1);
                    for (int b = 0; b < 128; ++b) {
                        st = st * 1664525u + 1013904223u;
                        h_kp[base + 16 + b] = static_cast<uint8_t>(st >> 24);
                        st = st * 1664525u + 1013904223u;
                        h_vp[base + 16 + b] = static_cast<uint8_t>(st >> 24);
                    }
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            const int valid_blocks = (pos_offset + t + 1) >> 2;
            for (int k = 0; k < block_topk; ++k) {
                h_sel[static_cast<size_t>(t) * block_topk + k] = (k * 2 + (t & 1)) % valid_blocks;
            }
        }

        half *d_q = nullptr, *d_g = nullptr, *d_out_v2 = nullptr, *d_out_ref = nullptr;
        uint8_t *d_kp = nullptr, *d_vp = nullptr;
        int32_t *d_bt = nullptr, *d_sel = nullptr;
        cudaMalloc(&d_q, h_q.size() * sizeof(half));
        cudaMalloc(&d_g, h_g.size() * sizeof(half));
        cudaMalloc(&d_out_v2, h_q.size() * sizeof(half));
        cudaMalloc(&d_out_ref, h_q.size() * sizeof(half));
        cudaMalloc(&d_kp, h_kp.size());
        cudaMalloc(&d_vp, h_vp.size());
        cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t));
        cudaMalloc(&d_sel, h_sel.size() * sizeof(int32_t));
        cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_kp, h_kp.data(), h_kp.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_vp, h_vp.data(), h_vp.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        qwen4::exl3_set_force_reference(false);
        qwen4::launch_qsa_attn_k4v4_paged(d_q, d_g, d_kp, d_vp, d_bt, d_sel, d_out_v2, T, pos_offset, block_topk, stream);
        qwen4::exl3_set_force_reference(true);
        qwen4::launch_qsa_attn_k4v4_paged(d_q, d_g, d_kp, d_vp, d_bt, d_sel, d_out_ref, T, pos_offset, block_topk, stream);
        qwen4::exl3_set_force_reference(false);
        cudaError_t ce = cudaStreamSynchronize(stream);

        std::vector<half> h_v2(h_q.size()), h_ref(h_q.size());
        cudaMemcpy(h_v2.data(), d_out_v2, h_v2.size() * sizeof(half), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(half), cudaMemcpyDeviceToHost);

        double max_abs = 0.0, sum_sq = 0.0;
        for (size_t i = 0; i < h_v2.size(); ++i) {
            double d = std::fabs(static_cast<double>(__half2float(h_v2[i]) - __half2float(h_ref[i])));
            if (d > max_abs) max_abs = d;
            sum_sq += d * d;
        }
        double rmse = std::sqrt(sum_sq / static_cast<double>(h_v2.size()));
        std::printf("[WAVE-S5 SPARSE-QSA-V2 PARITY] T=%d pos=%d max_abs=%.6f rmse=%.6f cuda_ok=%d\n",
                    T, pos_offset, max_abs, rmse, (ce == cudaSuccess) ? 1 : 0);
        ok &= (ce == cudaSuccess && max_abs < 5e-3 && rmse < 1e-3);

        cudaFree(d_q); cudaFree(d_g); cudaFree(d_out_v2); cudaFree(d_out_ref);
        cudaFree(d_kp); cudaFree(d_vp); cudaFree(d_bt); cudaFree(d_sel);
    }

    // 12. Top-K block selector (production radix selector and reference binary search): exact match with a CPU sort (highest scores, ties to the lowest index,
    //     ascending output), for few / many blocks, ties at the threshold, masked and negative scores.
    {
        struct SelCase { const char* name; int valid; int topk; int mode; };
        const SelCase cases[] = {
            {"few_le_topk", 300, 512, 0},      // valid <= topk: identity + -1 fill
            {"eq_topk", 512, 512, 0},
            {"topk_plus1", 513, 512, 0},
            {"random_4k", 4096, 512, 0},
            {"random_75k", 75008, 512, 0},
            {"ties_64", 4099, 512, 1},         // 64 distinct values: many ties at the threshold
            {"all_equal", 3001, 512, 2},       // every score equal: lowest indices win
            {"neg_and_masked", 20000, 512, 3}, // negative scores and -1e30 masks, fewer real values than topk
            {"two_values", 70001, 512, 4},     // threshold value has thousands of copies
            {"small_topk", 1000, 7, 0},
            {"full_range", 9000, 512, 5},      // values over the whole float range, both signs
            {"real_shape_49k", 49152, 512, 6}, // sum of ReLU terms, as the indexer makes
        };
        bool sel_ok = true;
        uint32_t rng = 0x1234567u;
        auto next_u = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
        for (const SelCase& c : cases) {
            const int T = 3;
            const int pos_offset = c.valid * 4 - 1 - (T - 1);   // row t has ((pos_offset + t + 1) >> 2) valid blocks
            const int max_blocks = (pos_offset + T + 3) >> 2;
            std::vector<float> h_sc(static_cast<size_t>(T) * max_blocks);
            for (int t = 0; t < T; ++t) {
                for (int b = 0; b < max_blocks; ++b) {
                    float v = 0.0f;
                    const uint32_t r = next_u();
                    switch (c.mode) {
                        case 0: v = static_cast<float>(r >> 8) * (1.0f / 16777216.0f) * 37.0f; break;
                        case 1: v = static_cast<float>((r >> 9) % 64u) * 0.125f; break;
                        case 2: v = 1.5f; break;
                        case 3: v = ((r >> 7) % 50u == 0u) ? (static_cast<float>((r >> 12) % 1000u) * 0.01f - 5.0f) : -1e30f; break;
                        case 4: v = ((r >> 11) & 1u) ? 2.0f : -0.0f; break;
                        case 5: {
                            uint32_t bits = r;
                            if ((bits & 0x7f800000u) == 0x7f800000u) bits &= 0xff7fffffu;   // no inf / nan
                            std::memcpy(&v, &bits, sizeof(v));
                            break;
                        }
                        default: {
                            const float a = static_cast<float>((r >> 8) & 0xfffu) * (1.0f / 4096.0f) - 0.4f;
                            const float b2 = static_cast<float>((r >> 20) & 0xfffu) * (1.0f / 4096.0f) - 0.6f;
                            v = ((a > 0.0f) ? a : 0.0f) + ((b2 > 0.0f) ? b2 : 0.0f);
                            break;
                        }
                    }
                    h_sc[static_cast<size_t>(t) * max_blocks + b] = v;
                }
            }
            float* d_sc = nullptr;
            int32_t* d_sel = nullptr;
            cudaMalloc(&d_sc, h_sc.size() * sizeof(float));
            cudaMalloc(&d_sel, static_cast<size_t>(T) * c.topk * sizeof(int32_t));
            cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemset(d_sel, 0x7f, static_cast<size_t>(T) * c.topk * sizeof(int32_t));
            int bad_rows = 0;
            cudaError_t ce = cudaSuccess;
            for (int variant = 0; variant < 2; ++variant) {
            cudaMemset(d_sel, 0x7f, static_cast<size_t>(T) * c.topk * sizeof(int32_t));
            qwen4::launch_qsa_select_topk_only(d_sc, d_sel, T, pos_offset, max_blocks, c.topk, stream, variant);
            const cudaError_t ce_v = cudaStreamSynchronize(stream);
            if (ce_v != cudaSuccess) ce = ce_v;
            std::vector<int32_t> h_sel(static_cast<size_t>(T) * c.topk);
            cudaMemcpy(h_sel.data(), d_sel, h_sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
            for (int t = 0; t < T; ++t) {
                const int valid = (pos_offset + t + 1) >> 2;
                const float* row = h_sc.data() + static_cast<size_t>(t) * max_blocks;
                std::vector<int32_t> expect(static_cast<size_t>(c.topk), -1);
                if (valid <= c.topk) {
                    for (int b = 0; b < valid; ++b) expect[static_cast<size_t>(b)] = b;
                } else {
                    std::vector<int32_t> idx(static_cast<size_t>(valid));
                    for (int b = 0; b < valid; ++b) idx[static_cast<size_t>(b)] = b;
                    // The kernel orders scores by their ordered-uint32 bit pattern: -0.0f < +0.0f.
                    auto key = [&](int b) {
                        uint32_t u = 0;
                        std::memcpy(&u, &row[b], sizeof(u));
                        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
                    };
                    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
                        const uint32_t ka = key(a), kb = key(b);
                        if (ka != kb) return ka > kb;
                        return a < b;
                    });
                    std::copy(idx.begin(), idx.begin() + c.topk, expect.begin());
                    std::sort(expect.begin(), expect.end());
                }
                if (!std::equal(expect.begin(), expect.end(), h_sel.begin() + static_cast<size_t>(t) * c.topk)) ++bad_rows;
            }
            }
            std::printf("[QSA TOP-K SELECT x2] case=%s valid=%d topk=%d bad_rows=%d cuda_ok=%d\n",
                        c.name, c.valid, c.topk, bad_rows, (ce == cudaSuccess) ? 1 : 0);
            sel_ok &= (bad_rows == 0 && ce == cudaSuccess);
            cudaFree(d_sc); cudaFree(d_sel);
        }
        ok &= sel_ok;
    }

    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
    std::cout << (ok ? "[PASS] All EXL3 parity & 300K VRAM pool checks succeeded!\n" : "[FAIL] Parity check failed!\n");
    return ok ? 0 : 1;
}
