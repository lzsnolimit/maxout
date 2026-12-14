// Model-free GPU unit tests of the launchers in kernels/qwen4_ops.cu and kernels/exl3_gemv_gemm.cu.
//
// The tests use no model file. The weights are synthetic: an EXL3 trellis is a bit stream in which each bit pattern
// is a legal weight tile, so random 16-bit words make a legal matrix. The widths are the widths of the model
// (2048, 8192, 512, 256 experts) with few rows, so the tests use a small quantity of VRAM.
//
// Each section compares a launcher with a CPU reference or with the reference path of the same launcher.
//
// usage: test_ops_synthetic [section ...]     (no section = all sections)
// sections: select indexer attn prep gdn hc shared moe exl3 l2 kprof
//
// The environment switches QWEN4_KPROF and QWEN4_MOE_GU_NG are read one time for each process. The test reads the
// same variables and calculates the expected behavior, so one binary tests each value in a separate process
// (see the add_test entries in CMakeLists.txt).
#include "format/exl3_loader.hpp"
#include "kernels/exl3_gemv_gemm.cuh"
#include "kernels/qwen4_ops.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

int g_fail = 0;
int g_checks = 0;

#define CHECK(cond, ...)                                              \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(cond)) {                                                \
            ++g_fail;                                                 \
            std::printf("[FAIL] line %d: %s : ", __LINE__, #cond);    \
            std::printf(__VA_ARGS__);                                 \
            std::printf("\n");                                        \
        }                                                             \
    } while (0)

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    float uni() { return static_cast<float>(next() >> 8) * (1.0f / 16777216.0f); }   // [0, 1)
    float sym(float a) { return (2.0f * uni() - 1.0f) * a; }                         // [-a, a)
};

// Device allocations of the current section. A DevScope frees the allocations made after its construction.
std::vector<void*> g_dev;

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)) != cudaSuccess) {
        std::printf("[FAIL] cudaMalloc of %zu bytes\n", n * sizeof(T));
        std::exit(2);
    }
    g_dev.push_back(p);
    return p;
}

template <class T>
T* to_dev(const std::vector<T>& h) {
    T* p = dalloc<T>(h.size());
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

template <class T>
std::vector<T> from_dev(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

template <class T>
T* dzero(size_t n) {
    T* p = dalloc<T>(n);
    cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T));
    return p;
}

struct DevScope {
    size_t mark;
    DevScope() : mark(g_dev.size()) {}
    ~DevScope() {
        while (g_dev.size() > mark) {
            cudaFree(g_dev.back());
            g_dev.pop_back();
        }
    }
};

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

struct Diff {
    double max_abs = 0.0;
    double rel_rms = 0.0;
    double ref_max = 0.0;
};

Diff diff_f16(const std::vector<half>& got, const std::vector<half>& ref) {
    Diff d;
    double sd = 0.0, sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = __half2float(got[i]), b = __half2float(ref[i]);
        const double e = std::fabs(a - b);
        d.max_abs = std::max(d.max_abs, std::isfinite(e) ? e : 1e30);
        d.ref_max = std::max(d.ref_max, std::fabs(b));
        sd += e * e;
        sr += b * b;
    }
    d.rel_rms = std::sqrt(sd / std::max(sr, 1e-30));
    return d;
}

Diff diff_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    Diff d;
    double sd = 0.0, sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        d.max_abs = std::max(d.max_abs, std::isfinite(e) ? e : 1e30);
        d.ref_max = std::max(d.ref_max, std::fabs(static_cast<double>(ref[i])));
        sd += e * e;
        sr += static_cast<double>(ref[i]) * ref[i];
    }
    d.rel_rms = std::sqrt(sd / std::max(sr, 1e-30));
    return d;
}

uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// One device slab for all synthetic weights, as the loader makes it. A kernel that reads some bytes after the end
// of a tensor (prefetch of the next tile) stays inside the slab.
struct Slab {
    uint8_t* base = nullptr;
    size_t cap = 0;
    size_t used = 0;
    bool init(size_t bytes) {
        cap = bytes;
        return cudaMalloc(&base, cap) == cudaSuccess && cudaMemset(base, 0, cap) == cudaSuccess;
    }
    template <class T>
    const T* put(const std::vector<T>& h) {
        const size_t bytes = h.size() * sizeof(T);
        const size_t at = (used + 255) & ~static_cast<size_t>(255);
        if (at + bytes + 65536 > cap) {
            std::printf("[FAIL] weight slab too small\n");
            std::exit(2);
        }
        cudaMemcpy(base + at, h.data(), bytes, cudaMemcpyHostToDevice);
        used = at + bytes;
        return reinterpret_cast<const T*>(base + at);
    }
    void release() {
        if (base) cudaFree(base);
        base = nullptr;
    }
};

struct Ctx {
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    cudaStream_t aux = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;
    bool kprof = false;        // QWEN4_KPROF=1: a profiler scope synchronizes the stream, so no stream capture
    Slab slab;
    qwen4::HyperConnectionWeights hc;
    qwen4::MoeWeights moe5;    // experts with K = 2.5 (k_x2 = 5), as the trunk has
    qwen4::MoeWeights moe4;    // experts with K = 2.0 (k_x2 = 4)
    qwen4::Exl3Matrix lin_k4;  // [2048 -> 2048] K = 4
};

const uint16_t* put_trellis(Slab& slab, Rng& rng, int in_features, int out_features, int k_x2) {
    std::vector<uint16_t> t(static_cast<size_t>(in_features / 16) * (out_features / 16) * k_x2 * 8);
    for (auto& v : t) v = static_cast<uint16_t>(rng.next() >> 11);
    return slab.put(t);
}

// Scale vector with random signs: +-amp * [0.75, 1.25).
const uint16_t* put_scale(Slab& slab, Rng& rng, int n, float amp) {
    std::vector<half> h(static_cast<size_t>(n));
    for (auto& v : h) {
        const float m = amp * (0.75f + 0.5f * rng.uni());
        v = __float2half_rn((rng.next() & 0x10000u) ? m : -m);
    }
    return reinterpret_cast<const uint16_t*>(slab.put(h));
}

const uint16_t* put_f16(Slab& slab, Rng& rng, size_t n, float amp) {
    std::vector<half> h(n);
    for (auto& v : h) v = __float2half_rn(rng.sym(amp));
    return reinterpret_cast<const uint16_t*>(slab.put(h));
}

qwen4::Exl3Matrix make_exl3(Slab& slab, Rng& rng, int in_features, int out_features, int k_x2, float su, float sv) {
    qwen4::Exl3Matrix m;
    m.trellis = put_trellis(slab, rng, in_features, out_features, k_x2);
    m.suh = put_scale(slab, rng, in_features, su);
    m.svh = put_scale(slab, rng, out_features, sv);
    m.in_features = in_features;
    m.out_features = out_features;
    m.k_x2 = k_x2;
    return m;
}

// The decoded weights have a standard deviation near 1. The scales keep each stage near 1:
// input rms 0.3 -> |x * suh| = 0.3 * 0.074 * sqrt(2048) = 1.
constexpr float kSuIn2048 = 0.074f;
constexpr float kSuIn512 = 0.10f;

void make_moe(Slab& slab, Rng& rng, int k_x2, qwen4::MoeWeights& moe) {
    moe.expert_k_x2 = k_x2;
    moe.router_gate.ptr = nullptr;
    moe.shared_expert_gate.ptr = put_f16(slab, rng, 2048, 0.05f);
    moe.shared_expert_gate.rows = 1;
    moe.shared_expert_gate.cols = 2048;
    moe.shared_gate = make_exl3(slab, rng, 2048, 512, 12, kSuIn2048, 1.0f);
    moe.shared_up = make_exl3(slab, rng, 2048, 512, 12, kSuIn2048, 1.0f);
    moe.shared_down = make_exl3(slab, rng, 512, 2048, 12, kSuIn512, 0.5f);
    // 256 experts. The scale vectors are different for each expert. The trellis data comes from 8 sets, which keeps
    // the slab small; an expert with a wrong index still gives a different result (other scales).
    const int kSets = 8;
    const uint16_t* gate_t[kSets];
    const uint16_t* up_t[kSets];
    const uint16_t* down_t[kSets];
    for (int s = 0; s < kSets; ++s) {
        gate_t[s] = put_trellis(slab, rng, 2048, 512, k_x2);
        up_t[s] = put_trellis(slab, rng, 2048, 512, k_x2);
        down_t[s] = put_trellis(slab, rng, 512, 2048, k_x2);
    }
    moe.experts_host.resize(256);
    for (int e = 0; e < 256; ++e) {
        qwen4::MoeExpertDeviceEntry& x = moe.experts_host[static_cast<size_t>(e)];
        x.gate_trellis = gate_t[e % kSets];
        x.up_trellis = up_t[(e * 3 + 1) % kSets];
        x.down_trellis = down_t[(e * 5 + 2) % kSets];
        x.gate_suh = put_scale(slab, rng, 2048, kSuIn2048);
        x.gate_svh = put_scale(slab, rng, 512, 1.0f);
        x.up_suh = put_scale(slab, rng, 2048, kSuIn2048);
        x.up_svh = put_scale(slab, rng, 512, 1.0f);
        x.down_suh = put_scale(slab, rng, 512, kSuIn512);
        x.down_svh = put_scale(slab, rng, 2048, 0.5f);
    }
    moe.experts_dev = slab.put(moe.experts_host);
}

bool make_ctx(Ctx& c) {
    if (cublasCreate(&c.cublas) != CUBLAS_STATUS_SUCCESS) return false;
    if (cudaStreamCreate(&c.stream) != cudaSuccess || cudaStreamCreate(&c.aux) != cudaSuccess) return false;
    if (cudaEventCreateWithFlags(&c.ev_fork, cudaEventDisableTiming) != cudaSuccess) return false;
    if (cudaEventCreateWithFlags(&c.ev_join, cudaEventDisableTiming) != cudaSuccess) return false;
    const char* kp = std::getenv("QWEN4_KPROF");
    c.kprof = (kp != nullptr && kp[0] == '1');
    if (!c.slab.init(72ULL << 20)) return false;
    Rng rng(0x51f15eedu);
    c.hc.hc_norm.ptr = put_f16(c.slab, rng, 8192, 0.2f);
    c.hc.input_mix_down.ptr = put_f16(c.slab, rng, 256ULL * 8192, 0.012f);
    c.hc.input_mix_up.ptr = put_f16(c.slab, rng, 8192ULL * 256, 0.12f);
    c.hc.block_inject.ptr = put_f16(c.slab, rng, 4ULL * 8192, 0.03f);
    make_moe(c.slab, rng, 5, c.moe5);
    make_moe(c.slab, rng, 4, c.moe4);
    c.lin_k4 = make_exl3(c.slab, rng, 2048, 2048, 8, kSuIn2048, 0.5f);
    return cudaGetLastError() == cudaSuccess;
}

void free_ctx(Ctx& c) {
    c.slab.release();
    cudaEventDestroy(c.ev_fork);
    cudaEventDestroy(c.ev_join);
    cudaStreamDestroy(c.aux);
    cudaStreamDestroy(c.stream);
    cublasDestroy(c.cublas);
}

// Runs `body` in a capture of c.stream and launches the graph one time. `inspect` sees the graph before the launch.
bool run_captured(Ctx& c, const std::function<void()>& body, const std::function<void(cudaGraph_t)>& inspect = nullptr) {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    if (cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
    body();
    if (cudaStreamEndCapture(c.stream, &g) != cudaSuccess || !g) return false;
    if (inspect) inspect(g);
    const bool good = (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess) &&
                      (cudaGraphLaunch(ge, c.stream) == cudaSuccess) &&
                      (cudaStreamSynchronize(c.stream) == cudaSuccess);
    if (ge) cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return good;
}

std::vector<cudaGraphNode_t> graph_nodes(cudaGraph_t g) {
    size_t n = 0;
    cudaGraphGetNodes(g, nullptr, &n);
    std::vector<cudaGraphNode_t> nodes(n);
    if (n) cudaGraphGetNodes(g, nodes.data(), &n);
    return nodes;
}

// Number of graph nodes that have 2 or more dependent nodes (a fork).
int graph_fork_nodes(cudaGraph_t g) {
    int forks = 0;
    for (cudaGraphNode_t node : graph_nodes(g)) {
        size_t dout = 0;
        cudaGraphNodeGetDependentNodes(node, nullptr, nullptr, &dout);
        if (dout > 1) ++forks;
    }
    (void)cudaGetLastError();
    return forks;
}

// ---------------------------------------------------------------------------------------------------------------
// select: launch_qsa_select_topk_only. Production radix selector (variant 0) and reference binary search
// (variant 1) against a CPU sort: highest scores, ties to the lowest index, ascending output.
// ---------------------------------------------------------------------------------------------------------------
void test_select(Ctx& c) {
    struct SelCase { const char* name; int valid; int topk; int mode; };
    const SelCase cases[] = {
        {"few_le_topk", 300, 512, 0},      // valid <= topk: identity and -1 fill
        {"eq_topk", 512, 512, 0},
        {"topk_plus1", 513, 512, 0},
        {"random_4k", 4096, 512, 0},
        {"random_75k", 75008, 512, 0},
        {"ties_64", 4099, 512, 1},         // 64 different values: many ties at the threshold
        {"all_equal", 3001, 512, 2},       // all scores equal: the lowest indices win
        {"neg_and_masked", 20000, 512, 3}, // negative scores and -1e30 masks, fewer real values than topk
        {"two_values", 70001, 512, 4},     // the threshold value has thousands of copies
        {"small_topk", 1000, 7, 0},
        {"below_256", 100, 7, 0},          // fewer blocks than threads: most threads have an empty range
        {"full_range", 9000, 512, 5},      // values in the full float range, both signs
        {"real_shape_49k", 49152, 512, 6}, // sum of ReLU terms, as the indexer makes
    };
    Rng rng(0x1234567u);
    for (const SelCase& sc : cases) {
        DevScope ds;
        const int T = 3;
        const int pos_offset = sc.valid * 4 - 1 - (T - 1);   // row t has ((pos_offset + t + 1) >> 2) valid blocks
        const int max_blocks = (pos_offset + T + 3) >> 2;
        std::vector<float> h_sc(static_cast<size_t>(T) * max_blocks);
        for (auto& out : h_sc) {
            float v = 0.0f;
            const uint32_t r = rng.next();
            switch (sc.mode) {
                case 0: v = static_cast<float>(r >> 8) * (1.0f / 16777216.0f) * 37.0f; break;
                case 1: v = static_cast<float>((r >> 9) % 64u) * 0.125f; break;
                case 2: v = 1.5f; break;
                case 3: v = ((r >> 7) % 50u == 0u) ? (static_cast<float>((r >> 12) % 1000u) * 0.01f - 5.0f) : -1e30f; break;
                case 4: v = ((r >> 11) & 1u) ? 2.0f : -0.0f; break;
                case 5: {
                    uint32_t bits = r;
                    if ((bits & 0x7f800000u) == 0x7f800000u) bits &= 0xff7fffffu;   // no inf, no nan
                    std::memcpy(&v, &bits, sizeof(v));
                    break;
                }
                default: {
                    const float a = static_cast<float>((r >> 8) & 0xfffu) * (1.0f / 4096.0f) - 0.4f;
                    const float b = static_cast<float>((r >> 20) & 0xfffu) * (1.0f / 4096.0f) - 0.6f;
                    v = ((a > 0.0f) ? a : 0.0f) + ((b > 0.0f) ? b : 0.0f);
                    break;
                }
            }
            out = v;
        }
        // CPU reference. The kernel orders scores by their ordered-uint32 bit pattern: -0.0f < +0.0f.
        std::vector<int32_t> expect(static_cast<size_t>(T) * sc.topk, -1);
        for (int t = 0; t < T; ++t) {
            const int valid = (pos_offset + t + 1) >> 2;
            const float* row = h_sc.data() + static_cast<size_t>(t) * max_blocks;
            int32_t* e = expect.data() + static_cast<size_t>(t) * sc.topk;
            if (valid <= sc.topk) {
                for (int b = 0; b < valid; ++b) e[b] = b;
                continue;
            }
            auto key = [&](int b) {
                uint32_t u = 0;
                std::memcpy(&u, &row[b], sizeof(u));
                return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
            };
            std::vector<int32_t> idx(static_cast<size_t>(valid));
            for (int b = 0; b < valid; ++b) idx[static_cast<size_t>(b)] = b;
            std::sort(idx.begin(), idx.end(), [&](int a, int b) {
                const uint32_t ka = key(a), kb = key(b);
                if (ka != kb) return ka > kb;
                return a < b;
            });
            std::copy(idx.begin(), idx.begin() + sc.topk, e);
            std::sort(e, e + sc.topk);
        }
        float* d_sc = to_dev(h_sc);
        int32_t* d_sel = dalloc<int32_t>(expect.size());
        std::vector<int32_t> got[2];
        for (int variant = 0; variant < 2; ++variant) {
            cudaMemset(d_sel, 0x7f, expect.size() * sizeof(int32_t));
            qwen4::launch_qsa_select_topk_only(d_sc, d_sel, T, pos_offset, max_blocks, sc.topk, c.stream, variant);
            const cudaError_t ce = cudaStreamSynchronize(c.stream);
            got[variant] = from_dev(d_sel, expect.size());
            CHECK(ce == cudaSuccess, "select case=%s variant=%d cuda error %d", sc.name, variant, static_cast<int>(ce));
            CHECK(got[variant] == expect, "select case=%s variant=%d differs from the CPU sort", sc.name, variant);
        }
        CHECK(got[0] == got[1], "select case=%s radix selector differs from the binary search", sc.name);
        // No row and no block: no launch, the output keeps its bytes.
        cudaMemset(d_sel, 0x7f, expect.size() * sizeof(int32_t));
        qwen4::launch_qsa_select_topk_only(d_sc, d_sel, 0, pos_offset, max_blocks, sc.topk, c.stream, 0);
        qwen4::launch_qsa_select_topk_only(d_sc, d_sel, T, pos_offset, 0, sc.topk, c.stream, 1);
        cudaStreamSynchronize(c.stream);
        const std::vector<int32_t> keep = from_dev(d_sel, expect.size());
        CHECK(std::all_of(keep.begin(), keep.end(), [](int32_t v) { return v == 0x7f7f7f7f; }),
              "select case=%s wrote output for T = 0 or max_blocks = 0", sc.name);
        std::printf("[select] case=%s valid=%d topk=%d done\n", sc.name, sc.valid, sc.topk);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// indexer: launch_qsa_indexer_topk (kernel choice, Tensor Core score kernel with padding warps, selector).
// ---------------------------------------------------------------------------------------------------------------
void test_indexer(Ctx& c) {
    // 1. One query at 16K context with 64 copies of each score: ascending output, exact match with a CPU sort of
    //    the scores of the kernel, same result from the device-position launcher.
    {
        DevScope ds;
        const int valid_blocks = 4096;
        const int num_pages = valid_blocks / 4;
        const int block_topk = 512;
        const int pos = valid_blocks * 4 - 1;
        std::vector<half> h_iq(512);
        for (int i = 0; i < 512; ++i) h_iq[i] = __float2half_rn(0.25f * std::sin(static_cast<float>(i) * 0.17f + 0.3f));
        std::vector<uint16_t> h_pk(static_cast<size_t>(valid_blocks) * 128);
        for (int b = 0; b < valid_blocks; ++b) {
            const int bucket = b % 64;
            for (int d = 0; d < 128; ++d) {
                h_pk[static_cast<size_t>(b) * 128 + d] =
                    f32_to_bf16(0.20f * std::cos(static_cast<float>(bucket * 13 + d * 7) * 0.09f));
            }
        }
        std::vector<int32_t> h_bt(num_pages);
        for (int p = 0; p < num_pages; ++p) h_bt[p] = p;
        half* d_iq = to_dev(h_iq);
        uint16_t* d_pk = to_dev(h_pk);
        int32_t* d_bt = to_dev(h_bt);
        int32_t* d_pos = to_dev(std::vector<int32_t>{pos});
        float* d_sc = dalloc<float>(valid_blocks);
        int32_t* d_sel0 = dalloc<int32_t>(block_topk);
        int32_t* d_sel1 = dalloc<int32_t>(block_topk);
        qwen4::launch_qsa_indexer_topk(d_iq, d_pk, d_bt, d_sc, d_sel0, 1, pos, block_topk, c.stream);
        cudaStreamSynchronize(c.stream);
        const std::vector<int32_t> sel = from_dev(d_sel0, block_topk);
        const std::vector<float> h_sc = from_dev(d_sc, valid_blocks);
        bool asc = true;
        for (int i = 1; i < block_topk; ++i) asc &= (sel[i] > sel[i - 1]);
        std::vector<int32_t> idx(valid_blocks);
        for (int b = 0; b < valid_blocks; ++b) idx[b] = b;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            if (h_sc[a] != h_sc[b]) return h_sc[a] > h_sc[b];
            return a < b;
        });
        std::vector<int32_t> cpu_top(idx.begin(), idx.begin() + block_topk);
        std::sort(cpu_top.begin(), cpu_top.end());
        CHECK(asc, "indexer T=1: output not ascending");
        CHECK(sel == cpu_top, "indexer T=1: selection differs from the CPU sort");
        for (int rep = 0; rep < 3; ++rep) {
            qwen4::launch_qsa_indexer_topk_devpos(d_iq, d_pk, d_bt, d_sc, d_sel1, 1, d_pos, valid_blocks, block_topk, c.stream);
            cudaStreamSynchronize(c.stream);
            CHECK(from_dev(d_sel1, block_topk) == sel, "indexer T=1: device-position launcher differs (rep %d)", rep);
        }
    }

    // 2. Tensor Core score kernel against the scalar reference. T = 32 and T = 40 have a 64-row tile whose second
    //    half is all or part padding (the warps of all-padding rows skip the MMA loop).
    for (const int T : {128, 32, 40}) {
        DevScope ds;
        const int pos_offset = 4096;
        const int max_blocks = (pos_offset + T + 3) >> 2;
        const int num_pages = (max_blocks + 3) >> 2;
        const int block_topk = 512;
        std::vector<half> h_q(static_cast<size_t>(T) * 4 * 128);
        std::vector<uint16_t> h_pk(static_cast<size_t>(num_pages) * 4 * 128);
        std::vector<int32_t> h_bt(static_cast<size_t>(num_pages));
        for (int p = 0; p < num_pages; ++p) h_bt[p] = (p * 37 + 11) % num_pages;   // permuted page table
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = __float2half_rn(0.25f * std::sin(static_cast<float>(i) * 0.013f + 0.3f));
        for (size_t i = 0; i < h_pk.size(); ++i) {
            const float v = 0.25f * std::cos(static_cast<float>(i) * 0.017f - 0.2f);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            h_pk[i] = static_cast<uint16_t>(u >> 16);
        }
        half* d_q = to_dev(h_q);
        uint16_t* d_pk = to_dev(h_pk);
        int32_t* d_bt = to_dev(h_bt);
        const size_t n_sc = static_cast<size_t>(T) * max_blocks, n_sel = static_cast<size_t>(T) * block_topk;
        float* d_sc_tc = dalloc<float>(n_sc);
        float* d_sc_ref = dalloc<float>(n_sc);
        int32_t* d_sel_tc = dalloc<int32_t>(n_sel);
        int32_t* d_sel_ref = dalloc<int32_t>(n_sel);
        qwen4::exl3_set_force_reference(false);
        qwen4::launch_qsa_indexer_topk(d_q, d_pk, d_bt, d_sc_tc, d_sel_tc, T, pos_offset, block_topk, c.stream);
        qwen4::exl3_set_force_reference(true);
        qwen4::launch_qsa_indexer_topk(d_q, d_pk, d_bt, d_sc_ref, d_sel_ref, T, pos_offset, block_topk, c.stream);
        qwen4::exl3_set_force_reference(false);
        const cudaError_t ce = cudaStreamSynchronize(c.stream);
        const std::vector<float> sc_tc = from_dev(d_sc_tc, n_sc), sc_ref = from_dev(d_sc_ref, n_sc);
        const std::vector<int32_t> sel_tc = from_dev(d_sel_tc, n_sel), sel_ref = from_dev(d_sel_ref, n_sel);
        double max_abs = 0.0;
        int masked_mismatch = 0, valid_scores = 0;
        for (size_t i = 0; i < n_sc; ++i) {
            if (sc_ref[i] < -1e20f) {
                if (sc_tc[i] > -1e20f) ++masked_mismatch;
            } else {
                ++valid_scores;
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(sc_tc[i]) - sc_ref[i]));
            }
        }
        int sel_match = 0;
        for (size_t i = 0; i < n_sel; ++i) sel_match += (sel_tc[i] == sel_ref[i]) ? 1 : 0;
        const double sel_ratio = static_cast<double>(sel_match) / static_cast<double>(n_sel);
        std::printf("[indexer] tc vs scalar T=%d max_abs=%.6f masked_mismatch=%d topk_same=%.4f\n", T, max_abs, masked_mismatch, sel_ratio);
        CHECK(ce == cudaSuccess, "indexer T=%d cuda error", T);
        CHECK(valid_scores > T * 1000, "indexer T=%d: too few valid scores", T);
        CHECK(masked_mismatch == 0, "indexer T=%d: masks differ", T);
        CHECK(max_abs < 5e-3, "indexer T=%d: score difference %.6f", T, max_abs);
        CHECK(sel_ratio >= 0.995, "indexer T=%d: selection ratio %.4f", T, sel_ratio);
    }

    // 3. Kernel choice. The score bits of a row do not depend on the batch split of its kernel; the two kernels
    //    differ in the last bits, so the bits show which kernel a launch used.
    {
        DevScope ds;
        const int T = 128;
        const int pos_offset = 4096;
        const int full_blocks = (pos_offset + T + 3) >> 2;
        const int num_pages = (full_blocks + 3) >> 2;
        const int block_topk = 512;
        std::vector<half> h_q(static_cast<size_t>(T) * 4 * 128);
        std::vector<uint16_t> h_pk(static_cast<size_t>(num_pages) * 4 * 128);
        std::vector<int32_t> h_bt(static_cast<size_t>(num_pages));
        for (int p = 0; p < num_pages; ++p) h_bt[p] = (p * 37 + 11) % num_pages;
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = __float2half_rn(0.25f * std::sin(static_cast<float>(i) * 0.011f + 0.7f));
        for (size_t i = 0; i < h_pk.size(); ++i) {
            const float v = 0.25f * std::cos(static_cast<float>(i) * 0.019f - 0.4f);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            h_pk[i] = static_cast<uint16_t>(u >> 16);
        }
        half* d_q = to_dev(h_q);
        uint16_t* d_pk = to_dev(h_pk);
        int32_t* d_bt = to_dev(h_bt);
        float* d_sc = dalloc<float>(static_cast<size_t>(T) * full_blocks);
        int32_t* d_sel = dalloc<int32_t>(static_cast<size_t>(T) * block_topk);
        bool cuda_ok = true;
        // Runs the rows [0, T) in the batches of `split` with the kernel `kern` of each batch. Gives for each row
        // the scores of its valid blocks and its selected blocks.
        auto run_split = [&](const std::vector<int>& split, const std::vector<int>& kern,
                             std::vector<std::vector<float>>& sc_rows, std::vector<int32_t>& sel_rows) {
            sc_rows.assign(static_cast<size_t>(T), {});
            sel_rows.assign(static_cast<size_t>(T) * block_topk, -2);
            int t0 = 0;
            for (size_t bi = 0; bi < split.size(); ++bi) {
                const int tb = split[bi];
                const int mb = (pos_offset + t0 + tb + 3) >> 2;
                qwen4::launch_qsa_indexer_topk(d_q + static_cast<size_t>(t0) * 512, d_pk, d_bt, d_sc, d_sel, tb,
                                               pos_offset + t0, block_topk, c.stream, kern[bi]);
                cuda_ok &= (cudaStreamSynchronize(c.stream) == cudaSuccess);
                const std::vector<float> h_sc = from_dev(d_sc, static_cast<size_t>(tb) * mb);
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
        auto rows_diff = [&](const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b, int row0, int row1) {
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
        run_split({T}, {AUTO}, tc_one, sel_tc_one);   // one Tensor Core launch (T >= 16)
        run_split({T}, {SC}, sc_one, sel_sc_one);     // one scalar launch
        const int differ = rows_diff(tc_one, sc_one, 0, T);
        CHECK(differ == T, "indexer: only %d of %d rows show the kernel in their bits", differ, T);
        // Tensor Core kernel: full tiles, part tiles, a batch below 16 rows.
        for (const std::vector<int>& split : {std::vector<int>{64, 64}, {50, 50, 28}, {32, 32, 32, 32}, {100, 6, 22}}) {
            run_split(split, std::vector<int>(split.size(), TC), got, sel_got);
            CHECK(rows_diff(got, tc_one, 0, T) == 0, "indexer: TC split of %zu batches changes score bits", split.size());
            CHECK(sel_got == sel_tc_one, "indexer: TC split of %zu batches changes the selection", split.size());
        }
        // Scalar kernel: batches of 1, 15 and more than 16 rows.
        run_split({1, 15, 40, 72}, {SC, SC, SC, SC}, got, sel_got);
        CHECK(rows_diff(got, sc_one, 0, T) == 0, "indexer: scalar split changes score bits");
        CHECK(sel_got == sel_sc_one, "indexer: scalar split changes the selection");
        // Automatic choice: 16 rows and more = Tensor Core, below = scalar.
        run_split({16, 100, 12}, {AUTO, AUTO, AUTO}, got, sel_got);
        CHECK(rows_diff(got, tc_one, 0, 116) == 0, "indexer: auto choice, rows of the batches with 16 rows or more are not TC");
        CHECK(rows_diff(got, sc_one, 116, T) == 0, "indexer: auto choice, rows of the batch below 16 rows are not scalar");
        // A mixed split as the prefill path makes it.
        run_split({64, 54, 10}, {TC, TC, SC}, got, sel_got);
        CHECK(rows_diff(got, tc_one, 0, 118) == 0 && rows_diff(got, sc_one, 118, T) == 0, "indexer: mixed split");
        // The reference switch gives the scalar kernel also when the caller names the Tensor Core kernel.
        qwen4::exl3_set_force_reference(true);
        run_split({T}, {TC}, got, sel_got);
        qwen4::exl3_set_force_reference(false);
        CHECK(rows_diff(got, sc_one, 0, T) == 0, "indexer: reference switch did not give the scalar kernel");
        CHECK(cuda_ok, "indexer: cuda error in the split runs");
        std::printf("[indexer] kernel choice done, rows_where_tc_and_scalar_differ=%d\n", differ);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// attn: launch_qsa_attn_k4v4_paged. Dense Tensor Core prefill kernel against single-token launches, sparse
// kernel against the scalar reference.
// ---------------------------------------------------------------------------------------------------------------
void fill_k4v4_pool(std::vector<uint8_t>& kp, std::vector<uint8_t>& vp, int num_pages) {
    kp.assign(static_cast<size_t>(num_pages) * 16 * 2 * 144, 0);
    vp.assign(kp.size(), 0);
    for (int p = 0; p < num_pages; ++p) {
        for (int s = 0; s < 16; ++s) {
            for (int kvh = 0; kvh < 2; ++kvh) {
                const size_t base = ((static_cast<size_t>(p) * 16 + s) * 2 + kvh) * 144;
                half* ks = reinterpret_cast<half*>(kp.data() + base);
                half* vs = reinterpret_cast<half*>(vp.data() + base);
                for (int g = 0; g < 8; ++g) {
                    ks[g] = __float2half_rn(0.05f + 0.01f * static_cast<float>((p + s + g) & 7));
                    vs[g] = __float2half_rn(0.04f + 0.01f * static_cast<float>((p + s + kvh + g) & 7));
                }
                uint32_t st = static_cast<uint32_t>(p * 131 + s * 17 + kvh * 7 + 1);
                for (int b = 0; b < 128; ++b) {
                    st = st * 1664525u + 1013904223u;
                    kp[base + 16 + b] = static_cast<uint8_t>(st >> 24);
                    st = st * 1664525u + 1013904223u;
                    vp[base + 16 + b] = static_cast<uint8_t>(st >> 24);
                }
            }
        }
    }
}

void test_attn(Ctx& c) {
    // 1. Dense: T = 207 in one launch against 207 launches of one token.
    {
        DevScope ds;
        const int T = 207;
        const int num_pages = (T + 15) / 16;
        std::vector<half> hq(static_cast<size_t>(T) * 4096), hg(hq.size());
        for (size_t i = 0; i < hq.size(); ++i) {
            hq[i] = __float2half_rn(0.20f * std::sin(static_cast<float>(i) * 0.017f));
            hg[i] = __float2half_rn(0.30f * std::cos(static_cast<float>(i) * 0.023f));
        }
        std::vector<uint8_t> hk, hv;
        fill_k4v4_pool(hk, hv, num_pages);
        std::vector<int32_t> hbt(num_pages);
        for (int p = 0; p < num_pages; ++p) hbt[p] = p;
        half* dq = to_dev(hq);
        half* dg = to_dev(hg);
        uint8_t* dk = to_dev(hk);
        uint8_t* dv = to_dev(hv);
        int32_t* dbt = to_dev(hbt);
        half* do_pf = dalloc<half>(hq.size());
        half* do_ref = dalloc<half>(hq.size());
        qwen4::launch_qsa_attn_k4v4_paged(dq, dg, dk, dv, dbt, nullptr, do_pf, T, 0, 2048, c.stream);
        for (int t = 0; t < T; ++t) {
            qwen4::launch_qsa_attn_k4v4_paged(dq + static_cast<size_t>(t) * 4096, dg + static_cast<size_t>(t) * 4096, dk, dv, dbt,
                                              nullptr, do_ref + static_cast<size_t>(t) * 4096, 1, t, 2048, c.stream);
        }
        const cudaError_t ce = cudaStreamSynchronize(c.stream);
        const Diff d = diff_f16(from_dev(do_pf, hq.size()), from_dev(do_ref, hq.size()));
        std::printf("[attn] dense T=%d max_abs=%.6f rel_rms=%.6f ref_max=%.4f\n", T, d.max_abs, d.rel_rms, d.ref_max);
        CHECK(ce == cudaSuccess, "attn dense: cuda error");
        CHECK(d.ref_max > 0.01, "attn dense: the reference output is near zero");
        CHECK(d.max_abs < 0.02, "attn dense: max_abs %.6f", d.max_abs);
    }
    // 2. Sparse: T = 64 at position 4096 with 512 selected blocks for each query.
    {
        DevScope ds;
        const int T = 64;
        const int pos_offset = 4096;
        const int num_pages = (pos_offset + T + 15) >> 4;
        const int block_topk = 512;
        std::vector<half> hq(static_cast<size_t>(T) * 4096), hg(hq.size());
        for (size_t i = 0; i < hq.size(); ++i) {
            hq[i] = __float2half_rn(0.3f * std::sin(static_cast<float>(i) * 0.011f));
            hg[i] = __float2half_rn(0.4f * std::cos(static_cast<float>(i) * 0.019f));
        }
        std::vector<uint8_t> hk, hv;
        fill_k4v4_pool(hk, hv, num_pages);
        std::vector<int32_t> hbt(static_cast<size_t>(num_pages)), hsel(static_cast<size_t>(T) * block_topk);
        for (int p = 0; p < num_pages; ++p) hbt[p] = (p * 53 + 7) % num_pages;
        for (int t = 0; t < T; ++t) {
            const int valid_blocks = (pos_offset + t + 1) >> 2;
            for (int k = 0; k < block_topk; ++k) hsel[static_cast<size_t>(t) * block_topk + k] = (k * 2 + (t & 1)) % valid_blocks;
        }
        half* dq = to_dev(hq);
        half* dg = to_dev(hg);
        uint8_t* dk = to_dev(hk);
        uint8_t* dv = to_dev(hv);
        int32_t* dbt = to_dev(hbt);
        int32_t* dsel = to_dev(hsel);
        half* do_v2 = dalloc<half>(hq.size());
        half* do_ref = dalloc<half>(hq.size());
        qwen4::exl3_set_force_reference(false);
        qwen4::launch_qsa_attn_k4v4_paged(dq, dg, dk, dv, dbt, dsel, do_v2, T, pos_offset, block_topk, c.stream);
        qwen4::exl3_set_force_reference(true);
        qwen4::launch_qsa_attn_k4v4_paged(dq, dg, dk, dv, dbt, dsel, do_ref, T, pos_offset, block_topk, c.stream);
        qwen4::exl3_set_force_reference(false);
        const cudaError_t ce = cudaStreamSynchronize(c.stream);
        const Diff d = diff_f16(from_dev(do_v2, hq.size()), from_dev(do_ref, hq.size()));
        std::printf("[attn] sparse T=%d max_abs=%.6f rel_rms=%.6f ref_max=%.4f\n", T, d.max_abs, d.rel_rms, d.ref_max);
        CHECK(ce == cudaSuccess, "attn sparse: cuda error");
        CHECK(d.ref_max > 0.01, "attn sparse: the reference output is near zero");
        CHECK(d.max_abs < 5e-3, "attn sparse: max_abs %.6f", d.max_abs);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// prep: launch_qsa_prep_and_write_k4v4. One launch of T tokens against T launches of one token (same bits), the
// K / V / index-key pools against the KV-only writer, and the gate output against the input (a copy).
// ---------------------------------------------------------------------------------------------------------------
void test_prep(Ctx& c) {
    DevScope ds;
    const int T = 37;
    const int pos_offset = 5;
    const int num_pages = 4;
    const float theta = 10000000.0f, eps = 1e-6f;
    Rng rng(0x7e57u);
    std::vector<half> hq(static_cast<size_t>(T) * 8192), hk(static_cast<size_t>(T) * 512), hv(hk.size()), hi(static_cast<size_t>(T) * 640);
    for (auto& v : hq) v = __float2half_rn(rng.sym(0.6f));
    for (auto& v : hk) v = __float2half_rn(rng.sym(0.6f));
    for (auto& v : hv) v = __float2half_rn(rng.sym(0.6f));
    for (auto& v : hi) v = __float2half_rn(rng.sym(0.6f));
    std::vector<uint16_t> n_q(256), n_k(256), n_iq(128), n_ik(128);
    for (auto& v : n_q) v = f32_to_bf16(rng.sym(0.2f));
    for (auto& v : n_k) v = f32_to_bf16(rng.sym(0.2f));
    for (auto& v : n_iq) v = f32_to_bf16(rng.sym(0.2f));
    for (auto& v : n_ik) v = f32_to_bf16(rng.sym(0.2f));
    const std::vector<int32_t> hbt = {2, 0, 3, 1};
    half* dq = to_dev(hq);
    half* dk = to_dev(hk);
    half* dv = to_dev(hv);
    half* di = to_dev(hi);
    uint16_t* dnq = to_dev(n_q);
    uint16_t* dnk = to_dev(n_k);
    uint16_t* dniq = to_dev(n_iq);
    uint16_t* dnik = to_dev(n_ik);
    int32_t* dbt = to_dev(hbt);
    const size_t n_qo = static_cast<size_t>(T) * 4096, n_iqo = static_cast<size_t>(T) * 512;
    const size_t n_pool = static_cast<size_t>(num_pages) * 16 * 2 * 144, n_pk = static_cast<size_t>(num_pages) * 4 * 128;
    struct Run {
        half *q, *g, *iq, *tail;
        uint8_t *kp, *vp;
        uint16_t* pk;
    } run[3];
    for (Run& r : run) {
        r.q = dzero<half>(n_qo);
        r.g = dzero<half>(n_qo);
        r.iq = dzero<half>(n_iqo);
        r.tail = dzero<half>(4 * 128);
        r.kp = dalloc<uint8_t>(n_pool);
        r.vp = dalloc<uint8_t>(n_pool);
        r.pk = dalloc<uint16_t>(n_pk);
        cudaMemset(r.kp, 0x5a, n_pool);
        cudaMemset(r.vp, 0x5a, n_pool);
        cudaMemset(r.pk, 0x5a, n_pk * sizeof(uint16_t));
    }
    // Run 0: one launch.
    qwen4::launch_qsa_prep_and_write_k4v4(dq, dk, dv, di, dnq, dnk, dniq, dnik, run[0].q, run[0].g, run[0].iq,
                                          run[0].kp, run[0].vp, run[0].pk, run[0].tail, dbt, T, pos_offset, theta, eps, c.stream);
    // Run 1: one launch for each token.
    for (int t = 0; t < T; ++t) {
        qwen4::launch_qsa_prep_and_write_k4v4(dq + static_cast<size_t>(t) * 8192, dk + static_cast<size_t>(t) * 512,
                                              dv + static_cast<size_t>(t) * 512, di + static_cast<size_t>(t) * 640, dnq, dnk, dniq, dnik,
                                              run[1].q + static_cast<size_t>(t) * 4096, run[1].g + static_cast<size_t>(t) * 4096,
                                              run[1].iq + static_cast<size_t>(t) * 512, run[1].kp, run[1].vp, run[1].pk, run[1].tail,
                                              dbt, 1, pos_offset + t, theta, eps, c.stream);
    }
    // Run 2: the KV-only writer (K / V / index-key pools only).
    qwen4::launch_qsa_kv_only_write_k4v4(dk, dv, di, dnk, dnik, run[2].kp, run[2].vp, run[2].pk, run[2].tail, dbt, T,
                                         pos_offset, theta, eps, c.stream);
    const cudaError_t ce = cudaStreamSynchronize(c.stream);
    CHECK(ce == cudaSuccess, "prep: cuda error");
    const auto q0 = from_dev(run[0].q, n_qo), g0 = from_dev(run[0].g, n_qo), iq0 = from_dev(run[0].iq, n_iqo);
    const auto kp0 = from_dev(run[0].kp, n_pool), vp0 = from_dev(run[0].vp, n_pool);
    const auto pk0 = from_dev(run[0].pk, n_pk);
    const auto tail0 = from_dev(run[0].tail, 4 * 128);
    CHECK(same_bits(q0, from_dev(run[1].q, n_qo)), "prep: q differs between one launch and single-token launches");
    CHECK(same_bits(g0, from_dev(run[1].g, n_qo)), "prep: gate differs between one launch and single-token launches");
    CHECK(same_bits(iq0, from_dev(run[1].iq, n_iqo)), "prep: index q differs between one launch and single-token launches");
    CHECK(same_bits(kp0, from_dev(run[1].kp, n_pool)), "prep: K pool differs between one launch and single-token launches");
    CHECK(same_bits(vp0, from_dev(run[1].vp, n_pool)), "prep: V pool differs between one launch and single-token launches");
    CHECK(same_bits(pk0, from_dev(run[1].pk, n_pk)), "prep: index-key pool differs between one launch and single-token launches");
    CHECK(same_bits(tail0, from_dev(run[1].tail, 4 * 128)), "prep: raw-key tail differs between one launch and single-token launches");
    CHECK(same_bits(kp0, from_dev(run[2].kp, n_pool)), "prep: K pool differs from the KV-only writer");
    CHECK(same_bits(vp0, from_dev(run[2].vp, n_pool)), "prep: V pool differs from the KV-only writer");
    CHECK(same_bits(pk0, from_dev(run[2].pk, n_pk)), "prep: index-key pool differs from the KV-only writer");
    // CPU references: the gate is a copy of the second half of each head of the q projection; the tail holds the
    // raw index keys of the last 4 positions; the pool slots of the written positions changed, the others did not.
    bool gate_copy = true;
    for (int t = 0; t < T && gate_copy; ++t) {
        for (int h = 0; h < 16 && gate_copy; ++h) {
            gate_copy = std::memcmp(&g0[(static_cast<size_t>(t) * 16 + h) * 256], &hq[(static_cast<size_t>(t) * 16 + h) * 512 + 256],
                                    256 * sizeof(half)) == 0;
        }
    }
    CHECK(gate_copy, "prep: gate output is not a copy of the input");
    bool tail_ok = true;
    for (int t = T - 4; t < T; ++t) {
        const int lane4 = (pos_offset + t) & 3;
        tail_ok &= std::memcmp(&tail0[static_cast<size_t>(lane4) * 128], &hi[static_cast<size_t>(t) * 640 + 512], 128 * sizeof(half)) == 0;
    }
    CHECK(tail_ok, "prep: raw-key tail is not the index keys of the last 4 positions");
    int slots_bad = 0;
    for (int pos = 0; pos < num_pages * 16; ++pos) {
        const bool written = (pos >= pos_offset && pos < pos_offset + T);
        const size_t off = (static_cast<size_t>(hbt[static_cast<size_t>(pos >> 4)]) * 16 + (pos & 15)) * 2 * 144;
        bool untouched = true;
        for (size_t b = 0; b < 288; ++b) untouched &= (kp0[off + b] == 0x5a && vp0[off + b] == 0x5a);
        if (written == untouched) ++slots_bad;
    }
    CHECK(slots_bad == 0, "prep: %d pool slots have the wrong written state", slots_bad);
    int q_nonzero = 0;
    for (const half& v : q0) q_nonzero += (__half2float(v) != 0.0f) ? 1 : 0;
    CHECK(q_nonzero > static_cast<int>(n_qo * 9 / 10), "prep: q output is mostly zero");
    std::printf("[prep] T=%d done\n", T);
}

// ---------------------------------------------------------------------------------------------------------------
// gdn: launch_gdn_recurrence_chunk64_wy. The batched 256-token path (4 chunks in one batch), the 64-token path
// and the tail against the sequential recurrence kernel.
// ---------------------------------------------------------------------------------------------------------------
void test_gdn(Ctx& c) {
    DevScope ds;
    const int T = 325;   // 256 (one batch of 4 chunks) + 64 (one chunk) + 5 (tail)
    Rng rng(0x6d6eu);
    std::vector<half> hqkv(static_cast<size_t>(T) * 8192), ha(static_cast<size_t>(T) * 32), hb(ha.size());
    for (auto& v : hqkv) v = __float2half_rn(rng.sym(0.5f));
    for (auto& v : ha) v = __float2half_rn(rng.sym(1.0f));
    for (auto& v : hb) v = __float2half_rn(rng.sym(2.0f));
    std::vector<uint16_t> h_alog(32), h_dt(32);
    for (auto& v : h_alog) v = f32_to_bf16(std::log(0.01f + 0.03f * rng.uni()));
    for (auto& v : h_dt) v = f32_to_bf16(rng.sym(0.5f));
    std::vector<float> h_state(32ULL * 128 * 128);
    for (auto& v : h_state) v = rng.sym(0.05f);
    half* dqkv = to_dev(hqkv);
    half* da = to_dev(ha);
    half* db = to_dev(hb);
    uint16_t* dalog = to_dev(h_alog);
    uint16_t* ddt = to_dev(h_dt);
    void* d_ws = dalloc<uint8_t>(16ULL << 20);
    void* d_small = dalloc<uint8_t>(128ULL << 10);
    const size_t n_y = static_cast<size_t>(T) * 4096;
    std::vector<half> y[3];
    std::vector<float> st[3];
    for (int v = 0; v < 3; ++v) {
        float* d_state = to_dev(h_state);
        half* d_y = dzero<half>(n_y);
        if (v == 0) {
            qwen4::launch_gdn_recurrence_f32(dqkv, da, db, dalog, ddt, d_state, d_y, T, c.stream);
        } else {
            qwen4::launch_gdn_recurrence_chunk64_wy(c.cublas, dqkv, da, db, dalog, ddt, d_state, d_y, d_ws, T, c.stream,
                                                    (v == 1) ? d_small : nullptr);
        }
        const cudaError_t ce = cudaStreamSynchronize(c.stream);
        CHECK(ce == cudaSuccess, "gdn variant %d: cuda error", v);
        y[v] = from_dev(d_y, n_y);
        st[v] = from_dev(d_state, h_state.size());
    }
    const char* names[3] = {"sequential", "batched 4 chunks", "single chunks"};
    for (int v = 1; v < 3; ++v) {
        const Diff dy = diff_f16(y[v], y[0]);
        const Diff dst = diff_f32(st[v], st[0]);
        std::printf("[gdn] %s vs sequential: y max_abs=%.6f rel_rms=%.6f ref_max=%.4f | state max_abs=%.6f rel_rms=%.6f ref_max=%.4f\n",
                    names[v], dy.max_abs, dy.rel_rms, dy.ref_max, dst.max_abs, dst.rel_rms, dst.ref_max);
        CHECK(dy.ref_max > 0.01 && dst.ref_max > 0.01, "gdn %s: the reference is near zero", names[v]);
        CHECK(dy.rel_rms < 5e-3, "gdn %s: y rel_rms %.6f", names[v], dy.rel_rms);
        CHECK(dst.rel_rms < 5e-3, "gdn %s: state rel_rms %.6f", names[v], dst.rel_rms);
    }
    // T = 0: no launch, state and output keep their bytes.
    {
        float* d_state = to_dev(h_state);
        half* d_y = dzero<half>(64);
        qwen4::launch_gdn_recurrence_chunk64_wy(c.cublas, dqkv, da, db, dalog, ddt, d_state, d_y, d_ws, 0, c.stream, d_small);
        cudaStreamSynchronize(c.stream);
        CHECK(same_bits(from_dev(d_state, h_state.size()), h_state), "gdn T=0 changed the state");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// hc: launch_hc_mix_f16 and launch_hc_apply_and_mix_f16. Fast path against the cuBLAS reference path, and the
// inject reduce kernel on an auxiliary stream (fork argument) against the one-stream form.
// ---------------------------------------------------------------------------------------------------------------
void test_hc(Ctx& c) {
    const float eps = 1e-6f;
    struct Out {
        std::vector<float> str, post;
        std::vector<half> mix;
        bool ok = true;
        int forks = -1;
    };
    enum Mode { kEager, kRef, kCaptured };
    const float kPostSentinel = -7.0f;
    auto run = [&](const qwen4::HyperConnectionWeights& hc, int M, bool with_apply, Mode mode, const qwen4::HcInjectFork* fork,
                   bool with_post) -> Out {
        DevScope ds;
        Out o;
        std::vector<float> h_str(static_cast<size_t>(M) * 8192), h_pp(static_cast<size_t>(M) * 4);
        std::vector<half> h_br(static_cast<size_t>(M) * 2048);
        for (size_t i = 0; i < h_str.size(); ++i) h_str[i] = 0.25f * std::sin(static_cast<float>(i) * 0.031f) + 0.05f * std::cos(static_cast<float>(i) * 0.0017f);
        for (size_t i = 0; i < h_br.size(); ++i) h_br[i] = __float2half_rn(0.15f * std::cos(static_cast<float>(i) * 0.073f));
        for (size_t i = 0; i < h_pp.size(); ++i) h_pp[i] = 0.8f + 0.1f * static_cast<float>(i % 4);
        float* d_str = to_dev(h_str);
        float* d_pp = to_dev(h_pp);
        half* d_br = to_dev(h_br);
        float* d_post = to_dev(std::vector<float>(static_cast<size_t>(M) * 4, kPostSentinel));
        half* d_mix = dzero<half>(static_cast<size_t>(M) * 2048);
        half* d_hn = dalloc<half>(static_cast<size_t>(M) * 8192);
        half* d_hl = dalloc<half>(static_cast<size_t>(M) * 256);
        half* d_hu = dalloc<half>(std::max<size_t>(M, 16) * 8192);
        half* d_hi = reinterpret_cast<half*>(dalloc<float>(static_cast<size_t>(M) * 16));
        float* post_arg = with_post ? d_post : nullptr;
        auto launch = [&]() {
            if (with_apply) {
                qwen4::launch_hc_apply_and_mix_f16(c.cublas, hc, d_str, d_br, d_pp, d_mix, post_arg, d_hn, d_hl, d_hu, d_hi, M, eps, c.stream, fork);
            } else {
                qwen4::launch_hc_mix_f16(c.cublas, hc, d_str, d_mix, post_arg, d_hn, d_hl, d_hu, d_hi, M, eps, c.stream, fork);
            }
        };
        if (mode == kCaptured) {
            o.ok = run_captured(c, launch, [&](cudaGraph_t g) { o.forks = graph_fork_nodes(g); });
        } else {
            qwen4::exl3_set_force_reference(mode == kRef);
            launch();
            qwen4::exl3_set_force_reference(false);
            o.ok = (cudaStreamSynchronize(c.stream) == cudaSuccess);
            cudaStreamSynchronize(c.aux);
        }
        (void)cudaGetLastError();
        o.str = from_dev(d_str, h_str.size());
        o.post = from_dev(d_post, h_pp.size());
        o.mix = from_dev(d_mix, static_cast<size_t>(M) * 2048);
        return o;
    };
    auto same = [](const Out& a, const Out& b) { return same_bits(a.str, b.str) && same_bits(a.post, b.post) && same_bits(a.mix, b.mix); };
    const qwen4::HcInjectFork fork{c.aux, c.ev_fork, c.ev_join};
    for (const int M : {1, 5, 16, 40, 207}) {
        for (const bool with_apply : {false, true}) {
            const char* kind = with_apply ? "apply_mix" : "mix";
            const Out base = run(c.hc, M, with_apply, kEager, nullptr, true);
            const Out ref = run(c.hc, M, with_apply, kRef, nullptr, true);
            const Diff dm = diff_f16(base.mix, ref.mix);
            const Diff dp = diff_f32(base.post, ref.post);
            std::printf("[hc] M=%d %s fast vs reference: mixed max_abs=%.6f ref_max=%.4f | post max_abs=%.6f\n", M, kind, dm.max_abs, dm.ref_max, dp.max_abs);
            CHECK(base.ok && ref.ok, "hc M=%d %s: cuda error", M, kind);
            CHECK(dm.ref_max > 0.01, "hc M=%d %s: mixed reference is near zero", M, kind);
            CHECK(dm.max_abs < 5e-3, "hc M=%d %s: mixed max_abs %.6f", M, kind, dm.max_abs);
            CHECK(dp.max_abs < 5e-3, "hc M=%d %s: post max_abs %.6f", M, kind, dp.max_abs);
            // post = 2 * sigmoid(...): each value is in (0, 2) and the sentinel is gone.
            CHECK(std::all_of(base.post.begin(), base.post.end(), [](float v) { return v > 0.0f && v < 2.0f; }), "hc M=%d %s: post out of range", M, kind);
            CHECK(same_bits(base.str, ref.str), "hc M=%d %s: streams differ between fast and reference", M, kind);
            // The fork argument does not change a bit, with eager launches and in a captured graph.
            const Out fe = run(c.hc, M, with_apply, kEager, &fork, true);
            CHECK(fe.ok && same(fe, base), "hc M=%d %s: fork argument (eager) changes the result", M, kind);
            if (!c.kprof) {
                const Out fc = run(c.hc, M, with_apply, kCaptured, &fork, true);
                CHECK(fc.ok && same(fc, base), "hc M=%d %s: fork argument (captured graph) changes the result", M, kind);
                // The branch is only on the M <= 16 path: the norm kernel then has 2 dependent nodes (reduce, down).
                CHECK(fc.forks == ((M <= 16) ? 1 : 0), "hc M=%d %s: %d fork nodes in the graph", M, kind, fc.forks);
                const Out nc = run(c.hc, M, with_apply, kCaptured, nullptr, true);
                CHECK(nc.ok && same(nc, base) && nc.forks == 0, "hc M=%d %s: captured graph with no fork argument (%d fork nodes)", M, kind, nc.forks);
            }
        }
    }
    for (const bool with_apply : {false, true}) {
        const int M = 5;
        const Out base = run(c.hc, M, with_apply, kEager, nullptr, true);
        // A fork whose event is not valid: the event record fails and the reduce kernel stays on the main stream.
        const qwen4::HcInjectFork bad_ev{c.aux, nullptr, nullptr};
        const Out be = run(c.hc, M, with_apply, kEager, &bad_ev, true);
        CHECK(same(be, base), "hc: fork with an invalid event changes the result");
        // A fork with no auxiliary stream is the one-stream form.
        const qwen4::HcInjectFork no_aux{nullptr, c.ev_fork, c.ev_join};
        const Out na = run(c.hc, M, with_apply, kEager, &no_aux, true);
        CHECK(na.ok && same(na, base), "hc: fork with no auxiliary stream changes the result");
        // Final mixer form (no post output) and weights with no inject matrix: same mixed output, post not written.
        const Out np = run(c.hc, M, with_apply, kEager, &fork, false);
        CHECK(np.ok && same_bits(np.mix, base.mix) && same_bits(np.str, base.str), "hc: no post output changes the mixed output");
        CHECK(std::all_of(np.post.begin(), np.post.end(), [&](float v) { return v == kPostSentinel; }), "hc: post written with no post output");
        qwen4::HyperConnectionWeights hc_no_inj = c.hc;
        hc_no_inj.block_inject.ptr = nullptr;
        const Out ni = run(hc_no_inj, M, with_apply, kEager, &fork, true);
        CHECK(ni.ok && same_bits(ni.mix, base.mix), "hc: weights with no inject matrix change the mixed output");
        CHECK(std::all_of(ni.post.begin(), ni.post.end(), [&](float v) { return v == kPostSentinel; }), "hc: post written with no inject matrix");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// shared: launch_moe_shared_m_fast. Phase 1 + phase 2 against phase 0 (same bits), and phase 0 against the
// path of general launchers (EXL3 linear by cuBLAS, SiLU multiply, gated add).
// ---------------------------------------------------------------------------------------------------------------
void test_shared(Ctx& c) {
    const qwen4::MoeWeights& moe = c.moe5;
    for (const int M : {1, 5, 16}) {
        DevScope ds;
        std::vector<half> hx(static_cast<size_t>(M) * 2048), ho(hx.size());
        for (size_t i = 0; i < hx.size(); ++i) {
            hx[i] = __float2half_rn(0.40f * std::sin(static_cast<float>(i) * 0.013f + 0.2f));
            ho[i] = __float2half_rn(0.10f * std::cos(static_cast<float>(i) * 0.029f));
        }
        half* dx = to_dev(hx);
        struct V { half *out, *xh, *yh, *gs; } v[4];
        for (V& s : v) {
            s.out = to_dev(ho);
            s.xh = dalloc<half>(static_cast<size_t>(M) * 4096);
            s.yh = dalloc<half>(1ULL << 20);
            s.gs = dalloc<half>(M);
        }
        // 0: all kernels in one call.
        qwen4::launch_moe_shared_m_fast(moe, dx, v[0].out, v[0].xh, v[0].yh, v[0].gs, M, c.stream);
        // 1: phase 1, then phase 2, on one stream. Phase 1 does not write the output.
        qwen4::launch_moe_shared_m_fast(moe, dx, v[1].out, v[1].xh, v[1].yh, v[1].gs, M, c.stream, 1);
        cudaError_t ce = cudaStreamSynchronize(c.stream);
        CHECK(same_bits(from_dev(v[1].out, ho.size()), ho), "shared M=%d: phase 1 changed the output", M);
        qwen4::launch_moe_shared_m_fast(moe, dx, v[1].out, v[1].xh, v[1].yh, v[1].gs, M, c.stream, 2);
        if (cudaStreamSynchronize(c.stream) != cudaSuccess) ce = cudaErrorUnknown;
        CHECK(ce == cudaSuccess, "shared M=%d: cuda error", M);
        const std::vector<half> h0 = from_dev(v[0].out, ho.size());
        CHECK(!same_bits(h0, ho), "shared M=%d: phase 0 did not change the output", M);
        CHECK(same_bits(from_dev(v[1].out, ho.size()), h0), "shared M=%d: phase 1 + 2 differ from phase 0", M);
        // 2: phase 1 as a graph branch on the auxiliary stream, phase 2 after the join.
        if (!c.kprof) {
            const bool good = run_captured(c, [&] {
                cudaEventRecord(c.ev_fork, c.stream);
                cudaStreamWaitEvent(c.aux, c.ev_fork, 0);
                qwen4::launch_moe_shared_m_fast(moe, dx, v[2].out, v[2].xh, v[2].yh, v[2].gs, M, c.aux, 1);
                cudaEventRecord(c.ev_join, c.aux);
                cudaStreamWaitEvent(c.stream, c.ev_join, 0);
                qwen4::launch_moe_shared_m_fast(moe, dx, v[2].out, v[2].xh, v[2].yh, v[2].gs, M, c.stream, 2);
            });
            CHECK(good, "shared M=%d: graph capture or launch failed", M);
            CHECK(same_bits(from_dev(v[2].out, ho.size()), h0), "shared M=%d: graph branch form differs from phase 0", M);
        }
        // 3: reference by the general launchers.
        half* d_logit = dalloc<half>(M);
        half* d_g = dalloc<half>(static_cast<size_t>(M) * 512);
        half* d_u = dalloc<half>(static_cast<size_t>(M) * 512);
        half* d_so = dalloc<half>(static_cast<size_t>(M) * 2048);
        half* d_lxh = dalloc<half>(static_cast<size_t>(M) * 2048);
        half* d_lyh = reinterpret_cast<half*>(dalloc<float>(8ULL * M * 2048));
        half* d_w = dalloc<half>(2048ULL * 2048);
        qwen4::launch_dense_linear_f16(c.cublas, dx, reinterpret_cast<const half*>(moe.shared_expert_gate.ptr), d_logit, M, 2048, 1, c.stream);
        qwen4::exl3_set_force_reference(true);
        qwen4::launch_exl3_linear_f16(c.cublas, moe.shared_gate, dx, d_g, d_lxh, d_lyh, d_w, M, c.stream);
        qwen4::launch_exl3_linear_f16(c.cublas, moe.shared_up, dx, d_u, d_lxh, d_lyh, d_w, M, c.stream);
        qwen4::launch_silu_mul_f16(d_g, d_u, d_g, M * 512, c.stream);
        qwen4::launch_exl3_linear_f16(c.cublas, moe.shared_down, d_g, d_so, d_lxh, d_lyh, d_w, M, c.stream);
        qwen4::exl3_set_force_reference(false);
        qwen4::launch_moe_add_shared_f16(v[3].out, d_so, d_logit, M, c.stream);
        CHECK(cudaStreamSynchronize(c.stream) == cudaSuccess, "shared M=%d: cuda error in the reference", M);
        const std::vector<half> href = from_dev(v[3].out, ho.size());
        const Diff d = diff_f16(h0, href);
        const Diff moved = diff_f16(href, ho);
        std::printf("[shared] M=%d fast vs general launchers: max_abs=%.6f rel_rms=%.6f ref_max=%.4f (the add moved the output by up to %.4f)\n",
                    M, d.max_abs, d.rel_rms, d.ref_max, moved.max_abs);
        CHECK(moved.max_abs > 0.05, "shared M=%d: the shared expert output is near zero", M);
        CHECK(d.rel_rms < 1e-2, "shared M=%d: rel_rms %.6f against the general launchers", M, d.rel_rms);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// moe: launch_moe_top8_prefill_mma. Gate/up kernel with 1, 2 or 4 column groups, wide layout (T > 1024) with the
// in-place mid kernel, and the choice of the group count (set_moe_gate_up_groups, QWEN4_MOE_GU_NG).
// ---------------------------------------------------------------------------------------------------------------
int env_gate_up_groups() {
    const char* e = std::getenv("QWEN4_MOE_GU_NG");
    const int v = e ? std::atoi(e) : 4;
    return (v == 1 || v == 2) ? v : 4;
}

void test_moe(Ctx& c) {
    // 1. Prefill launcher (T = 40) against the single-token launcher, for both expert bitrates.
    std::vector<half> t40_out5;   // eager output of the K = 2.5 run, the reference of part 3
    half* t40_x = nullptr;
    int32_t* t40_ids = nullptr;
    float* t40_w = nullptr;
    DevScope ds_t40;
    const int T40 = 40;
    {
        std::vector<half> hx(static_cast<size_t>(T40) * 2048);
        std::vector<int32_t> hids(static_cast<size_t>(T40) * 8);
        std::vector<float> hw(static_cast<size_t>(T40) * 8);
        for (int t = 0; t < T40; ++t) {
            for (int d = 0; d < 2048; ++d) hx[static_cast<size_t>(t) * 2048 + d] = __float2half_rn(0.40f * std::sin(static_cast<float>(d + t * 29) * 0.05f));
            for (int k = 0; k < 8; ++k) {
                hids[static_cast<size_t>(t) * 8 + k] = (t * 37 + k * 31) & 255;
                hw[static_cast<size_t>(t) * 8 + k] = 0.05f + 0.02f * static_cast<float>(k);
            }
        }
        half* dx = to_dev(hx);
        int32_t* dids = to_dev(hids);
        float* dw = to_dev(hw);
        t40_x = dx;
        t40_ids = dids;
        t40_w = dw;
        for (const qwen4::MoeWeights* moe : {&c.moe5, &c.moe4}) {
            DevScope ds;
            half* dy_pf = dzero<half>(hx.size());
            half* dy_m1 = dzero<half>(hx.size());
            void* d_meta = dalloc<uint8_t>(192ULL << 10);
            void* d_act = dalloc<uint8_t>(24ULL << 20);
            half* d_mid = dalloc<half>(5 * 8 * 512);
            half* d_xh = dalloc<half>(2 * 5 * 8 * 2048);
            half* d_yh = dalloc<half>(2 * 5 * 8 * 2048);
            qwen4::set_moe_gate_up_groups(-1);
            qwen4::launch_moe_top8_prefill_mma(*moe, dx, dids, dw, dy_pf, d_meta, d_act, T40, c.stream);
            for (int t = 0; t < T40; ++t) {
                qwen4::launch_moe_top8_exl3_gemv(*moe, dx + static_cast<size_t>(t) * 2048, dids + static_cast<size_t>(t) * 8, dw + static_cast<size_t>(t) * 8,
                                                 dy_m1 + static_cast<size_t>(t) * 2048, d_mid, d_xh, d_yh, 1, c.stream, nullptr);
            }
            const cudaError_t ce = cudaStreamSynchronize(c.stream);
            const std::vector<half> h_pf = from_dev(dy_pf, hx.size());
            const Diff d = diff_f16(h_pf, from_dev(dy_m1, hx.size()));
            std::printf("[moe] prefill T=%d k_x2=%d vs single-token launcher: max_abs=%.6f rel_rms=%.6f ref_max=%.4f\n",
                        T40, moe->expert_k_x2, d.max_abs, d.rel_rms, d.ref_max);
            CHECK(ce == cudaSuccess, "moe T=40 k_x2=%d: cuda error", moe->expert_k_x2);
            CHECK(d.ref_max > 0.05, "moe T=40 k_x2=%d: the reference output is near zero", moe->expert_k_x2);
            CHECK(d.rel_rms < 1e-2, "moe T=40 k_x2=%d: rel_rms %.6f", moe->expert_k_x2, d.rel_rms);
            if (moe->expert_k_x2 == 5) t40_out5 = h_pf;
        }
    }

    // 2. Gate/up kernel with 2 or 4 column groups against the 1-group kernel. Bit compare of the down input of each
    //    (token, top-8 slot) row and, in the normal layout, of the up output. The bucket sort gives the rows of one
    //    expert in an order that is not fixed, so the rows are compared by (token, slot), not by sorted position.
    //    T = 3: tiles with fewer than 16 rows. T = 300: tiles with 1 to 64 rows. T = 2048: wide layout.
    const qwen4::MoeWeights& moe = c.moe5;
    for (const int T : {3, 300, 1024, 2048}) {
        DevScope ds;
        const bool wide = (T > 1024);
        const int mk = T * 8;
        std::vector<half> hx(static_cast<size_t>(T) * 2048);
        std::vector<int32_t> hids(static_cast<size_t>(T) * 8);
        std::vector<float> hw(static_cast<size_t>(T) * 8);
        uint32_t rng = 12345u + static_cast<uint32_t>(T);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < 2048; ++d) hx[static_cast<size_t>(t) * 2048 + d] = __float2half_rn(0.40f * std::sin(static_cast<float>(d + t * 29) * 0.05f));
            rng = rng * 1664525u + 1013904223u;
            // Skewed routing: half of the tokens use a group of 32 experts, so some experts get more than 64 rows
            // (2 tiles or more) and others only a few rows.
            const int base = (t & 1) ? static_cast<int>((rng >> 24) & 31) : static_cast<int>(rng >> 24);
            for (int k = 0; k < 8; ++k) {
                hids[static_cast<size_t>(t) * 8 + k] = (base + k * 31) & 255;
                hw[static_cast<size_t>(t) * 8 + k] = 0.05f + 0.02f * static_cast<float>(k);
            }
        }
        half* dx = to_dev(hx);
        half* dy = dalloc<half>(hx.size());
        int32_t* dids = to_dev(hids);
        float* dw = to_dev(hw);
        uint8_t* d_meta = dalloc<uint8_t>(272ULL << 10);
        uint8_t* d_act = dalloc<uint8_t>(32ULL << 20);
        // Stable after the launch: normal layout yh_u at 8 MiB and xh_d at 16 MiB; wide layout xh_d at 16 MiB.
        // Metadata: sorted_tok at 8 KiB, sorted_k at 8 KiB + 3 * (32 or 64 KiB).
        const size_t row_bytes = 512 * sizeof(half);
        const size_t sorted_bytes = wide ? 65536ULL : 32768ULL;
        const int n_reg = wide ? 1 : 2;
        std::vector<uint8_t> raw(static_cast<size_t>(mk) * row_bytes);
        std::vector<int32_t> s_tok(static_cast<size_t>(mk)), s_k(static_cast<size_t>(mk));
        std::vector<uint8_t> ref(static_cast<size_t>(n_reg) * mk * row_bytes), got(ref.size());
        std::vector<half> out_ref, out_got;
        auto capture = [&](std::vector<uint8_t>& dst) {
            bool keys_ok = true;
            cudaMemcpy(s_tok.data(), d_meta + 8192, static_cast<size_t>(mk) * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(s_k.data(), d_meta + 8192 + 3 * sorted_bytes, static_cast<size_t>(mk) * 4, cudaMemcpyDeviceToHost);
            std::vector<uint8_t> seen(static_cast<size_t>(mk), 0);
            for (int reg = 0; reg < n_reg; ++reg) {
                const size_t off = wide ? (16ULL << 20) : ((reg == 0) ? (8ULL << 20) : (16ULL << 20));
                cudaMemcpy(raw.data(), d_act + off, raw.size(), cudaMemcpyDeviceToHost);
                for (int r = 0; r < mk; ++r) {
                    const int key = s_tok[static_cast<size_t>(r)] * 8 + s_k[static_cast<size_t>(r)];
                    if (key < 0 || key >= mk) { keys_ok = false; continue; }
                    if (reg == 0) {
                        if (seen[static_cast<size_t>(key)]) keys_ok = false;
                        seen[static_cast<size_t>(key)] = 1;
                    }
                    std::memcpy(dst.data() + (static_cast<size_t>(reg) * mk + key) * row_bytes, raw.data() + static_cast<size_t>(r) * row_bytes, row_bytes);
                }
            }
            return keys_ok;
        };
        // Column groups of the gate/up kernel. The first entry is the reference; the second repeats it.
        const int cfgs[] = {1, 1, 2, 4};
        for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
            const int gu = cfgs[ci];
            qwen4::set_moe_gate_up_groups(gu);
            cudaMemset(d_act, 0, 32ULL << 20);
            qwen4::launch_moe_top8_prefill_mma(moe, dx, dids, dw, dy, d_meta, d_act, T, c.stream);
            const cudaError_t ce = cudaStreamSynchronize(c.stream);
            CHECK(ce == cudaSuccess, "moe T=%d groups=%d: cuda error", T, gu);
            const bool keys_ok = capture((ci == 0) ? ref : got);
            CHECK(keys_ok, "moe T=%d groups=%d: the sorted (token, slot) keys are not a permutation", T, gu);
            if (ci == 0) {
                out_ref = from_dev(dy, hx.size());
                int nonzero = 0;
                for (const uint8_t b : ref) nonzero += (b != 0) ? 1 : 0;
                CHECK(nonzero > static_cast<int>(ref.size() / 2), "moe T=%d: the rows of the reference are mostly zero", T);
                continue;
            }
            out_got = from_dev(dy, hx.size());
            const bool rows_same = (std::memcmp(ref.data(), got.data(), ref.size()) == 0);
            const Diff d = diff_f16(out_got, out_ref);
            std::printf("[moe] T=%d groups=%d rows_bits_same=%d out_max_abs=%.6f ref_max=%.4f\n", T, gu, rows_same ? 1 : 0, d.max_abs, d.ref_max);
            CHECK(rows_same, "moe T=%d groups=%d: rows differ from the 1-group kernel", T, gu);
            if (T <= 256) {
                // No atomicAdd on this path: the final output has the same bits.
                CHECK(same_bits(out_got, out_ref), "moe T=%d groups=%d: output bits differ from the 1-group kernel", T, gu);
            } else {
                // The down kernel adds with atomicAdd: the order of the 8 additions of one element is not fixed.
                CHECK(d.max_abs < 2e-3 * std::max(1.0, d.ref_max), "moe T=%d groups=%d: output max_abs %.6f", T, gu, d.max_abs);
            }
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
                qwen4::launch_moe_top8_prefill_mma(moe, dx + static_cast<size_t>(hf) * T1 * 2048, dids + static_cast<size_t>(hf) * T1 * 8,
                                                   dw + static_cast<size_t>(hf) * T1 * 8, dy, d_meta, d_act, T1, c.stream);
                cudaStreamSynchronize(c.stream);
                cudaMemcpy(s_tok.data(), d_meta + 8192, static_cast<size_t>(mk1) * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(s_k.data(), d_meta + 8192 + 3 * 32768ULL, static_cast<size_t>(mk1) * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(raw.data(), d_act + (16ULL << 20), static_cast<size_t>(mk1) * row_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(out2.data() + static_cast<size_t>(hf) * T1 * 2048, dy, static_cast<size_t>(T1) * 2048 * sizeof(half), cudaMemcpyDeviceToHost);
                for (int r = 0; r < mk1; ++r) {
                    const int key = (s_tok[static_cast<size_t>(r)] + hf * T1) * 8 + s_k[static_cast<size_t>(r)];
                    if (key < 0 || key >= mk) { keys2_ok = false; continue; }
                    std::memcpy(ref2.data() + static_cast<size_t>(key) * row_bytes, raw.data() + static_cast<size_t>(r) * row_bytes, row_bytes);
                }
            }
            const bool wide_rows_same = keys2_ok && (std::memcmp(ref.data(), ref2.data(), ref.size()) == 0);
            const Diff d2 = diff_f16(out_ref, out2);
            std::printf("[moe] T=2048 wide layout vs 2 x 1024 (normal layout): rows_bits_same=%d out_max_abs=%.6f\n", wide_rows_same ? 1 : 0, d2.max_abs);
            CHECK(wide_rows_same, "moe: rows of the wide layout differ from the normal layout");
            CHECK(d2.max_abs < 2e-3 * std::max(1.0, d2.ref_max), "moe: wide layout output max_abs %.6f", d2.max_abs);
        }
        qwen4::set_moe_gate_up_groups(-1);
    }

    // 3. Choice of the group count. An override of 1, 2 or 4 is used; each other value gives the choice back to
    //    QWEN4_MOE_GU_NG (1 or 2) or the default 4. A captured graph shows the grid of the gate/up kernel:
    //    4 / groups blocks in x and 2 * max_tiles blocks in y. Experts with another bitrate use the 1-group kernel.
    {
        DevScope ds;
        half* dx = t40_x;
        int32_t* dids = t40_ids;
        float* dw = t40_w;
        const size_t n_out = static_cast<size_t>(T40) * 2048;
        half* dy = dalloc<half>(n_out);
        void* d_meta = dalloc<uint8_t>(192ULL << 10);
        void* d_act = dalloc<uint8_t>(24ULL << 20);
        const int mk = T40 * 8;
        const int max_tiles = (mk <= 256) ? mk : (255 + (mk - 255 + 63) / 64);
        const int env_ng = env_gate_up_groups();
        auto grid_x_of = [&](const qwen4::MoeWeights& w, bool* good) {
            int gx = -1;
            *good = run_captured(c, [&] { qwen4::launch_moe_top8_prefill_mma(w, dx, dids, dw, dy, d_meta, d_act, T40, c.stream); },
                                 [&](cudaGraph_t g) {
                                     for (cudaGraphNode_t node : graph_nodes(g)) {
                                         cudaGraphNodeType type;
                                         cudaKernelNodeParams kp;
                                         if (cudaGraphNodeGetType(node, &type) != cudaSuccess || type != cudaGraphNodeTypeKernel) continue;
                                         if (cudaGraphKernelNodeGetParams(node, &kp) != cudaSuccess) continue;
                                         if (static_cast<int>(kp.gridDim.y) == 2 * max_tiles) gx = static_cast<int>(kp.gridDim.x);
                                     }
                                 });
            return gx;
        };
        for (const int ov : {1, 2, 4, -1, 3, 0}) {
            const int expect = (ov == 1 || ov == 2 || ov == 4) ? ov : env_ng;
            qwen4::set_moe_gate_up_groups(ov);
            cudaMemset(dy, 0, n_out * sizeof(half));
            if (!c.kprof) {
                bool good = false;
                const int gx = grid_x_of(c.moe5, &good);
                CHECK(good, "moe override=%d: graph capture or launch failed", ov);
                CHECK(gx == 4 / expect, "moe override=%d env_groups=%d: gate/up grid x = %d, expected %d", ov, env_ng, gx, 4 / expect);
            } else {
                qwen4::launch_moe_top8_prefill_mma(c.moe5, dx, dids, dw, dy, d_meta, d_act, T40, c.stream);
                cudaStreamSynchronize(c.stream);
            }
            // T <= 256 has no atomicAdd: each group count gives the bits of the eager run of part 1.
            CHECK(same_bits(from_dev(dy, n_out), t40_out5), "moe override=%d: output bits differ", ov);
        }
        if (!c.kprof) {
            qwen4::set_moe_gate_up_groups(4);
            bool good = false;
            const int gx = grid_x_of(c.moe4, &good);
            CHECK(good && gx == 4, "moe k_x2=4: gate/up grid x = %d, expected 4 (1-group kernel)", gx);
        }
        qwen4::set_moe_gate_up_groups(-1);
        std::printf("[moe] group choice done, QWEN4_MOE_GU_NG gives %d groups\n", env_ng);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// exl3: launch_exl3_linear_f16 against tile reconstruction + cuBLAS.
// ---------------------------------------------------------------------------------------------------------------
void test_exl3(Ctx& c) {
    qwen4::Exl3Matrix exp_gate;
    const qwen4::MoeExpertDeviceEntry& e0 = c.moe5.experts_host[7];
    exp_gate.trellis = e0.gate_trellis;
    exp_gate.suh = e0.gate_suh;
    exp_gate.svh = e0.gate_svh;
    exp_gate.in_features = 2048;
    exp_gate.out_features = 512;
    exp_gate.k_x2 = 5;
    struct Case { const char* name; const qwen4::Exl3Matrix* m; };
    const Case cases[] = {
        {"K6 2048x512", &c.moe5.shared_gate},
        {"K6 512x2048", &c.moe5.shared_down},
        {"K4 2048x2048", &c.lin_k4},
        {"K2.5 2048x512", &exp_gate},
    };
    for (const Case& cs : cases) {
        for (const int M : {1, 32, 64, 128}) {
            DevScope ds;
            const qwen4::Exl3Matrix& mat = *cs.m;
            const int K = mat.in_features, N = mat.out_features;
            std::vector<half> h_x(static_cast<size_t>(M) * K);
            for (int m = 0; m < M; ++m) {
                for (int i = 0; i < K; ++i) h_x[static_cast<size_t>(m) * K + i] = __float2half_rn(0.40f * std::sin(static_cast<float>(i + m * 17) * 0.13f));
            }
            half* d_x = to_dev(h_x);
            half* d_xh = dalloc<half>(static_cast<size_t>(M) * K);
            half* d_yh_fast = reinterpret_cast<half*>(dalloc<float>(8ULL * M * N));
            half* d_yh_ref = dalloc<half>(static_cast<size_t>(M) * N);
            half* d_y_fast = dalloc<half>(static_cast<size_t>(M) * N);
            half* d_y_ref = dalloc<half>(static_cast<size_t>(M) * N);
            half* d_w = dalloc<half>(static_cast<size_t>(K) * N);
            qwen4::exl3_set_force_reference(false);
            qwen4::launch_exl3_linear_f16(c.cublas, mat, d_x, d_y_fast, d_xh, d_yh_fast, d_w, M, c.stream);
            qwen4::launch_wht128_pre_f16(d_x, reinterpret_cast<const half*>(mat.suh), d_xh, M, K, c.stream);
            const float alpha = 1.0f, beta = 0.0f;
            cublasSetStream(c.cublas, c.stream);
            qwen4::launch_exl3_reconstruct_f16(mat, d_w, 0, N >> 4, c.stream);
            cublasGemmEx(c.cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_w, CUDA_R_16F, N, d_xh, CUDA_R_16F, K, &beta,
                         d_yh_ref, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            qwen4::launch_wht128_post_f16(d_yh_ref, reinterpret_cast<const half*>(mat.svh), d_y_ref, M, N, c.stream);
            const cudaError_t ce = cudaStreamSynchronize(c.stream);
            const Diff d = diff_f16(from_dev(d_y_fast, static_cast<size_t>(M) * N), from_dev(d_y_ref, static_cast<size_t>(M) * N));
            std::printf("[exl3] %s M=%d: max_abs=%.6f rel_rms=%.6f ref_max=%.4f\n", cs.name, M, d.max_abs, d.rel_rms, d.ref_max);
            CHECK(ce == cudaSuccess, "exl3 %s M=%d: cuda error", cs.name, M);
            CHECK(d.ref_max > 0.1, "exl3 %s M=%d: the reference output is near zero", cs.name, M);
            CHECK(d.rel_rms < 5e-3, "exl3 %s M=%d: rel_rms %.6f", cs.name, M, d.rel_rms);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// l2: launch_l2_prefetch. The kernel reads only. It writes the sink only when the sum of the first 32-bit words
// that one thread reads is 0x9e3779b9; the test uses this to show which words the kernel reads.
// ---------------------------------------------------------------------------------------------------------------
void test_l2(Ctx& c) {
    DevScope ds;
    const uint32_t kMagic = 0x9e3779b9u;
    const uint32_t kSink0 = 0x12345678u;
    const size_t kWords = 512;                 // 16-byte words for each region
    const size_t kBytes = kWords * 16;
    uint8_t* d = dalloc<uint8_t>(5 * kBytes);
    uint32_t* d_sink = dalloc<uint32_t>(1);
    // Runs the launcher on data that is zero but for the value `v` at byte offset `at`. Gives the sink value.
    auto sink_after = [&](size_t at, uint32_t v, const qwen4::L2Region* regs, int n) {
        std::vector<uint8_t> h(5 * kBytes, 0);
        if (at + 4 <= h.size()) std::memcpy(h.data() + at, &v, 4);
        cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sink, &kSink0, 4, cudaMemcpyHostToDevice);
        qwen4::launch_l2_prefetch(regs, n, d_sink, c.stream);
        const cudaError_t ce = cudaStreamSynchronize(c.stream);
        CHECK(ce == cudaSuccess, "l2: cuda error");
        CHECK(same_bits(from_dev(d, h.size()), h), "l2: the kernel changed the data");
        return from_dev(d_sink, 1)[0];
    };
    // 5 regions of 512 words: the launcher uses the first 4 (2,048 words, one block of 128 threads).
    const qwen4::L2Region regs[5] = {{d, kBytes}, {d + kBytes, kBytes}, {d + 2 * kBytes, kBytes}, {d + 3 * kBytes, kBytes}, {d + 4 * kBytes, kBytes}};
    CHECK(sink_after(0, 0u, regs, 5) == kSink0, "l2: sink written for zero data");
    for (int r = 0; r < 4; ++r) {
        // Word 128 * k of the concatenated regions belongs to thread 0.
        CHECK(sink_after(static_cast<size_t>(r) * kBytes + 256 * 16, kMagic, regs, 5) == kMagic, "l2: region %d is not read", r);
        // Word 1 of a region belongs to thread 1, which does not write the sink. A second 32-bit word is not summed.
        CHECK(sink_after(static_cast<size_t>(r) * kBytes + 16, kMagic, regs, 5) == kSink0, "l2: sink written by a thread that is not thread 0 (region %d)", r);
        CHECK(sink_after(static_cast<size_t>(r) * kBytes + 256 * 16 + 4, kMagic, regs, 5) == kSink0, "l2: region %d: a word that is not the first of its 16 bytes is summed", r);
    }
    CHECK(sink_after(4 * kBytes, kMagic, regs, 5) == kSink0, "l2: the fifth region is read");
    // Regions that are skipped: null pointer, fewer than 32 bytes. Then only region 3 is read, as the first one.
    const qwen4::L2Region skip[4] = {{nullptr, 4096}, {d, 31}, {d + 3 * kBytes, kBytes}, {nullptr, 0}};
    CHECK(sink_after(3 * kBytes, kMagic, skip, 4) == kMagic, "l2: region after skipped regions is not read");
    CHECK(sink_after(0, kMagic, skip, 4) == kSink0, "l2: a region below 32 bytes is read");
    // No usable region: no launch.
    CHECK(sink_after(0, kMagic, skip, 2) == kSink0, "l2: launch with no usable region");
    CHECK(sink_after(0, kMagic, regs, 0) == kSink0, "l2: launch with zero regions");
    // Odd alignment: the first whole 16-byte word of {d + 3, ...} is word 1 of the buffer.
    const qwen4::L2Region odd[1] = {{d + 3, kBytes - 3}};
    CHECK(sink_after(16, kMagic, odd, 1) == kMagic, "l2: first aligned word of an unaligned region is not read");
    CHECK(sink_after(0, kMagic, odd, 1) == kSink0, "l2: bytes in front of an unaligned region are read");
    // A large region uses more than one block (32 KiB for each block); the data keeps its bytes.
    {
        const size_t n = (3ULL << 20) + 40;
        std::vector<uint8_t> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xffu);
        uint8_t* big = to_dev(h);
        cudaMemcpy(d_sink, &kSink0, 4, cudaMemcpyHostToDevice);
        const qwen4::L2Region big_regs[5] = {{big + 3, (1ULL << 20) + 5}, {nullptr, 4096}, {big + (1ULL << 20) + 64, 20},
                                             {big + (2ULL << 20), 1ULL << 20}, {big + (3ULL << 20), 40}};
        qwen4::launch_l2_prefetch(big_regs, 5, d_sink, c.stream);
        CHECK(cudaStreamSynchronize(c.stream) == cudaSuccess, "l2: cuda error for the large regions");
        if (!c.kprof) {
            // As a branch of a captured graph.
            const bool good = run_captured(c, [&] {
                cudaEventRecord(c.ev_fork, c.stream);
                cudaStreamWaitEvent(c.aux, c.ev_fork, 0);
                qwen4::launch_l2_prefetch(big_regs, 5, d_sink, c.aux);
                qwen4::launch_l2_prefetch(big_regs + 3, 1, d_sink, c.stream);
                cudaEventRecord(c.ev_join, c.aux);
                cudaStreamWaitEvent(c.stream, c.ev_join, 0);
                qwen4::launch_l2_prefetch(big_regs + 4, 1, d_sink, c.stream);
            });
            CHECK(good, "l2: graph capture or launch failed");
        }
        CHECK(same_bits(from_dev(big, n), h), "l2: the kernel changed the large data");
    }
    std::printf("[l2] done\n");
}

// ---------------------------------------------------------------------------------------------------------------
// kprof: the kernel profiler (QWEN4_KPROF=1). With the profiler on, each scope in a launcher adds one row count;
// with the profiler off, the dump prints nothing.
// ---------------------------------------------------------------------------------------------------------------
std::string capture_stdout(const std::function<void()>& fn) {
    namespace fs = std::filesystem;
#ifdef _WIN32
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(getpid());
#endif
    const fs::path path = fs::temp_directory_path() / ("qwen4_test_ops_synthetic_" + std::to_string(pid) + ".txt");
    std::fflush(stdout);
#ifdef _WIN32
    const int saved = _dup(_fileno(stdout));
#else
    const int saved = dup(fileno(stdout));
#endif
    if (saved < 0 || std::freopen(path.string().c_str(), "w", stdout) == nullptr) {
        std::fprintf(stderr, "[FAIL] cannot redirect stdout\n");
        std::exit(2);
    }
    fn();
    std::fflush(stdout);
#ifdef _WIN32
    _dup2(saved, _fileno(stdout));
    _close(saved);
#else
    dup2(saved, fileno(stdout));
    close(saved);
#endif
    std::clearerr(stdout);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string text;
    {
        std::ifstream in(path, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        text = ss.str();
    }
    std::error_code ec;
    fs::remove(path, ec);
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
    return text;
}

struct KRow {
    std::string name;
    double ms = 0.0;
    long n = 0;
    double pct = 0.0;
};

// Parses the text of kprof_dump. Row format: "  %-40s %10.2f ms  n=%-7ld %5.1f%%".
bool parse_kprof(const std::string& text, double* total, std::vector<KRow>* rows) {
    std::istringstream in(text);
    std::string line;
    if (!std::getline(in, line)) return false;
    if (std::sscanf(line.c_str(), "=== KPROF (stream-synchronized sub-nodes, total %lf ms) ===", total) != 1) return false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const size_t pos = line.rfind(" ms  n=");
        if (line.size() < 4 || line[0] != ' ' || line[1] != ' ' || pos == std::string::npos) return false;
        const std::string left = line.substr(2, pos - 2);
        const size_t q = left.find_last_of(' ');
        if (q == std::string::npos) return false;
        KRow r;
        r.ms = std::atof(left.c_str() + q + 1);
        r.name = left.substr(0, q);
        while (!r.name.empty() && r.name.back() == ' ') r.name.pop_back();
        if (std::sscanf(line.c_str() + pos + 7, "%ld %lf%%", &r.n, &r.pct) != 2) return false;
        rows->push_back(r);
    }
    return true;
}

std::string pad_right(const std::string& s, size_t w) { return (s.size() >= w) ? s : s + std::string(w - s.size(), ' '); }
std::string pad_left(const std::string& s, size_t w) { return (s.size() >= w) ? s : std::string(w - s.size(), ' ') + s; }

void test_kprof(Ctx& c) {
    CHECK(qwen4::kprof_enabled() == c.kprof, "kprof: kprof_enabled() does not agree with QWEN4_KPROF");

    // 1. The row table and the dump format, with rows added by kprof_add.
    qwen4::kprof_reset();
    qwen4::kprof_add("alpha", 1.5);
    qwen4::kprof_add("beta", 4.0);
    qwen4::kprof_add("alpha", 2.5);
    std::string text = capture_stdout([] { qwen4::kprof_dump(); });
    if (!c.kprof) {
        CHECK(text.empty(), "kprof off: the dump printed %zu characters", text.size());
    } else {
        const std::string expect =
            "=== KPROF (stream-synchronized sub-nodes, total 8.00 ms) ===\n"
            "  " + pad_right("alpha", 40) + " " + pad_left("4.00", 10) + " ms  n=" + pad_right("2", 7) + " " + pad_left("50.0", 5) + "%\n" +
            "  " + pad_right("beta", 40) + " " + pad_left("4.00", 10) + " ms  n=" + pad_right("1", 7) + " " + pad_left("50.0", 5) + "%\n";
        CHECK(text == expect, "kprof: dump text is\n%s\nexpected\n%s", text.c_str(), expect.c_str());

        // Table limit of 96 rows: the rows after the limit are dropped; a row in the table still counts.
        qwen4::kprof_reset();
        for (int i = 0; i < 100; ++i) {
            char name[16];
            std::snprintf(name, sizeof(name), "row%03d", i);
            qwen4::kprof_add(name, 1.0);
        }
        qwen4::kprof_add("row000", 2.0);
        qwen4::kprof_add("row099", 5.0);   // dropped
        double total = -1.0;
        std::vector<KRow> rows;
        text = capture_stdout([] { qwen4::kprof_dump(); });
        CHECK(parse_kprof(text, &total, &rows), "kprof: cannot parse the dump of the full table");
        CHECK(rows.size() == 96, "kprof: %zu rows in the full table", rows.size());
        CHECK(std::fabs(total - 98.0) < 0.006, "kprof: total %.2f of the full table", total);
        if (rows.size() == 96) {
            CHECK(rows[0].name == "row000" && rows[0].n == 2 && std::fabs(rows[0].ms - 3.0) < 0.006, "kprof: first row of the full table");
            CHECK(rows[95].name == "row095" && rows[95].n == 1, "kprof: last row of the full table");
        }

        // A name longer than the 47 characters of a row is cut; the second add finds the cut row.
        qwen4::kprof_reset();
        const std::string long_name(60, 'x');
        qwen4::kprof_add(long_name.c_str(), 1.0);
        qwen4::kprof_add(long_name.c_str(), 1.0);
        rows.clear();
        text = capture_stdout([] { qwen4::kprof_dump(); });
        CHECK(parse_kprof(text, &total, &rows) && rows.size() == 1, "kprof: long name gives %zu rows", rows.size());
        if (rows.size() == 1) CHECK(rows[0].name == std::string(47, 'x') && rows[0].n == 2, "kprof: long name row '%s' n=%ld", rows[0].name.c_str(), rows[0].n);

        // A total of zero: the percent column is 0.0.
        qwen4::kprof_reset();
        qwen4::kprof_add("zero", 0.0);
        rows.clear();
        text = capture_stdout([] { qwen4::kprof_dump(); });
        CHECK(parse_kprof(text, &total, &rows) && rows.size() == 1 && total == 0.0, "kprof: dump of a zero total");
        if (rows.size() == 1) CHECK(rows[0].pct == 0.0 && rows[0].ms == 0.0, "kprof: zero row");

        // An empty table: only the header line.
        qwen4::kprof_reset();
        text = capture_stdout([] { qwen4::kprof_dump(); });
        CHECK(text == "=== KPROF (stream-synchronized sub-nodes, total 0.00 ms) ===\n", "kprof: dump of an empty table is '%s'", text.c_str());
    }

    // 2. The scopes of the launchers. The inputs are zero (legal for each kernel); the results of these launchers
    //    have their checks in the other sections, which also run with the profiler on.
    DevScope ds;
    const float eps = 1e-6f, theta = 10000000.0f;
    std::map<std::string, long> expect;
    qwen4::kprof_reset();
    qwen4::exl3_set_force_reference(false);
    {   // EXL3 linear: one pre-WHT scope and one GEMM scope, whose name has the row class.
        const qwen4::Exl3Matrix& mat = c.moe5.shared_gate;
        half* d_x = dzero<half>(128 * 2048);
        half* d_y = dalloc<half>(128 * 512);
        half* d_xh = dalloc<half>(128 * 2048);
        half* d_yh = reinterpret_cast<half*>(dalloc<float>(8ULL * 128 * 512));
        half* d_w = dalloc<half>(2048ULL * 512);
        const std::pair<int, const char*> rows_cls[] = {{1, "<=16"}, {16, "<=16"}, {32, "<64"}, {64, "<128"}, {128, ">=128"}};
        for (const auto& rc : rows_cls) {
            qwen4::launch_exl3_linear_f16(c.cublas, mat, d_x, d_y, d_xh, d_yh, d_w, rc.first, c.stream);
            expect["exl3.wht_pre K2048"] += 1;
            expect[std::string("exl3.gemm 2048x512 k12 r") + rc.second] += 1;
        }
    }
    {   // HC mixers: M = 5 (M <= 16 path) and M = 40 (prefill path with the down and up scopes).
        for (const int M : {5, 40}) {
            float* d_str = dzero<float>(static_cast<size_t>(M) * 8192);
            float* d_pp = dzero<float>(static_cast<size_t>(M) * 4);
            float* d_post = dzero<float>(static_cast<size_t>(M) * 4);
            half* d_br = dzero<half>(static_cast<size_t>(M) * 2048);
            half* d_mix = dalloc<half>(static_cast<size_t>(M) * 2048);
            half* d_hn = dalloc<half>(static_cast<size_t>(M) * 8192);
            half* d_hl = dalloc<half>(static_cast<size_t>(M) * 256);
            half* d_hu = dalloc<half>(std::max<size_t>(M, 16) * 8192);
            half* d_hi = reinterpret_cast<half*>(dalloc<float>(static_cast<size_t>(M) * 16));
            qwen4::launch_hc_mix_f16(c.cublas, c.hc, d_str, d_mix, d_post, d_hn, d_hl, d_hu, d_hi, M, eps, c.stream);
            qwen4::launch_hc_apply_and_mix_f16(c.cublas, c.hc, d_str, d_br, d_pp, d_mix, d_post, d_hn, d_hl, d_hu, d_hi, M, eps, c.stream);
            expect["hc.norm(+inj)"] += 1;
            expect["hc.apply_norm(+inj)"] += 1;
            if (M > 16) {
                expect["hc.down_silu_mma"] += 2;
                expect["hc.up_collapse_mma"] += 2;
            }
        }
    }
    {   // QSA: prep, indexer (both score kernels), attention (dense and sparse).
        const int T = 16, pos_offset = 4096, block_topk = 512;
        const int num_pages = (pos_offset + T + 15) >> 4;
        half* d_qp = dzero<half>(static_cast<size_t>(T) * 8192);
        half* d_kp_in = dzero<half>(static_cast<size_t>(T) * 512);
        half* d_idx_in = dzero<half>(static_cast<size_t>(T) * 640);
        uint16_t* d_norm = dzero<uint16_t>(256);
        half* d_q = dzero<half>(static_cast<size_t>(T) * 4096);
        half* d_g = dzero<half>(static_cast<size_t>(T) * 4096);
        half* d_iq = dzero<half>(static_cast<size_t>(T) * 512);
        half* d_out = dalloc<half>(static_cast<size_t>(T) * 4096);
        half* d_tail = dzero<half>(4 * 128);
        uint8_t* d_kpool = dzero<uint8_t>(static_cast<size_t>(num_pages) * 16 * 2 * 144);
        uint8_t* d_vpool = dzero<uint8_t>(static_cast<size_t>(num_pages) * 16 * 2 * 144);
        uint16_t* d_pk = dzero<uint16_t>(static_cast<size_t>(num_pages) * 4 * 128);
        std::vector<int32_t> hbt(static_cast<size_t>(num_pages));
        for (int p = 0; p < num_pages; ++p) hbt[static_cast<size_t>(p)] = p;
        int32_t* d_bt = to_dev(hbt);
        const int max_blocks = (pos_offset + T + 3) >> 2;
        float* d_sc = dalloc<float>(static_cast<size_t>(T) * max_blocks);
        int32_t* d_sel = dzero<int32_t>(static_cast<size_t>(T) * block_topk);
        qwen4::launch_qsa_prep_and_write_k4v4(d_qp, d_kp_in, d_kp_in, d_idx_in, d_norm, d_norm, d_norm, d_norm, d_q, d_g, d_iq,
                                              d_kpool, d_vpool, d_pk, d_tail, d_bt, T, pos_offset, theta, eps, c.stream);
        expect["qsa.prep_write_kv"] += 1;
        qwen4::launch_qsa_indexer_topk(d_iq, d_pk, d_bt, d_sc, d_sel, T, pos_offset, block_topk, c.stream);
        expect["qsa.idx_score_tc"] += 1;
        qwen4::launch_qsa_indexer_topk(d_iq, d_pk, d_bt, d_sc, d_sel, 1, pos_offset, block_topk, c.stream);
        qwen4::launch_qsa_indexer_topk(d_iq, d_pk, d_bt, d_sc, d_sel, T, pos_offset, block_topk, c.stream, qwen4::kIndexerScoreScalar);
        expect["qsa.idx_score_scalar"] += 2;
        expect["qsa.idx_select_topk"] += 3;
        qwen4::launch_qsa_attn_k4v4_paged(d_q, d_g, d_kpool, d_vpool, d_bt, d_sel, d_out, T, pos_offset, block_topk, c.stream);
        expect["qsa.attn_sparse_v2"] += 1;
        qwen4::launch_qsa_attn_k4v4_paged(d_q, d_g, d_kpool, d_vpool, d_bt, nullptr, d_out, T, 0, block_topk, c.stream);
        qwen4::launch_qsa_attn_k4v4_paged(d_q, d_g, d_kpool, d_vpool, d_bt, d_sel, d_out, T, 0, block_topk, c.stream);   // context below the budget
        expect["qsa.attn_dense_tc"] += 2;
        qwen4::launch_qsa_attn_k4v4_paged(d_q, d_g, d_kpool, d_vpool, d_bt, nullptr, d_out, 1, 0, block_topk, c.stream);   // T < 16: no scope
    }
    {   // GDN: T = 576 = 2 batches of 4 chunks + 1 single chunk (the single chunk has no sub-scope).
        const int T = 576;
        half* d_qkv = dzero<half>(static_cast<size_t>(T) * 8192);
        half* d_ab = dzero<half>(static_cast<size_t>(T) * 32);
        uint16_t* d_w32 = dzero<uint16_t>(32);
        float* d_state = dzero<float>(32ULL * 128 * 128);
        half* d_y = dalloc<half>(static_cast<size_t>(T) * 4096);
        void* d_ws = dalloc<uint8_t>(16ULL << 20);
        void* d_small = dalloc<uint8_t>(128ULL << 10);
        qwen4::launch_gdn_recurrence_chunk64_wy(c.cublas, d_qkv, d_ab, d_ab, d_w32, d_w32, d_state, d_y, d_ws, T, c.stream, d_small);
        qwen4::launch_gdn_recurrence_chunk64_wy(c.cublas, d_qkv, d_ab, d_ab, d_w32, d_w32, d_state, d_y, d_ws, 64, c.stream, d_small);
        qwen4::launch_gdn_recurrence_chunk64_wy(c.cublas, d_qkv, d_ab, d_ab, d_w32, d_w32, d_state, d_y, d_ws, 0, c.stream, d_small);   // no scope
        expect["gdn.wy_recurrence(all)"] += 2;
        for (const char* sub : {"gdn.wy_prep(sub)", "gdn.wy_cublas_gram x2(sub)", "gdn.wy_invert(sub)", "gdn.wy_cublas_wu x2(sub)", "gdn.wy_state_loop(sub)"}) {
            expect[sub] += 2;
        }
    }
    {   // MoE prefill: 4 scopes for each launch.
        const int T = 40;
        half* d_x = dzero<half>(static_cast<size_t>(T) * 2048);
        half* d_y = dalloc<half>(static_cast<size_t>(T) * 2048);
        int32_t* d_ids = dzero<int32_t>(static_cast<size_t>(T) * 8);
        float* d_w = dzero<float>(static_cast<size_t>(T) * 8);
        void* d_meta = dalloc<uint8_t>(192ULL << 10);
        void* d_act = dalloc<uint8_t>(24ULL << 20);
        qwen4::set_moe_gate_up_groups(-1);
        for (const qwen4::MoeWeights* moe : {&c.moe5, &c.moe4, &c.moe5}) {
            qwen4::launch_moe_top8_prefill_mma(*moe, d_x, d_ids, d_w, d_y, d_meta, d_act, T, c.stream);
            for (const char* name : {"moe.bucket_sort", "moe.gate_up_mma", "moe.mid_silu_wht", "moe.down_mma+sum"}) expect[name] += 1;
        }
    }
    const cudaError_t ce = cudaStreamSynchronize(c.stream);
    CHECK(ce == cudaSuccess && cudaGetLastError() == cudaSuccess, "kprof: cuda error in the launcher sequence");
    text = capture_stdout([] { qwen4::kprof_dump(); });
    if (!c.kprof) {
        CHECK(text.empty(), "kprof off: the dump after the launchers printed %zu characters", text.size());
        std::printf("[kprof] profiler off: no rows, as expected\n");
        return;
    }
    double total = -1.0, sum_ms = 0.0, sum_pct = 0.0;
    std::vector<KRow> rows;
    CHECK(parse_kprof(text, &total, &rows), "kprof: cannot parse the dump:\n%s", text.c_str());
    std::map<std::string, long> got;
    for (const KRow& r : rows) {
        CHECK(got.count(r.name) == 0, "kprof: row '%s' is two times in the dump", r.name.c_str());
        got[r.name] = r.n;
        CHECK(r.ms >= 0.0 && r.ms < 60000.0, "kprof: row '%s' has %.2f ms", r.name.c_str(), r.ms);
        sum_ms += r.ms;
        sum_pct += r.pct;
    }
    for (const auto& e : expect) {
        const long n = got.count(e.first) ? got[e.first] : 0;
        CHECK(n == e.second, "kprof: row '%s' has n=%ld, expected %ld", e.first.c_str(), n, e.second);
    }
    for (const auto& g : got) CHECK(expect.count(g.first) == 1, "kprof: row '%s' is not expected", g.first.c_str());
    CHECK(std::fabs(sum_ms - total) < 0.005 * static_cast<double>(rows.size()) + 0.01, "kprof: total %.2f, sum of the rows %.2f", total, sum_ms);
    CHECK(total > 0.0, "kprof: the launchers have a total time of zero");
    CHECK(std::fabs(sum_pct - 100.0) < 0.06 * static_cast<double>(rows.size()), "kprof: the percent column has the sum %.1f", sum_pct);
    std::printf("[kprof] profiler on: %zu rows, total %.2f ms, all counts as expected\n", rows.size(), total);
    qwen4::kprof_reset();
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    struct Section { const char* name; void (*fn)(Ctx&); };
    const Section sections[] = {
        {"select", test_select}, {"indexer", test_indexer}, {"attn", test_attn}, {"prep", test_prep},
        {"gdn", test_gdn},       {"hc", test_hc},           {"shared", test_shared}, {"moe", test_moe},
        {"exl3", test_exl3},     {"l2", test_l2},           {"kprof", test_kprof},
    };
    for (int a = 1; a < argc; ++a) {
        bool known = false;
        for (const Section& s : sections) known |= (std::strcmp(argv[a], s.name) == 0);
        if (!known) {
            std::printf("[FAIL] unknown section '%s'\n", argv[a]);
            return 2;
        }
    }
    Ctx c;
    if (!make_ctx(c)) {
        std::printf("[FAIL] CUDA setup failed (no device, or not enough free memory)\n");
        return 2;
    }
    qwen4::exl3_set_force_reference(false);
    const char* gu = std::getenv("QWEN4_MOE_GU_NG");
    std::printf("[setup] weight slab %.1f MiB, QWEN4_KPROF %s, QWEN4_MOE_GU_NG %s\n", static_cast<double>(c.slab.used) / (1024.0 * 1024.0),
                c.kprof ? "on" : "off", gu ? gu : "(not set)");
    for (const Section& s : sections) {
        bool sel = (argc <= 1);
        for (int a = 1; a < argc; ++a) sel |= (std::strcmp(argv[a], s.name) == 0);
        if (!sel) continue;
        const int fail0 = g_fail, checks0 = g_checks;
        s.fn(c);
        const cudaError_t ce = cudaDeviceSynchronize();
        CHECK(ce == cudaSuccess, "section %s: cuda error %d at the end", s.name, static_cast<int>(ce));
        (void)cudaGetLastError();
        std::printf("[%s] section %s: %d checks, %d failed\n", (g_fail == fail0) ? "OK" : "FAIL", s.name, g_checks - checks0, g_fail - fail0);
    }
    free_ctx(c);
    std::printf("%s test_ops_synthetic: %d checks, %d failed\n", g_fail ? "[FAIL]" : "[PASS]", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
