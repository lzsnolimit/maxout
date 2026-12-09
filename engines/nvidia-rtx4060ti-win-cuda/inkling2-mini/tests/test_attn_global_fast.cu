// Bit-identity test and microbenchmark: fast global k3v3 decode kernel and verify kernels (1 row, 2..8 rows)
// (attn_k3v3_global_decode_fast_kernel, attn_k3v3_global_verify1_fast_kernel,
// attn_k3v3_global_verify_rows_fast_kernel) against the reference kernels
// (attn_k8v4_decode_meta_kernel<true, 3>, attn_k8v4_global_verify_split_kernel<3>). Compares part_o, part_ml and
// the merged output bit for bit. A launch counter checks that the fast mode used a fast kernel.
//
//   ink4060_test_attn_fast                    quick suite (CTest): context up to 20K keys
//   ink4060_test_attn_fast --full [--mode M]  adds 75K / 150K / 299K contexts (about 0.6 GB VRAM); --mode 0..3
//                                             runs one KV content mode only
//   ink4060_test_attn_fast --big              production slab shape: 8 global visits, every visit index 0..7, a
//                                             400K-key slab (2.66 GB VRAM) with shuffled blocks, so the compared
//                                             keys have slab offsets below and above 2^31
//   ink4060_test_attn_fast --repeat N         runs the selected suite N times (for runs beside another GPU load)
//   ink4060_test_attn_fast --bench [visits] [--rows R] [--ctx P]   timing table reference vs fast
//                                             (visits = slab stride, default 8)
// Tensor-core verify kernel (INK4060_ATTN_TC_DECODE, off by default, other output bits; verify launches of 1..8
// rows and the single-token decode step):
//   the default run and --tc [--full]         accuracy against a double-precision CPU reference within a stated
//                                             tolerance, invariants bit for bit (causal mask, row, row-count and
//                                             stream independence, decode step = 1-row verify launch,
//                                             determinism), routing and the default-off path
//   ink4060_test_attn_fast --tc-dev [--ps P,P,..]    deviation tables: tensor-core selections and the noise
//                                             baselines (other fp32 orders, prefill tensor-core kernel) against the
//                                             fp32 reference kernel and against the double reference
//   ink4060_test_attn_fast --tc-bench [--ps P,..] [--rounds N] [--tc-rows R,..]   speed per launch and per round
//                                             (8 visits x streams). --tc-rows: one stream with R rows per launch
//                                             (0 = the single-token decode step); for R > 5 also two launches of
//                                             5 and R - 5 rows. "ntile" lines: the n-tile kernel (same bits)
// n-tile kernel of the tensor-core path (INK4060_ATTN_TC_NTILE, attn_k3v3_global_verify_tcn_kernel; same output bits
// as the row-tile kernels):
//   the default run and --tc [--full]         all bits against the row-tile kernels for each row count, selection,
//                                             position source, KV content mode and stream count; switch and counter
//   ink4060_test_attn_fast --tc-ntile [--ps P,P,..] [--full]   that bit comparison alone, at the given positions
//                                             (for example 72000,299000; about 0.9 MB of VRAM per 1000 keys)
//   ink4060_test_attn_fast --tc-swap [N]      device probe alone: mma results with exchanged operand roles, N cases
//                                             (default 65536) of 256 elements, 8 input classes, 1 and 2 steps
//   --tc-abl (standalone variant build)       phase ablation of the row-tile and the n-tile kernel
//   ink4060_test_attn_fast --tc-replay F1,F2,..      the deviation tables for dumps of real launches (CLI --dump-attn,
//                                             engine/attn_dump.hpp); --tc-dump-synth F writes such a file from the
//                                             synthetic generator (format check). The standalone variant build
//                                             adds the prefill tensor-core kernel and the 8 / 15 split orders.
#ifdef INK4060_TC_VARIANT_BENCH
#include "ink4060_phase4_kernels.cu"   // standalone variant benchmark: kernel templates in this translation unit
#include <cuda_fp16.h>
namespace ink4060 {   // launchers of other kernel files that the included file refers to (not used here)
void launch_gemv_q6_g32(const __nv_bfloat16*, const uint8_t*, const uint8_t*, const __half*, __nv_bfloat16*, float*, int, int, cudaStream_t) { std::abort(); }
void launch_gemv_q8_g32(const __nv_bfloat16*, const int8_t*, const __half*, __nv_bfloat16*, float*, int, int, cudaStream_t) { std::abort(); }
}
// two unnamed namespaces with device code in one translation unit are ambiguous in the generated host stub
#define INK_TEST_NAMESPACE namespace attn_fast_test
#else
#define INK_TEST_NAMESPACE namespace
#endif
#include "ink4060_kernels.cuh"
#include "engine/attn_dump.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace ink4060;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::printf("CUDA error %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e_));           \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

INK_TEST_NAMESPACE {

constexpr int H = 24, KVH = 8, REXT = 1024, CODE = 3, MAXR = 8;
constexpr int BUFR = 16;   // rows of the input and output buffers (the snapshots of the bit suites hold MAXR rows)
constexpr size_t TOK = KVH * 104;
constexpr float QK_CLIP = 22.627417f, FLOOR_POS = 8192.0f, ALPHA = 0.1f;

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Approximate normal(0, 1) from one 64-bit hash (sum of four 16-bit uniforms).
__device__ __forceinline__ float hash_normal(uint64_t h) {
    const float u = static_cast<float>(h & 0xffff) + static_cast<float>((h >> 16) & 0xffff) +
                    static_cast<float>((h >> 32) & 0xffff) + static_cast<float>(h >> 48);
    return (u * (1.0f / 65536.0f) - 2.0f) * 1.7320508f;
}

// Raw slab bytes. mode 0: random & 0x77 (the attn_bench pattern); 2: all 256 values in every byte (all scale
// codes, zero scales, largest scales); 3: random codes, E4M3 scales near 1.0 with a few zero scales; 4: as 3 for
// K, V scales 256..448 (large V values).
__global__ void fill_slab_kernel(uint8_t* p, size_t n, uint64_t seed, int mode) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t h = mix64(seed ^ (i * 0x100000001B3ull));
    uint8_t b = static_cast<uint8_t>(h);
    if (mode == 0) {
        b &= 0x77;
    } else if (mode == 3 || mode == 4) {
        const size_t in_tok = i % TOK;
        if (in_tok >= KVH * 96) {
            const uint32_t r = static_cast<uint32_t>(h >> 8);
            b = ((r & 63u) == 0) ? 0 : static_cast<uint8_t>(40 + (r >> 6) % 27);
            if (mode == 4 && in_tok >= KVH * 100) b = static_cast<uint8_t>(0x78 + (r >> 6) % 7);
        }
    }
    p[i] = b;
}

// K / V rows for the real KV write kernel: normal values, a per-row magnitude, some all-zero heads and some rows
// equal to the row before (equal scores).
__global__ void fill_rows_kernel(__nv_bfloat16* p, int rows, int pos0, uint64_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t width = static_cast<size_t>(KVH) * 128;
    if (i >= static_cast<size_t>(rows) * width) return;
    int pos = pos0 + static_cast<int>(i / width);
    const int col = static_cast<int>(i % width);
    if ((mix64(seed ^ (0xD1B54A32D192ED03ull * static_cast<uint64_t>(pos))) & 15u) == 0 && pos > 0) --pos;
    const uint64_t hr = mix64(seed + 0x632BE59BD9B4E019ull * static_cast<uint64_t>(pos) + static_cast<uint64_t>(col >> 7));
    float mag = exp2f(static_cast<float>(hr & 1023) * (6.0f / 1024.0f) - 3.0f);
    if (((hr >> 10) & 63u) == 0) mag = 0.0f;
    const uint64_t h = mix64(seed ^ (static_cast<uint64_t>(pos) << 20) ^ static_cast<uint64_t>(col));
    p[i] = __float2bfloat16(hash_normal(h) * mag);
}

__global__ void fill_bf16_kernel(__nv_bfloat16* p, size_t n, uint64_t seed, float mean, float sigma) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    p[i] = __float2bfloat16(mean + sigma * hash_normal(mix64(seed ^ (i * 0x9E3779B97F4A7C15ull))));
}

__global__ void expf_probe_kernel(const float* in, float* out, int n) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < n) out[i] = expf(in[i]);
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

void fill_bf16(__nv_bfloat16* p, size_t n, uint64_t seed, float mean, float sigma) {
    fill_bf16_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, n, seed, mean, sigma);
}

struct Ctx {
    int max_keys = 0, visits = 0, visit = 0;
    uint8_t* slab = nullptr;
    int32_t* bt = nullptr;
    std::vector<int32_t> h_bt;
    size_t slab_bytes = 0;
    __nv_bfloat16 *q = nullptr, *qs = nullptr, *rel = nullptr, *sink = nullptr, *gate = nullptr, *out = nullptr;
    float* po = nullptr;
    float2* pml = nullptr;
    DecodeStepMeta* dm = nullptr;
    float qk_clip = QK_CLIP, floor_pos = FLOOR_POS, alpha = ALPHA;   // a replay of a dump sets the values of the model
    size_t n_po = static_cast<size_t>(MAXR) * H * kAttnMaxSplits * 128;
    size_t n_pml = static_cast<size_t>(MAXR) * H * kAttnMaxSplits;
    size_t n_out = static_cast<size_t>(MAXR) * H * 128;
    size_t n_q = static_cast<size_t>(BUFR) * H * 128;   // rows of q, gate, out (and BUFR rows of rel, sink, po, pml)

    void init(int max_keys_, int visits_, uint64_t seed) {
        max_keys = max_keys_;
        visits = visits_;
        visit = visits - 1;
        const size_t blocks = (static_cast<size_t>(max_keys) + 15) / 16;
        slab_bytes = blocks * visits * 16 * TOK;
        slab = dalloc<uint8_t>(slab_bytes);
        h_bt.resize(blocks);
        for (size_t i = 0; i < blocks; ++i) h_bt[i] = static_cast<int32_t>(i);
        std::mt19937 g(static_cast<uint32_t>(seed));
        std::shuffle(h_bt.begin(), h_bt.end(), g);   // paged: physical blocks in random order
        bt = dalloc<int32_t>(blocks);
        CK(cudaMemcpy(bt, h_bt.data(), blocks * sizeof(int32_t), cudaMemcpyHostToDevice));
        q = dalloc<__nv_bfloat16>(n_q);
        qs = dalloc<__nv_bfloat16>(static_cast<size_t>(H) * 128);
        rel = dalloc<__nv_bfloat16>(static_cast<size_t>(BUFR) * H * REXT);
        sink = dalloc<__nv_bfloat16>(static_cast<size_t>(BUFR) * H);
        gate = dalloc<__nv_bfloat16>(n_q);
        out = dalloc<__nv_bfloat16>(n_q);
        po = dalloc<float>(n_po * (BUFR / MAXR));
        pml = dalloc<float2>(n_pml * (BUFR / MAXR));
        dm = dalloc<DecodeStepMeta>(1);
    }

    void release() {
        for (void* p : {static_cast<void*>(slab), static_cast<void*>(bt), static_cast<void*>(q), static_cast<void*>(qs),
                        static_cast<void*>(rel), static_cast<void*>(sink), static_cast<void*>(gate), static_cast<void*>(out),
                        static_cast<void*>(po), static_cast<void*>(pml), static_cast<void*>(dm)}) {
            CK(cudaFree(p));
        }
        slab = nullptr;
    }

    // KV content. mode 1 runs the real k3v3 write kernel on synthetic K / V rows (real code and scale statistics).
    void fill_kv(int mode, uint64_t seed) {
        if (mode != 1) {
            fill_slab_kernel<<<static_cast<unsigned>((slab_bytes + 255) / 256), 256>>>(slab, slab_bytes, seed, mode);
            CK(cudaDeviceSynchronize());
            return;
        }
        constexpr int kChunk = 4096;
        const size_t n = static_cast<size_t>(kChunk) * KVH * 128;
        auto* k = dalloc<__nv_bfloat16>(n);
        auto* v = dalloc<__nv_bfloat16>(n);
        for (int p0 = 0; p0 < max_keys; p0 += kChunk) {
            const int rows = std::min(kChunk, max_keys - p0);
            fill_rows_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(k, rows, p0, seed * 2 + 1);
            fill_rows_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(v, rows, p0, seed * 2 + 2);
            launch_kv_write_paged_k8v4_prefill(k, v, slab, bt, p0, rows, visit, visits, KVH, QK_CLIP, 1e-6f, nullptr,
                                               nullptr, 0, CODE, nullptr);
        }
        CK(cudaDeviceSynchronize());
        CK(cudaFree(k));
        CK(cudaFree(v));
    }

    // Reads back 512 keys spread over the context and prints the statistics of the stored E4M3 scale bytes and of
    // the code bytes, so that the log shows what each KV mode holds (mode 1 must show the write kernel output).
    void describe_kv(int mode, int seed) {
        std::vector<uint8_t> tok(TOK);
        std::vector<int> ksc, vsc;
        size_t code_nonzero = 0, code_bytes = 0;
        uint64_t hsh = 1469598103934665603ull;
        for (int i = 0; i < 512; ++i) {
            const int kp = static_cast<int>((static_cast<int64_t>(max_keys - 1) * i) / 511);
            const size_t off = (static_cast<size_t>(h_bt[kp >> 4]) * visits + visit) * 16 * TOK + static_cast<size_t>(kp & 15) * TOK;
            CK(cudaMemcpy(tok.data(), slab + off, TOK, cudaMemcpyDeviceToHost));
            for (size_t b = 0; b < static_cast<size_t>(KVH) * 96; ++b) {
                code_nonzero += tok[b] != 0;
                ++code_bytes;
            }
            for (int b = 0; b < KVH * 4; ++b) {
                ksc.push_back(tok[KVH * 96 + b]);
                vsc.push_back(tok[KVH * 100 + b]);
            }
            for (uint8_t b : tok) hsh = (hsh ^ b) * 1099511628211ull;
        }
        std::sort(ksc.begin(), ksc.end());
        std::sort(vsc.begin(), vsc.end());
        std::printf("KV mode=%d seed=%d: sample hash %016llx, code bytes nonzero %.1f%%, K scale byte min/median/max %d/%d/%d, "
                    "V scale byte min/median/max %d/%d/%d\n",
                    mode, seed, static_cast<unsigned long long>(hsh), 100.0 * code_nonzero / code_bytes, ksc.front(),
                    ksc[ksc.size() / 2], ksc.back(), vsc.front(), vsc[vsc.size() / 2], vsc.back());
    }

    void fill_inputs_ex(uint64_t seed, float qs_mean, float qs_sigma, float rel_sigma) {
        fill_bf16(q, n_q, seed * 7 + 1, 0.0f, 1.0f);
        fill_bf16(qs, static_cast<size_t>(H) * 128, seed * 7 + 2, qs_mean, qs_sigma);
        fill_bf16(rel, static_cast<size_t>(BUFR) * H * REXT, seed * 7 + 3, 0.0f, rel_sigma);
        fill_bf16(sink, static_cast<size_t>(BUFR) * H, seed * 7 + 4, 0.0f, 1.0f);
        fill_bf16(gate, n_q, seed * 7 + 5, 0.0f, 1.0f);
        CK(cudaDeviceSynchronize());
    }

    void fill_inputs(uint64_t seed) {
        // odd seeds: scale near 1 (as a trained clip scale), even seeds: the attn_bench scale (signed, small)
        fill_inputs_ex(seed, (seed & 1) ? 1.0f : 0.0f, (seed & 1) ? 0.15f : 0.3f, 0.5f);
    }

    // kind 0: decode (seq_len = P + 1), 1: verify with d_meta (16 splits), 2: verify with host pos0.
    // in_row: first row of the input buffers (q, rel, sink, gate) that the launch uses; the outputs start at row 0.
    void launch(int kind, int P, int rows, bool use_rel, int in_row = 0, cudaStream_t st = nullptr) {
        const size_t ir = static_cast<size_t>(in_row);
        const __nv_bfloat16* r = use_rel ? rel + ir * H * REXT : nullptr;
        if (kind == 0) {
            launch_paged_attn_k8v4_decode_meta(q + ir * H * 128, qs, r, sink + ir * H, gate + ir * H * 128, slab, bt, dm, po, pml,
                                               out, visit, visits, H, KVH, REXT, qk_clip, floor_pos, alpha, st, nullptr, 0,
                                               CODE);
        } else {
            launch_attn_k8v4_global_verify_split(q + ir * H * 128, qs, r, sink + ir * H, gate + ir * H * 128, slab, bt, po, pml,
                                                 out, kind == 1 ? -12345 : P, rows, visit, visits, H, KVH, REXT, qk_clip,
                                                 floor_pos, alpha, st, nullptr, 0, CODE, kind == 1 ? dm : nullptr);
        }
    }

    void set_meta(int P) {
        const DecodeStepMeta hm{P, P + 1};
        CK(cudaMemcpy(dm, &hm, sizeof(hm), cudaMemcpyHostToDevice));
    }
};

struct Snap {
    std::vector<uint32_t> po;
    std::vector<uint32_t> pml;
    std::vector<uint16_t> out;
};

void run_snap(Ctx& c, int fast, int kind, int P, int rows, bool use_rel, Snap& s) {
    CK(cudaMemset(c.po, 0xA5, c.n_po * 4));
    CK(cudaMemset(c.pml, 0xA5, c.n_pml * 8));
    CK(cudaMemset(c.out, 0xA5, c.n_out * 2));
    set_attn_global_fast_override(fast);
    set_attn_tc_decode_override(0);   // the bit suites compare the bit-identical kernels only
    c.launch(kind, P, rows, use_rel);
    CK(cudaDeviceSynchronize());
    s.po.resize(c.n_po);
    s.pml.resize(c.n_pml * 2);
    s.out.resize(c.n_out);
    CK(cudaMemcpy(s.po.data(), c.po, c.n_po * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s.pml.data(), c.pml, c.n_pml * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s.out.data(), c.out, c.n_out * 2, cudaMemcpyDeviceToHost));
}

template <typename T>
size_t diff_count(const std::vector<T>& a, const std::vector<T>& b, size_t* first) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            if (n == 0) *first = i;
            ++n;
        }
    }
    return n;
}

const char* kKind[] = {"decode", "verify-meta", "verify-pos0"};

// The launchers use the fast kernels on compute capability 8.9 only.
bool device_is_sm89() {
    int dev = 0, major = 0, minor = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    return major == 8 && minor == 9;
}

// Launches outside the fast configuration must use the reference kernels with the fast mode on: other KV code,
// other head ratio, odd KV head count, host slab given, slab not 16 B aligned. Returns the number of errors.
size_t run_routing(Ctx& c) {
    struct Cfg { const char* name; int heads, kvh, code; bool host; int shift; };
    const Cfg cfgs[] = {
        {"kv code 1 (k4v4 global)", 24, 8, 1, false, 0},
        {"2 q heads per KV head", 16, 8, 3, false, 0},
        {"odd KV head count", 21, 7, 3, false, 0},
        {"host slab given", 24, 8, 3, true, 0},
        {"slab not 16 B aligned", 24, 8, 3, false, 4},
    };
    const int P = 300;
    std::vector<int32_t> h_ident(64);
    for (int i = 0; i < 64; ++i) h_ident[i] = i;
    int32_t* bt = dalloc<int32_t>(64);
    CK(cudaMemcpy(bt, h_ident.data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice));
    c.fill_kv(0, 4242);   // bytes & 0x77: finite values in every KV layout
    c.fill_inputs(4242);
    c.set_meta(P);
    size_t errors = 0;
    Snap a, b;
    for (const Cfg& f : cfgs) {
        for (int kind = 0; kind < 2; ++kind) {
            auto launch = [&] {
                const uint8_t* slab = c.slab + f.shift;
                const uint8_t* host = f.host ? c.slab : nullptr;
                const int32_t vram_blocks = f.host ? (1 << 30) : 0;
                if (kind == 0) {
                    launch_paged_attn_k8v4_decode_meta(c.q, c.qs, c.rel, c.sink, c.gate, slab, bt, c.dm, c.po, c.pml, c.out,
                                                       c.visit, c.visits, f.heads, f.kvh, REXT, QK_CLIP, FLOOR_POS, ALPHA,
                                                       nullptr, host, vram_blocks, f.code);
                } else {
                    launch_attn_k8v4_global_verify_split(c.q, c.qs, c.rel, c.sink, c.gate, slab, bt, c.po, c.pml, c.out, P, 1,
                                                         c.visit, c.visits, f.heads, f.kvh, REXT, QK_CLIP, FLOOR_POS, ALPHA,
                                                         nullptr, host, vram_blocks, f.code, c.dm);
                }
            };
            auto snap = [&](int fast, Snap& s) {
                set_attn_tc_decode_override(0);
                CK(cudaMemset(c.po, 0xA5, c.n_po * 4));
                CK(cudaMemset(c.pml, 0xA5, c.n_pml * 8));
                CK(cudaMemset(c.out, 0xA5, c.n_out * 2));
                set_attn_global_fast_override(fast);
                launch();
                CK(cudaDeviceSynchronize());
                s.po.resize(c.n_po);
                s.pml.resize(c.n_pml * 2);
                s.out.resize(c.n_out);
                CK(cudaMemcpy(s.po.data(), c.po, c.n_po * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(s.pml.data(), c.pml, c.n_pml * 8, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(s.out.data(), c.out, c.n_out * 2, cudaMemcpyDeviceToHost));
            };
            const uint64_t n0 = attn_global_fast_launches();
            snap(0, a);
            snap(1, b);
            const uint64_t n1 = attn_global_fast_launches();
            size_t f0 = 0;
            const size_t d = diff_count(a.po, b.po, &f0) + diff_count(a.pml, b.pml, &f0) + diff_count(a.out, b.out, &f0);
            if (n1 != n0 || d != 0) {
                ++errors;
                std::printf("ROUTING ERROR %s, %s: fast launches %llu, differing words %zu\n", f.name, kKind[kind],
                            static_cast<unsigned long long>(n1 - n0), d);
            }
        }
    }
    // override -1: the INK4060_ATTN_FAST environment decides (default on)
    {
        const char* e = std::getenv("INK4060_ATTN_FAST");
        const bool expect = device_is_sm89() && !(e && e[0] == '0');
        set_attn_global_fast_override(-1);
        const uint64_t n0 = attn_global_fast_launches();
        c.launch(0, P, 1, true);
        c.launch(1, P, 1, true);
        CK(cudaDeviceSynchronize());
        const uint64_t n1 = attn_global_fast_launches();
        if (n1 - n0 != (expect ? 2u : 0u)) {
            ++errors;
            std::printf("ROUTING ERROR environment default: fast launches %llu, expected %d\n",
                        static_cast<unsigned long long>(n1 - n0), expect ? 2 : 0);
        }
    }
    // master switch: the reference kernels run even with the fast override on
    {
        set_reference_kernels_override(1);
        set_attn_global_fast_override(1);
        const uint64_t n0 = attn_global_fast_launches();
        for (int rows = 1; rows <= MAXR; ++rows) c.launch(1, P, rows, true);
        c.launch(0, P, 1, true);
        CK(cudaDeviceSynchronize());
        const uint64_t n1 = attn_global_fast_launches();
        set_reference_kernels_override(0);
        c.launch(0, P, 1, true);
        c.launch(1, P, 4, true);
        CK(cudaDeviceSynchronize());
        const uint64_t n2 = attn_global_fast_launches();
        set_reference_kernels_override(-1);
        set_attn_global_fast_override(-1);
        if (n1 != n0 || n2 - n1 != (device_is_sm89() ? 2u : 0u)) {
            ++errors;
            std::printf("ROUTING ERROR master switch: fast launches %llu (forced reference), %llu (not forced)\n",
                        static_cast<unsigned long long>(n1 - n0), static_cast<unsigned long long>(n2 - n1));
        }
    }
    CK(cudaFree(bt));
    std::printf("routing: 5 configurations outside the fast path, the environment default and the master switch, %zu errors\n", errors);
    return errors;
}

int run_suite(bool full, int only_mode) {
    // exp(+-0) == 1 on the device: the fast kernel skips expf(m_prev - m) when the running max did not move
    {
        const float h_in[2] = {0.0f, -0.0f};
        float h_out[2] = {0.0f, 0.0f};
        float* d_in = dalloc<float>(2);
        float* d_out = dalloc<float>(2);
        CK(cudaMemcpy(d_in, h_in, sizeof(h_in), cudaMemcpyHostToDevice));
        expf_probe_kernel<<<1, 32>>>(d_in, d_out, 2);
        CK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
        uint32_t b0, b1;
        std::memcpy(&b0, &h_out[0], 4);
        std::memcpy(&b1, &h_out[1], 4);
        if (b0 != 0x3f800000u || b1 != 0x3f800000u) {
            std::printf("FAIL: device expf(+-0) = %08x %08x, expected 3f800000\n", b0, b1);
            return 1;
        }
    }

    std::vector<int> Ps;
    for (int p = 0; p <= 40; ++p) Ps.push_back(p);
    for (int p : {47, 48, 49, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 1000, 1023, 1024, 1025, 4095, 4096, 4097,
                  5000, 8191, 8192, 12345, 19999})
        Ps.push_back(p);
    if (full) {
        for (int p : {65536, 74999, 75000, 75001, 75013, 150000, 299000, 299007, 299983}) Ps.push_back(p);
    }
    const int max_p = *std::max_element(Ps.begin(), Ps.end());

    const bool sm89 = device_is_sm89();
    Ctx c;
    c.init(max_p + MAXR + 16, 2, 4060);
    size_t cases = 0, fast_cases = 0, path_errors = 0, bad_cases = 0, bad_words = 0, rows_with_weight = 0;
    Snap a, b;
    const int n_seeds = full ? 3 : 2;
    for (int mode = 0; mode < 4; ++mode) {
        if (only_mode >= 0 && mode != only_mode) continue;
        for (int seed = 1; seed <= n_seeds; ++seed) {
            if (mode == 1) CK(cudaMemset(c.slab, 0, c.slab_bytes));   // the write kernel must produce all of it
            c.fill_kv(mode, static_cast<uint64_t>(mode) * 1000 + seed);
            c.describe_kv(mode, seed);
            c.fill_inputs(static_cast<uint64_t>(mode) * 100 + seed);
            for (int P : Ps) {
                c.set_meta(P);
                for (int kind = 0; kind < 3; ++kind) {
                    for (int rows = 1; rows <= (kind == 0 ? 1 : MAXR); ++rows) {
                        // rel table off for one seed (rel_tab == nullptr path)
                        const bool use_rel = !(seed == 2);
                        // decode and verify with 1..8 rows have fast kernels on compute capability 8.9
                        const bool expect_fast = sm89;
                        const uint64_t n0 = attn_global_fast_launches();
                        run_snap(c, 0, kind, P, rows, use_rel, a);
                        const uint64_t n1 = attn_global_fast_launches();
                        run_snap(c, 1, kind, P, rows, use_rel, b);
                        const uint64_t n2 = attn_global_fast_launches();
                        if (n1 != n0 || n2 - n1 != (expect_fast ? 1u : 0u)) {
                            if (++path_errors <= 5) {
                                std::printf("PATH ERROR %s P=%d rows=%d: fast launches %llu (reference mode), %llu (fast mode)\n",
                                            kKind[kind], P, rows, static_cast<unsigned long long>(n1 - n0),
                                            static_cast<unsigned long long>(n2 - n1));
                            }
                        }
                        if (expect_fast) ++fast_cases;
                        size_t f0 = 0, f1 = 0, f2 = 0;
                        const size_t d0 = diff_count(a.po, b.po, &f0);
                        const size_t d1 = diff_count(a.pml, b.pml, &f1);
                        const size_t d2 = diff_count(a.out, b.out, &f2);
                        ++cases;
                        // sanity: count split entries with weight (l > 0, not NaN) so that an empty comparison shows
                        for (size_t i = 0; i < static_cast<size_t>(rows) * H * kAttnMaxSplits; ++i) {
                            float l;
                            std::memcpy(&l, &a.pml[2 * i + 1], 4);
                            if (l > 0.0f) ++rows_with_weight;
                        }
                        if (d0 + d1 + d2) {
                            ++bad_cases;
                            bad_words += d0 + d1 + d2;
                            if (bad_cases <= 20) {
                                std::printf("MISMATCH mode=%d seed=%d %s P=%d rows=%d rel=%d: part_o %zu (first %zu: %08x vs %08x) "
                                            "part_ml %zu (first %zu: %08x vs %08x) out %zu (first %zu)\n",
                                            mode, seed, kKind[kind], P, rows, use_rel ? 1 : 0, d0, f0,
                                            d0 ? a.po[f0] : 0u, d0 ? b.po[f0] : 0u, d1, f1, d1 ? a.pml[f1] : 0u,
                                            d1 ? b.pml[f1] : 0u, d2, f2);
                            }
                        }
                    }
                }
            }
            std::printf("mode=%d seed=%d done: cases=%zu mismatching=%zu\n", mode, seed, cases, bad_cases);
            std::fflush(stdout);
        }
    }
    const size_t routing_errors = run_routing(c);
    set_attn_global_fast_override(-1);
    std::printf("attn_global_fast bit-identity: %zu cases (%zu fast kernel against reference, %zu reference in both "
                "modes), %zu mismatching cases, %zu mismatching words, %zu kernel path errors, "
                "%zu weighted split entries, max context %d\n",
                cases, fast_cases, cases - fast_cases, bad_cases, bad_words, path_errors, rows_with_weight, max_p);
    if (!sm89) std::printf("note: this device is not compute capability 8.9, the launchers use the reference kernels only\n");
    if (rows_with_weight == 0 || (sm89 && fast_cases == 0)) {
        std::printf("FAIL: nothing was compared\n");
        return 1;
    }
    const bool bad = bad_cases != 0 || path_errors != 0 || routing_errors != 0;
    std::printf(bad ? "FAIL\n" : "PASS\n");
    return bad ? 1 : 0;
}

// Production slab shape: 8 global visits, each visit index, slab offsets above 2^31 (run_suite uses 2 visits and
// the last visit index only). KV mode 0 = random bytes in the whole slab, 1 = output of the k3v3 write kernel.
int run_big() {
    constexpr int kVisits = 8, kMaxKeys = 400000;
    const bool sm89 = device_is_sm89();
    Ctx c;
    c.init(kMaxKeys + MAXR + 16, kVisits, 4061);
    const std::vector<int> Ps = {4097, 75000, 150000, 299000, 399983};
    size_t cases = 0, fast_cases = 0, path_errors = 0, bad_cases = 0, bad_words = 0, rows_with_weight = 0;
    Snap a, b;
    std::printf("big slab: %zu bytes, %d visits, %d keys\n", c.slab_bytes, kVisits, kMaxKeys);
    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 0) c.fill_kv(0, 77);
        for (int visit = 0; visit < kVisits; ++visit) {
            c.visit = visit;
            if (mode == 1) c.fill_kv(1, 1000 + visit);   // the write kernel writes the keys of this visit
            c.describe_kv(mode, visit);
            c.fill_inputs(static_cast<uint64_t>(mode) * 100 + visit + 1);
            for (int P : Ps) {
                // keys of this context whose token starts at or above 2^31 in the slab
                size_t high = 0;
                for (int kp = 0; kp <= P; kp += 16) {
                    const size_t off = (static_cast<size_t>(c.h_bt[kp >> 4]) * kVisits + visit) * 16 * TOK;
                    if (off >= (1ull << 31)) high += 16;
                }
                c.set_meta(P);
                size_t bad_here = 0;
                for (int kind = 0; kind < 3; ++kind) {
                    for (int rows = 1; rows <= (kind == 0 ? 1 : MAXR); ++rows) {
                        const bool use_rel = (visit & 1) == 0;
                        const uint64_t n0 = attn_global_fast_launches();
                        run_snap(c, 0, kind, P, rows, use_rel, a);
                        const uint64_t n1 = attn_global_fast_launches();
                        run_snap(c, 1, kind, P, rows, use_rel, b);
                        const uint64_t n2 = attn_global_fast_launches();
                        if (n1 != n0 || n2 - n1 != (sm89 ? 1u : 0u)) {
                            if (++path_errors <= 5) {
                                std::printf("PATH ERROR %s P=%d rows=%d visit=%d: fast launches %llu (reference mode), %llu (fast mode)\n",
                                            kKind[kind], P, rows, visit, static_cast<unsigned long long>(n1 - n0),
                                            static_cast<unsigned long long>(n2 - n1));
                            }
                        }
                        if (sm89) ++fast_cases;
                        size_t f0 = 0, f1 = 0, f2 = 0;
                        const size_t d0 = diff_count(a.po, b.po, &f0);
                        const size_t d1 = diff_count(a.pml, b.pml, &f1);
                        const size_t d2 = diff_count(a.out, b.out, &f2);
                        ++cases;
                        for (size_t i = 0; i < static_cast<size_t>(rows) * H * kAttnMaxSplits; ++i) {
                            float l;
                            std::memcpy(&l, &a.pml[2 * i + 1], 4);
                            if (l > 0.0f) ++rows_with_weight;
                        }
                        if (d0 + d1 + d2) {
                            ++bad_cases;
                            ++bad_here;
                            bad_words += d0 + d1 + d2;
                            if (bad_cases <= 20) {
                                std::printf("MISMATCH big mode=%d visit=%d %s P=%d rows=%d rel=%d: part_o %zu part_ml %zu out %zu\n",
                                            mode, visit, kKind[kind], P, rows, use_rel ? 1 : 0, d0, d1, d2);
                            }
                        }
                    }
                }
                std::printf("big mode=%d visit=%d P=%d: keys at slab offset >= 2^31: %zu of %d, mismatching cases %zu\n", mode,
                            visit, P, high, P + 1, bad_here);
            }
            std::fflush(stdout);
        }
    }
    set_attn_global_fast_override(-1);
    std::printf("attn_global_fast big-slab bit-identity: %zu cases (%zu fast kernel against reference), %zu mismatching cases, "
                "%zu mismatching words, %zu kernel path errors, %zu weighted split entries\n",
                cases, fast_cases, bad_cases, bad_words, path_errors, rows_with_weight);
    if (rows_with_weight == 0 || (sm89 && fast_cases == 0)) {
        std::printf("FAIL: nothing was compared\n");
        return 1;
    }
    const bool bad = bad_cases != 0 || path_errors != 0;
    std::printf(bad ? "FAIL\n" : "PASS\n");
    return bad ? 1 : 0;
}

int run_bench(int visits, int only_rows, int only_ctx) {
    Ctx c;
    c.init((only_ctx > 0 ? only_ctx : 299000) + MAXR + 16, visits, 4060);   // --ctx P: memory for P keys only
    c.fill_kv(1, 77);
    c.fill_inputs(77);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::printf("slab stride %d visits, KV bytes per call = P * %zu\n", visits, TOK);
    std::printf("%-12s %7s %4s | %9s %8s | %9s %8s | %6s\n", "kind", "P", "rows", "ref ms", "GB/s", "fast ms", "GB/s", "x");
    for (int kind = 0; kind < 2; ++kind) {
        for (int rows : {1, 2, 4, 8}) {
            if (kind == 0 && rows != 1) continue;
            if (only_rows > 0 && rows != only_rows) continue;
            for (int P : {8192, 75000, 150000, 299000}) {
                if (only_ctx > 0 && P != only_ctx) continue;
                c.set_meta(P);
                double ms[2] = {0.0, 0.0};
                for (int fast = 0; fast < 2; ++fast) {
                    set_attn_global_fast_override(fast);
                    for (int i = 0; i < 3; ++i) c.launch(kind, P, rows, true);
                    CK(cudaDeviceSynchronize());
                    const int it = 40;
                    double best = 1e30;
                    for (int rep = 0; rep < 3; ++rep) {
                        CK(cudaEventRecord(e0));
                        for (int i = 0; i < it; ++i) c.launch(kind, P, rows, true);
                        CK(cudaEventRecord(e1));
                        CK(cudaEventSynchronize(e1));
                        float t = 0.0f;
                        CK(cudaEventElapsedTime(&t, e0, e1));
                        best = std::min(best, static_cast<double>(t) / it);
                    }
                    ms[fast] = best;
                }
                const double bytes = static_cast<double>(P) * TOK;
                std::printf("%-12s %7d %4d | %9.3f %8.1f | %9.3f %8.1f | %6.2f\n", kKind[kind], P, rows, ms[0],
                            bytes / ms[0] / 1e6, ms[1], bytes / ms[1] / 1e6, ms[0] / ms[1]);
                std::fflush(stdout);
            }
        }
    }
    set_attn_global_fast_override(-1);
    return 0;
}


// =============================================================================
// Tensor-core verify kernel (INK4060_ATTN_TC_DECODE, off by default): its bits differ from the reference kernels,
// so it is compared with a double-precision CPU reference within a stated tolerance, and its invariants (causal
// mask, row and stream independence, determinism, routing) are checked bit for bit.
// =============================================================================
const double kInfD = std::numeric_limits<double>::infinity();

float h_bf(uint16_t u) {
    const uint32_t b = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

// float -> BF16 round to nearest even -> float (finite values)
float h_bf_round(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&f, &b, 4);
    return f;
}

float h_e4m3(uint32_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    return e ? std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7) : static_cast<float>(m) * 0.001953125f;
}

double h_rot_sign(int d) { return ((static_cast<uint32_t>(d) * 0x9E3779B1u) & 0x80000000u) ? -1.0 : 1.0; }

// y = r * H x with the float constant r of the kernels (H = Sylvester Hadamard matrix of order 128)
void h_wht128(double* x) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int j = 0; j < 128; ++j) {
            if ((j & h) == 0) {
                const double a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    for (int j = 0; j < 128; ++j) x[j] *= static_cast<double>(0.08838834764831845f);
}

__global__ void tau_probe_kernel(float* out, int pos0, int rows, float floor_pos, float alpha) {
    const int r = static_cast<int>(threadIdx.x);
    if (r < rows) out[r] = 1.0f + alpha * logf(fmaxf(static_cast<float>(pos0 + r + 1) / floor_pos, 1.0f));
}

__global__ void copy_q_from_k_kernel(__nv_bfloat16* q, const __nv_bfloat16* k, int rows) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(rows) * H * 128) return;
    const int d = static_cast<int>(i % 128), h = static_cast<int>((i / 128) % H), r = static_cast<int>(i / (128 * H));
    q[i] = k[(static_cast<size_t>(r) * KVH + h / 3) * 128 + d];
}

struct HostIn {
    std::vector<uint16_t> q, qs, rel, sink, gate;
    std::vector<uint8_t> slab;
};

void host_inputs(const Ctx& c, HostIn& h, bool with_slab) {
    h.q.resize(c.n_q);
    h.qs.resize(static_cast<size_t>(H) * 128);
    h.rel.resize(static_cast<size_t>(BUFR) * H * REXT);
    h.sink.resize(static_cast<size_t>(BUFR) * H);
    h.gate.resize(c.n_q);
    CK(cudaMemcpy(h.q.data(), c.q, h.q.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.qs.data(), c.qs, h.qs.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.rel.data(), c.rel, h.rel.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.sink.data(), c.sink, h.sink.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.gate.data(), c.gate, h.gate.size() * 2, cudaMemcpyDeviceToHost));
    if (with_slab) {
        h.slab.resize(c.slab_bytes);
        CK(cudaMemcpy(h.slab.data(), c.slab, c.slab_bytes, cudaMemcpyDeviceToHost));
    }
}

// Per (row, head): y = attention output before the gate (128 dims), out = y * sigmoid(gate), M = max key score,
// lse = log of the sum of exp(score) over the keys, vn = sqrt of the attention-weighted mean of |v|^2 (the scale
// of the attended values: |y| <= vn).
struct Ref {
    std::vector<double> y, out, M, lse, vn, top, neff;
    double top_med = 0.0, top_max = 0.0, neff_med = 0.0, neff_min = 0.0;
    void resize(int rows) {
        top.assign(static_cast<size_t>(rows) * H, 0.0);
        neff.assign(static_cast<size_t>(rows) * H, 0.0);
        y.assign(static_cast<size_t>(rows) * H * 128, 0.0);
        out.assign(static_cast<size_t>(rows) * H * 128, 0.0);
        M.assign(static_cast<size_t>(rows) * H, 0.0);
        lse.assign(static_cast<size_t>(rows) * H, 0.0);
        vn.assign(static_cast<size_t>(rows) * H, 0.0);
    }
};

// Double-precision reference of launch_attn_k8v4_global_verify_split (k3v3 code) for the rows row_off ..
// row_off + rows - 1 of the input buffers at the positions P .. P + rows - 1. The Q vector is prepared with the
// float operations of the kernels (same bits); tau[r] comes from the device (tau_probe_kernel). The rest is
// double: scores in the rotated domain, softmax over the keys 0..pos and the sink, V sum, inverse rotation.
void cpu_ref(const Ctx& c, const HostIn& hi, int P, int rows, int row_off, bool use_rel, const std::vector<float>& tau, Ref& ref) {
    ref.resize(rows);
    const int nkeys = P + rows;
    const double attn_scale = static_cast<double>(static_cast<float>(1.0 / std::sqrt(128.0)));
    auto work = [&](int kvh) {
        std::vector<float> K(static_cast<size_t>(nkeys) * 128), V(static_cast<size_t>(nkeys) * 128);
        std::vector<double> v2(nkeys), s(nkeys);
        for (int kp = 0; kp < nkeys; ++kp) {
            const uint8_t* tok = hi.slab.data() + (static_cast<size_t>(c.h_bt[kp >> 4]) * c.visits + c.visit) * 16 * TOK +
                                 static_cast<size_t>(kp & 15) * TOK;
            double vv = 0.0;
            for (int l = 0; l < 32; ++l) {
                const float ksc = h_e4m3(tok[KVH * 96 + kvh * 4 + (l >> 3)]);
                const float vsc = h_e4m3(tok[KVH * 100 + kvh * 4 + (l >> 3)]);
                const uint32_t klo = tok[kvh * 32 + l], khi = (tok[KVH * 32 + kvh * 16 + (l >> 1)] >> ((l & 1) * 4)) & 15u;
                const uint32_t vlo = tok[KVH * 48 + kvh * 32 + l], vhi = (tok[KVH * 80 + kvh * 16 + (l >> 1)] >> ((l & 1) * 4)) & 15u;
                for (int i = 0; i < 4; ++i) {
                    const float kc = static_cast<float>(((klo >> (2 * i)) & 3u) | (((khi >> i) & 1u) << 2));
                    const float vc = static_cast<float>(((vlo >> (2 * i)) & 3u) | (((vhi >> i) & 1u) << 2));
                    K[static_cast<size_t>(kp) * 128 + l * 4 + i] = (kc - 3.5f) * ksc;
                    const float vf = (vc - 3.5f) * vsc;
                    V[static_cast<size_t>(kp) * 128 + l * 4 + i] = vf;
                    vv += static_cast<double>(vf) * vf;
                }
            }
            v2[kp] = vv;
        }
        for (int r = 0; r < rows; ++r) {
            const int pos = P + r;
            for (int g3 = 0; g3 < 3; ++g3) {
                const int h = kvh * 3 + g3;
                const size_t qoff = (static_cast<size_t>(row_off + r) * H + h) * 128;
                float qv[128], ss[32];
                for (int l = 0; l < 32; ++l) {
                    float a = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        qv[l * 4 + i] = h_bf(hi.q[qoff + l * 4 + i]) * h_bf(hi.qs[static_cast<size_t>(h) * 128 + l * 4 + i]);
                        a = std::fmaf(qv[l * 4 + i], qv[l * 4 + i], a);
                    }
                    ss[l] = a;
                }
                for (int o = 16; o > 0; o >>= 1) {   // warp_sum
                    float nx[32];
                    for (int l = 0; l < 32; ++l) nx[l] = ss[l] + ss[l ^ o];
                    std::memcpy(ss, nx, sizeof(ss));
                }
                const float q_fac = std::fmin(c.qk_clip / (std::sqrt(ss[0]) + 1e-6f), 1.0f);
                double qr[128];
                for (int d = 0; d < 128; ++d) {
                    const float qc = h_bf_round(qv[d] * q_fac);
                    qr[d] = static_cast<double>(h_bf_round(qc * tau[r])) * h_rot_sign(d);
                }
                h_wht128(qr);
                const size_t rh = static_cast<size_t>(row_off + r) * H + h;
                double mx = -kInfD;
                for (int kp = 0; kp <= pos; ++kp) {
                    const float* kr = &K[static_cast<size_t>(kp) * 128];
                    double dot = 0.0;
                    for (int d = 0; d < 128; ++d) dot += qr[d] * kr[d];
                    double sc = dot * attn_scale;
                    const int dist = pos - kp;
                    if (use_rel && dist < REXT) sc += h_bf(hi.rel[rh * REXT + dist]);
                    s[kp] = sc;
                    mx = std::max(mx, sc);
                }
                double L = 0.0, L2 = 0.0, vnw = 0.0, o[128];
                for (int d = 0; d < 128; ++d) o[d] = 0.0;
                for (int kp = 0; kp <= pos; ++kp) {
                    const double w = std::exp(s[kp] - mx);
                    const float* vr = &V[static_cast<size_t>(kp) * 128];
                    L += w;
                    L2 += w * w;
                    vnw += w * v2[kp];
                    for (int d = 0; d < 128; ++d) o[d] += w * vr[d];
                }
                const double sk = h_bf(hi.sink[rh]);
                const double denom = L + std::exp(sk - mx);
                h_wht128(o);
                const size_t oo = (static_cast<size_t>(r) * H + h) * 128;
                for (int d = 0; d < 128; ++d) {
                    const double y = o[d] * h_rot_sign(d) / denom;
                    const double gv = h_bf(hi.gate[qoff + d]);
                    ref.y[oo + d] = y;
                    ref.out[oo + d] = y * (1.0 / (1.0 + std::exp(-gv)));
                }
                ref.M[static_cast<size_t>(r) * H + h] = mx;
                ref.lse[static_cast<size_t>(r) * H + h] = mx + std::log(L);
                ref.vn[static_cast<size_t>(r) * H + h] = std::sqrt(vnw / denom);
                ref.top[static_cast<size_t>(r) * H + h] = 1.0 / L;          // weight of the strongest key among the keys
                ref.neff[static_cast<size_t>(r) * H + h] = L * L / L2;
            }
        }
    };
    std::vector<std::thread> th;
    for (int kvh = 0; kvh < KVH; ++kvh) th.emplace_back(work, kvh);
    for (auto& t : th) t.join();
    std::vector<double> a = ref.top, b = ref.neff;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    ref.top_med = a[a.size() / 2];
    ref.top_max = a.back();
    ref.neff_med = b[b.size() / 2];
    ref.neff_min = b.front();
}

std::vector<float> probe_tau(const Ctx& c, int P, int rows) {
    std::vector<float> tau(rows);
    float* d = dalloc<float>(rows);
    tau_probe_kernel<<<1, 32>>>(d, P, rows, c.floor_pos, c.alpha);
    CK(cudaMemcpy(tau.data(), d, rows * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaFree(d));
    return tau;
}

// Result of one or more launches for consecutive rows, in double: y, M, lse from part_o / part_ml (merged on the
// host in double, with the sink), and the BF16 output of the merge kernel. has_y is false for the prefill kernels.
struct Res {
    std::vector<double> y, out, M, lse;
    bool has_y = true;
    void resize(int rows) {
        y.assign(static_cast<size_t>(rows) * H * 128, 0.0);
        out.assign(static_cast<size_t>(rows) * H * 128, 0.0);
        M.assign(static_cast<size_t>(rows) * H, 0.0);
        lse.assign(static_cast<size_t>(rows) * H, 0.0);
    }
};

// Host merge of the split entries of rows 0..rows-1 of a snapshot (unused entries must be zero) into res rows
// dst_row.. ; in_row = row of the sink in the input buffers.
void host_merge(const Snap& s, const HostIn& hi, int rows, int in_row, int dst_row, Res& res) {
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < H; ++h) {
            const size_t base = (static_cast<size_t>(r) * H + h) * kAttnMaxSplits;
            const double sk = h_bf(hi.sink[static_cast<size_t>(in_row + r) * H + h]);
            double mk = -kInfD;
            float mlv[kAttnMaxSplits][2];
            for (int sp = 0; sp < kAttnMaxSplits; ++sp) {
                std::memcpy(mlv[sp], &s.pml[(base + sp) * 2], 8);
                if (mlv[sp][1] > 0.0f) mk = std::max(mk, static_cast<double>(mlv[sp][0]));
            }
            const double mf = std::max(mk, sk);
            double L = 0.0, o[128];
            for (int d = 0; d < 128; ++d) o[d] = 0.0;
            for (int sp = 0; sp < kAttnMaxSplits; ++sp) {
                if (!(mlv[sp][1] > 0.0f)) continue;
                const double w = std::exp(static_cast<double>(mlv[sp][0]) - mf);
                L += static_cast<double>(mlv[sp][1]) * w;
                for (int d = 0; d < 128; ++d) {
                    float f;
                    std::memcpy(&f, &s.po[(base + sp) * 128 + d], 4);
                    o[d] += static_cast<double>(f) * w;
                }
            }
            const double denom = L + std::exp(sk - mf);
            const size_t oo = (static_cast<size_t>(dst_row + r) * H + h) * 128;
            for (int d = 0; d < 128; ++d) {
                res.y[oo + d] = o[d] / denom;
                res.out[oo + d] = h_bf(s.out[(static_cast<size_t>(r) * H + h) * 128 + d]);
            }
            res.M[static_cast<size_t>(dst_row + r) * H + h] = mk;
            res.lse[static_cast<size_t>(dst_row + r) * H + h] = (L > 0.0) ? mf + std::log(L) : -kInfD;
        }
    }
}

// One launch with zeroed partial buffers. fast: 0 = reference kernels, 1 = fast kernels; tc = tensor-core
// selection (0 = off). kind 0 = single-token decode step (rows must be 1, position from d_meta), 1 = verify with
// the position from d_meta, 2 = verify with host pos0. Rows in_row.. of the inputs, outputs at row 0.
void run_tc_snap(Ctx& c, int fast, int tc, int kind, int P, int rows, bool use_rel, int in_row, Snap& s) {
    CK(cudaMemset(c.po, 0, c.n_po * 4));
    CK(cudaMemset(c.pml, 0, c.n_pml * 8));
    CK(cudaMemset(c.out, 0, c.n_out * 2));
    set_attn_global_fast_override(fast);
    set_attn_tc_decode_override(tc);
    if (kind != 2) c.set_meta(P);
    c.launch(kind, P, rows, use_rel, in_row);
    CK(cudaDeviceSynchronize());
    set_attn_tc_decode_override(0);
    s.po.resize(c.n_po);
    s.pml.resize(c.n_pml * 2);
    s.out.resize(c.n_out);
    CK(cudaMemcpy(s.po.data(), c.po, c.n_po * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s.pml.data(), c.pml, c.n_pml * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s.out.data(), c.out, c.n_out * 2, cudaMemcpyDeviceToHost));
}

// Rows 0..n-1 (positions P..P+n-1) by verify launches of `per` rows each.
void collect_verify(Ctx& c, const HostIn& hi, int fast, int tc, int P, int n, int per, bool use_rel, Res& res) {
    res.resize(n);
    res.has_y = true;
    Snap s;
    for (int off = 0; off < n; off += per) {
        const int rows = std::min(per, n - off);
        run_tc_snap(c, fast, tc, 2, P + off, rows, use_rel, off, s);
        host_merge(s, hi, rows, off, off, res);
    }
}

// Rows 0..n-1 by launch_attn_k8v4_prefill with `per` rows per launch (per <= 8: fp32 kernel with one chain per
// row and un-rotated keys; per >= 9: the BF16 tensor-core prefill kernel). Only the BF16 output exists.
void collect_prefill(Ctx& c, int P, int n, int per, bool use_rel, Res& res) {
    res.resize(n);
    res.has_y = false;
    std::vector<uint16_t> out(c.n_q);
    for (int off = 0; off < n; off += per) {
        const int rows = std::min(per, n - off);
        CK(cudaMemset(c.out, 0, c.n_q * 2));
        launch_attn_k8v4_prefill(c.q + static_cast<size_t>(off) * H * 128, c.qs,
                                 use_rel ? c.rel + static_cast<size_t>(off) * H * REXT : nullptr,
                                 c.sink + static_cast<size_t>(off) * H, c.gate + static_cast<size_t>(off) * H * 128, c.slab,
                                 c.bt, nullptr, c.out, P + off, rows, 1, c.visit, c.visits, 0, H, KVH, REXT, c.qk_clip,
                                 c.floor_pos, c.alpha, nullptr, nullptr, 0, CODE, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(out.data(), c.out, c.n_q * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < static_cast<size_t>(rows) * H * 128; ++i) res.out[static_cast<size_t>(off) * H * 128 + i] = h_bf(out[i]);
    }
}

struct Stat {
    double mx = 0.0, sq = 0.0;
    size_t n = 0;
    void add(double x) {
        if (!(x == x)) x = kInfD;   // NaN counts as an infinite error
        mx = std::max(mx, x);
        sq += x * x;
        ++n;
    }
    double rms() const { return n ? std::sqrt(sq / n) : 0.0; }
};

// Deviation of a against b over n rows: per (row, head) |a - b|_2 / |b|_2 and |a - b|_2 / vn for y and for the
// BF16 output, and the absolute difference of the max logit and of the log-sum.
struct Dev {
    Stat y_rel, y_vn, out_rel, out_vn, dM, dlse;
    Stat dMn, dlsen;   // the same differences divided by max(1, |max logit of b|)
};
template <typename A, typename B>
void add_dev(Dev& dv, const A& a, const B& b, const std::vector<double>& vn, const std::vector<uint16_t>& gate, int gate_row0,
             int n, bool with_y) {
    for (int r = 0; r < n; ++r) {
        for (int h = 0; h < H; ++h) {
            const size_t rh = static_cast<size_t>(r) * H + h, oo = rh * 128;
            double dy = 0.0, ny = 0.0, dout = 0.0, nout = 0.0, gs = 0.0;
            for (int d = 0; d < 128; ++d) {
                if (with_y) {
                    dy += (a.y[oo + d] - b.y[oo + d]) * (a.y[oo + d] - b.y[oo + d]);
                    ny += b.y[oo + d] * b.y[oo + d];
                }
                dout += (a.out[oo + d] - b.out[oo + d]) * (a.out[oo + d] - b.out[oo + d]);
                nout += b.out[oo + d] * b.out[oo + d];
                const double sg = 1.0 / (1.0 + std::exp(-static_cast<double>(h_bf(gate[(static_cast<size_t>(gate_row0 + r) * H + h) * 128 + d]))));
                gs += sg * sg;
            }
            const double v = vn[rh];
            if (with_y) {
                dv.y_rel.add(ny > 0.0 ? std::sqrt(dy / ny) : (dy > 0.0 ? kInfD : 0.0));
                dv.y_vn.add(v > 0.0 ? std::sqrt(dy) / v : (dy > 0.0 ? kInfD : 0.0));
                dv.dM.add(std::fabs(a.M[rh] - b.M[rh]));
                dv.dlse.add(std::fabs(a.lse[rh] - b.lse[rh]));
                const double sn = std::max(1.0, std::fabs(b.M[rh]));
                dv.dMn.add(std::fabs(a.M[rh] - b.M[rh]) / sn);
                dv.dlsen.add(std::fabs(a.lse[rh] - b.lse[rh]) / sn);
            }
            dv.out_rel.add(nout > 0.0 ? std::sqrt(dout / nout) : (dout > 0.0 ? kInfD : 0.0));
            // the output is y * sigmoid(gate): scale vn by the rms of the gate factor
            const double vg = v * std::sqrt(gs / 128.0);
            dv.out_vn.add(vg > 0.0 ? std::sqrt(dout) / vg : (dout > 0.0 ? kInfD : 0.0));
        }
    }
}

// Tolerances of the tensor-core kernel against the double reference, per selection value (index v >> 1):
// kTcTolY: |y - y_ref|_2 / vn per (row, head); kTcTolS: error of the max logit and of the log-sum, divided by
// max(1, |max logit|). Selection 1 rounds Q and P to BF16 (relative step 2^-8 per element); a BF16 pair keeps 16
// bits. The BF16 output of the merge kernel is checked with 2 * kTcTolY + 0.012 (its own rounding step).
// Largest values of the suite on sm_89: y 6.7e-3, 9.2e-4, 6.6e-3, 1.4e-5; logit / log-sum 1.0e-2, 1.4e-3, 1.0e-2, 1.6e-5;
// fp32 reference kernel 4.6e-6 (1.2e-5 with the 75K context of --full). The tolerances are about 4 times these values.
constexpr double kTcTolY[4] = {3e-2, 4e-3, 3e-2, 6e-5};
constexpr double kTcTolS[4] = {4e-2, 6e-3, 4e-2, 6e-5};
constexpr double kTcTolRef = 5e-5;   // the fp32 reference kernel against the double reference

bool same_bits(const Snap& a, const Snap& b, int rows_a0, int rows_b0, int rows) {
    const size_t wpo = static_cast<size_t>(H) * kAttnMaxSplits * 128, wml = static_cast<size_t>(H) * kAttnMaxSplits * 2,
                 wout = static_cast<size_t>(H) * 128;
    return std::memcmp(&a.po[rows_a0 * wpo], &b.po[rows_b0 * wpo], rows * wpo * 4) == 0 &&
           std::memcmp(&a.pml[rows_a0 * wml], &b.pml[rows_b0 * wml], rows * wml * 4) == 0 &&
           std::memcmp(&a.out[rows_a0 * wout], &b.out[rows_b0 * wout], rows * wout * 2) == 0;
}

bool load_dump(const std::string& path, Ctx& c, HostIn& hi, AttnDumpData& d);
size_t dump_out_diff(Ctx& c, const AttnDumpData& d);

// CUDA graph capture of the tensor-core launches, as the verify rounds and the decode step of the engine do it.
// Shapes: verify with 4 rows (fused rounds), with 6 and 8 rows (single-stream rounds, the kernel with two mma row
// tiles) and the single-token decode step. For each selection the FIRST launch of each of its two kernel
// instances in this process is inside a capture, so the shared-memory attribute is set during a capture; the first
// launch of the 1-tile instance is a decode step for the selections 3 and 5 and a 4-row verify launch for 7 and 1.
// Checks per shape: the capture takes the tensor-core path (the tensor-core counter moves by one, the fp32 fast
// counter does not move, a replay does not count), a replay gives the bits of an eager launch of the same
// selection, a replay reads the position from d_meta (the argument struct is captured by value), and the bits are
// not those of the fp32 path. Must run before any other tensor-core launch of the process.
int run_tc_graph() {
    if (!device_is_sm89()) {
        std::printf("tc-graph: this device is not compute capability 8.9, the tensor-core verify kernel is not used\nPASS\n");
        return 0;
    }
    size_t errors = 0;
    auto fail = [&](const char* what, int a = 0) {
        if (++errors <= 30) std::printf("TC GRAPH ERROR %s (selection * 100 + kind * 10 + rows = %d)\n", what, a);
    };
    Ctx c;
    c.init(6000 + BUFR + 16, 2, 4063);
    c.fill_kv(1, 9101);
    c.fill_inputs(9101);
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    Snap g1, g2, e1, e2, f1;
    auto grab = [&](Snap& s) {
        s.po.resize(c.n_po);
        s.pml.resize(c.n_pml * 2);
        s.out.resize(c.n_out);
        CK(cudaMemcpy(s.po.data(), c.po, c.n_po * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.pml.data(), c.pml, c.n_pml * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.out.data(), c.out, c.n_out * 2, cudaMemcpyDeviceToHost));
    };
    auto replay = [&](cudaGraphExec_t exec, int P, Snap& s) {
        CK(cudaMemset(c.po, 0, c.n_po * 4));
        CK(cudaMemset(c.pml, 0, c.n_pml * 8));
        CK(cudaMemset(c.out, 0, c.n_out * 2));
        c.set_meta(P);
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        grab(s);
    };
    const int P1 = 3000, P2 = 5003;
    struct Shape { int kind, rows; };
    size_t cases = 0;
    // n-tile masks: the default, 0 (row-tile kernels only) and 7 (n-tile kernel for all row classes). In the first
    // two passes the eager launches use the mask of the capture, so the first launch of each kernel instance of
    // the two families is inside a capture. In the last pass the eager launches use the row-tile kernels: a
    // captured graph keeps its kernel, and both families give the same bits.
    for (int nmask : {-1, 0, 7}) {
    set_attn_tc_ntile_override(nmask);
    const int eff_mask = attn_tc_ntile_mask();
    for (int tc : {7, 1, 3, 5}) {
        const bool decode_first = tc == 3 || tc == 5;
        const Shape shapes[4] = {decode_first ? Shape{0, 1} : Shape{1, 4}, {1, 8}, decode_first ? Shape{1, 4} : Shape{0, 1}, {1, 6}};
        for (const Shape& sh : shapes) {
            const int kind = sh.kind, rows = sh.rows, id = tc * 100 + kind * 10 + rows;
            const size_t out_words = static_cast<size_t>(rows) * H * 128;
            set_attn_global_fast_override(1);
            set_attn_tc_decode_override(tc);
            c.set_meta(P1);
            const uint64_t n0 = attn_tc_decode_launches(), f0 = attn_global_fast_launches(), x0 = attn_tc_ntile_launches();
            const int row_bit = rows > kAttnTcTileRows ? 1 : rows <= 2 ? 2 : 4;
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            c.launch(kind, P1, rows, true, 0, st);
            CK(cudaStreamEndCapture(st, &graph));
            if (attn_tc_decode_launches() != n0 + 1) fail("the capture did not take the tensor-core path", id);
            if (attn_global_fast_launches() != f0) fail("the capture counted an fp32 fast launch", id);
            if (attn_tc_ntile_launches() != x0 + ((eff_mask & row_bit) ? 1u : 0u)) fail("n-tile launch counter of the capture", id);
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            set_attn_tc_decode_override(0);   // a captured graph keeps the selection of its capture
            replay(exec, P1, g1);
            replay(exec, P2, g2);
            if (attn_tc_decode_launches() != n0 + 1) fail("a graph replay moved the launch counter", id);
            set_attn_tc_ntile_override(nmask == 7 ? 0 : nmask);
            run_tc_snap(c, 1, tc, kind, P1, rows, true, 0, e1);
            run_tc_snap(c, 1, tc, kind, P2, rows, true, 0, e2);
            set_attn_tc_ntile_override(nmask);
            run_tc_snap(c, 1, 0, kind, P1, rows, true, 0, f1);
            if (!same_bits(g1, e1, 0, 0, MAXR)) fail("graph replay differs from the eager launch", id);
            if (!same_bits(g2, e2, 0, 0, MAXR)) fail("graph replay at the second position differs from the eager launch", id);
            if (std::memcmp(g1.out.data(), g2.out.data(), out_words * 2) == 0) fail("the replay did not read the position from d_meta", id);
            if (std::memcmp(g1.out.data(), f1.out.data(), out_words * 2) == 0) fail("the graph holds the fp32 bits", id);
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
            cases += 4;
        }
    }
    }
    set_attn_tc_ntile_override(-1);
    set_attn_tc_decode_override(0);
    set_attn_global_fast_override(-1);
    CK(cudaStreamDestroy(st));
    c.release();
    std::printf("tc-graph: %zu checks, %zu errors (verify with 4, 6, 8 rows and the decode step; n-tile masks default, 0, 7; "
                "first launch of each kernel instance inside a graph capture; eager launches by the other kernel family)\n",
                cases, errors);
    std::printf(errors ? "FAIL\n" : "PASS\n");
    return errors ? 1 : 0;
}

// ntile_mask: the n-tile selection of the pass (-1 = environment / default). with_accuracy = false skips section 2
// (the double reference): the n-tile kernel has the bits of the row-tile kernels, which run_tc_ntile compares.
int run_tc_suite(bool full, int ntile_mask = -1, bool with_accuracy = true) {
    if (!device_is_sm89()) {
        std::printf("tc: this device is not compute capability 8.9, the tensor-core verify kernel is not used\nPASS\n");
        return 0;
    }
    set_attn_tc_ntile_override(ntile_mask);
    std::printf("tc suite: n-tile mask %d%s\n", attn_tc_ntile_mask(), with_accuracy ? "" : ", invariants only");
    size_t errors = 0;
    auto fail = [&](const char* what, int a = 0, int b = 0, int cc = 0) {
        if (++errors <= 30) std::printf("TC ERROR %s (%d, %d, %d)\n", what, a, b, cc);
    };
    Ctx c;
    const int kMaxP = full ? 75000 : 20000;   // --full: one long context (140 tiles per chain, about 125 MB of VRAM)
    c.init(kMaxP + BUFR + 16, 2, 4062);
    HostIn hi;
    Snap a, b, r0;
    Ref ref;
    Res res;

    // ---- 1. Routing: default (on, 7), master switch, fast switch off, every row count and the decode step ----
    c.fill_kv(1, 9001);
    c.fill_inputs(9001);
    {
        const int P = 5000;
        const char* e = std::getenv("INK4060_ATTN_TC_DECODE");
        // On by default with the value 7; a number in the variable replaces it (0 or text that is not a number = off).
        if (kAttnTcDecodeDefault != 7 || attn_tc_decode_from_text(nullptr) != 7 || attn_tc_decode_from_text("0") != 0 ||
            attn_tc_decode_from_text("1") != 1 || attn_tc_decode_from_text("off") != 0)
            fail("value of the INK4060_ATTN_TC_DECODE text", attn_tc_decode_from_text(nullptr));
        const int env = attn_tc_decode_from_text(e);
        set_attn_tc_decode_override(-1);
        if (attn_tc_decode_mode() != ((env > 0 && (env & 1)) ? (env & 7) : 0)) fail("environment default of the selection", attn_tc_decode_mode());
        set_attn_tc_decode_override(-3);   // a negative value other than -1 is "environment" too
        if (attn_tc_decode_mode() != ((env > 0 && (env & 1)) ? (env & 7) : 0)) fail("negative override", attn_tc_decode_mode());
        set_attn_tc_decode_override(0);
        run_tc_snap(c, 0, 0, 1, P, 4, true, 0, r0);
        const uint64_t n0 = attn_tc_decode_launches();
        run_tc_snap(c, 1, 0, 1, P, 4, true, 0, a);      // selection 0: the fast fp32 kernel, reference bits
        if (attn_tc_decode_launches() != n0 || !same_bits(a, r0, 0, 0, MAXR)) fail("selection 0 is not the bit-identical path");
        run_tc_snap(c, 1, 2, 1, P, 4, true, 0, a);      // even value: off
        if (attn_tc_decode_launches() != n0 || !same_bits(a, r0, 0, 0, MAXR)) fail("even selection value is not off");
        set_reference_kernels_override(1);
        run_tc_snap(c, 1, 7, 1, P, 4, true, 0, a);      // master switch wins
        set_reference_kernels_override(-1);
        if (attn_tc_decode_launches() != n0 || !same_bits(a, r0, 0, 0, MAXR)) fail("master switch does not force the reference");
        run_tc_snap(c, 0, 7, 1, P, 4, true, 0, a);      // INK4060_ATTN_FAST=0 wins
        if (attn_tc_decode_launches() != n0 || !same_bits(a, r0, 0, 0, MAXR)) fail("fast switch off does not force the reference");
        static_assert(kAttnTcMaxRows == MAXR && kAttnTcTileRows == 5, "the suite covers 1..8 rows, two kernels");
        // Every shape (rows 0 = the single-token decode step): off, even value, master switch and fast switch off
        // give the reference bits and no tensor-core launch. On: one tensor-core launch, no fp32 fast launch, and
        // other output bits.
        for (int rows = 0; rows <= MAXR; ++rows) {
            const int kind = rows == 0 ? 0 : 1 + (rows & 1), nr = std::max(rows, 1);
            run_tc_snap(c, 0, 0, kind, P, nr, true, 0, r0);
            const uint64_t n3 = attn_tc_decode_launches();
            run_tc_snap(c, 1, 0, kind, P, nr, true, 0, a);
            if (attn_tc_decode_launches() != n3 || !same_bits(a, r0, 0, 0, MAXR)) fail("selection 0 is not the bit-identical path", rows);
            run_tc_snap(c, 1, 6, kind, P, nr, true, 0, a);
            if (attn_tc_decode_launches() != n3 || !same_bits(a, r0, 0, 0, MAXR)) fail("even selection value is not off", rows);
            set_reference_kernels_override(1);
            run_tc_snap(c, 1, 7, kind, P, nr, true, 0, a);
            set_reference_kernels_override(-1);
            if (attn_tc_decode_launches() != n3 || !same_bits(a, r0, 0, 0, MAXR)) fail("master switch does not force the reference", rows);
            run_tc_snap(c, 0, 7, kind, P, nr, true, 0, a);
            if (attn_tc_decode_launches() != n3 || !same_bits(a, r0, 0, 0, MAXR)) fail("fast switch off does not force the reference", rows);
            for (int v : {1, 3, 5, 7, 9}) {
                const uint64_t n1 = attn_tc_decode_launches(), f1 = attn_global_fast_launches();
                run_tc_snap(c, 1, v, kind, P, nr, true, 0, a);
                if (attn_tc_decode_launches() != n1 + 1) fail("launch counter", v, rows);
                if (attn_global_fast_launches() != f1) fail("an fp32 fast launch was counted with the selection on", v, rows);
                if (std::memcmp(a.out.data(), r0.out.data(), static_cast<size_t>(nr) * H * 128 * 2) == 0) fail("the selection gives the fp32 bits", v, rows);
            }
        }
        // fused launcher: refuses when off, with a bad stream count and with a row count above the limit
        AttnTcVerifyArgs ta{};
        AttnTcVerifyOut to[4];
        for (int s = 0; s < 4; ++s) {
            ta.s[s] = AttnTcVerifyStream{c.q, c.rel, c.bt, c.po, c.pml, nullptr, P, 4};
            to[s] = AttnTcVerifyOut{c.sink, c.gate, c.out};
        }
        auto fused = [&](int ns) {
            return launch_attn_k3v3_global_verify_tc_multi(ta, to, ns, c.qs, c.slab, c.visit, c.visits, H, KVH, REXT, QK_CLIP,
                                                           FLOOR_POS, ALPHA, nullptr, nullptr, CODE);
        };
        const uint64_t n2 = attn_tc_decode_launches();
        set_attn_global_fast_override(1);
        set_attn_tc_decode_override(0);
        if (fused(1)) fail("fused launcher ran with the selection off");
        set_attn_tc_decode_override(1);
        if (fused(0) || fused(5)) fail("fused launcher ran with a bad stream count");
        ta.s[0].rows = kAttnTcMaxRows + 1;
        if (fused(1)) fail("fused launcher ran with a row count above the limit");
        ta.s[0].rows = 0;
        if (fused(1)) fail("fused launcher ran with no rows");
        if (launch_attn_k3v3_global_verify_tc_multi(ta, to, 1, c.qs, c.slab, c.visit, c.visits, H, KVH, REXT, QK_CLIP,
                                                    FLOOR_POS, ALPHA, nullptr, c.slab, CODE)) {
            fail("fused launcher ran with a host slab");
        }
        CK(cudaDeviceSynchronize());
        set_attn_tc_decode_override(0);
        if (attn_tc_decode_launches() != n2) fail("refused fused launches were counted");
    }

    // ---- 2. Accuracy against the double reference ----
    Dev worst[4], ref_worst;
    size_t acc_cases = 0, dec_cases = 0, wide_cases = 0;   // decode-step shapes and 6..8-row shapes (each with 4 selections)
    std::vector<int> Ps = {0, 1, 2, 14, 15, 16, 17, 31, 32, 33, 127, 300, 1023, 1024, 1040, 2047, 4097, 12345, 19999};
    if (full) Ps.push_back(74999);
    if (!with_accuracy) Ps.clear();
    for (int mode : {1, 3}) {
        for (int seed = 1; seed <= 2; ++seed) {
            c.fill_kv(mode, 9100 + mode * 10 + seed);
            c.fill_inputs(9100 + mode * 10 + seed);
            host_inputs(c, hi, true);
            for (int P : Ps) {
                for (int rows = 1; rows <= kAttnTcMaxRows; ++rows) {
                    if (P > 2047 && rows != 1 && rows != 4 && rows < 6) continue;
                    const bool use_rel = !(seed == 2 && (P & 1));
                    // 1 row: the single-token decode step (kind 0) in half of the cases
                    const int kind = (rows == 1 && ((P + seed) & 2)) ? 0 : 1 + ((P + rows + seed) & 1);
                    if (kind == 0) ++dec_cases;
                    if (rows > kAttnTcTileRows) ++wide_cases;
                    const int in_row = (P + seed) % (BUFR - kAttnTcMaxRows + 1);
                    const std::vector<float> tau = probe_tau(c, P, rows);
                    cpu_ref(c, hi, P, rows, in_row, use_rel, tau, ref);
                    for (int v : {1, 3, 5, 7}) {
                        const uint64_t n1 = attn_tc_decode_launches();
                        run_tc_snap(c, 1, v, kind, P, rows, use_rel, in_row, a);
                        if (attn_tc_decode_launches() != n1 + 1) fail("accuracy case did not use the tensor-core kernel", P, rows, v);
                        res.resize(rows);
                        host_merge(a, hi, rows, in_row, 0, res);
                        Dev dv;
                        add_dev(dv, res, ref, ref.vn, hi.gate, in_row, rows, true);
                        const double ty = kTcTolY[v >> 1], ts = kTcTolS[v >> 1];
                        if (!(dv.y_vn.mx <= ty) || !(dv.dMn.mx <= ts) || !(dv.dlsen.mx <= ts) || !(dv.out_vn.mx <= 2.0 * ty + 0.012)) {
                            fail("accuracy", P, rows, v);
                            if (errors <= 30) {
                                std::printf("  mode=%d seed=%d P=%d rows=%d sel=%d rel=%d kind=%d: y/vn %.3g (tol %.3g) dM %.3g dlse %.3g (tol %.3g) out/vn %.3g\n",
                                            mode, seed, P, rows, v, use_rel ? 1 : 0, kind, dv.y_vn.mx, ty, dv.dMn.mx, dv.dlsen.mx, ts, dv.out_vn.mx);
                            }
                        }
                        Dev& w = worst[v >> 1];
                        w.y_vn.mx = std::max(w.y_vn.mx, dv.y_vn.mx);
                        w.dMn.mx = std::max(w.dMn.mx, dv.dMn.mx);
                        w.dlsen.mx = std::max(w.dlsen.mx, dv.dlsen.mx);
                        w.out_vn.mx = std::max(w.out_vn.mx, dv.out_vn.mx);
                        ++acc_cases;
                    }
                    // the reference kernel against the same double reference: checks the CPU reference itself
                    if (rows == 4 || P < 64) {
                        run_tc_snap(c, 0, 0, kind, P, rows, use_rel, in_row, a);
                        res.resize(rows);
                        host_merge(a, hi, rows, in_row, 0, res);
                        Dev dv;
                        add_dev(dv, res, ref, ref.vn, hi.gate, in_row, rows, true);
                        if (!(dv.y_vn.mx <= kTcTolRef) || !(dv.dMn.mx <= kTcTolRef) || !(dv.dlsen.mx <= kTcTolRef)) {
                            fail("the reference kernel does not agree with the CPU reference", P, rows, mode);
                            if (errors <= 30) std::printf("  y/vn %.3g dM %.3g dlse %.3g\n", dv.y_vn.mx, dv.dMn.mx, dv.dlsen.mx);
                        }
                        ref_worst.y_vn.mx = std::max(ref_worst.y_vn.mx, dv.y_vn.mx);
                        ref_worst.dMn.mx = std::max(ref_worst.dMn.mx, dv.dMn.mx);
                        ref_worst.dlsen.mx = std::max(ref_worst.dlsen.mx, dv.dlsen.mx);
                    }
                }
            }
            std::printf("tc accuracy mode=%d seed=%d done: %zu cases, %zu errors\n", mode, seed, acc_cases, errors);
            std::fflush(stdout);
        }
    }
    for (int i = 0; i < 4; ++i) {
        std::printf("tc accuracy selection %d: worst y/vn %.3g (tol %.3g), max logit %.3g, log-sum %.3g (tol %.3g), out/vn %.3g\n",
                    2 * i + 1, worst[i].y_vn.mx, kTcTolY[i], worst[i].dMn.mx, worst[i].dlsen.mx, kTcTolS[i], worst[i].out_vn.mx);
    }
    std::printf("fp32 reference kernel against the double reference: worst y/vn %.3g, max logit %.3g, log-sum %.3g (tol %.3g)\n",
                ref_worst.y_vn.mx, ref_worst.dMn.mx, ref_worst.dlsen.mx, kTcTolRef);
    std::printf("tc accuracy shapes: %zu with 6..8 rows, %zu single-token decode steps (4 selections each)\n", wide_cases, dec_cases);
    if (with_accuracy && (wide_cases == 0 || dec_cases == 0)) fail("the accuracy suite has no 6..8-row case or no decode-step case");

    // ---- 3. Invariants, bit for bit ----
    size_t inv_cases = 0, row_proofs = 0, dec_proofs = 0;
    c.fill_kv(1, 9201);
    c.fill_inputs(9201);
    std::vector<int> inv_ps = {0, 3, 13, 14, 15, 16, 29, 500, 1022, 1023, 1024, 1025, 4094, 12345, 19990};
    if (full) inv_ps.push_back(74990);
    Snap one[MAXR], one_meta[MAXR];
    for (int v : {1, 3, 5, 7}) {
        for (int P : inv_ps) {
            for (int kind = 1; kind <= 2; ++kind) {
                const bool use_rel = (P & 2) == 0;
                // The 1-row launch of each position P + r is the reference of the position (the 1-tile kernel).
                // The position comes from d_meta (kind 1) or from the host (kind 2): same bits.
                for (int r = 0; r < MAXR; ++r) {
                    run_tc_snap(c, 1, v, kind, P + r, 1, use_rel, r, one[r]);
                    if (kind == 1) one_meta[r] = one[r];
                    else if (!same_bits(one[r], one_meta[r], 0, 0, MAXR)) fail("the position source changes the result", P, r, v);
                }
                // determinism: the same launch twice (4 rows: 1-tile kernel, 8 rows: 2-tile kernel)
                for (int rows : {4, MAXR}) {
                    run_tc_snap(c, 1, v, kind, P, rows, use_rel, 0, a);
                    run_tc_snap(c, 1, v, kind, P, rows, use_rel, 0, b);
                    if (!same_bits(a, b, 0, 0, MAXR)) fail("two equal launches differ", P, v, rows);
                }
                // Launch at P + off with `rows` rows, for every row count 1..8 and the offsets 0..3: each row has
                // the bits of the 1-row launch of its position, whatever its row index, the number of rows of the
                // launch and the kernel (1..5 rows: one mma row tile, 6..8 rows: two).
                for (int off = 0; off <= 3; ++off) {
                    for (int rows = 1; rows <= kAttnTcMaxRows; ++rows) {
                        if (off + rows > MAXR) continue;
                        run_tc_snap(c, 1, v, kind, P + off, rows, use_rel, off, b);
                        for (int r = 0; r < rows; ++r) {
                            if (!same_bits(b, one[off + r], r, 0, 1)) fail("a row depends on the launch shape", P, rows * 10 + off, v * 10 + r);
                            if (rows > kAttnTcTileRows) ++row_proofs;
                        }
                        ++inv_cases;
                    }
                }
                // The single-token decode step at P + r is the 1-row verify launch of the position (same bits in
                // the split entries and in the merged output).
                if (kind == 1) {
                    for (int r : {0, 3, 7}) {
                        const uint64_t n1 = attn_tc_decode_launches(), f1 = attn_global_fast_launches();
                        run_tc_snap(c, 1, v, 0, P + r, 1, use_rel, r, b);
                        if (attn_tc_decode_launches() != n1 + 1 || attn_global_fast_launches() != f1) fail("decode step did not use the tensor-core kernel", P, r, v);
                        if (!same_bits(b, one[r], 0, 0, MAXR)) fail("the decode step differs from the 1-row verify launch", P, r, v);
                        ++dec_proofs;
                    }
                    ++inv_cases;
                }
                ++inv_cases;
            }
        }
        // causal mask: the keys after a row do not change it; the key of the row itself does
        for (int P : {7, 15, 16, 40, 1500, 12345, 8, 41, 1501, 12346}) {
            const int rows = (P & 1) ? 4 : MAXR;   // the 1-tile kernel and the 2-tile kernel
            run_tc_snap(c, 1, v, 2, P, rows, true, 0, a);
            std::vector<uint8_t> save(static_cast<size_t>(TOK) * 40);
            auto tok_ptr = [&](int kp) {
                return c.slab + (static_cast<size_t>(c.h_bt[kp >> 4]) * c.visits + c.visit) * 16 * TOK + static_cast<size_t>(kp & 15) * TOK;
            };
            for (int k = 0; k < 40; ++k) {   // keys P + rows .. : after all rows (the rest of the block and the next blocks)
                const int kp = P + rows + k;
                CK(cudaMemcpy(save.data() + static_cast<size_t>(k) * TOK, tok_ptr(kp), TOK, cudaMemcpyDeviceToHost));
                CK(cudaMemset(tok_ptr(kp), 0x6B + k, TOK));
            }
            run_tc_snap(c, 1, v, 2, P, rows, true, 0, b);
            if (!same_bits(a, b, 0, 0, rows)) fail("keys after the last row change the result", P, v);
            for (int k = 0; k < 40; ++k) CK(cudaMemcpy(tok_ptr(P + rows + k), save.data() + static_cast<size_t>(k) * TOK, TOK, cudaMemcpyHostToDevice));
            // the key of the last row: rows 0..rows-2 keep their bits, the last row changes
            const int kp = P + rows - 1;
            CK(cudaMemcpy(save.data(), tok_ptr(kp), TOK, cudaMemcpyDeviceToHost));
            std::vector<uint8_t> flip(save.begin(), save.begin() + TOK);
            for (size_t i = 0; i < static_cast<size_t>(KVH) * 96; ++i) flip[i] ^= 0x55;
            CK(cudaMemcpy(tok_ptr(kp), flip.data(), TOK, cudaMemcpyHostToDevice));
            run_tc_snap(c, 1, v, 2, P, rows, true, 0, b);
            if (!same_bits(a, b, 0, 0, rows - 1)) fail("a later key changes an earlier row", P, v);
            if (same_bits(a, b, rows - 1, rows - 1, 1)) fail("the key of a row does not change the row", P, v);
            CK(cudaMemcpy(tok_ptr(kp), save.data(), TOK, cudaMemcpyHostToDevice));
            run_tc_snap(c, 1, v, 2, P, rows, true, 0, b);
            if (!same_bits(a, b, 0, 0, rows)) fail("restore of the KV content", P, v);
            // bit 7 of a scale byte has no meaning (the reference decode ignores it): same bits with it set
            const int nk = std::min(P + 1, 33);
            for (int k = 0; k < nk; ++k) {
                CK(cudaMemcpy(save.data(), tok_ptr(k), TOK, cudaMemcpyDeviceToHost));
                for (size_t i = static_cast<size_t>(KVH) * 96; i < TOK; ++i) save[i] |= 0x80;
                CK(cudaMemcpy(tok_ptr(k), save.data(), TOK, cudaMemcpyHostToDevice));
            }
            run_tc_snap(c, 1, v, 2, P, rows, true, 0, b);
            if (!same_bits(a, b, 0, 0, rows)) fail("bit 7 of the scale bytes changes the result", P, v);
            for (int k = 0; k < nk; ++k) {
                CK(cudaMemcpy(save.data(), tok_ptr(k), TOK, cudaMemcpyDeviceToHost));
                for (size_t i = static_cast<size_t>(KVH) * 96; i < TOK; ++i) save[i] &= 0x7f;
                CK(cudaMemcpy(tok_ptr(k), save.data(), TOK, cudaMemcpyHostToDevice));
            }
            ++inv_cases;
        }
        // stream independence: 1..4 streams in one fused launch against the per-stream launches. Row set 0: 1..5
        // rows per stream (1-tile kernel). Row set 1: streams of 7 and 6 rows with streams of 1 and 2 rows (the
        // 2-tile kernel runs every stream of the launch); with 1 stream the launch has 7 rows.
        for (int rs = 0; rs < 2; ++rs) {
            const int sp[4] = {19000, 37, 4096, 12001};
            const int sr[4] = {rs ? 7 : 4, 1, rs ? 6 : 5, rs ? 2 : 4}, so[4] = {0, rs ? 7 : 4, rs ? 8 : 5, rs ? 14 : 10};
            const size_t wpo = static_cast<size_t>(H) * kAttnMaxSplits * 128, wml = static_cast<size_t>(H) * kAttnMaxSplits;
            DecodeStepMeta* dms = dalloc<DecodeStepMeta>(4);
            for (int ns = 1; ns <= 4; ++ns) {
                AttnTcVerifyArgs ta{};
                AttnTcVerifyOut to[4];
                DecodeStepMeta hm[4];
                for (int s = 0; s < ns; ++s) {
                    hm[s] = DecodeStepMeta{sp[s], sp[s] + 1};
                    const bool meta = (s & 1) != 0;
                    ta.s[s] = AttnTcVerifyStream{c.q + static_cast<size_t>(so[s]) * H * 128, c.rel + static_cast<size_t>(so[s]) * H * REXT, c.bt,
                                                 c.po + so[s] * wpo, c.pml + so[s] * wml, meta ? dms + s : nullptr,
                                                 meta ? -777 : sp[s], sr[s]};
                    to[s] = AttnTcVerifyOut{c.sink + static_cast<size_t>(so[s]) * H, c.gate + static_cast<size_t>(so[s]) * H * 128,
                                            c.out + static_cast<size_t>(so[s]) * H * 128};
                }
                CK(cudaMemcpy(dms, hm, sizeof(hm), cudaMemcpyHostToDevice));
                const size_t k2 = BUFR / MAXR;   // the fused launch uses all BUFR rows of the buffers
                CK(cudaMemset(c.po, 0, c.n_po * k2 * 4));
                CK(cudaMemset(c.pml, 0, c.n_pml * k2 * 8));
                CK(cudaMemset(c.out, 0, c.n_q * 2));
                set_attn_global_fast_override(1);
                set_attn_tc_decode_override(v);
                const uint64_t n1 = attn_tc_decode_launches();
                const bool ran = launch_attn_k3v3_global_verify_tc_multi(ta, to, ns, c.qs, c.slab, c.visit, c.visits, H, KVH, REXT,
                                                                         QK_CLIP, FLOOR_POS, ALPHA, nullptr, nullptr, CODE);
                CK(cudaDeviceSynchronize());
                set_attn_tc_decode_override(0);
                if (!ran || attn_tc_decode_launches() != n1 + 1) fail("fused launch did not run", ns, v);
                a.po.resize(c.n_po * k2);
                a.pml.resize(c.n_pml * 2 * k2);
                a.out.resize(c.n_q);
                CK(cudaMemcpy(a.po.data(), c.po, c.n_po * k2 * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(a.pml.data(), c.pml, c.n_pml * k2 * 8, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(a.out.data(), c.out, c.n_q * 2, cudaMemcpyDeviceToHost));
                for (int s = 0; s < ns; ++s) {
                    run_tc_snap(c, 1, v, 2, sp[s], sr[s], true, so[s], b);
                    if (!same_bits(a, b, so[s], 0, sr[s])) fail("a stream of a fused launch differs from its own launch", ns, s, v);
                }
                ++inv_cases;
            }
            CK(cudaFree(dms));
        }
    }
    // ---- 4. Dump of a launch (engine/attn_dump.hpp) and its replay: same bits from another block layout ----
    {
        const char* path = "attn_dump_selftest.bin";
        for (int P : {37, 5003}) {
            c.visit = 0;                       // 2 visits in the slab: the dump takes one of them
            c.fill_kv(1, 9250 + P);
            c.visit = 1;
            c.fill_kv(1, 9260 + P);
            c.fill_inputs(9270 + P);
            const bool use_rel = P > 100;
            run_tc_snap(c, 0, 0, 2, P, 4, use_rel, 0, r0);
            AttnDumpHeader h;
            h.heads = H; h.kv_heads = KVH; h.rel_extent = REXT; h.kv_code = CODE; h.pos0 = P; h.rows = 4;
            h.global_visit_idx = c.visit; h.num_global_visits = c.visits; h.stream = 2;
            h.qk_clip = c.qk_clip; h.floor_pos = c.floor_pos; h.alpha = c.alpha; h.tok_bytes = static_cast<uint32_t>(TOK);
            AttnDumpData d, d2;
            if (!attn_dump_gather(d, h, c.q, c.qs, use_rel ? c.rel : nullptr, c.sink, c.gate, c.out, c.slab, c.bt) ||
                !attn_dump_save(path, d)) {
                fail("dump write", P);
                continue;
            }
            run_tc_snap(c, 1, 7, 2, P, 4, use_rel, 0, a);
            Ctx c2;
            HostIn hi2;
            if (!load_dump(path, c2, hi2, d2)) {
                fail("dump read", P);
                continue;
            }
            if (d2.h.stream != 2 || d2.h.pos0 != P || d2.kv != d.kv || d2.q != d.q || d2.rel != d.rel) fail("dump content", P);
            if (dump_out_diff(c2, d2) != 0) fail("the replay of a dump differs from the dumped output", P);
            run_tc_snap(c2, 1, 7, 2, P, 4, use_rel, 0, b);
            if (!same_bits(a, b, 0, 0, 4)) fail("the tensor-core result depends on the physical block layout", P);
            c2.release();
            // a cut file and a missing file are refused
            if (FILE* f = std::fopen(path, "wb")) {
                std::fwrite(&d.h, sizeof(d.h), 1, f);
                std::fclose(f);
            }
            if (attn_dump_load(path, d2)) fail("a cut dump file was accepted", P);
            std::remove(path);
            if (attn_dump_load(path, d2)) fail("a missing dump file was accepted", P);
            ++inv_cases;
        }
        c.visit = 1;
    }
    set_attn_global_fast_override(-1);
    set_attn_tc_decode_override(-1);
    set_attn_tc_ntile_override(-1);
    std::printf("tc bit proofs: %zu rows of 6..8-row launches equal to the 1-row launch of their position, %zu decode steps equal "
                "to the 1-row verify launch\n", row_proofs, dec_proofs);
    if (row_proofs == 0 || dec_proofs == 0) fail("no bit proof ran");
    std::printf("attn tc decode: %zu accuracy cases against the double reference, %zu invariant cases, %zu errors\n", acc_cases,
                inv_cases, errors);
    std::printf(errors ? "FAIL\n" : "PASS\n");
    return errors ? 1 : 0;
}

// ---- Device probe: is an mma result independent of the operand that holds each factor? ----
// PTX does not specify it, and the n-tile kernel needs it. For 16 vectors u_a and 16 vectors v_b of 16 BF16 values
// and accumulators c[a][b], D[a][b] = c[a][b] + sum_k u_a[k] * v_b[k] over 1 or 2 mma steps is computed four times:
//   d0: u in A (rows), v in B (columns)                      -- the roles of the row-tile kernels
//   d1: v in A, u in B, the same k index for each product    -- the roles of the n-tile kernel; must equal d0
//   d2, d3: roles of d0 with another k order (k halves exchanged; neighbours exchanged) -- controls: they show
//           whether the inputs make an internal accumulation order visible
// What would break d0 == d1: products that are not exact or not symmetric in their factors before the sum (for
// example a truncated multiplier that treats multiplicand and multiplier differently), a sum whose rounding
// depends on the (row, column) position of the element, or a sign-of-zero / NaN rule that names an operand.
// Input classes (case % 8): 0 normal values; 1 any finite BF16 pattern (denormals, zeros, extremes); 2 exponents
// over 130 binades; 3 denormal factors; 4 products that cancel in pairs, with small rests; 5 signed zeros in
// factors and accumulators; 6 products in bands 12 binades apart (sticky bits) with large accumulators; 7 large
// exponents (overflow, infinities, NaN).
__device__ __forceinline__ void probe_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// u, v: [cases][2 steps][16 vectors][16 k] BF16 words; c, d0..d3: [cases][16][16]. One warp per case.
__global__ void mma_swap_probe_kernel(const uint16_t* u, const uint16_t* v, const float* c, float* d0, float* d1, float* d2,
                                      float* d3, int steps) {
    const size_t cs = blockIdx.x;
    const int lane = static_cast<int>(threadIdx.x), g = lane >> 2, t = lane & 3;
    u += cs * 512;
    v += cs * 512;
    c += cs * 256;
    auto pr = [](const uint16_t* p, int k) { return static_cast<uint32_t>(p[k]) | (static_cast<uint32_t>(p[k + 1]) << 16); };
    auto sw = [](uint32_t x) { return (x >> 16) | (x << 16); };
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
        float r0[4], r1[4], r2[4], r3[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            r0[e] = r2[e] = r3[e] = c[(g + 8 * (e >> 1)) * 16 + 8 * hb + 2 * t + (e & 1)];   // rows u, columns v
            r1[e] = c[(8 * hb + 2 * t + (e & 1)) * 16 + g + 8 * (e >> 1)];                    // rows v, columns u
        }
        for (int s = 0; s < steps; ++s) {
            const uint16_t* us = u + s * 256;
            const uint16_t* vs = v + s * 256;
            const uint32_t ua0 = pr(us + g * 16, 2 * t), ua1 = pr(us + (g + 8) * 16, 2 * t);
            const uint32_t ua2 = pr(us + g * 16, 8 + 2 * t), ua3 = pr(us + (g + 8) * 16, 8 + 2 * t);
            const uint32_t vb0 = pr(vs + (8 * hb + g) * 16, 2 * t), vb1 = pr(vs + (8 * hb + g) * 16, 8 + 2 * t);
            const uint32_t va0 = pr(vs + g * 16, 2 * t), va1 = pr(vs + (g + 8) * 16, 2 * t);
            const uint32_t va2 = pr(vs + g * 16, 8 + 2 * t), va3 = pr(vs + (g + 8) * 16, 8 + 2 * t);
            const uint32_t ub0 = pr(us + (8 * hb + g) * 16, 2 * t), ub1 = pr(us + (8 * hb + g) * 16, 8 + 2 * t);
            probe_mma(r0, ua0, ua1, ua2, ua3, vb0, vb1);
            probe_mma(r1, va0, va1, va2, va3, ub0, ub1);
            probe_mma(r2, ua2, ua3, ua0, ua1, vb1, vb0);                                  // k halves exchanged
            probe_mma(r3, sw(ua0), sw(ua1), sw(ua2), sw(ua3), sw(vb0), sw(vb1));          // k neighbours exchanged
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const size_t i0 = cs * 256 + (g + 8 * (e >> 1)) * 16 + 8 * hb + 2 * t + (e & 1);
            d0[i0] = r0[e];
            d2[i0] = r2[e];
            d3[i0] = r3[e];
            d1[cs * 256 + (8 * hb + 2 * t + (e & 1)) * 16 + g + 8 * (e >> 1)] = r1[e];
        }
    }
}

int run_tc_swap_probe(int total_cases) {
    if (!device_is_sm89()) {
        std::printf("tc-swap: this device is not compute capability 8.9, the tensor-core verify kernel is not used\nPASS\n");
        return 0;
    }
    constexpr int kBatch = 8192;
    std::vector<uint16_t> hu(static_cast<size_t>(kBatch) * 512), hv(hu.size());
    std::vector<uint32_t> hc(static_cast<size_t>(kBatch) * 256), h0(hc.size()), h1(hc.size()), h2(hc.size()), h3(hc.size());
    auto* du = dalloc<uint16_t>(hu.size());
    auto* dv = dalloc<uint16_t>(hv.size());
    auto* dc = dalloc<float>(hc.size());
    float* dd[4];
    for (auto& p : dd) p = dalloc<float>(hc.size());
    std::mt19937_64 rng(0x6A77);
    auto bfw = [&](uint32_t e_lo, uint32_t e_n) {   // random sign and mantissa, exponent e_lo .. e_lo + e_n - 1
        const uint32_t r = static_cast<uint32_t>(rng());
        return static_cast<uint16_t>((r & 0x8000u) | ((e_lo + (r >> 16) % e_n) << 7) | (r & 127u));
    };
    auto f32 = [&](uint32_t e_lo, uint32_t e_n) {
        const uint32_t r = static_cast<uint32_t>(rng()), r2 = static_cast<uint32_t>(rng());
        return (r & 0x80000000u) | ((e_lo + (r >> 8) % e_n) << 23) | (r2 & 0x7fffffu);
    };
    struct Tally { size_t elems = 0, diff = 0, diff_nonfinite = 0, nonfinite = 0, ctl_halves = 0, ctl_neigh = 0; } tl[8][2];
    size_t done = 0;
    while (done < static_cast<size_t>(total_cases)) {
        for (int cs = 0; cs < kBatch; ++cs) {
            const int cls = cs % 8;
            uint16_t* u = &hu[static_cast<size_t>(cs) * 512];
            uint16_t* v = &hv[static_cast<size_t>(cs) * 512];
            uint32_t* c = &hc[static_cast<size_t>(cs) * 256];
            for (int i = 0; i < 512; ++i) {
                switch (cls) {
                    case 0: u[i] = bfw(120, 15); v[i] = bfw(120, 15); break;
                    case 1: u[i] = bfw(0, 255); v[i] = bfw(0, 255); break;
                    case 2: u[i] = bfw(62, 130); v[i] = bfw(62, 130); break;
                    case 3: u[i] = bfw(0, 3); v[i] = bfw((rng() & 1) ? 200 : 120, 30); break;
                    case 4: u[i] = bfw(118, 20); v[i] = bfw(118, 20); break;
                    case 5: u[i] = (rng() & 1) ? static_cast<uint16_t>(rng() & 0x8000u) : bfw(100, 60); v[i] = (rng() & 3) ? bfw(100, 60) : static_cast<uint16_t>(rng() & 0x8000u); break;
                    case 6: u[i] = bfw(127 + 12 * static_cast<uint32_t>(rng() % 5), 1); v[i] = bfw(127, 1); break;
                    default: u[i] = bfw(180, 75); v[i] = bfw(180, 75); break;
                }
            }
            if (cls == 4) {   // u_a[k + 1] = -u_a[k] and v_b[k + 1] = v_b[k] for even k: the products cancel in pairs
                for (int i = 0; i < 512; i += 2) {
                    u[i + 1] = u[i] ^ 0x8000u;
                    v[i + 1] = v[i];
                }
                for (int j = 0; j < 24; ++j) u[rng() % 512] = bfw(90, 40);   // small rests
            }
            for (int i = 0; i < 256; ++i) {
                switch (cls) {
                    case 1: c[i] = f32(0, 255); break;
                    case 2: c[i] = f32(40, 170); break;
                    case 3: c[i] = (rng() & 1) ? f32(0, 2) : f32(1, 60); break;
                    case 4: c[i] = (rng() & 3) ? f32(90, 50) : 0u; break;
                    case 5: c[i] = (rng() & 1) ? (static_cast<uint32_t>(rng()) & 0x80000000u) : f32(0, 40); break;
                    case 6: c[i] = f32(127 + 24 * static_cast<uint32_t>(rng() % 4), 1); break;
                    case 7: c[i] = f32(200, 55); break;
                    default: c[i] = f32(118, 20); break;
                }
            }
        }
        CK(cudaMemcpy(du, hu.data(), hu.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dc, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice));
        for (int steps = 1; steps <= 2; ++steps) {
            mma_swap_probe_kernel<<<kBatch, 32>>>(du, dv, dc, dd[0], dd[1], dd[2], dd[3], steps);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(h0.data(), dd[0], h0.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h1.data(), dd[1], h1.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h2.data(), dd[2], h2.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h3.data(), dd[3], h3.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h0.size(); ++i) {
                Tally& t = tl[(i / 256) % 8][steps - 1];
                const bool nf = (h0[i] & 0x7f800000u) == 0x7f800000u || (h1[i] & 0x7f800000u) == 0x7f800000u;
                ++t.elems;
                t.nonfinite += nf;
                if (h0[i] != h1[i]) ++(nf ? t.diff_nonfinite : t.diff);
                t.ctl_halves += h0[i] != h2[i];
                t.ctl_neigh += h0[i] != h3[i];
            }
        }
        done += kBatch;
    }
    for (void* p : {static_cast<void*>(du), static_cast<void*>(dv), static_cast<void*>(dc), static_cast<void*>(dd[0]),
                    static_cast<void*>(dd[1]), static_cast<void*>(dd[2]), static_cast<void*>(dd[3])}) {
        CK(cudaFree(p));
    }
    static const char* nm[8] = {"normal", "any finite pattern", "130 binades", "denormal factors", "cancellation", "signed zeros",
                                "sticky bands", "overflow / inf / NaN"};
    size_t bad = 0, ctl = 0, bad_nf = 0;
    std::printf("tc-swap: mma result with exchanged operand roles (d1) against the usual roles (d0), %zu cases of 256 elements per step count\n", done);
    std::printf("%-22s %5s | %10s %10s %12s %14s | %12s %12s\n", "class", "steps", "elements", "different", "non-finite", "diff non-finite", "ctl k halves", "ctl k neigh");
    for (int cls = 0; cls < 8; ++cls) {
        for (int st = 0; st < 2; ++st) {
            const Tally& t = tl[cls][st];
            std::printf("%-22s %5d | %10zu %10zu %12zu %14zu | %12zu %12zu\n", nm[cls], st + 1, t.elems, t.diff, t.nonfinite, t.diff_nonfinite,
                        t.ctl_halves, t.ctl_neigh);
            bad += t.diff;
            bad_nf += t.diff_nonfinite;
            ctl += t.ctl_halves + t.ctl_neigh;
        }
    }
    std::printf("tc-swap: %zu different finite elements (must be 0), %zu different non-finite elements (reported, not an error: the "
                "attention kernels have finite values), controls with another k order: %zu different elements\n", bad, bad_nf, ctl);
    std::printf(bad ? "FAIL\n" : "PASS\n");
    return bad ? 1 : 0;
}

// ---- n-tile kernel (INK4060_ATTN_TC_NTILE): switch, counter, and all output bits against the row-tile kernels ----
// For each selection, position, position source, row count 1..8 and the decode step: the launch with the n-tile
// kernel (mask 7: all row classes) has the split entries and the merged output of the launch with the row-tile
// kernels (mask 0), bit for bit. KV content: the write kernel (mode 1) at all positions; raw byte modes 0, 2, 3, 4
// (all byte values, zero scales, the largest scales) at a subset. Fused launches of 1..4 streams the same.
// Ps_in: positions of a custom run (--tc-ntile --ps ..); the slab holds the largest position.
int run_tc_ntile(bool full, const std::vector<int>& Ps_in) {
    if (!device_is_sm89()) {
        std::printf("tc-ntile: this device is not compute capability 8.9, the tensor-core verify kernel is not used\nPASS\n");
        return 0;
    }
    size_t errors = 0, cases = 0, launches = 0;
    auto fail = [&](const char* what, int a = 0, int b = 0, int cc = 0) {
        if (++errors <= 30) std::printf("TC NTILE ERROR %s (%d, %d, %d)\n", what, a, b, cc);
    };
    std::vector<int> Ps = Ps_in;
    if (Ps.empty()) {
        Ps = {0, 1, 5, 15, 16, 17, 255, 256, 257, 1023, 1024, 1025, 2047, 4097, 12345, 19990};
        if (full) Ps.push_back(74990);
    }
    const int max_p = *std::max_element(Ps.begin(), Ps.end());
    Ctx c;
    c.init(std::max(max_p, 20000) + BUFR + 16, max_p > 100000 ? 1 : 2, 4066);
    Snap a, b;

    // ---- 1. Switch and counter ----
    c.fill_kv(1, 9301);
    c.fill_inputs(9301);
    {
        const char* e = std::getenv("INK4060_ATTN_TC_NTILE");
        const int env = e ? std::atoi(e) : kAttnTcNtileDefault;
        const int env_mask = env > 0 ? (env & 7) : 0;
        set_attn_tc_ntile_override(-1);
        if (attn_tc_ntile_mask() != env_mask) fail("environment default of the n-tile mask", attn_tc_ntile_mask());
        set_attn_tc_ntile_override(-5);   // a negative value is "environment"
        if (attn_tc_ntile_mask() != env_mask) fail("negative override", attn_tc_ntile_mask());
        const int ov[5][2] = {{0, 0}, {7, 7}, {8, 0}, {13, 5}, {2, 2}};
        for (const auto& o : ov) {
            set_attn_tc_ntile_override(o[0]);
            if (attn_tc_ntile_mask() != o[1]) fail("override value of the n-tile mask", o[0], attn_tc_ntile_mask());
        }
        const int P = 5000;
        for (int rows = 0; rows <= MAXR; ++rows) {   // rows 0 = the single-token decode step
            const int kind = rows == 0 ? 0 : 1 + (rows & 1), nr = std::max(rows, 1);
            const int row_bit = nr > kAttnTcTileRows ? 1 : nr <= 2 ? 2 : 4;
            for (int mask = 0; mask <= 7; ++mask) {
                set_attn_tc_ntile_override(mask);
                const uint64_t n0 = attn_tc_decode_launches(), x0 = attn_tc_ntile_launches();
                run_tc_snap(c, 1, 7, kind, P, nr, true, 0, a);
                if (attn_tc_decode_launches() != n0 + 1) fail("tensor-core launch counter", rows, mask);
                if (attn_tc_ntile_launches() != x0 + ((mask & row_bit) ? 1u : 0u)) fail("n-tile launch counter", rows, mask);
                ++launches;
            }
            // the mask has no effect when the tensor-core path is off, under the master switch and with the fast
            // switch off
            set_attn_tc_ntile_override(7);
            const uint64_t n1 = attn_tc_decode_launches(), x1 = attn_tc_ntile_launches();
            run_tc_snap(c, 1, 0, kind, P, nr, true, 0, a);
            run_tc_snap(c, 0, 0, kind, P, nr, true, 0, b);
            if (!same_bits(a, b, 0, 0, MAXR)) fail("selection 0 with the n-tile mask is not the bit-identical path", rows);
            set_reference_kernels_override(1);
            run_tc_snap(c, 1, 7, kind, P, nr, true, 0, a);
            set_reference_kernels_override(-1);
            if (!same_bits(a, b, 0, 0, MAXR)) fail("master switch does not force the reference with the n-tile mask", rows);
            run_tc_snap(c, 0, 7, kind, P, nr, true, 0, a);
            if (!same_bits(a, b, 0, 0, MAXR)) fail("fast switch off does not force the reference with the n-tile mask", rows);
            if (attn_tc_decode_launches() != n1 || attn_tc_ntile_launches() != x1) fail("an n-tile launch ran with the tensor-core path off", rows);
        }
    }

    // Start-up self-check: it ran before the first n-tile launch and passed. A failed check (override 0) leaves the
    // row-tile kernel in use: same bits, the fallback counter moves, the n-tile counter does not.
    {
        const int P = 5000;
        std::printf("tc-ntile: self-check wall time %.2f ms (last selection checked), fallbacks so far %llu\n",
                    static_cast<double>(attn_tc_ntile_selfcheck_ms()), static_cast<unsigned long long>(attn_tc_ntile_selfcheck_fallbacks()));
        if (!(attn_tc_ntile_selfcheck_ms() > 0.0f)) fail("the self-check did not run");
        if (attn_tc_ntile_selfcheck_fallbacks() != 0) fail("the self-check failed on this device");
        // Start-up form (the call at model load): 0 when the tensor-core path or the mask is off, 1 when the check of
        // the selection in force passed, -1 when it failed; the state function gives the last result.
        set_attn_tc_decode_override(0);
        set_attn_tc_ntile_override(7);
        if (attn_tc_ntile_startup_check() != 0 || attn_tc_ntile_selfcheck_state() != 0) fail("start-up check with the tensor-core path off");
        for (int v : {1, 3, 5, 7}) {
            set_attn_tc_decode_override(v);
            set_attn_tc_ntile_override(0);
            if (attn_tc_ntile_startup_check() != 0 || attn_tc_ntile_selfcheck_state() != 0) fail("start-up check with the mask off", v);
            set_attn_tc_ntile_override(3);
            if (attn_tc_ntile_startup_check() != 1 || attn_tc_ntile_selfcheck_state() != 1) fail("start-up check, passed", v);
            set_attn_tc_ntile_selfcheck_override(0);
            if (attn_tc_ntile_startup_check() != -1 || attn_tc_ntile_selfcheck_state() != -1) fail("start-up check, failed", v);
            set_attn_tc_ntile_selfcheck_override(-1);
        }
        set_attn_tc_decode_override(-1);
        set_attn_tc_ntile_override(-1);
        if (kAttnTcNtileDefault != 3) fail("default mask of the n-tile kernel");
        for (int v : {1, 3, 5, 7}) {   // the check itself: equal inputs pass, perturbed inputs are found
            if (!attn_tc_ntile_selfcheck_probe(v, false)) fail("self-check probe", v);
            if (attn_tc_ntile_selfcheck_probe(v, true)) fail("the self-check did not find a perturbed n-tile launch", v);
        }
        for (int v : {1, 3, 5, 7}) {
            for (int rows : {1, 4, 8}) {
                set_attn_tc_ntile_override(0);
                run_tc_snap(c, 1, v, 1, P, rows, true, 0, a);
                set_attn_tc_ntile_override(7);
                const uint64_t fb0 = attn_tc_ntile_selfcheck_fallbacks(), x0 = attn_tc_ntile_launches(), n0 = attn_tc_decode_launches();
                run_tc_snap(c, 1, v, 1, P, rows, true, 0, b);
                if (attn_tc_ntile_selfcheck_fallbacks() != fb0 || attn_tc_ntile_launches() != x0 + 1) fail("counters with a passed self-check", v, rows);
                set_attn_tc_ntile_selfcheck_override(0);
                run_tc_snap(c, 1, v, 1, P, rows, true, 0, b);
                set_attn_tc_ntile_selfcheck_override(-1);
                if (attn_tc_ntile_selfcheck_fallbacks() != fb0 + 1 || attn_tc_ntile_launches() != x0 + 1 || attn_tc_decode_launches() != n0 + 2) {
                    fail("counters with a failed self-check", v, rows);
                }
                if (!same_bits(a, b, 0, 0, MAXR)) fail("the fallback after a failed self-check is not the row-tile result", v, rows);
                set_attn_tc_ntile_override(0);
                set_attn_tc_ntile_selfcheck_override(0);
                run_tc_snap(c, 1, v, 1, P, rows, true, 0, b);
                set_attn_tc_ntile_selfcheck_override(-1);
                if (attn_tc_ntile_selfcheck_fallbacks() != fb0 + 1) fail("a fallback was counted with the mask off", v, rows);
                launches += 4;
            }
        }
    }

    // ---- 2. All bits: n-tile kernel (mask 7) against the row-tile kernels (mask 0) ----
    auto compare = [&](int v, int kind, int P, int rows, bool use_rel, int in_row, int mode) {
        set_attn_tc_ntile_override(0);
        const uint64_t x0 = attn_tc_ntile_launches();
        run_tc_snap(c, 1, v, kind, P, rows, use_rel, in_row, a);
        if (attn_tc_ntile_launches() != x0) fail("the row-tile launch used the n-tile kernel", P, rows, v);
        set_attn_tc_ntile_override(7);
        run_tc_snap(c, 1, v, kind, P, rows, use_rel, in_row, b);
        if (attn_tc_ntile_launches() != x0 + 1) fail("the n-tile launch did not use the n-tile kernel", P, rows, v);
        if (!same_bits(a, b, 0, 0, MAXR)) {
            fail("the n-tile kernel differs from the row-tile kernel", P, rows * 10 + kind, v * 10 + mode);
            if (errors <= 30) {
                size_t first = 0;
                const size_t npo = diff_count(a.po, b.po, &first), nml = diff_count(a.pml, b.pml, &first), nout = diff_count(a.out, b.out, &first);
                std::printf("  mode=%d P=%d rows=%d kind=%d sel=%d rel=%d in_row=%d: different words part_o %zu, part_ml %zu, out %zu\n",
                            mode, P, rows, kind, v, use_rel ? 1 : 0, in_row, npo, nml, nout);
            }
        }
        size_t nz = 0;
        for (size_t i = 0; i < static_cast<size_t>(rows) * H * 128; ++i) nz += b.out[i] != 0;
        if (nz == 0) fail("the n-tile launch wrote no output", P, rows, v);
        ++cases;
        launches += 2;
    };
    for (int mode : {1, 0, 2, 3, 4}) {
        c.fill_kv(mode, 9310 + mode);
        c.fill_inputs(9310 + mode);
        for (int v : {7, 1, 3, 5}) {
            for (size_t pi = 0; pi < Ps.size(); ++pi) {
                const int P = Ps[pi];
                if (mode != 1 && (pi % 5) != static_cast<size_t>(mode)) continue;   // raw byte modes: a subset of the positions
                for (int kind = 1; kind <= 2; ++kind) {
                    for (int rows = 1; rows <= kAttnTcMaxRows; ++rows) {
                        const bool use_rel = ((P + rows + kind) & 3) != 0;
                        compare(v, kind, P, rows, use_rel, (P + rows) % (BUFR - MAXR + 1), mode);
                    }
                }
                compare(v, 0, P, 1, (P & 1) == 0, P % BUFR, mode);   // the single-token decode step
            }
        }
        std::printf("tc-ntile mode=%d done: %zu comparisons, %zu errors\n", mode, cases, errors);
        std::fflush(stdout);
    }

    // ---- 3. Fused launches of 1..4 streams: all buffers, mask 7 against mask 0 ----
    c.fill_kv(1, 9321);
    c.fill_inputs(9321);
    {
        const int row_sets[5][4] = {{4, 1, 5, 4}, {7, 1, 6, 2}, {2, 1, 2, 1}, {8, 8, 8, 8}, {3, 8, 1, 5}};
        const int sp[4] = {std::min(19000, max_p), 37, 4096, 12001};
        const size_t wpo = static_cast<size_t>(H) * kAttnMaxSplits * 128, wml = static_cast<size_t>(H) * kAttnMaxSplits;
        const size_t k2 = BUFR / MAXR;
        DecodeStepMeta* dms = dalloc<DecodeStepMeta>(4);
        std::vector<uint32_t> fpo[2], fml[2];
        std::vector<uint16_t> fout[2];
        for (int v : {7, 1, 3, 5}) {
            for (const auto& sr : row_sets) {
                for (int ns = 1; ns <= 4; ++ns) {
                    int so[4] = {0, 0, 0, 0}, total = 0;
                    for (int s2 = 0; s2 < ns; ++s2) {
                        so[s2] = total;
                        total += sr[s2];
                    }
                    if (total > BUFR) continue;
                    AttnTcVerifyArgs ta{};
                    AttnTcVerifyOut to[4];
                    DecodeStepMeta hm[4];
                    int max_rows = 0;
                    for (int s2 = 0; s2 < ns; ++s2) {
                        hm[s2] = DecodeStepMeta{sp[s2], sp[s2] + 1};
                        const bool meta = (s2 & 1) != 0;
                        ta.s[s2] = AttnTcVerifyStream{c.q + static_cast<size_t>(so[s2]) * H * 128, c.rel + static_cast<size_t>(so[s2]) * H * REXT, c.bt,
                                                      c.po + so[s2] * wpo, c.pml + so[s2] * wml, meta ? dms + s2 : nullptr,
                                                      meta ? -777 : sp[s2], sr[s2]};
                        to[s2] = AttnTcVerifyOut{c.sink + static_cast<size_t>(so[s2]) * H, c.gate + static_cast<size_t>(so[s2]) * H * 128,
                                                 c.out + static_cast<size_t>(so[s2]) * H * 128};
                        max_rows = std::max(max_rows, sr[s2]);
                    }
                    CK(cudaMemcpy(dms, hm, sizeof(hm), cudaMemcpyHostToDevice));
                    for (int k = 0; k < 2; ++k) {
                        CK(cudaMemset(c.po, 0, c.n_po * k2 * 4));
                        CK(cudaMemset(c.pml, 0, c.n_pml * k2 * 8));
                        CK(cudaMemset(c.out, 0, c.n_q * 2));
                        set_attn_global_fast_override(1);
                        set_attn_tc_decode_override(v);
                        set_attn_tc_ntile_override(k ? 7 : 0);
                        const uint64_t n1 = attn_tc_decode_launches(), x1 = attn_tc_ntile_launches();
                        const bool ran = launch_attn_k3v3_global_verify_tc_multi(ta, to, ns, c.qs, c.slab, c.visit, c.visits, H, KVH, REXT,
                                                                                 QK_CLIP, FLOOR_POS, ALPHA, nullptr, nullptr, CODE);
                        CK(cudaDeviceSynchronize());
                        set_attn_tc_decode_override(0);
                        if (!ran || attn_tc_decode_launches() != n1 + 1) fail("fused launch did not run", ns, v, k);
                        if (attn_tc_ntile_launches() != x1 + static_cast<uint64_t>(k)) fail("n-tile counter of a fused launch", ns, v, k);
                        fpo[k].resize(c.n_po * k2);
                        fml[k].resize(c.n_pml * 2 * k2);
                        fout[k].resize(c.n_q);
                        CK(cudaMemcpy(fpo[k].data(), c.po, c.n_po * k2 * 4, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(fml[k].data(), c.pml, c.n_pml * k2 * 8, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(fout[k].data(), c.out, c.n_q * 2, cudaMemcpyDeviceToHost));
                        ++launches;
                    }
                    if (fpo[0] != fpo[1] || fml[0] != fml[1] || fout[0] != fout[1]) fail("a fused n-tile launch differs from the fused row-tile launch", ns, v, max_rows);
                    ++cases;
                }
            }
        }
        CK(cudaFree(dms));
    }
    set_attn_global_fast_override(-1);
    set_attn_tc_decode_override(-1);
    set_attn_tc_ntile_override(-1);
    c.release();
    std::printf("tc-ntile: %zu bit comparisons of the n-tile kernel with the row-tile kernels (%zu positions up to %d, rows 1..8, "
                "decode step, 4 selections, 5 KV modes, fused 1..4 streams), %zu launches, %zu errors\n", cases, Ps.size(), max_p,
                launches, errors);
    std::printf(errors ? "FAIL\n" : "PASS\n");
    return errors ? 1 : 0;
}

#ifdef INK4060_TC_VARIANT_BENCH
void collect_ref_splits(Ctx& c, const HostIn& hi, int P, int n, int per, bool use_rel, int splits, Res& res);
void collect_prefill_tc_direct(Ctx& c, int P, int n, bool use_rel, Res& res);
#endif

// ---- Deviation tables (--tc-dev, --tc-replay): tensor-core selections and the noise baselines against the fp32 reference ----
struct Scen {
    const char* name;
    int kv_mode;       // 1 = write kernel on synthetic rows, 4 = raw bytes with large V scales
    float qs_mean, qs_sigma, rel_sigma;
    bool use_rel;
    int special;       // 1 = Q rows are copies of K rows (peaked attention)
};

struct DevAgg {
    Dev d[16];
    const char* name[16] = {};
};

void print_dev_legend(int n) {
    if (n > 0) std::printf("%d rows per case, ", n);
    std::printf("24 heads; y = merged output before the gate (from the fp32 split entries, merged on the host\n"
                "in double), out = BF16 output; rel = |a-b|/|b| per (row, head), vn = |a-b| / (weighted rms norm of the attended\n"
                "V rows); values are max / rms over the (row, head) vectors. top-p = attention weight of the strongest key,\n"
                "n-eff = 1 / sum of squared weights (double reference).\n");
}

// One case: rows 0..N-1 of the input buffers at the positions P..P+N-1, verify launches of `per` rows.
// agg (optional) collects the rows of the table over several cases.
void dev_case(Ctx& c, const HostIn& hi, int P, int N, int per, bool use_rel, const char* label, DevAgg* agg) {
    Ref ref;
    Res r_ref, r_x;
    struct Row {
        const char* name;
        Dev vs_ref, vs_true;
    };
    const std::vector<float> tau = probe_tau(c, P, N);
    cpu_ref(c, hi, P, N, 0, use_rel, tau, ref);
    collect_verify(c, hi, 0, 0, P, N, per, use_rel, r_ref);
    std::vector<Row> rows;
    auto add = [&](const char* name, const Res& x, bool cmp_ref) {
        Row rw{name, {}, {}};
        if (cmp_ref) add_dev(rw.vs_ref, x, r_ref, ref.vn, hi.gate, 0, N, x.has_y);
        add_dev(rw.vs_true, x, ref, ref.vn, hi.gate, 0, N, x.has_y);
        rows.push_back(rw);
    };
    add("fp32 reference", r_ref, false);
    collect_verify(c, hi, 1, 0, P, N, per, use_rel, r_x);
    add("fp32 fast kernel (same bits expected)", r_x, true);
    collect_verify(c, hi, 0, 0, P, N, 1, use_rel, r_x);
    add("fp32 order A: reference, 1-row launches", r_x, true);
#ifdef INK4060_TC_VARIANT_BENCH
    collect_ref_splits(c, hi, P, N, per, use_rel, 8, r_x);
    add("fp32 order S8: reference kernel, 8 splits", r_x, true);
    collect_ref_splits(c, hi, P, N, per, use_rel, 15, r_x);
    add("fp32 order S15: reference kernel, 15 splits", r_x, true);
#endif
    collect_prefill(c, P, N, 8, use_rel, r_x);
    add("fp32 order B: 1-chain kernel, un-rotated K", r_x, true);
    if (N >= 9) {
        const uint64_t n0 = prefill_staged_attn_launches();
        collect_prefill(c, P, N, 16, use_rel, r_x);
        if (prefill_staged_attn_launches() != n0 + 1) std::printf("WARNING: the prefill tensor-core kernel was not used\n");
        add("prefill tensor-core kernel (production)", r_x, true);
    } else {
#ifdef INK4060_TC_VARIANT_BENCH
        collect_prefill_tc_direct(c, P, N, use_rel, r_x);
        add("prefill tensor-core kernel (production)", r_x, true);
#endif
    }
    for (int v : {1, 3, 5, 7}) {
        static const char* nm[4] = {"tc decode sel 1 (Q bf16, P bf16)", "tc decode sel 3 (Q pair, P bf16)",
                                    "tc decode sel 5 (Q bf16, P pair)", "tc decode sel 7 (Q pair, P pair)"};
        const uint64_t n0 = attn_tc_decode_launches();
        collect_verify(c, hi, 1, v, P, N, per, use_rel, r_x);
        if (attn_tc_decode_launches() != n0 + static_cast<uint64_t>((N + per - 1) / per)) {
            std::printf("WARNING: the tensor-core decode kernel was not used\n");
        }
        add(nm[v >> 1], r_x, true);
    }
    // how peaked the attention is (double reference): weight of the strongest key, effective number of keys
    std::printf("\n== %s, P=%d rows=%d rel=%d; top-p median %.3g max %.3g, n-eff median %.3g min %.3g\n", label, P, N, use_rel ? 1 : 0,
                ref.top_med, ref.top_max, ref.neff_med, ref.neff_min);
    std::printf("%-44s | %-19s | %-19s | %-19s | %-19s | %-19s | %-19s || %-19s | %-19s\n", "kernel (against the fp32 reference)",
                "y rel", "y vn", "max logit abs", "log-sum abs", "out rel", "out vn", "y vn vs double", "out vn vs double");
    for (size_t i = 0; i < rows.size(); ++i) {
        const Row& rw = rows[i];
        auto pr = [](const Stat& st) { std::printf(" %9.3g/%9.3g |", st.mx, st.rms()); };
        std::printf("%-44s |", rw.name);
        pr(rw.vs_ref.y_rel); pr(rw.vs_ref.y_vn); pr(rw.vs_ref.dM); pr(rw.vs_ref.dlse); pr(rw.vs_ref.out_rel); pr(rw.vs_ref.out_vn);
        std::printf("|");
        pr(rw.vs_true.y_vn); pr(rw.vs_true.out_vn);
        std::printf("\n");
        if (agg && i < 16) {
            agg->name[i] = rw.name;
            auto mrg = [](Stat& d, const Stat& st) { d.mx = std::max(d.mx, st.mx); d.sq += st.sq; d.n += st.n; };
            mrg(agg->d[i].y_rel, rw.vs_ref.y_rel); mrg(agg->d[i].y_vn, rw.vs_ref.y_vn); mrg(agg->d[i].dM, rw.vs_ref.dM);
            mrg(agg->d[i].dlse, rw.vs_ref.dlse); mrg(agg->d[i].out_rel, rw.vs_ref.out_rel); mrg(agg->d[i].out_vn, rw.vs_ref.out_vn);
        }
    }
    std::fflush(stdout);
}

void print_agg(const DevAgg& agg, const char* title) {
    std::printf("\n== %s (against the fp32 reference): rms values\n", title);
    std::printf("%-44s | %10s | %10s | %10s | %10s | %10s | %10s\n", "kernel", "y rel", "y vn", "max logit", "log-sum", "out rel", "out vn");
    for (int i = 0; i < 16; ++i) {
        if (!agg.name[i]) continue;
        std::printf("%-44s | %10.3g | %10.3g | %10.3g | %10.3g | %10.3g | %10.3g\n", agg.name[i], agg.d[i].y_rel.rms(),
                    agg.d[i].y_vn.rms(), agg.d[i].dM.rms(), agg.d[i].dlse.rms(), agg.d[i].out_rel.rms(), agg.d[i].out_vn.rms());
    }
}

int run_tc_dev(const std::vector<int>& Ps_in) {
    const std::vector<int> Ps = Ps_in.empty() ? std::vector<int>{1197, 18013, 72013} : Ps_in;
    const int maxP = *std::max_element(Ps.begin(), Ps.end());
    const Scen scens[] = {
        {"base", 1, 1.0f, 0.15f, 0.5f, true, 0},
        {"peaked", 1, 4.0f, 0.0f, 0.5f, true, 1},
        {"near-uniform", 1, 0.01f, 0.0f, 0.5f, false, 0},
        {"large-V", 4, 1.0f, 0.15f, 0.5f, true, 0},
        {"rel-dominated", 1, 1.0f, 0.15f, 3.0f, true, 0},
    };
    constexpr int N = 16;
    Ctx c;
    c.init(maxP + N + 32, maxP >= 150000 ? 1 : 2, 4063);   // one visit for the largest contexts (VRAM beside a live server)
    HostIn hi;
    std::printf("tc-dev (synthetic inputs): ");
    print_dev_legend(N);
    DevAgg agg;
    for (const Scen& sc : scens) {
        c.fill_kv(sc.kv_mode, 9300 + sc.kv_mode);
        if (sc.kv_mode == 1) c.describe_kv(1, 9300 + sc.kv_mode);
        host_inputs(c, hi, true);
        for (int P : Ps) {
            c.fill_inputs_ex(9400 + P, sc.qs_mean, sc.qs_sigma, sc.rel_sigma);
            if (sc.special == 1) {
                // Q row r = the K row (before clip and quantization) of key P / 2 + r, for all q heads of a KV head
                const size_t n = static_cast<size_t>(N) * KVH * 128;
                auto* k = dalloc<__nv_bfloat16>(n);
                fill_rows_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(k, N, P / 2, static_cast<uint64_t>(9300 + sc.kv_mode) * 2 + 1);
                copy_q_from_k_kernel<<<static_cast<unsigned>((static_cast<size_t>(N) * H * 128 + 255) / 256), 256>>>(c.q, k, N);
                CK(cudaDeviceSynchronize());
                CK(cudaFree(k));
            }
            host_inputs(c, hi, false);
            char label[96];
            std::snprintf(label, sizeof(label), "scenario %s (kv mode %d)", sc.name, sc.kv_mode);
            dev_case(c, hi, P, N, 4, sc.use_rel, label, std::strcmp(sc.name, "base") == 0 ? &agg : nullptr);
        }
    }
    print_agg(agg, "base scenario, all P together");
    set_attn_global_fast_override(-1);
    set_attn_tc_decode_override(-1);
    return 0;
}

// Loads a dump of a real launch into c (one visit, identity block table) and hi. False: not usable here.
bool load_dump(const std::string& path, Ctx& c, HostIn& hi, AttnDumpData& d) {
    if (!attn_dump_load(path, d)) {
        std::printf("cannot read dump %s\n", path.c_str());
        return false;
    }
    const AttnDumpHeader& h = d.h;
    if (h.heads != H || h.kv_heads != KVH || h.rel_extent != REXT || !(h.kv_code & 2) || h.tok_bytes != TOK || h.rows > MAXR) {
        std::printf("dump %s has another shape (heads %d, kv heads %d, rel extent %d, kv code %d, rows %d)\n", path.c_str(), h.heads,
                    h.kv_heads, h.rel_extent, h.kv_code, h.rows);
        return false;
    }
    c.init(static_cast<int>(h.blocks) * 16, 1, 1);
    for (size_t i = 0; i < c.h_bt.size(); ++i) c.h_bt[i] = static_cast<int32_t>(i);
    CK(cudaMemcpy(c.bt, c.h_bt.data(), c.h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c.slab, d.kv.data(), d.kv.size(), cudaMemcpyHostToDevice));
    c.qk_clip = h.qk_clip;
    c.floor_pos = h.floor_pos;
    c.alpha = h.alpha;
    c.fill_inputs(1);   // rows above the dump keep generator values (not used)
    CK(cudaMemcpy(c.q, d.q.data(), d.q.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c.qs, d.q_scale.data(), d.q_scale.size() * 2, cudaMemcpyHostToDevice));
    if (h.has_rel) CK(cudaMemcpy(c.rel, d.rel.data(), d.rel.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c.sink, d.sink.data(), d.sink.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c.gate, d.gate.data(), d.gate.size() * 2, cudaMemcpyHostToDevice));
    host_inputs(c, hi, true);
    return true;
}

// The fp32 reference launch of a loaded dump must give the BF16 output that the dump holds (when the dump came
// from a build with the bit-identical kernels). Returns the number of different words.
size_t dump_out_diff(Ctx& c, const AttnDumpData& d) {
    Snap s;
    run_tc_snap(c, 0, 0, 2, d.h.pos0, d.h.rows, d.h.has_rel != 0, 0, s);
    size_t n = 0;
    for (size_t i = 0; i < d.out.size(); ++i) n += s.out[i] != d.out[i];
    return n;
}

int run_tc_replay(const std::vector<std::string>& files) {
    std::printf("tc-replay (dumps of real launches): ");
    print_dev_legend(0);
    DevAgg agg;
    int bad = 0;
    for (const std::string& f : files) {
        Ctx c;
        HostIn hi;
        AttnDumpData d;
        if (!load_dump(f, c, hi, d)) {
            ++bad;
            continue;
        }
        const size_t nd = dump_out_diff(c, d);
        std::printf("\ndump %s: stream %d, global visit %d of %d, pos0=%d rows=%d, clip %.6g floor %.6g alpha %.6g; fp32 reference "
                    "against the dumped output: %zu different words of %zu%s\n", f.c_str(), d.h.stream, d.h.global_visit_idx,
                    d.h.num_global_visits, d.h.pos0, d.h.rows, d.h.qk_clip, d.h.floor_pos, d.h.alpha, nd, d.out.size(),
                    nd ? " (expected 0 for a dump from the bit-identical kernels: check the dump)" : "");
        dev_case(c, hi, d.h.pos0, d.h.rows, d.h.rows, d.h.has_rel != 0, f.c_str(), &agg);
        c.release();
    }
    print_agg(agg, "all dumps together");
    set_attn_global_fast_override(-1);
    set_attn_tc_decode_override(-1);
    return bad ? 1 : 0;
}

// Writes a dump file from the synthetic generator with the functions that the engine uses (format check, and an
// input for --tc-replay without a full-model run).
int run_tc_dump_synth(const std::string& path, int P) {
    Ctx c;
    c.init(P + BUFR + 16, 3, 4066);
    c.visit = 1;
    c.fill_kv(1, 9700);
    c.fill_inputs(9701);
    Snap s;
    run_tc_snap(c, 0, 0, 2, P, 4, true, 0, s);
    AttnDumpHeader h;
    h.heads = H; h.kv_heads = KVH; h.rel_extent = REXT; h.kv_code = CODE; h.pos0 = P; h.rows = 4;
    h.global_visit_idx = c.visit; h.num_global_visits = c.visits; h.stream = 0;
    h.qk_clip = c.qk_clip; h.floor_pos = c.floor_pos; h.alpha = c.alpha; h.tok_bytes = static_cast<uint32_t>(TOK);
    AttnDumpData d;
    const bool ok = attn_dump_gather(d, h, c.q, c.qs, c.rel, c.sink, c.gate, c.out, c.slab, c.bt) && attn_dump_save(path, d);
    std::printf("synthetic dump %s: %s, %zu KV bytes\n", path.c_str(), ok ? "ok" : "FAILED", d.kv.size());
    return ok ? 0 : 1;
}

// ---- Speed (--tc-bench): the fast fp32 kernel against the tensor-core selections through the launcher ----
// One round = 8 global visits x streams launches (each with its merge launch). The launches of a round read
// different slab regions (visit index and block range change), so the L2 cache is cold as in a decode round.
// tc_rows (--tc-rows): one stream with the given rows per launch; 0 = the single-token decode step. For more than
// kAttnTcTileRows rows the table also has the same rows as two launches of kAttnTcTileRows and the rest ("2 launches":
// same output bits, the keys are read twice). "cal" lines: the 4-row selection 1 launch before and after the
// shapes of a context (the SM clock moves the numbers by about 10 %: compare inside one batch only).
int run_tc_bench(const std::vector<int>& Ps_in, int rounds, const std::vector<int>& tc_rows) {
    const std::vector<int> Ps = Ps_in.empty() ? std::vector<int>{1200, 18000, 72000} : Ps_in;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    struct Shape { int rows, streams; };
    std::vector<Shape> shapes;
    for (int r : tc_rows) shapes.push_back(Shape{r, 1});
    if (shapes.empty()) shapes = {{4, 4}, {4, 1}, {1, 4}, {1, 1}};
    std::printf("tc-bench: eager launches (kernel + merge), best of 3 x %d rounds; round = 8 visits x streams launches; rows 0 = decode step\n", rounds);
    std::printf("%7s %4s %7s %6s | %-22s | %10s %10s | %8s\n", "P", "rows", "streams", "MB/rnd", "kernel", "ms/launch", "ms/round", "vs fp32");
    bool warm = false;
    for (int P : Ps) {
        // regions: visits x block ranges, at least about 100 MB in total (more than the L2 cache)
        const int visits = (P >= 150000) ? 1 : (P >= 40000) ? 2 : 8;
        const int nreg = std::max(1, static_cast<int>(100e6 / (static_cast<double>(P) * TOK * visits)));
        Ctx c;
        const int span = ((P + BUFR + 16 + 15) / 16) * 16;
        c.init(span * nreg, visits, 4064);
        for (int v = 0; v < visits; ++v) {
            c.visit = v;
            c.fill_kv(1, 9500 + v);
        }
        c.fill_inputs(9500);
        c.set_meta(P);
        // One timed configuration: per_round launches of `rows` rows (0 = decode step) with selection v;
        // split = two launches (kAttnTcTileRows rows and the rest) for one set of rows.
        auto time_cfg = [&](int rows, int per_round, int v, bool split, int n_rounds, int ntile_mask = 0) {
            set_attn_global_fast_override(1);
            set_attn_tc_decode_override(v);
            set_attn_tc_ntile_override(ntile_mask);
            auto round = [&](int rnd) {
                for (int i = 0; i < per_round; ++i) {
                    const int k = rnd * per_round + i;
                    c.visit = k % visits;
                    const int32_t* bt = c.bt + static_cast<size_t>((k / visits) % nreg) * (span / 16);
                    if (rows == 0) {
                        launch_paged_attn_k8v4_decode_meta(c.q, c.qs, c.rel, c.sink, c.gate, c.slab, bt, c.dm, c.po, c.pml, c.out,
                                                           c.visit, c.visits, H, KVH, REXT, QK_CLIP, FLOOR_POS, ALPHA, nullptr,
                                                           nullptr, 0, CODE);
                        continue;
                    }
                    const int r0 = split ? kAttnTcTileRows : rows;
                    launch_attn_k8v4_global_verify_split(c.q, c.qs, c.rel, c.sink, c.gate, c.slab, bt, c.po, c.pml, c.out, P,
                                                         r0, c.visit, c.visits, H, KVH, REXT, QK_CLIP, FLOOR_POS, ALPHA,
                                                         nullptr, nullptr, 0, CODE, nullptr);
                    if (split) {
                        const size_t o = static_cast<size_t>(r0);
                        launch_attn_k8v4_global_verify_split(c.q + o * H * 128, c.qs, c.rel + o * H * REXT, c.sink + o * H,
                                                             c.gate + o * H * 128, c.slab, bt, c.po, c.pml, c.out + o * H * 128,
                                                             P + r0, rows - r0, c.visit, c.visits, H, KVH, REXT, QK_CLIP,
                                                             FLOOR_POS, ALPHA, nullptr, nullptr, 0, CODE, nullptr);
                    }
                }
            };
            round(0);
            CK(cudaDeviceSynchronize());
            double best = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                CK(cudaEventRecord(e0));
                for (int rnd = 0; rnd < n_rounds; ++rnd) round(rnd + 1);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float tm = 0.0f;
                CK(cudaEventElapsedTime(&tm, e0, e1));
                best = std::min(best, static_cast<double>(tm) / n_rounds);
            }
            return best;
        };
        if (!warm) {   // the first measurements after idle read low: about 2 s of launches before the first number
            for (int i = 0; i < 6; ++i) time_cfg(4, 8, 1, false, std::max(4, 120000 / std::max(P, 1200)));
            warm = true;
        }
        std::printf("%7d %4d %7d %6s | %-22s | %10.4f %10s | %8s\n", P, 4, 1, "", "cal: tc sel 1 (before)", time_cfg(4, 8, 1, false, rounds) / 8, "", "");
        for (const Shape& sh : shapes) {
            const int rows = sh.rows, per_round = 8 * sh.streams;
            double base = 0.0;
            // 0: fp32; 1..4: selections 1, 3, 5, 7 with the row-tile kernels; 5, 6: selections 1, 7 as two launches;
            // 7..10: selections 1, 3, 5, 7 with the n-tile kernel (same bits); 11: selection 7 row-tile again (drift)
            for (int cfg = 0; cfg < 12; ++cfg) {
                const bool split = cfg == 5 || cfg == 6;
                if (split && rows <= kAttnTcTileRows) continue;
                const int v = cfg == 0 ? 0 : cfg <= 4 ? 2 * cfg - 1 : cfg == 5 ? 1 : cfg == 6 ? 7 : cfg <= 10 ? 2 * (cfg - 6) - 1 : 7;
                const double best = time_cfg(rows, per_round, v, split, rounds, (cfg >= 7 && cfg <= 10) ? 7 : 0);
                if (cfg == 0) base = best;
                static const char* nm[12] = {"fp32 fast (production)", "tc sel 1", "tc sel 3", "tc sel 5", "tc sel 7",
                                             "tc sel 1, 2 launches", "tc sel 7, 2 launches", "tc sel 1 ntile", "tc sel 3 ntile",
                                             "tc sel 5 ntile", "tc sel 7 ntile", "tc sel 7 (again)"};
                std::printf("%7d %4d %7d %6.0f | %-22s | %10.4f %10.3f | %7.1f%%\n", P, rows, sh.streams,
                            static_cast<double>(P) * TOK * per_round / 1e6, nm[cfg], best / per_round, best,
                            100.0 * (best - base) / base);
                std::fflush(stdout);
            }
        }
        std::printf("%7d %4d %7d %6s | %-22s | %10.4f %10s | %8s\n", P, 4, 1, "", "cal: tc sel 1 (after)", time_cfg(4, 8, 1, false, rounds) / 8, "", "");
        set_attn_tc_decode_override(-1);
        set_attn_tc_ntile_override(-1);
        set_attn_global_fast_override(-1);
        c.release();
    }
    return 0;
}

#ifdef INK4060_TC_VARIANT_BENCH
// ---- Variant micro-benchmark (--tc-var), standalone build only: this file includes the kernel source, so the
// kernel templates are visible. Build: nvcc -O3 -std=c++20 -arch=sm_89 -DINK4060_TC_VARIANT_BENCH -I kernels -I src
// tests/test_attn_global_fast.cu. Chain count, fetch lead, CTA shape, phase switches (ABL) and fused streams.
struct Var {
    const char* name;
    int W, S;
    void (*launch)(const AttnTcVerifyArgs&, int, int, const Ctx&, int);
};
template <int W, int L, int M, int A>
void var_launch(const AttnTcVerifyArgs& a, int ns, int S, const Ctx& c, int visit) {
    static const bool ok = cudaFuncSetAttribute(attn_k3v3_global_verify_tc_kernel<W, L, M, A>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, tcv_smem_bytes(W, L)) == cudaSuccess;
    if (!ok) {
        std::printf("cudaFuncSetAttribute failed (W=%d lead=%d, %d B)\n", W, L, tcv_smem_bytes(W, L));
        std::exit(2);
    }
    attn_k3v3_global_verify_tc_kernel<W, L, M, A><<<dim3(KVH, S, ns), W * 32, tcv_smem_bytes(W, L)>>>(
        a, c.qs, c.slab, S, visit, c.visits, H, KVH, REXT, QK_CLIP, FLOOR_POS, ALPHA);
}

// Rows 0..n-1 by the reference kernel with `splits` split chains (another valid fp32 order).
void collect_ref_splits(Ctx& c, const HostIn& hi, int P, int n, int per, bool use_rel, int splits, Res& res) {
    res.resize(n);
    res.has_y = true;
    Snap s;
    for (int off = 0; off < n; off += per) {
        const int rows = std::min(per, n - off);
        CK(cudaMemset(c.po, 0, c.n_po * 4));
        CK(cudaMemset(c.pml, 0, c.n_pml * 8));
        CK(cudaMemset(c.out, 0, c.n_out * 2));
        attn_k8v4_global_verify_split_kernel<3><<<dim3(KVH, splits), 256>>>(
            c.q + static_cast<size_t>(off) * H * 128, c.qs, use_rel ? c.rel + static_cast<size_t>(off) * H * REXT : nullptr, c.slab,
            nullptr, 0, c.bt, c.po, c.pml, P + off, rows, splits, c.visit, c.visits, H, KVH, REXT, c.qk_clip, c.floor_pos, c.alpha,
            CODE, nullptr);
        attn_k8v4_global_verify_merge_kernel<<<dim3(H, rows), 128>>>(c.po, c.pml, c.sink + static_cast<size_t>(off) * H,
                                                                     c.gate + static_cast<size_t>(off) * H * 128, c.out, H, splits);
        CK(cudaDeviceSynchronize());
        s.po.resize(c.n_po);
        s.pml.resize(c.n_pml * 2);
        s.out.resize(c.n_out);
        CK(cudaMemcpy(s.po.data(), c.po, c.n_po * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.pml.data(), c.pml, c.n_pml * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.out.data(), c.out, c.n_out * 2, cudaMemcpyDeviceToHost));
        host_merge(s, hi, rows, off, off, res);
    }
}

// Rows 0..n-1 (n <= 8) in one launch of the production prefill tensor-core kernel (the public launcher uses it
// for 9 rows or more only).
void collect_prefill_tc_direct(Ctx& c, int P, int n, bool use_rel, Res& res) {
    res.resize(n);
    res.has_y = false;
    std::vector<uint16_t> out(c.n_q);
    CK(cudaMemset(c.out, 0, c.n_q * 2));
    attn_g3_prefill_tc_kernel<3><<<dim3((n * 3 + 127) / 128, KVH), 256>>>(c.q, c.qs, use_rel ? c.rel : nullptr, c.sink, c.gate, c.slab,
                                                                          nullptr, 0, c.bt, c.out, P, n, c.visit, c.visits, H, KVH,
                                                                          REXT, c.qk_clip, c.floor_pos, c.alpha, CODE);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(out.data(), c.out, c.n_q * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < static_cast<size_t>(n) * H * 128; ++i) res.out[i] = h_bf(out[i]);
}

int run_tc_var(const std::vector<int>& Ps_in, int rounds) {
    const std::vector<int> Ps = Ps_in.empty() ? std::vector<int>{72000} : Ps_in;
#define V(W, L, M, A, S, NAME) Var{NAME, W, S, &var_launch<W, L, M, A>}
    const Var vars[] = {
        V(8, 2, 0, 0, 4, "W8 S4 lead2 (production shape)"),
        V(8, 1, 0, 0, 4, "W8 S4 lead1"),
        V(8, 3, 0, 0, 4, "W8 S4 lead3"),
        V(12, 2, 0, 0, 4, "W12 S4 lead2"),
        V(12, 1, 0, 0, 4, "W12 S4 lead1"),
        V(16, 1, 0, 0, 4, "W16 S4 lead1"),
        V(4, 2, 0, 0, 8, "W4 S8 lead2 (2 CTA per SM)"),
        V(6, 1, 0, 0, 8, "W6 S8 lead1 (2 CTA per SM)"),
        V(4, 2, 0, 0, 4, "W4 S4 lead2 (4 warps per SM)"),
        V(8, 2, 1, 0, 4, "W8 S4 lead2, Q pair"),
        V(8, 2, 2, 0, 4, "W8 S4 lead2, P pair"),
        V(8, 2, 3, 0, 4, "W8 S4 lead2, Q pair + P pair"),
        V(12, 2, 3, 0, 4, "W12 S4 lead2, Q pair + P pair"),
        V(4, 1, 0, 0, 8, "W4 S8 lead1 (2 CTA per SM)"),
        V(4, 2, 3, 0, 8, "W4 S8 lead2, Q pair + P pair"),
        V(12, 1, 3, 0, 4, "W12 S4 lead1, Q pair + P pair"),
        V(8, 2, 0, 1, 4, "phase: no fetch (compute on stale bytes)"),
        V(8, 2, 0, 30, 4, "phase: fetch only"),
        V(8, 2, 0, 31, 4, "phase: loop only (no fetch, no work)"),
        V(8, 2, 0, 2, 4, "phase: no K/V decode"),
        V(8, 2, 0, 8, 4, "phase: no softmax"),
        V(8, 2, 0, 20, 4, "phase: no mma (decode + softmax + fetch)"),
        V(8, 2, 0, 21, 4, "phase: decode + softmax only"),
        V(8, 2, 0, 11, 4, "phase: mma only"),
    };
#undef V
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::printf("tc-var: direct kernel launches (kernel + merge), best of 3 x %d rounds of 32 launches (8 visits x 4 streams);\n"
                "fused = 8 launches of 4 streams each\n", rounds);
    for (int P : Ps) {
        // at least 4 block ranges (the 4 streams of a fused launch must not read the same bytes); slab 100..250 MB
        const int visits = (P >= 40000) ? 1 : (P >= 8000) ? 2 : 8;
        const int nreg = std::max(4, static_cast<int>(100e6 / (static_cast<double>(P) * TOK * visits)));
        Ctx c;
        const int span = ((P + BUFR + 16 + 15) / 16) * 16;
        c.init(span * nreg, visits, 4065);
        for (int v = 0; v < visits; ++v) {
            c.visit = v;
            c.fill_kv(1, 9600 + v);
        }
        c.fill_inputs(9600);
        const size_t wpo = static_cast<size_t>(H) * kAttnMaxSplits * 128, wml = static_cast<size_t>(H) * kAttnMaxSplits;
        for (int rows : {4, 1}) {
            std::printf("%7s %4s | %-42s | %10s %10s | %10s %10s\n", "P", "rows", "variant", "ms/launch", "ms/round", "fused ms/l", "fused ms/r");
            // baseline: the fast fp32 kernel through the launcher
            for (int vi = -1; vi < static_cast<int>(sizeof(vars) / sizeof(vars[0])); ++vi) {
                double res[2] = {0.0, 0.0};
                for (int fused = 0; fused < 2; ++fused) {
                    if (vi < 0 && fused) continue;
                    auto round = [&](int rnd) {
                        for (int i = 0; i < 32; i += (fused ? 4 : 1)) {
                            const int k = rnd * 32 + i;
                            const int visit = (k / 4) % visits;
                            AttnTcVerifyArgs ta{};
                            const int ns = fused ? 4 : 1;
                            for (int s = 0; s < ns; ++s) {
                                const int32_t* bt = c.bt + static_cast<size_t>((k + s) % nreg) * (span / 16);
                                ta.s[s] = AttnTcVerifyStream{c.q + static_cast<size_t>(4 * s) * H * 128, c.rel + static_cast<size_t>(4 * s) * H * REXT, bt,
                                                             c.po + 4 * s * wpo, c.pml + 4 * s * wml, nullptr, P, rows};
                            }
                            if (vi < 0) {
                                launch_attn_k8v4_global_verify_split(c.q, c.qs, c.rel, c.sink, c.gate, c.slab, ta.s[0].block_table, c.po,
                                                                     c.pml, c.out, P, rows, visit, c.visits, H, KVH, REXT, QK_CLIP,
                                                                     FLOOR_POS, ALPHA, nullptr, nullptr, 0, CODE, nullptr);
                            } else {
                                vars[vi].launch(ta, ns, vars[vi].S, c, visit);
                                for (int s = 0; s < ns; ++s) {
                                    attn_k8v4_global_verify_merge_kernel<<<dim3(H, rows), 128>>>(
                                        c.po + 4 * s * wpo, c.pml + 4 * s * wml, c.sink + static_cast<size_t>(4 * s) * H,
                                        c.gate + static_cast<size_t>(4 * s) * H * 128, c.out + static_cast<size_t>(4 * s) * H * 128, H, vars[vi].S);
                                }
                            }
                        }
                    };
                    set_attn_global_fast_override(1);
                    set_attn_tc_decode_override(0);
                    round(0);
                    CK(cudaDeviceSynchronize());
                    double best = 1e30;
                    for (int rep = 0; rep < 3; ++rep) {
                        CK(cudaEventRecord(e0));
                        for (int rnd = 0; rnd < rounds; ++rnd) round(rnd + 1);
                        CK(cudaEventRecord(e1));
                        CK(cudaEventSynchronize(e1));
                        float tm = 0.0f;
                        CK(cudaEventElapsedTime(&tm, e0, e1));
                        best = std::min(best, static_cast<double>(tm) / rounds);
                    }
                    res[fused] = best;
                }
                if (vi < 0) {
                    std::printf("%7d %4d | %-42s | %10.4f %10.3f | %10s %10s\n", P, rows, "fp32 fast kernel (production)", res[0] / 32, res[0], "-", "-");
                } else {
                    std::printf("%7d %4d | %-42s | %10.4f %10.3f | %10.4f %10.3f\n", P, rows, vars[vi].name, res[0] / 32, res[0], res[1] / 32, res[1]);
                }
                std::fflush(stdout);
            }
        }
        set_attn_global_fast_override(-1);
        set_attn_tc_decode_override(-1);
        c.release();
    }
    return 0;
}

// ---- Phase ablation (--tc-abl), standalone build only: the row-tile kernel (10c) and the n-tile kernel (10c-n) with
// the ABL phase switches, one stream, rows per launch from --tc-rows (default 8, 4, 2). Cumulative phases:
// loop only (31), fetch only (30), + K/V decode (28), + Q K^T mma (24), + softmax (16), + P V mma (0 = the full
// kernel), and the full compute without the fetch (1). Outputs are not valid with ABL != 0.
struct AblVar {
    const char* name;
    int rows_lo, rows_hi;   // row counts that the instance takes
    void (*launch)(const AttnTcVerifyArgs&, const Ctx&, int);
};
template <int L, int M, int A, int MT>
void abl_old(const AttnTcVerifyArgs& a, const Ctx& c, int visit) {
    static const bool ok = cudaFuncSetAttribute(attn_k3v3_global_verify_tc_kernel<8, L, M, A, MT>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, tcv_smem_bytes(8, L, MT)) == cudaSuccess;
    if (!ok) std::exit(2);
    attn_k3v3_global_verify_tc_kernel<8, L, M, A, MT><<<dim3(KVH, kAttnTcSplits, 1), 256, tcv_smem_bytes(8, L, MT)>>>(
        a, c.qs, c.slab, kAttnTcSplits, visit, c.visits, H, KVH, REXT, QK_CLIP, FLOOR_POS, ALPHA);
}
template <int L, int M, int A, int NT>
void abl_new(const AttnTcVerifyArgs& a, const Ctx& c, int visit) {
    static const bool ok = cudaFuncSetAttribute(attn_k3v3_global_verify_tcn_kernel<8, L, M, A, NT>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, tcn_smem_bytes(8, L, NT)) == cudaSuccess;
    if (!ok) std::exit(2);
    attn_k3v3_global_verify_tcn_kernel<8, L, M, A, NT><<<dim3(KVH, kAttnTcSplits, 1), 256, tcn_smem_bytes(8, L, NT)>>>(
        a, c.qs, c.slab, kAttnTcSplits, visit, c.visits, H, KVH, REXT, QK_CLIP, FLOOR_POS, ALPHA);
}

int run_tc_abl(const std::vector<int>& Ps_in, int rounds, const std::vector<int>& rows_in) {
    const std::vector<int> Ps = Ps_in.empty() ? std::vector<int>{72000} : Ps_in;
    const std::vector<int> rows_list = rows_in.empty() ? std::vector<int>{8, 4, 2} : rows_in;
#define PH(FN, LO, HI, L, M, T, TXT)                                                                          \
    AblVar{TXT ": full", LO, HI, &FN<L, M, 0, T>}, AblVar{TXT ": loop only", LO, HI, &FN<L, M, 31, T>},        \
    AblVar{TXT ": fetch only", LO, HI, &FN<L, M, 30, T>}, AblVar{TXT ": + K/V decode", LO, HI, &FN<L, M, 28, T>}, \
    AblVar{TXT ": + QK mma", LO, HI, &FN<L, M, 24, T>}, AblVar{TXT ": + softmax", LO, HI, &FN<L, M, 16, T>},   \
    AblVar{TXT ": full, no fetch", LO, HI, &FN<L, M, 1, T>}
    const AblVar vars[] = {
        PH(abl_old, 6, 8, 2, 3, 2, "sel 7 row-tile MT2"),
        PH(abl_new, 6, 8, 2, 3, 3, "sel 7 n-tile NT3"),
        PH(abl_old, 1, 5, 2, 3, 1, "sel 7 row-tile MT1"),
        PH(abl_new, 3, 5, 2, 3, 2, "sel 7 n-tile NT2"),
        PH(abl_new, 1, 2, 2, 3, 1, "sel 7 n-tile NT1"),
        AblVar{"sel 1 row-tile MT2: full", 6, 8, &abl_old<2, 0, 0, 2>},
        AblVar{"sel 1 n-tile NT3: full", 6, 8, &abl_new<2, 0, 0, 3>},
        AblVar{"sel 1 n-tile NT3: full, no fetch", 6, 8, &abl_new<2, 0, 1, 3>},
        AblVar{"sel 1 row-tile MT1: full", 1, 5, &abl_old<2, 0, 0, 1>},
        AblVar{"sel 1 row-tile MT1: full, no fetch", 1, 5, &abl_old<2, 0, 1, 1>},
        AblVar{"sel 1 n-tile NT2: full", 3, 5, &abl_new<2, 0, 0, 2>},
        AblVar{"sel 1 n-tile NT1: full", 1, 2, &abl_new<2, 0, 0, 1>},
        AblVar{"sel 7 n-tile NT3 lead 1: full", 6, 8, &abl_new<1, 3, 0, 3>},
        AblVar{"sel 7 n-tile NT3 lead 3: full", 6, 8, &abl_new<3, 3, 0, 3>},
        AblVar{"sel 7 n-tile NT2 lead 1: full", 3, 5, &abl_new<1, 3, 0, 2>},
        AblVar{"sel 7 n-tile NT1 lead 1: full", 1, 2, &abl_new<1, 3, 0, 1>},
        AblVar{"sel 7 n-tile NT1 lead 3: full", 1, 2, &abl_new<3, 3, 0, 1>},
        AblVar{"sel 1 n-tile NT3 lead 1: full", 6, 8, &abl_new<1, 0, 0, 3>},
        AblVar{"sel 7 row-tile MT2 lead 1: full", 6, 8, &abl_old<1, 3, 0, 2>},
        AblVar{"sel 7 row-tile MT1 lead 1: full", 1, 5, &abl_old<1, 3, 0, 1>},
        AblVar{"sel 7 n-tile NT3: full (again)", 6, 8, &abl_new<2, 3, 0, 3>},
        AblVar{"sel 7 n-tile NT3 lead 1: full (again)", 6, 8, &abl_new<1, 3, 0, 3>},
        AblVar{"sel 7 row-tile MT2: full (again)", 6, 8, &abl_old<2, 3, 0, 2>},
        AblVar{"sel 7 row-tile MT1: full (again)", 1, 5, &abl_old<2, 3, 0, 1>},
    };
#undef PH
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::printf("tc-abl: direct kernel launches (kernel + merge), 1 stream, best of 3 x %d rounds of 8 launches\n", rounds);
    for (int P : Ps) {
        const int visits = (P >= 40000) ? 1 : (P >= 8000) ? 2 : 8;
        const int nreg = std::max(2, static_cast<int>(100e6 / (static_cast<double>(P) * TOK * visits)));
        Ctx c;
        const int span = ((P + BUFR + 16 + 15) / 16) * 16;
        c.init(span * nreg, visits, 4067);
        for (int v = 0; v < visits; ++v) {
            c.visit = v;
            c.fill_kv(1, 9700 + v);
        }
        c.fill_inputs(9700);
        auto time_var = [&](const AblVar& var, int rows, int n_rounds) {
            auto round = [&](int rnd) {
                for (int i = 0; i < 8; ++i) {
                    const int k = rnd * 8 + i;
                    AttnTcVerifyArgs ta{};
                    ta.s[0] = AttnTcVerifyStream{c.q, c.rel, c.bt + static_cast<size_t>((k / visits) % nreg) * (span / 16), c.po, c.pml, nullptr, P, rows};
                    var.launch(ta, c, k % visits);
                    attn_k8v4_global_verify_merge_kernel<<<dim3(H, rows), 128>>>(c.po, c.pml, c.sink, c.gate, c.out, H, kAttnTcSplits);
                }
            };
            round(0);
            CK(cudaDeviceSynchronize());
            double best = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                CK(cudaEventRecord(e0));
                for (int rnd = 0; rnd < n_rounds; ++rnd) round(rnd + 1);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float tm = 0.0f;
                CK(cudaEventElapsedTime(&tm, e0, e1));
                best = std::min(best, static_cast<double>(tm) / n_rounds);
            }
            return best / 8;
        };
        for (int i = 0; i < 6; ++i) time_var(vars[14], 4, std::max(4, 120000 / std::max(P, 1200)));   // warm-up, about 2 s
        for (int rows : rows_list) {
            std::printf("%7s %4s | %-36s | %10s\n", "P", "rows", "variant", "ms/launch");
            for (const AblVar& var : vars) {
                if (rows < var.rows_lo || rows > var.rows_hi) continue;
                std::printf("%7d %4d | %-36s | %10.4f\n", P, rows, var.name, time_var(var, rows, rounds));
                std::fflush(stdout);
            }
        }
        c.release();
    }
    return 0;
}
#endif   // INK4060_TC_VARIANT_BENCH

}  // namespace
#ifdef INK4060_TC_VARIANT_BENCH
using namespace attn_fast_test;
#endif

int main(int argc, char** argv) {
    bool full = false, bench = false, big = false, tc = false, tc_dev = false, tc_bench = false, tc_var = false;
    bool tc_graph = false, tc_ntile = false, tc_abl = false;
    int tc_swap = 0;
    int visits = 8, only_mode = -1, only_rows = 0, only_ctx = 0, repeat = 1, rounds = 4;
    std::vector<int> ps, tc_rows;
    std::vector<std::string> replay;
    std::string dump_synth;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--full") full = true;
        else if (a == "--big") big = true;
        else if (a == "--repeat" && i + 1 < argc) repeat = std::max(1, std::atoi(argv[++i]));
        else if (a == "--mode" && i + 1 < argc) only_mode = std::atoi(argv[++i]);
        else if (a == "--rows" && i + 1 < argc) only_rows = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) only_ctx = std::atoi(argv[++i]);
        else if (a == "--tc") tc = true;
        else if (a == "--tc-graph") tc_graph = true;
        else if (a == "--tc-dev") tc_dev = true;
        else if (a == "--tc-bench") tc_bench = true;
        else if (a == "--tc-var") tc_var = true;
        else if (a == "--tc-ntile") tc_ntile = true;
        else if (a == "--tc-abl") tc_abl = true;
        else if (a == "--tc-swap") tc_swap = (i + 1 < argc && argv[i + 1][0] != '-') ? std::max(1, std::atoi(argv[++i])) : 65536;
        else if (a == "--tc-dump-synth" && i + 1 < argc) dump_synth = argv[++i];
        else if (a == "--tc-replay" && i + 1 < argc) {
            std::string v = argv[++i];
            for (size_t p0 = 0; p0 <= v.size();) {
                const size_t p1 = std::min(v.find(',', p0), v.size());
                if (p1 > p0) replay.push_back(v.substr(p0, p1 - p0));
                p0 = p1 + 1;
            }
        }
        else if (a == "--rounds" && i + 1 < argc) rounds = std::max(1, std::atoi(argv[++i]));
        else if ((a == "--ps" || a == "--tc-rows") && i + 1 < argc) {
            std::vector<int>& dst = a == "--ps" ? ps : tc_rows;
            for (const char* p = argv[++i]; *p;) {
                dst.push_back(std::clamp(std::atoi(p), 0, a == "--ps" ? 1 << 30 : MAXR));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        }
        else if (a == "--bench") {
            bench = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') visits = std::max(1, std::atoi(argv[++i]));
        }
    }
    if (bench) return run_bench(visits, only_rows, only_ctx);
    if (!dump_synth.empty()) return run_tc_dump_synth(dump_synth, ps.empty() ? 5000 : ps[0]);
    if (!replay.empty()) return run_tc_replay(replay);
    if (tc_dev) return run_tc_dev(ps);
    if (tc_bench) return run_tc_bench(ps, rounds, tc_rows);
#ifdef INK4060_TC_VARIANT_BENCH
    if (tc_var) return run_tc_var(ps, rounds);
    if (tc_abl) return run_tc_abl(ps, rounds, tc_rows);
#endif
    if (tc_var || tc_abl) {
        std::printf("--tc-var and --tc-abl need the standalone build with -DINK4060_TC_VARIANT_BENCH\n");
        return 2;
    }
    if (tc_graph) return run_tc_graph();
    if (tc_swap) return run_tc_swap_probe(tc_swap);
    if (tc_ntile) return run_tc_ntile(full, ps);
    // The graph test must see the first tensor-core launch of the process. Then the suite with the default n-tile
    // mask, its invariants with the row-tile kernels only (mask 0) and with the n-tile kernel for all row classes
    // (mask 7), and the bit comparison of the two kernel families.
    auto tc_all = [&](bool f) {
        int r = run_tc_graph();
        if (r == 0) r = run_tc_suite(f);
        if (r == 0) r = run_tc_suite(f, 0, false);
        if (r == 0) r = run_tc_suite(f, 7, false);
        if (r == 0) r = run_tc_swap_probe(f ? 262144 : 16384);
        if (r == 0) r = run_tc_ntile(f, {});
        return r;
    };
    if (tc) return tc_all(full);
    int rc = 0;
    for (int r = 0; r < repeat && rc == 0; ++r) {
        if (repeat > 1) std::printf("== repeat %d of %d\n", r + 1, repeat);
        rc = big ? run_big() : run_suite(full, only_mode);
    }
    // the default run (CTest) also runs the tensor-core suites
    if (rc == 0 && !big && !full && only_mode < 0) rc = tc_all(false);
    return rc;
}
