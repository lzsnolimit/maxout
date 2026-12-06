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
#include "ink4060_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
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

namespace {

constexpr int H = 24, KVH = 8, REXT = 1024, CODE = 3, MAXR = 8;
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
// codes, zero scales, largest scales); 3: random codes, E4M3 scales near 1.0 with a few zero scales.
__global__ void fill_slab_kernel(uint8_t* p, size_t n, uint64_t seed, int mode) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t h = mix64(seed ^ (i * 0x100000001B3ull));
    uint8_t b = static_cast<uint8_t>(h);
    if (mode == 0) {
        b &= 0x77;
    } else if (mode == 3) {
        const size_t in_tok = i % TOK;
        if (in_tok >= KVH * 96) {
            const uint32_t r = static_cast<uint32_t>(h >> 8);
            b = ((r & 63u) == 0) ? 0 : static_cast<uint8_t>(40 + (r >> 6) % 27);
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
    size_t n_po = static_cast<size_t>(MAXR) * H * kAttnMaxSplits * 128;
    size_t n_pml = static_cast<size_t>(MAXR) * H * kAttnMaxSplits;
    size_t n_out = static_cast<size_t>(MAXR) * H * 128;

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
        q = dalloc<__nv_bfloat16>(n_out);
        qs = dalloc<__nv_bfloat16>(static_cast<size_t>(H) * 128);
        rel = dalloc<__nv_bfloat16>(static_cast<size_t>(MAXR) * H * REXT);
        sink = dalloc<__nv_bfloat16>(static_cast<size_t>(MAXR) * H);
        gate = dalloc<__nv_bfloat16>(n_out);
        out = dalloc<__nv_bfloat16>(n_out);
        po = dalloc<float>(n_po);
        pml = dalloc<float2>(n_pml);
        dm = dalloc<DecodeStepMeta>(1);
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

    void fill_inputs(uint64_t seed) {
        fill_bf16(q, n_out, seed * 7 + 1, 0.0f, 1.0f);
        // odd seeds: scale near 1 (as a trained clip scale), even seeds: the attn_bench scale (signed, small)
        fill_bf16(qs, static_cast<size_t>(H) * 128, seed * 7 + 2, (seed & 1) ? 1.0f : 0.0f, (seed & 1) ? 0.15f : 0.3f);
        fill_bf16(rel, static_cast<size_t>(MAXR) * H * REXT, seed * 7 + 3, 0.0f, 0.5f);
        fill_bf16(sink, static_cast<size_t>(MAXR) * H, seed * 7 + 4, 0.0f, 1.0f);
        fill_bf16(gate, n_out, seed * 7 + 5, 0.0f, 1.0f);
        CK(cudaDeviceSynchronize());
    }

    // kind 0: decode (seq_len = P + 1), 1: verify with d_meta (16 splits), 2: verify with host pos0.
    void launch(int kind, int P, int rows, bool use_rel) {
        const __nv_bfloat16* r = use_rel ? rel : nullptr;
        if (kind == 0) {
            launch_paged_attn_k8v4_decode_meta(q, qs, r, sink, gate, slab, bt, dm, po, pml, out, visit, visits, H, KVH,
                                               REXT, QK_CLIP, FLOOR_POS, ALPHA, nullptr, nullptr, 0, CODE);
        } else {
            launch_attn_k8v4_global_verify_split(q, qs, r, sink, gate, slab, bt, po, pml, out, kind == 1 ? -12345 : P,
                                                 rows, visit, visits, H, KVH, REXT, QK_CLIP, FLOOR_POS, ALPHA, nullptr,
                                                 nullptr, 0, CODE, kind == 1 ? dm : nullptr);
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

}  // namespace

int main(int argc, char** argv) {
    bool full = false, bench = false, big = false;
    int visits = 8, only_mode = -1, only_rows = 0, only_ctx = 0, repeat = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--full") full = true;
        else if (a == "--big") big = true;
        else if (a == "--repeat" && i + 1 < argc) repeat = std::max(1, std::atoi(argv[++i]));
        else if (a == "--mode" && i + 1 < argc) only_mode = std::atoi(argv[++i]);
        else if (a == "--rows" && i + 1 < argc) only_rows = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) only_ctx = std::atoi(argv[++i]);
        else if (a == "--bench") {
            bench = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') visits = std::max(1, std::atoi(argv[++i]));
        }
    }
    if (bench) return run_bench(visits, only_rows, only_ctx);
    int rc = 0;
    for (int r = 0; r < repeat && rc == 0; ++r) {
        if (repeat > 1) std::printf("== repeat %d of %d\n", r + 1, repeat);
        rc = big ? run_big() : run_suite(full, only_mode);
    }
    return rc;
}
