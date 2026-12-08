// p7a_bench: loop-controller chain of a prefill chunk (node-p7a). One translation unit with the kernels.
//
//   p7a_bench bits                 byte comparison of the fused controller kernel against the reference launches
//                                  (rows 1024, 1000, 100, 47, 44, 33, 32, 17; normal and stress data; 1-role and 3-role launches)
//   p7a_bench split [rows] [reps]  time of each kernel of the reference chain: inside the chain (events), alone
//                                  back to back, alone after a 64 MiB L2 sweep, and against the row count
//   p7a_bench time [rows] [reps]   reference chain against the fused launches (A/B in turns, hot and swept)
//   p7a_bench rel [reps]           global rel table kernel: reference, 8-distance kernel, variants without the
//                                  argument structure on the stack, 1 / 2 / 4 (row, head) pairs per block
//   p7a_bench all                  bits, split, time, rel with the defaults
//
// Build: nvcc -O3 -std=c++20 -arch=sm_89 -I <repo>/kernels -I <repo>/src -o p7a_bench.exe p7a_bench.cu
#include "ink4060_phase4_kernels.cu"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace ink4060 {
// Not used here; defined in another translation unit of the engine.
void launch_gemv_q6_g32(const __nv_bfloat16*, const uint8_t*, const uint8_t*, const __half*, __nv_bfloat16*, float*, int, int, cudaStream_t) { std::abort(); }
void launch_gemv_q8_g32(const __nv_bfloat16*, const int8_t*, const __half*, __nv_bfloat16*, float*, int, int, cudaStream_t) { std::abort(); }
namespace {
__global__ void p7a_sweep_read_kernel(const uint4* buf, size_t n16, float* sink) {
    const size_t per = n16 / gridDim.x;
    const uint4* p = buf + static_cast<size_t>(blockIdx.x) * per;
    uint32_t acc = 0;
    for (size_t i = threadIdx.x; i < per; i += blockDim.x) acc += __ldg(p + i).x;
    if (acc == 0x12345u) sink[0] = 1.0f;
}
__global__ void p7a_empty_kernel(float* sink) {
    if (sink == nullptr && threadIdx.x == 4096u) __trap();
}

// Rel table, 8 distances per thread, for one stream without verify meta: the text of rel_table_v8_kernel with the
// position as a scalar argument (no RelMultiArgs copy on the stack, no 64-bit division) and NRH (row, head) pairs
// of 128 threads per block.
template <int NRH>
__global__ void __launch_bounds__(128 * NRH) p7a_rel_v8s_kernel(
    const __nv_bfloat16* __restrict__ rel_raw,
    const __nv_bfloat16* __restrict__ rel_scale,
    const __nv_bfloat16* __restrict__ rel_proj,
    int pos0, unsigned total_rh,
    __nv_bfloat16* __restrict__ rel_tab,
    int heads, int d_rel, int rel_extent,
    int is_global, float rel_clip, float floor_pos, float alpha) {
    __shared__ float r_shs[NRH][32];
    const int sub = static_cast<int>(threadIdx.x) >> 7;
    const int tl = static_cast<int>(threadIdx.x) & 127;
    const unsigned rh_u = blockIdx.x * static_cast<unsigned>(NRH) + static_cast<unsigned>(sub);
    const bool live = rh_u < total_rh;
    const unsigned rh_c = live ? rh_u : total_rh - 1u;
    const size_t rh = rh_c;
    const int row = static_cast<int>(rh_c / static_cast<unsigned>(heads));
    const int h = static_cast<int>(rh_c % static_cast<unsigned>(heads));
    const int pos = pos0 + row;
    const int max_d = live ? min(rel_extent, pos + 1) : 0;
    float* const r_sh = r_shs[sub];

    if (tl < 32) {
        const int lane = tl;
        float r = (lane < d_rel)
                      ? (bf_f(rel_raw[rh * d_rel + lane]) * bf_f(rel_scale[h * d_rel + lane]))
                      : 0.0f;
        const float norm = sqrtf(warp_sum(r * r));
        r *= fminf(rel_clip / (norm + 1e-6f), 1.0f);
        if (lane < d_rel) {
            const float tau = is_global
                                  ? (1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)))
                                  : 1.0f;
            const float rf = is_global ? bf_round(bf_round(r) * tau) : bf_round(r);
            r_sh[lane] = rf;
        }
    }
    __syncthreads();

    float r[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) r[j] = (j < d_rel) ? r_sh[j] : 0.0f;
    __nv_bfloat16* dst = rel_tab + rh * rel_extent;
    for (int d0 = tl * 8; d0 < max_d; d0 += 1024) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j < d_rel) {
                const uint4 pv = __ldg(reinterpret_cast<const uint4*>(rel_proj + static_cast<size_t>(j) * rel_extent + d0));
                const uint32_t ps[4] = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[2 * k] = __fmaf_rn(r[j], bf_u16(static_cast<uint16_t>(ps[k] & 0xffffu)), acc[2 * k]);
                    acc[2 * k + 1] = __fmaf_rn(r[j], bf_u16(static_cast<uint16_t>(ps[k] >> 16)), acc[2 * k + 1]);
                }
            }
        }
        if (d0 + 8 <= max_d) {
            *reinterpret_cast<uint4*>(dst + d0) = make_uint4(pack_bf16_pair(acc[0], acc[1]), pack_bf16_pair(acc[2], acc[3]),
                                                             pack_bf16_pair(acc[4], acc[5]), pack_bf16_pair(acc[6], acc[7]));
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (d0 + e < max_d) dst[d0 + e] = to_bf(acc[e]);
            }
        }
    }
}
// Copy of gemm_bf16_staged_kernel for the limit test. BKT = columns staged per step. F bit 0: no mma (the fragments
// are loaded and folded into the accumulators with xor); bit 1: global loads and shared-memory stores in step 0
// only; bit 2: no block barriers after step 0 (with bit 1); bit 3: the loads of step s + 1 are issued before the
// barriers of step s (same output as the production kernel).
template <int BKT, int F>
__global__ void __launch_bounds__(128) p7a_gemm_probe_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out_bf16, int rows, int N, int K) {
    constexpr int KV = BKT / 8;
    constexpr int NX = 16 * KV / 128;
    constexpr int NW = 64 * KV / 128;
    __shared__ __align__(16) uint16_t sx[16][BKT];
    __shared__ __align__(16) uint16_t sw[64][BKT];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int t0 = static_cast<int>(blockIdx.y) * 16;
    if (t0 >= rows) return;
    const int n_warp_base = warp * 16;
    float acc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    uint4 xv[NX], wv[NW];
    auto load = [&](int k0) {
#pragma unroll
        for (int p = 0; p < NX; ++p) {
            const int idx = tid + p * 128;
            const int lr = min(t0 + idx / KV, rows - 1);
            xv[p] = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(lr) * K + k0 + (idx % KV) * 8));
        }
#pragma unroll
        for (int p = 0; p < NW; ++p) {
            const int idx = tid + p * 128;
            wv[p] = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(idx / KV) * K + k0 + (idx % KV) * 8));
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int p = 0; p < NX; ++p) {
            const int idx = tid + p * 128;
            *reinterpret_cast<uint4*>(&sx[idx / KV][(idx % KV) * 8]) = xv[p];
        }
#pragma unroll
        for (int p = 0; p < NW; ++p) {
            const int idx = tid + p * 128;
            *reinterpret_cast<uint4*>(&sw[idx / KV][(idx % KV) * 8]) = wv[p];
        }
    };
    if (F & 8) load(0);
    for (int k0 = 0; k0 < K; k0 += BKT) {
        if (!(F & 2) || k0 == 0) {
            if (!(F & 8)) load(k0);
            store();
            if ((F & 8) && k0 + BKT < K) load(k0 + BKT);
        }
        if (!(F & 4) || k0 == 0) __syncthreads();
        for (int kk = 0; kk < BKT; kk += 32) {
            uint32_t b_lo[2][2], b_hi[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int wr = warp * 16 + nt * 8 + g;
                b_lo[nt][0] = *reinterpret_cast<const uint32_t*>(&sw[wr][kk + 2 * t]);
                b_lo[nt][1] = *reinterpret_cast<const uint32_t*>(&sw[wr][kk + 2 * t + 8]);
                b_hi[nt][0] = *reinterpret_cast<const uint32_t*>(&sw[wr][kk + 16 + 2 * t]);
                b_hi[nt][1] = *reinterpret_cast<const uint32_t*>(&sw[wr][kk + 16 + 2 * t + 8]);
            }
            const int r0 = g, r1 = g + 8;
            const uint32_t a_lo0 = *reinterpret_cast<const uint32_t*>(&sx[r0][kk + 2 * t]);
            const uint32_t a_lo1 = *reinterpret_cast<const uint32_t*>(&sx[r1][kk + 2 * t]);
            const uint32_t a_lo2 = *reinterpret_cast<const uint32_t*>(&sx[r0][kk + 2 * t + 8]);
            const uint32_t a_lo3 = *reinterpret_cast<const uint32_t*>(&sx[r1][kk + 2 * t + 8]);
            const uint32_t a_hi0 = *reinterpret_cast<const uint32_t*>(&sx[r0][kk + 16 + 2 * t]);
            const uint32_t a_hi1 = *reinterpret_cast<const uint32_t*>(&sx[r1][kk + 16 + 2 * t]);
            const uint32_t a_hi2 = *reinterpret_cast<const uint32_t*>(&sx[r0][kk + 16 + 2 * t + 8]);
            const uint32_t a_hi3 = *reinterpret_cast<const uint32_t*>(&sx[r1][kk + 16 + 2 * t + 8]);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                if (F & 1) {
                    const uint32_t m = a_lo0 ^ a_lo1 ^ a_lo2 ^ a_lo3 ^ a_hi0 ^ a_hi1 ^ a_hi2 ^ a_hi3 ^ b_lo[nt][0] ^ b_lo[nt][1] ^ b_hi[nt][0] ^ b_hi[nt][1];
                    acc[nt][0] = __uint_as_float(__float_as_uint(acc[nt][0]) ^ m);
                } else {
                    mma_bf16_m16n8k16(acc[nt], a_lo0, a_lo1, a_lo2, a_lo3, b_lo[nt][0], b_lo[nt][1]);
                    mma_bf16_m16n8k16(acc[nt], a_hi0, a_hi1, a_hi2, a_hi3, b_hi[nt][0], b_hi[nt][1]);
                }
            }
        }
        if (!(F & 4)) __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int c0 = n_warp_base + nt * 8 + 2 * t;
        if (t0 + g < rows) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(t0 + g) * N + c0) = __floats2bfloat162_rn(acc[nt][0], acc[nt][1]);
        if (t0 + g + 8 < rows) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(t0 + g + 8) * N + c0) = __floats2bfloat162_rn(acc[nt][2], acc[nt][3]);
    }
}
// 50 MB of 16 B stores with the grid of the rel kernel and no arithmetic (store floor of the table).
__global__ void __launch_bounds__(128) p7a_rel_store_kernel(__nv_bfloat16* __restrict__ rel_tab, int rel_extent) {
    const uint32_t v = blockIdx.x * 2654435761u + threadIdx.x;
    __nv_bfloat16* dst = rel_tab + static_cast<size_t>(blockIdx.x) * rel_extent;
    for (int d0 = threadIdx.x * 8; d0 < rel_extent; d0 += 1024) *reinterpret_cast<uint4*>(dst + d0) = make_uint4(v, v, v, v);
}
}  // namespace
}  // namespace ink4060
using namespace ink4060;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_));                        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

template <typename T>
static T* up(const std::vector<T>& h) {
    T* d;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <typename T>
static T* dalloc(size_t n) {
    T* d;
    CK(cudaMalloc(&d, n * sizeof(T)));
    CK(cudaMemset(d, 0, n * sizeof(T)));
    return d;
}
static std::vector<float> gen_f32(size_t n, uint32_t seed, float sd) {
    std::vector<float> h(n);
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, sd);
    for (auto& v : h) v = nd(g);
    return h;
}
static std::vector<__nv_bfloat16> gen_bf16(size_t n, uint32_t seed, float mean, float sd) {
    std::vector<__nv_bfloat16> h(n);
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(mean, sd);
    for (auto& v : h) v = __float2bfloat16(nd(g));
    return h;
}
static cudaEvent_t g_e0, g_e1;
struct Tm {
    double mn, med;
};
template <class FA>
static Tm time1(FA&& fa, int reps, int samples = 7) {
    for (int i = 0; i < 2; ++i) fa();
    CK(cudaDeviceSynchronize());
    std::vector<double> va;
    for (int s = 0; s < samples; ++s) {
        float ms = 0.0f;
        CK(cudaEventRecord(g_e0));
        for (int i = 0; i < reps; ++i) fa();
        CK(cudaEventRecord(g_e1));
        CK(cudaEventSynchronize(g_e1));
        CK(cudaEventElapsedTime(&ms, g_e0, g_e1));
        va.push_back(ms / reps);
    }
    std::sort(va.begin(), va.end());
    return {va[0], va[va.size() / 2]};
}
// A and B measured in turns.
template <class FA, class FB>
static void time2(FA&& fa, FB&& fb, int reps, Tm& ta, Tm& tb) {
    for (int i = 0; i < 2; ++i) {
        fa();
        fb();
    }
    CK(cudaDeviceSynchronize());
    std::vector<double> va, vb;
    for (int s = 0; s < 7; ++s) {
        float ms = 0.0f;
        CK(cudaEventRecord(g_e0));
        for (int i = 0; i < reps; ++i) fa();
        CK(cudaEventRecord(g_e1));
        CK(cudaEventSynchronize(g_e1));
        CK(cudaEventElapsedTime(&ms, g_e0, g_e1));
        va.push_back(ms / reps);
        CK(cudaEventRecord(g_e0));
        for (int i = 0; i < reps; ++i) fb();
        CK(cudaEventRecord(g_e1));
        CK(cudaEventSynchronize(g_e1));
        CK(cudaEventElapsedTime(&ms, g_e0, g_e1));
        vb.push_back(ms / reps);
    }
    std::sort(va.begin(), va.end());
    std::sort(vb.begin(), vb.end());
    ta = {va[0], va[3]};
    tb = {vb[0], vb[3]};
}
// Number of different elements; prints the first one.
static size_t diff_elems(const char* what, const void* a, const void* b, size_t n_elem, size_t elem, size_t cols) {
    std::vector<uint8_t> ha(n_elem * elem), hb(n_elem * elem);
    CK(cudaMemcpy(ha.data(), a, n_elem * elem, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), b, n_elem * elem, cudaMemcpyDeviceToHost));
    size_t d = 0, first = 0;
    for (size_t i = 0; i < n_elem; ++i) {
        if (std::memcmp(&ha[i * elem], &hb[i * elem], elem) != 0) {
            if (!d) first = i;
            ++d;
        }
    }
    if (d) {
        uint32_t va = 0, vb = 0;
        std::memcpy(&va, &ha[first * elem], elem);
        std::memcpy(&vb, &hb[first * elem], elem);
        std::printf("    DIFF %s: %zu of %zu elements; first at row %zu col %zu: ref %08x new %08x\n", what, d, n_elem, first / cols, first % cols, va, vb);
    }
    return d;
}

// ---------------------------------------------------------------------------------------------------------------
// Controller chain
// ---------------------------------------------------------------------------------------------------------------
struct Ctrl {
    int rows, C, rank;
    float eps;
    __nv_bfloat16 *bank0, *bank1;
    float* q[4];
    float* h[3];
    float *hm_src, *hm;
    __nv_bfloat16 *down[4], *forget[4], *gain[4], *normw[4];
    float *msg, *gated;
    __nv_bfloat16 *ctrl_in, *zeta;
};
struct CtrlOut {
    __nv_bfloat16* u[4];      // 3 attention roles, MLP role
    __nv_bfloat16* zeta[4];
    float* gated[4];          // role 3: copy of the in-place output
};
// stress: 0 = normal data; 1 = rows with zeros, equal banks, large and tiny values, saturated gates
static Ctrl make_ctrl(int rows, int stress) {
    Ctrl c{};
    c.rows = rows;
    c.C = 2304;
    c.rank = 64;
    c.eps = 1e-6f;
    const size_t C = c.C;
    const size_t rc = static_cast<size_t>(rows) * C;
    auto b0 = gen_bf16(rc, 11, 0.0f, 1.0f);
    auto b1 = gen_bf16(rc, 12, 0.0f, 1.0f);
    std::vector<std::vector<float>> hs;
    for (int r = 0; r < 3; ++r) hs.push_back(gen_f32(rc, 70 + r, 1.0f));
    auto hm = gen_f32(rc, 80, 1.0f);
    if (stress) {
        for (int row = 0; row < rows; ++row) {
            const int kind = row % 11;
            for (size_t i = 0; i < C; ++i) {
                const size_t o = static_cast<size_t>(row) * C + i;
                if (kind == 1) b0[o] = __float2bfloat16(0.0f);                      // zero bank row
                if (kind == 2) { b0[o] = __float2bfloat16(0.0f); b1[o] = __float2bfloat16(0.0f); }
                if (kind == 3) b1[o] = b0[o];                                       // equal banks: softmax tie
                if (kind == 4) { hs[0][o] = 0.0f; hs[1][o] = 0.0f; hs[2][o] = 0.0f; hm[o] = 0.0f; }   // zero h
                if (kind == 5) { hs[0][o] *= 1e-20f; hs[1][o] *= 1e20f; hs[2][o] *= 1e-30f; hm[o] *= 3e18f; }
                if (kind == 6) b0[o] = __float2bfloat16(__bfloat162float(b0[o]) * 1e4f);
                if (kind == 7) b1[o] = __float2bfloat16(__bfloat162float(b1[o]) * 1e-18f);
                if (kind == 8 && i % 7 == 0) { hs[0][o] = -0.0f; hm[o] = -0.0f; }
                if (kind == 9) { hs[0][o] = 1e-42f; hm[o] = -1e-41f; }              // denormal h
            }
        }
    }
    c.bank0 = up(b0);
    c.bank1 = up(b1);
    for (int r = 0; r < 4; ++r) {
        c.q[r] = up(gen_f32(C, 20 + r, stress ? 3.0f : 0.05f));
        c.down[r] = up(gen_bf16(static_cast<size_t>(c.rank) * 2 * C, 30 + r, 0.0f, stress ? 0.2f : 0.02f));
        c.forget[r] = up(gen_bf16(C * c.rank, 40 + r, 0.0f, 0.05f));
        c.gain[r] = up(gen_bf16(C * c.rank, 50 + r, 0.0f, 0.05f));
        c.normw[r] = up(gen_bf16(C, 60 + r, 1.0f, 0.05f));
    }
    for (int r = 0; r < 3; ++r) c.h[r] = up(hs[r]);
    c.hm_src = up(hm);
    c.hm = dalloc<float>(rc);
    c.msg = dalloc<float>(rc);
    c.gated = dalloc<float>(rc);
    c.ctrl_in = dalloc<__nv_bfloat16>(2 * rc);
    c.zeta = dalloc<__nv_bfloat16>(static_cast<size_t>(rows) * c.rank);
    return c;
}
static void free_ctrl(Ctrl& c) {
    CK(cudaFree(c.bank0)); CK(cudaFree(c.bank1));
    for (int r = 0; r < 4; ++r) { CK(cudaFree(c.q[r])); CK(cudaFree(c.down[r])); CK(cudaFree(c.forget[r])); CK(cudaFree(c.gain[r])); CK(cudaFree(c.normw[r])); }
    for (int r = 0; r < 3; ++r) CK(cudaFree(c.h[r]));
    CK(cudaFree(c.hm_src)); CK(cudaFree(c.hm)); CK(cudaFree(c.msg)); CK(cudaFree(c.gated)); CK(cudaFree(c.ctrl_in)); CK(cudaFree(c.zeta));
}
static CtrlOut make_out(const Ctrl& c, bool with_dbg) {
    CtrlOut o{};
    const size_t rc = static_cast<size_t>(c.rows) * c.C;
    for (int r = 0; r < 4; ++r) {
        o.u[r] = dalloc<__nv_bfloat16>(rc);
        if (with_dbg) {
            o.zeta[r] = dalloc<__nv_bfloat16>(static_cast<size_t>(c.rows) * c.rank);
            o.gated[r] = dalloc<float>(rc);
        }
    }
    return o;
}
static void free_out(CtrlOut& o) {
    for (int r = 0; r < 4; ++r) {
        CK(cudaFree(o.u[r]));
        if (o.zeta[r]) CK(cudaFree(o.zeta[r]));
        if (o.gated[r]) CK(cudaFree(o.gated[r]));
    }
}
static void reset_hm(const Ctrl& c) {
    CK(cudaMemcpyAsync(c.hm, c.hm_src, static_cast<size_t>(c.rows) * c.C * sizeof(float), cudaMemcpyDeviceToDevice, 0));
}
static const float* h_of(const Ctrl& c, int r, bool shared_h) { return shared_h ? c.h[0] : c.h[r]; }

// The reference launches of ModelRunner::enqueue_48_visits for one controller visit. dbg: zeta and the gate output
// of each role go to their own buffers (for the comparison).
static void ref_visit(const Ctrl& c, const CtrlOut& o, bool shared_h, bool dbg) {
    const int n = c.rows;
    reset_hm(c);
    for (int r = 0; r < 3; ++r) {
        __nv_bfloat16* zeta = dbg ? o.zeta[r] : c.zeta;
        float* gated = dbg ? o.gated[r] : c.gated;
        launch_loop_messages_role(c.bank0, c.bank1, c.q[r], c.msg, n, c.C, c.eps, 0);
        launch_loop_gate(h_of(c, r, shared_h), c.msg, c.down[r], c.forget[r], c.gain[r], zeta, gated, n, c.C, c.rank, c.eps, 0, c.ctrl_in);
        launch_rms_norm_bf16(nullptr, gated, c.normw[r], o.u[r], n, c.C, c.eps, 0);
    }
    launch_loop_messages_role(c.bank0, c.bank1, c.q[3], c.msg, n, c.C, c.eps, 0);
    launch_loop_gate(c.hm, c.msg, c.down[3], c.forget[3], c.gain[3], dbg ? o.zeta[3] : c.zeta, c.hm, n, c.C, c.rank, c.eps, 0, c.ctrl_in);
    launch_rms_norm_bf16(nullptr, c.hm, c.normw[3], o.u[3], n, c.C, c.eps, 0);
    if (dbg) CK(cudaMemcpyAsync(o.gated[3], c.hm, static_cast<size_t>(n) * c.C * sizeof(float), cudaMemcpyDeviceToDevice, 0));
}
static int g_fused_fail = 0;
static void fill_role(CtrlPfArgs& a, int slot, const Ctrl& c, const CtrlOut& o, int r, const float* h) {
    a.query[slot] = c.q[r];
    a.h[slot] = h;
    a.down[slot] = c.down[r];
    a.forget[slot] = c.forget[r];
    a.gain[slot] = c.gain[r];
    a.norm_w[slot] = c.normw[r];
    a.u[slot] = o.u[r];
}
// mode 1: four launches of one role. mode 3: one launch of the three attention roles, one launch of the MLP role.
// mlp_gated: 0 = no gate output, 1 = gate output in place (as the reference). dbg: zeta and gate output of each role
// (mode 1 only).
static void fused_visit(const Ctrl& c, const CtrlOut& o, int mode, bool shared_h, int mlp_gated, bool dbg) {
    const int n = c.rows;
    reset_hm(c);
    if (mode == 3) {
        CtrlPfArgs a{};
        for (int r = 0; r < 3; ++r) fill_role(a, r, c, o, r, h_of(c, r, shared_h));
        if (!launch_loop_ctrl_prefill(c.bank0, c.bank1, a, 3, n, c.C, c.rank, c.eps, 0)) ++g_fused_fail;
    } else {
        for (int r = 0; r < 3; ++r) {
            CtrlPfArgs a{};
            fill_role(a, 0, c, o, r, h_of(c, r, shared_h));
            if (dbg) {
                a.zeta[0] = o.zeta[r];
                a.gated[0] = o.gated[r];
            }
            if (!launch_loop_ctrl_prefill(c.bank0, c.bank1, a, 1, n, c.C, c.rank, c.eps, 0)) ++g_fused_fail;
        }
    }
    CtrlPfArgs a{};
    fill_role(a, 0, c, o, 3, c.hm);
    if (dbg) a.zeta[0] = o.zeta[3];
    if (mlp_gated) a.gated[0] = c.hm;
    if (!launch_loop_ctrl_prefill(c.bank0, c.bank1, a, 1, n, c.C, c.rank, c.eps, 0)) ++g_fused_fail;
    if (dbg && mlp_gated) CK(cudaMemcpyAsync(o.gated[3], c.hm, static_cast<size_t>(n) * c.C * sizeof(float), cudaMemcpyDeviceToDevice, 0));
}

static size_t bits_case(int rows, int stress) {
    Ctrl c = make_ctrl(rows, stress);
    CtrlOut oa = make_out(c, true), ob = make_out(c, true);
    const size_t rc = static_cast<size_t>(rows) * c.C;
    size_t total = 0;
    for (int shared = 0; shared < 2; ++shared) {
        ref_visit(c, oa, shared != 0, true);
        CK(cudaDeviceSynchronize());
        // (a) one role per launch, with zeta and the gate output
        for (int r = 0; r < 4; ++r) {
            CK(cudaMemset(ob.u[r], 0x5a, rc * 2));
            CK(cudaMemset(ob.zeta[r], 0x5a, static_cast<size_t>(rows) * c.rank * 2));
            CK(cudaMemset(ob.gated[r], 0x5a, rc * 4));
        }
        fused_visit(c, ob, 1, shared != 0, 1, true);
        CK(cudaDeviceSynchronize());
        size_t d = 0;
        char nm[96];
        for (int r = 0; r < 4; ++r) {
            std::snprintf(nm, sizeof nm, "rows %d stress %d shared_h %d role %d zeta", rows, stress, shared, r);
            d += diff_elems(nm, oa.zeta[r], ob.zeta[r], static_cast<size_t>(rows) * c.rank, 2, c.rank);
            std::snprintf(nm, sizeof nm, "rows %d stress %d shared_h %d role %d gated", rows, stress, shared, r);
            d += diff_elems(nm, oa.gated[r], ob.gated[r], rc, 4, c.C);
            std::snprintf(nm, sizeof nm, "rows %d stress %d shared_h %d role %d u", rows, stress, shared, r);
            d += diff_elems(nm, oa.u[r], ob.u[r], rc, 2, c.C);
        }
        std::printf("  bits rows %4d stress %d shared_h %d, 4 launches of 1 role (zeta, gated, u): %s\n", rows, stress, shared, d ? "FAIL" : "IDENTICAL");
        total += d;
        // (b) three roles in one launch + the MLP role without a gate output
        for (int r = 0; r < 4; ++r) CK(cudaMemset(ob.u[r], 0x5a, rc * 2));
        fused_visit(c, ob, 3, shared != 0, 0, false);
        CK(cudaDeviceSynchronize());
        d = 0;
        for (int r = 0; r < 4; ++r) {
            std::snprintf(nm, sizeof nm, "rows %d stress %d shared_h %d role %d u (3-role launch)", rows, stress, shared, r);
            d += diff_elems(nm, oa.u[r], ob.u[r], rc, 2, c.C);
        }
        std::printf("  bits rows %4d stress %d shared_h %d, 3-role launch + MLP role (u): %s\n", rows, stress, shared, d ? "FAIL" : "IDENTICAL");
        total += d;
        std::fflush(stdout);
    }
    // the reference outputs must not be trivial
    {
        std::vector<uint16_t> hu(rc);
        CK(cudaMemcpy(hu.data(), oa.u[0], rc * 2, cudaMemcpyDeviceToHost));
        size_t nz = 0, nan = 0;
        for (uint16_t v : hu) {
            nz += (v & 0x7fffu) != 0;
            nan += (v & 0x7f80u) == 0x7f80u;
        }
        std::printf("  reference u[0]: %zu of %zu non-zero, %zu inf/nan\n", nz, rc, nan);
    }
    free_out(oa);
    free_out(ob);
    free_ctrl(c);
    return total;
}
static int run_bits() {
    const uint64_t n0 = ctrl_pf_launches();
    size_t total = 0;
    const int rows_list[] = {1024, 1000, 100, 47, 44, 33, 32, 17};
    for (int rows : rows_list) {
        for (int stress = 0; stress < 2; ++stress) total += bits_case(rows, stress);
    }
    // fall-back cases: the launcher must refuse and launch nothing
    {
        Ctrl c = make_ctrl(32, 0);
        CtrlOut o = make_out(c, false);
        CtrlPfArgs a{};
        fill_role(a, 0, c, o, 0, c.h[0]);
        const uint64_t m0 = ctrl_pf_launches();
        int refused = 0;
        refused += !launch_loop_ctrl_prefill(c.bank0, c.bank1, a, 1, 16, c.C, c.rank, c.eps, 0);
        refused += !launch_loop_ctrl_prefill(c.bank0, c.bank1, a, 1, 32, 2288, c.rank, c.eps, 0);
        refused += !launch_loop_ctrl_prefill(c.bank0, c.bank1, a, 1, 32, c.C, 32, c.eps, 0);
        refused += !launch_loop_ctrl_prefill(c.bank0, c.bank1, a, 2, 32, c.C, c.rank, c.eps, 0);   // role 1 not filled
        set_ctrl_pf_override(0);
        refused += !launch_loop_ctrl_prefill(c.bank0, c.bank1, a, 1, 32, c.C, c.rank, c.eps, 0);
        set_ctrl_pf_override(-1);
        std::printf("  fall-back: %d of 5 refused, launches counted %llu (must be 5 and 0)\n", refused,
                    static_cast<unsigned long long>(ctrl_pf_launches() - m0));
        if (refused != 5 || ctrl_pf_launches() != m0) ++total;
        free_out(o);
        free_ctrl(c);
    }
    std::printf("P7A bits: fused launches %llu, refused %d => %s\n", static_cast<unsigned long long>(ctrl_pf_launches() - n0), g_fused_fail,
                (total || g_fused_fail) ? "BITS_FAIL" : "BITS_OK");
    return (total || g_fused_fail) ? 1 : 0;
}

struct Sweep {
    uint4* buf;
    float* sink;
    size_t bytes;
    void run() const { p7a_sweep_read_kernel<<<136, 256>>>(buf, bytes / 16, sink); }
};
static Sweep make_sweep() {
    Sweep s{};
    s.bytes = size_t(64) << 20;
    s.buf = dalloc<uint4>(s.bytes / 16);
    s.sink = dalloc<float>(16);
    return s;
}

static int run_time(int rows, int reps) {
    Ctrl c = make_ctrl(rows, 0);
    CtrlOut oa = make_out(c, false), ob = make_out(c, false);
    Sweep sw = make_sweep();
    const size_t rc = static_cast<size_t>(rows) * c.C;
    for (int i = 0; i < 300; ++i) ref_visit(c, oa, false, false);   // warm the clock
    CK(cudaDeviceSynchronize());
    Tm cp = time1([&] { reset_hm(c); }, reps);
    Tm sp = time1([&] { sw.run(); }, reps);
    std::printf("P7A time rows %d: parts in each timed visit: input copy min %.4f ms; 64 MiB sweep min %.4f ms\n", rows, cp.mn, sp.mn);
    struct V {
        const char* name;
        int mode, mlp_gated, variant;
    };
    const V vs[] = {{"4 x 1 role", 1, 0, 0}, {"4 x 1 role, MLP gate output in place", 1, 1, 0}, {"3 roles + MLP role", 3, 0, 0}};
    for (int shared = 0; shared < 2; ++shared) {
        for (int swept = 0; swept < 2; ++swept) {
            for (const V& v : vs) {
                Tm ta, tb;
                time2(
                    [&] {
                        if (swept) sw.run();
                        ref_visit(c, oa, shared != 0, false);
                    },
                    [&] {
                        if (swept) sw.run();
                        fused_visit(c, ob, v.mode, shared != 0, v.mlp_gated, false);
                    },
                    reps, ta, tb);
                const double base = cp.mn + (swept ? sp.mn : 0.0);
                std::printf("P7A time %-8s %-5s | reference min %.4f med %.4f | fused (%s) min %.4f med %.4f | net of copy%s: %.4f -> %.4f ms per visit, "
                            "ratio %.3f | x 24: %.2f -> %.2f ms per chunk\n",
                            shared ? "shared h" : "own h", swept ? "swept" : "hot", ta.mn, ta.med, v.name, tb.mn, tb.med, swept ? " and sweep" : "",
                            ta.mn - base, tb.mn - base, (tb.mn - base) / (ta.mn - base), 24.0 * (ta.mn - base), 24.0 * (tb.mn - base));
                std::fflush(stdout);
            }
        }
    }
    // bits of the timed state
    ref_visit(c, oa, false, false);
    fused_visit(c, ob, 3, false, 0, false);
    CK(cudaDeviceSynchronize());
    size_t d = 0;
    for (int r = 0; r < 4; ++r) d += diff_elems("time u", oa.u[r], ob.u[r], rc, 2, c.C);
    // rows sweep of one fused role and of the reference role (hot, back to back)
    std::printf("P7A time: bits of the timed buffers %s; fused launcher refused %d\n", d ? "FAIL" : "IDENTICAL", g_fused_fail);
    for (int n : {64, 128, 256, 512, 1024}) {
        if (n > rows) continue;
        Ctrl cn = c;
        cn.rows = n;
        CtrlPfArgs a{};
        fill_role(a, 0, cn, ob, 0, cn.h[0]);
        Tm tf = time1([&] { launch_loop_ctrl_prefill(cn.bank0, cn.bank1, a, 1, n, cn.C, cn.rank, cn.eps, 0); }, reps);
        Tm tr = time1(
            [&] {
                launch_loop_messages_role(cn.bank0, cn.bank1, cn.q[0], cn.msg, n, cn.C, cn.eps, 0);
                launch_loop_gate(cn.h[0], cn.msg, cn.down[0], cn.forget[0], cn.gain[0], cn.zeta, cn.gated, n, cn.C, cn.rank, cn.eps, 0, cn.ctrl_in);
                launch_rms_norm_bf16(nullptr, cn.gated, cn.normw[0], oa.u[0], n, cn.C, cn.eps, 0);
            },
            reps);
        std::printf("P7A time one role, rows %4d, back to back: reference %.1f us, fused %.1f us (%.2f us per 16-row tile)\n", n, 1000.0 * tr.mn, 1000.0 * tf.mn,
                    1000.0 * tf.mn / (n / 16));
    }
    std::printf("P7A_BENCH_DONE time %s\n", (d || g_fused_fail) ? "FAIL" : "OK");
    return (d || g_fused_fail) ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Split of the reference chain by kernel
// ---------------------------------------------------------------------------------------------------------------
static const char* kKernelName[5] = {"message", "norm-concat", "gate down GEMM", "gate up", "RMSNorm"};
// kernel k (0..4) of role r, as launch_loop_messages_role / launch_loop_gate / launch_rms_norm_bf16 launch it
static void launch_one(const Ctrl& c, const CtrlOut& o, int r, int k, int n) {
    const float* h = (r == 3) ? c.hm : c.h[r];
    float* gated = (r == 3) ? c.hm : c.gated;
    switch (k) {
    case 0: loop_messages_role_kernel<<<n, 256, 0, 0>>>(c.bank0, c.bank1, c.q[r], c.msg, c.C, c.eps); break;
    case 1: loop_gate_norm_concat_kernel<<<n, 256, 0, 0>>>(h, c.msg, c.ctrl_in, c.C, c.eps); break;
    case 2: gemm_bf16_staged_kernel<<<dim3(1, (n + 15) / 16), 128, 0, 0>>>(c.ctrl_in, c.down[r], c.zeta, n, c.rank, 2 * c.C); break;
    case 3: loop_gate_up_tc_staged_kernel<<<dim3(c.C / 64, (n + 63) / 64), 128, 0, 0>>>(h, c.msg, c.zeta, c.forget[r], c.gain[r], gated, n, c.C, c.rank); break;
    default: rms_norm_bf16_kernel<<<n, 256, 0, 0>>>(nullptr, gated, c.normw[r], o.u[r], c.C, c.eps); break;
    }
}
static int run_split(int rows, int reps) {
    Ctrl c = make_ctrl(rows, 0);
    CtrlOut oa = make_out(c, false), ob = make_out(c, false);
    Sweep sw = make_sweep();
    const size_t rc = static_cast<size_t>(rows) * c.C;
    for (int i = 0; i < 300; ++i) ref_visit(c, oa, false, false);
    CK(cudaDeviceSynchronize());
    // 1. the direct launches are the launcher chain (bytes and time)
    ref_visit(c, oa, false, false);
    reset_hm(c);
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 5; ++k) launch_one(c, ob, r, k, rows);
    CK(cudaDeviceSynchronize());
    size_t d = 0;
    for (int r = 0; r < 4; ++r) d += diff_elems("split u", oa.u[r], ob.u[r], rc, 2, c.C);
    Tm cp = time1([&] { reset_hm(c); }, reps);
    Tm ta, tb;
    time2([&] { ref_visit(c, oa, false, false); },
          [&] {
              reset_hm(c);
              for (int r = 0; r < 4; ++r)
                  for (int k = 0; k < 5; ++k) launch_one(c, ob, r, k, rows);
          },
          reps, ta, tb);
    std::printf("P7A split rows %d: launcher chain %.4f ms, direct launches %.4f ms per visit (input copy %.4f ms in each); bytes %s\n", rows, ta.mn, tb.mn, cp.mn,
                d ? "DIFFER" : "equal");
    // 2. time of each kernel inside the chain: events between the launches; one visit before the timed visit
    {
        std::vector<cudaEvent_t> ev(21);
        for (auto& e : ev) CK(cudaEventCreate(&e));
        std::vector<std::vector<double>> acc(20);
        const int n_s = std::max(20, reps * 3);
        for (int s = 0; s < n_s; ++s) {
            reset_hm(c);
            for (int r = 0; r < 4; ++r)
                for (int k = 0; k < 5; ++k) launch_one(c, ob, r, k, rows);
            reset_hm(c);
            int e = 0;
            CK(cudaEventRecord(ev[e++]));
            for (int r = 0; r < 4; ++r) {
                for (int k = 0; k < 5; ++k) {
                    launch_one(c, ob, r, k, rows);
                    CK(cudaEventRecord(ev[e++]));
                }
            }
            CK(cudaEventSynchronize(ev[20]));
            for (int i = 0; i < 20; ++i) {
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev[i], ev[i + 1]));
                acc[i].push_back(ms);
            }
        }
        double sum_med = 0.0, per_k[5] = {0, 0, 0, 0, 0};
        std::printf("P7A split in-chain, us per launch (median of %d; min): rows %d\n", n_s, rows);
        for (int r = 0; r < 4; ++r) {
            std::printf("  role %d:", r);
            for (int k = 0; k < 5; ++k) {
                auto& v = acc[r * 5 + k];
                std::sort(v.begin(), v.end());
                const double med = v[v.size() / 2];
                sum_med += med;
                per_k[k] += med;
                std::printf(" %s %.1f (%.1f);", kKernelName[k], 1000.0 * med, 1000.0 * v[0]);
            }
            std::printf("\n");
        }
        std::printf("  sum of the medians %.4f ms per visit; per kernel class (4 roles):", sum_med);
        for (int k = 0; k < 5; ++k) std::printf(" %s %.1f us (%.1f %%);", kKernelName[k], 1000.0 * per_k[k], 100.0 * per_k[k] / sum_med);
        std::printf("\n  x 24 visits per chunk:");
        for (int k = 0; k < 5; ++k) std::printf(" %s %.2f ms;", kKernelName[k], 24.0 * per_k[k]);
        std::printf(" sum %.2f ms\n", 24.0 * sum_med);
        std::fflush(stdout);
    }
    // 3. each kernel alone: back to back (hot), after a 64 MiB sweep, and against the row count; empty launch of the grid
    {
        Tm sp = time1([&] { sw.run(); }, reps);
        // a valid input state for each kernel: one full chain of role 0
        for (int k = 0; k < 5; ++k) launch_one(c, ob, 0, k, rows);
        CK(cudaDeviceSynchronize());
        const dim3 grids[5] = {dim3(rows), dim3(rows), dim3(1, (rows + 15) / 16), dim3(c.C / 64, (rows + 63) / 64), dim3(rows)};
        const int threads[5] = {256, 256, 128, 128, 256};
        for (int k = 0; k < 5; ++k) {
            Tm th = time1([&] { launch_one(c, ob, 0, k, rows); }, 16);
            Tm ts = time1(
                [&] {
                    sw.run();
                    launch_one(c, ob, 0, k, rows);
                },
                8);
            Tm te = time1([&] { p7a_empty_kernel<<<grids[k], threads[k], 0, 0>>>(sw.sink); }, 16);
            std::printf("P7A split alone %-15s: back to back %.1f us; after a 64 MiB sweep %.1f us; empty launch of its grid (%u blocks x %d threads) %.1f us; rows:",
                        kKernelName[k], 1000.0 * th.mn, 1000.0 * (ts.mn - sp.mn), grids[k].x * grids[k].y, threads[k], 1000.0 * te.mn);
            for (int n : {64, 128, 256, 512, 1024}) {
                if (n > rows) continue;
                Tm tn = time1([&] { launch_one(c, ob, 0, k, n); }, 16);
                std::printf(" %d: %.1f;", n, 1000.0 * tn.mn);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
        Tm te = time1([&] { p7a_empty_kernel<<<1, 32, 0, 0>>>(sw.sink); }, 64);
        std::printf("P7A split: empty launch of 1 block x 32 threads %.2f us\n", 1000.0 * te.mn);
    }
    std::printf("P7A_BENCH_DONE split %s\n", d ? "FAIL" : "OK");
    return d ? 1 : 0;
}

// Limit test of the gate down GEMM and stage times of the fused kernel.
static int run_lim(int reps) {
    Ctrl c = make_ctrl(1024, 0);
    CtrlOut o = make_out(c, false);
    for (int i = 0; i < 300; ++i) ref_visit(c, o, false, false);
    CK(cudaDeviceSynchronize());
    // valid norm-concat input and reference zeta
    for (int k = 0; k < 3; ++k) launch_one(c, o, 0, k, 1024);
    __nv_bfloat16* z2 = dalloc<__nv_bfloat16>(static_cast<size_t>(1024) * c.rank);
    const int K = 2 * c.C;
    struct G {
        const char* name;
        std::function<void(int)> f;
        bool same;
    };
#define GP(BK, F) [&](int n) { p7a_gemm_probe_kernel<BK, F><<<dim3(1, (n + 15) / 16), 128, 0, 0>>>(c.ctrl_in, c.down[0], z2, n, c.rank, K); }
    const G gs[] = {
        {"production kernel (128 columns per step, 36 steps)", [&](int n) { gemm_bf16_staged_kernel<<<dim3(1, (n + 15) / 16), 128, 0, 0>>>(c.ctrl_in, c.down[0], z2, n, c.rank, K); }, true},
        {"copy, 128 columns", GP(128, 0), true},
        {"copy, 128 columns, no mma", GP(128, 1), false},
        {"copy, 128 columns, loads in step 0 only", GP(128, 2), false},
        {"copy, 128 columns, loads in step 0 only, no barriers", GP(128, 6), false},
        {"copy, 128 columns, no mma, loads in step 0 only, no barriers", GP(128, 7), false},
        {"copy, 128 columns, loads one step early", GP(128, 8), true},
        {"copy, 64 columns (72 steps)", GP(64, 0), true},
        {"copy, 256 columns (18 steps)", GP(256, 0), true},
        {"copy, 256 columns, loads one step early", GP(256, 8), true},
        {"copy, 256 columns, no mma", GP(256, 1), false},
    };
#undef GP
    size_t bad = 0;
    for (const G& g : gs) {
        std::printf("P7A lim gate down %-62s:", g.name);
        for (int n : {16, 64, 512, 1024}) {
            Tm t = time1([&] { g.f(n); }, 16);
            std::printf(" rows %d: %.1f us;", n, 1000.0 * t.mn);
        }
        if (g.same) {
            CK(cudaMemset(z2, 0x5a, static_cast<size_t>(1024) * c.rank * 2));
            g.f(1000);
            CK(cudaDeviceSynchronize());
            gemm_bf16_staged_kernel<<<dim3(1, 64), 128, 0, 0>>>(c.ctrl_in, c.down[0], c.zeta, 1024, c.rank, K);
            CK(cudaDeviceSynchronize());
            const size_t d = diff_elems("lim zeta", c.zeta, z2, static_cast<size_t>(1000) * c.rank, 2, c.rank);
            bad += d;
            std::printf(" bits %s", d ? "FAIL" : "same");
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    std::printf("P7A_BENCH_DONE lim %s\n", bad ? "FAIL" : "OK");
    return bad ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Global rel table
// ---------------------------------------------------------------------------------------------------------------
static int run_rel(int reps) {
    const int rows = 1024, H = 24, DREL = 16, REXT = 1024;
    const float rel_clip = 4.0f, floor_pos = 1024.0f, alpha = 0.25f;
    const size_t n_tab = static_cast<size_t>(rows) * H * REXT;
    __nv_bfloat16* raw = up(gen_bf16(static_cast<size_t>(rows) * H * DREL, 1, 0.0f, 1.0f));
    __nv_bfloat16* scale = up(gen_bf16(static_cast<size_t>(H) * DREL, 2, 1.0f, 0.2f));
    __nv_bfloat16* proj = up(gen_bf16(static_cast<size_t>(DREL) * REXT, 3, 0.0f, 0.5f));
    __nv_bfloat16* ta = dalloc<__nv_bfloat16>(n_tab);
    __nv_bfloat16* tb = dalloc<__nv_bfloat16>(n_tab);
    Sweep sw = make_sweep();
    const unsigned total_rh = static_cast<unsigned>(rows) * H;
    size_t total = 0;
    for (int pos0 : {36000, 0, 500, 1023}) {
        for (int is_global = 0; is_global < 2; ++is_global) {
            set_d10_override(0);
            launch_rel_table_prefill(raw, scale, proj, pos0, ta, rows, H, DREL, REXT, is_global, rel_clip, floor_pos, alpha, 0, nullptr);
            set_d10_override(-1);
            CK(cudaDeviceSynchronize());
            size_t d = 0;
            for (int nrh = 1; nrh <= 4; nrh *= 2) {
                CK(cudaMemset(tb, 0x5a, n_tab * 2));
                if (pos0 + 1 < REXT) {
                    // rows with fewer than REXT distances: the reference leaves the rest of the row as it is
                    set_d10_override(0);
                    CK(cudaMemset(ta, 0x5a, n_tab * 2));
                    launch_rel_table_prefill(raw, scale, proj, pos0, ta, rows, H, DREL, REXT, is_global, rel_clip, floor_pos, alpha, 0, nullptr);
                    set_d10_override(-1);
                }
                const unsigned nb = (total_rh + nrh - 1) / nrh;
                if (nrh == 1) p7a_rel_v8s_kernel<1><<<nb, 128, 0, 0>>>(raw, scale, proj, pos0, total_rh, tb, H, DREL, REXT, is_global, rel_clip, floor_pos, alpha);
                if (nrh == 2) p7a_rel_v8s_kernel<2><<<nb, 256, 0, 0>>>(raw, scale, proj, pos0, total_rh, tb, H, DREL, REXT, is_global, rel_clip, floor_pos, alpha);
                if (nrh == 4) p7a_rel_v8s_kernel<4><<<nb, 512, 0, 0>>>(raw, scale, proj, pos0, total_rh, tb, H, DREL, REXT, is_global, rel_clip, floor_pos, alpha);
                CK(cudaDeviceSynchronize());
                char nm[64];
                std::snprintf(nm, sizeof nm, "rel pos0 %d global %d nrh %d", pos0, is_global, nrh);
                d += diff_elems(nm, ta, tb, n_tab, 2, REXT);
            }
            std::printf("  rel bits pos0 %5d global %d: variants with 1, 2, 4 pairs per block against the reference kernel: %s\n", pos0, is_global, d ? "FAIL" : "IDENTICAL");
            total += d;
        }
    }
    Tm sp = time1([&] { sw.run(); }, reps);
    for (int pos0 : {36000, 0}) {
        const int is_global = 1;
        auto ref = [&] {
            set_d10_override(0);
            launch_rel_table_prefill(raw, scale, proj, pos0, ta, rows, H, DREL, REXT, is_global, rel_clip, floor_pos, alpha, 0, nullptr);
            set_d10_override(-1);
        };
        auto v8 = [&] {
            RelMultiArgs one{};
            one.pos0[0] = pos0;
            one.num_streams = 1;
            rel_table_v8_kernel<<<total_rh, 128, 0, 0>>>(raw, scale, proj, one, tb, H, DREL, REXT, is_global, rel_clip, floor_pos, alpha);
        };
        auto s1 = [&] { p7a_rel_v8s_kernel<1><<<total_rh, 128, 0, 0>>>(raw, scale, proj, pos0, total_rh, tb, H, DREL, REXT, is_global, rel_clip, floor_pos, alpha); };
        auto prod = [&] { launch_rel_table_prefill(raw, scale, proj, pos0 ? pos0 : 1023, tb, rows, H, DREL, REXT, is_global, rel_clip, floor_pos, alpha, 0, nullptr); };
        auto s2 = [&] { p7a_rel_v8s_kernel<2><<<(total_rh + 1) / 2, 256, 0, 0>>>(raw, scale, proj, pos0, total_rh, tb, H, DREL, REXT, is_global, rel_clip, floor_pos, alpha); };
        auto s4 = [&] { p7a_rel_v8s_kernel<4><<<(total_rh + 3) / 4, 512, 0, 0>>>(raw, scale, proj, pos0, total_rh, tb, H, DREL, REXT, is_global, rel_clip, floor_pos, alpha); };
        auto st = [&] { p7a_rel_store_kernel<<<total_rh, 128, 0, 0>>>(tb, REXT); };
        auto em = [&] { p7a_empty_kernel<<<total_rh, 128, 0, 0>>>(sw.sink); };
        struct K {
            const char* name;
            std::function<void()> f;
        };
        const K ks[] = {{"reference kernel", ref}, {"8-distance kernel (production)", v8}, {"no stack, 1 pair per block", s1}, {"production launcher (pos0 0: 1023)", prod}, {"no stack, 2 pairs per block", s2},
                        {"no stack, 4 pairs per block", s4}, {"16 B stores only", st}, {"empty blocks", em}};
        for (const K& k : ks) {
            Tm tb2 = time1([&] { k.f(); }, 16);
            Tm ts = time1(
                [&] {
                    k.f();
                    sw.run();
                },
                8);
            std::printf("P7A rel pos0 %5d %-32s: back to back %.1f us (median %.1f); with the write-back (launch + 64 MiB read - read) %.1f us\n", pos0, k.name,
                        1000.0 * tb2.mn, 1000.0 * tb2.med, 1000.0 * (ts.mn - sp.mn));
            std::fflush(stdout);
        }
    }
    std::printf("P7A_BENCH_DONE rel %s\n", total ? "BITS_FAIL" : "BITS_OK");
    return total ? 1 : 0;
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    CK(cudaFree(0));
    CK(cudaEventCreate(&g_e0));
    CK(cudaEventCreate(&g_e1));
    const int a2 = argc > 2 ? std::atoi(argv[2]) : 0;
    const int a3 = argc > 3 ? std::atoi(argv[3]) : 0;
    if (mode == "bits") return run_bits();
    if (mode == "split") return run_split(a2 > 0 ? a2 : 1024, a3 > 0 ? a3 : 10);
    if (mode == "time") return run_time(a2 > 0 ? a2 : 1024, a3 > 0 ? a3 : 10);
    if (mode == "rel") return run_rel(a2 > 0 ? a2 : 10);
    if (mode == "lim") return run_lim(a2 > 0 ? a2 : 10);
    if (mode == "all") {
        int rc = run_bits();
        rc |= run_split(1024, 10);
        rc |= run_time(1024, 10);
        rc |= run_rel(10);
        return rc;
    }
    std::printf("usage: p7a_bench bits | split [rows] [reps] | time [rows] [reps] | rel [reps] | all\n");
    return 2;
}
