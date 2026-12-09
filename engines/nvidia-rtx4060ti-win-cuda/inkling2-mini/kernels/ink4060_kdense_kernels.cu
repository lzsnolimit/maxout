// FP32 Q6_G32 GEMV for launches of 1..8 rows: the "row-tile" kernel (perf/pw-kdense, INK4060_KDENSE).
//
// It replaces gemv_q6_g32_kernel (1 row, ink4060_kernels.cu) and gemv_batch_q6_g32_kernel<R> (2..8 rows,
// ink4060_dspark_kernels.cu) with the same output bits. For each output element (row r, output n) those kernels do:
//   - for each weight group g of 32 columns: loc_g = fma(q_31, x_31, ... fma(q_1, x_1, fma(q_0, x_0, 0)) ...),
//     q = code - 32 as FP32, x = the BF16 input as FP32;
//   - 8 lanes; lane l owns the groups g = l, l + 8, l + 16, ...: acc_l = fma(loc_g, scale_g, acc_l) in this order;
//   - out = ((acc_0 + acc_4) + (acc_2 + acc_6)) + ((acc_1 + acc_5) + (acc_3 + acc_7))  (xor 4, 2, 1 shuffle sum).
// This kernel keeps each of these chains and the sum tree. It changes only which thread makes a chain.
//
// What limits the old kernels (measured, ablation): the load path of the SM. A thread loads 16 bytes of x for each
// 8 FMAs of each row. Here a thread makes the chains of NN consecutive outputs with one load of x (and one BF16
// conversion), so the loads for each FMA go down by the factor NN. The weight decode is not shared (each weight has
// one user). Tried and not kept (isolated bench, same bits): two threads for each lane (more warps for a small N: not
// faster), a shared-memory decode table (slower: its loads use the same load path), a register prefetch of the next
// weight group, a 5-instruction decode, 8 outputs for each thread (register spills).
#include "ink4060_kernels.cuh"

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace ink4060 {

namespace {

struct KdenseGroup {
    const __nv_bfloat16* x[kQ6GroupMax];
    const uint8_t* lo4[kQ6GroupMax];
    const uint8_t* hi2[kQ6GroupMax];
    const __half* sc[kQ6GroupMax];
    __nv_bfloat16* out_bf16[kQ6GroupMax];
    float* out_fp32[kQ6GroupMax];
    int N[kQ6GroupMax];
    int unit0[kQ6GroupMax + 1];   // first unit of matrix i; unit0[n] = all units
    int n;
    int K;
};

// A unit = NN consecutive outputs of one matrix = 8 lanes. 128 threads = 16 units for each block.
template <int ROWS, int NN>
__global__ void __launch_bounds__(128) gemv_q6_g32_rt_kernel(const KdenseGroup G) {
    const int lane = static_cast<int>(threadIdx.x & 7);
    const unsigned unit_mask = 0xffu << (((threadIdx.x & 31) >> 3) * 8);
    const int unit = static_cast<int>(blockIdx.x) * 16 + static_cast<int>(threadIdx.x >> 3);
    if (unit >= G.unit0[G.n]) return;   // a whole unit leaves: no shuffle crosses a unit
    int mi = 0;
#pragma unroll
    for (int i = 1; i < kQ6GroupMax; ++i) mi += (i < G.n && unit >= G.unit0[i]) ? 1 : 0;
    const int N = G.N[mi];
    const int K = G.K;
    const int n0 = (unit - G.unit0[mi]) * NN;
    const int ng = K >> 5;
    const __nv_bfloat16* x = G.x[mi];
    const uint8_t* r_lo[NN];
    const uint8_t* r_hi[NN];
    const __half* r_sc[NN];
#pragma unroll
    for (int j = 0; j < NN; ++j) {
        // outputs after the last one of the matrix read the last weight row again and store nothing
        const size_t row = static_cast<size_t>(n0 + j < N ? n0 + j : N - 1);
        r_lo[j] = G.lo4[mi] + row * static_cast<size_t>(K >> 1);
        r_hi[j] = G.hi2[mi] + row * static_cast<size_t>(K >> 2);
        r_sc[j] = G.sc[mi] + row * static_cast<size_t>(ng);
    }
    float acc[NN][ROWS];
#pragma unroll
    for (int j = 0; j < NN; ++j)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[j][r] = 0.0f;

    const int ngl = lane < ng ? (ng - lane + 7) >> 3 : 0;   // groups of this lane
    for (int i = 0; i < ngl; ++i) {
        const int g = lane + 8 * i;
        float sc[NN];
        float loc[NN][ROWS];
#pragma unroll
        for (int j = 0; j < NN; ++j) {
            sc[j] = 0.0f;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) loc[j][r] = 0.0f;
        }
        if (i < ngl) {
            uint4 c_lo[NN];
            uint2 c_hi[NN];
#pragma unroll
            for (int j = 0; j < NN; ++j) {
                c_lo[j] = __ldg(reinterpret_cast<const uint4*>(r_lo[j] + static_cast<size_t>(g) * 16));
                c_hi[j] = __ldg(reinterpret_cast<const uint2*>(r_hi[j] + static_cast<size_t>(g) * 8));
                sc[j] = __half2float(__ldg(r_sc[j] + g));
            }
            const int kbase = g << 5;
#pragma unroll
            for (int p = 0; p < 4; ++p) {   // 8 columns
                float q[NN][8];
#pragma unroll
                for (int j = 0; j < NN; ++j) {
                    const uint32_t lw = p == 0 ? c_lo[j].x : p == 1 ? c_lo[j].y : p == 2 ? c_lo[j].z : c_lo[j].w;
                    const uint32_t hw = ((p < 2 ? c_hi[j].x : c_hi[j].y) >> ((p & 1) ? 16 : 0)) & 0xffffu;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        q[j][e] = static_cast<float>(static_cast<int>(((lw >> (4 * e)) & 0xfu) | (((hw >> (2 * e)) & 3u) << 4)) - 32);
                    }
                }
                const int koff = kbase + p * 8;
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint4 u = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * K + koff));
                    float xf[8];
                    xf[0] = __uint_as_float((u.x & 0xffffu) << 16);
                    xf[1] = __uint_as_float(u.x & 0xffff0000u);
                    xf[2] = __uint_as_float((u.y & 0xffffu) << 16);
                    xf[3] = __uint_as_float(u.y & 0xffff0000u);
                    xf[4] = __uint_as_float((u.z & 0xffffu) << 16);
                    xf[5] = __uint_as_float(u.z & 0xffff0000u);
                    xf[6] = __uint_as_float((u.w & 0xffffu) << 16);
                    xf[7] = __uint_as_float(u.w & 0xffff0000u);
#pragma unroll
                    for (int e = 0; e < 8; ++e)
#pragma unroll
                        for (int j = 0; j < NN; ++j) loc[j][r] = __fmaf_rn(q[j][e], xf[e], loc[j][r]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NN; ++j)
#pragma unroll
            for (int r = 0; r < ROWS; ++r) acc[j][r] = __fmaf_rn(loc[j][r], sc[j], acc[j][r]);
    }
    __nv_bfloat16* ob = G.out_bf16[mi];
    float* of = G.out_fp32[mi];
#pragma unroll
    for (int j = 0; j < NN; ++j) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float v = acc[j][r];
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(unit_mask, v, o);
            if (lane == 0 && n0 + j < N) {
                if (ob) ob[static_cast<size_t>(r) * N + n0 + j] = __float2bfloat16_rn(v);
                if (of) of[static_cast<size_t>(r) * N + n0 + j] = v;
            }
        }
    }
}

template <int NN>
void kdense_launch(const Q6LinearDesc* d, int n, int rows, int K, cudaStream_t stream) {
    KdenseGroup G{};
    int units = 0;
    for (int i = 0; i < n; ++i) {
        G.x[i] = d[i].x;
        G.lo4[i] = d[i].lo4;
        G.hi2[i] = d[i].hi2;
        G.sc[i] = d[i].scales;
        G.out_bf16[i] = d[i].out_bf16;
        G.out_fp32[i] = d[i].out_fp32;
        G.N[i] = d[i].N;
        G.unit0[i] = units;
        units += (d[i].N + NN - 1) / NN;
    }
    for (int i = n; i <= kQ6GroupMax; ++i) G.unit0[i] = units;
    G.n = n;
    G.K = K;
    const int grid = (units + 15) / 16;
    switch (rows) {
        case 1: gemv_q6_g32_rt_kernel<1, NN><<<grid, 128, 0, stream>>>(G); break;
        case 2: gemv_q6_g32_rt_kernel<2, NN><<<grid, 128, 0, stream>>>(G); break;
        case 3: gemv_q6_g32_rt_kernel<3, NN><<<grid, 128, 0, stream>>>(G); break;
        case 4: gemv_q6_g32_rt_kernel<4, NN><<<grid, 128, 0, stream>>>(G); break;
        case 5: gemv_q6_g32_rt_kernel<5, NN><<<grid, 128, 0, stream>>>(G); break;
        case 6: gemv_q6_g32_rt_kernel<6, NN><<<grid, 128, 0, stream>>>(G); break;
        case 7: gemv_q6_g32_rt_kernel<7, NN><<<grid, 128, 0, stream>>>(G); break;
        default: gemv_q6_g32_rt_kernel<8, NN><<<grid, 128, 0, stream>>>(G); break;
    }
}

std::atomic<int> g_kdense_override{-1};
std::atomic<int> g_kdense_layout{0};   // 0 = selected by the launcher; else NN (tests)
std::atomic<uint64_t> g_kdense_launches{0};

int kdense_mask() {
    static const int env_mask = [] {
        const char* e = std::getenv("INK4060_KDENSE");
        return e ? std::atoi(e) : (kKdenseSingle | kKdenseGroup);
    }();
    if (reference_kernels_forced()) return 0;
    const int ov = g_kdense_override.load(std::memory_order_relaxed);
    return ov < 0 ? env_mask : ov;
}

// The kernel loads x 16 bytes at a time (as gemv_batch_q6_g32_kernel does; gemv_q6_g32_kernel reads single values).
bool kdense_x_aligned(const __nv_bfloat16* x) { return (reinterpret_cast<uintptr_t>(x) & 15u) == 0; }

void kdense_dispatch(const Q6LinearDesc* d, int n, int rows, int K, cudaStream_t stream) {
    int out_total = 0;
    for (int i = 0; i < n; ++i) out_total += d[i].N;
    int nn = g_kdense_layout.load(std::memory_order_relaxed);
    if (!nn) nn = kdense_select_layout(out_total, rows);
    g_kdense_launches.fetch_add(1, std::memory_order_relaxed);
    if (nn == 4) kdense_launch<4>(d, n, rows, K, stream);
    else if (nn == 2) kdense_launch<2>(d, n, rows, K, stream);
    else kdense_launch<1>(d, n, rows, K, stream);
}

}  // namespace

// Outputs for each thread, by the number of outputs of the launch and its rows (measured, isolated:
// tests/test_kdense.cu --bench, layout sweep). A launch needs enough warps for each SM; more outputs for each thread
// give fewer loads of x for each FMA.
int kdense_select_layout(int out_total, int rows) {
    if (out_total >= 16384) return 4;                 // the unembed
    if (out_total >= 8192) return rows >= 8 ? 4 : 2;  // the linears of a visit in one launch
    if (out_total < 512 || rows == 2 || rows == 3) return 1;
    return 2;                                         // Wo, single linears
}

void set_kdense_override(int mask) { g_kdense_override.store(mask); }
uint64_t kdense_launches() { return g_kdense_launches.load(); }
bool set_kdense_layout_override(int nn) {
    if (nn != 0 && nn != 1 && nn != 2 && nn != 4) return false;
    g_kdense_layout.store(nn);
    return true;
}

bool launch_gemv_q6_rt_group(const Q6LinearDesc* d, int n, int rows, int K, cudaStream_t stream) {
    if (!(kdense_mask() & kKdenseGroup) || n < 1 || n > kQ6GroupMax || rows < 1 || rows > kKdenseMaxRows || K <= 0) return false;
    for (int i = 0; i < n; ++i)
        if (d[i].N <= 0 || !kdense_x_aligned(d[i].x)) return false;
    kdense_dispatch(d, n, rows, K, stream);
    return true;
}

bool launch_gemv_q6_rt(
    const __nv_bfloat16* x, const uint8_t* lo4, const uint8_t* hi2, const __half* scales,
    __nv_bfloat16* out_bf16, float* out_fp32, int rows, int N, int K, cudaStream_t stream) {
    if (!(kdense_mask() & kKdenseSingle) || rows < 1 || rows > kKdenseMaxRows || N <= 0 || K <= 0 || !kdense_x_aligned(x)) return false;
    const Q6LinearDesc d{x, lo4, hi2, scales, out_bf16, out_fp32, N};
    kdense_dispatch(&d, 1, rows, K, stream);
    return true;
}

}  // namespace ink4060
