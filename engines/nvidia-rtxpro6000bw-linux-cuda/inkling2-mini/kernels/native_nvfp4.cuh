// Native path of the expert GEMMs (node X1). The NVFP4 weights go from device memory to the operand registers of
// the block-scaled FP4 tensor-core instruction with no decode; the activations are quantised to NVFP4 (one row
// scale amax / 1536 and one E4M3 scale for each 16 values). MXFP8 layers: the activations are quantised to MXFP8
// and written back as BF16 (each value is exact), and the BF16 kernels run on them.
// The path changes the output against the BF16 path: it is behind the switch MX_NATIVE (default off).
// The translation unit needs -gencode arch=compute_120a,code=sm_120a and -fmad=false.
//
// Operand map of mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col (lane = 4 g + tid),
// checked on the card by tools/mx_bench_native --probe:
//   a0: row g, values 8 tid .. 8 tid + 7 (value i in bits 4 i .. 4 i + 3);  a1: row g + 8, same values;
//   a2: row g, values 32 + 8 tid ..;  a3: row g + 8, values 32 + 8 tid ..
//   b0: column g, values 8 tid ..;  b1: column g, values 32 + 8 tid ..
//   c0, c1: row g, columns 2 tid and 2 tid + 1;  c2, c3: row g + 8
//   scale of A: byte q of the register of lane 4 g + kSfaTid0 is the scale of row g and values 16 q .. 16 q + 15;
//               lane 4 g + kSfaTid1 gives row g + 8.  Scale of B: lane 4 g + kSfbTid, column g.
// With the stored layout (value 2 j in the low nibble of byte j, rows along k) the registers b0 and b1 are the
// stored bytes 4 tid .. 4 tid + 3 and 16 + 4 tid .. of the 32 bytes of a K step, and the scale register is the 4
// stored scale codes of the step.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "engine/native_path.hpp"

namespace mxn {

// Which lane of a group of 4 gives the scale register (found by the probe; all lanes pass a valid register).
#ifndef MXN_SFA_TID0
#define MXN_SFA_TID0 0
#endif
#ifndef MXN_SFA_TID1
#define MXN_SFA_TID1 1
#endif

#ifdef MX_EMU
// The host test gives the model of the instruction.
void emu_mma_nvf4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb);
inline uint32_t ldw(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline void stw(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
#else
__device__ __forceinline__ uint32_t ldw(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ void stw(uint8_t* p, uint32_t v) { *reinterpret_cast<uint32_t*>(p) = v; }
#endif
#ifdef MX_EMU
// The host test gives the barrier of the lanes of one warp.
void emu_syncwarp();
inline void sync_warp() { emu_syncwarp(); }
inline uint4 ldq(const uint8_t* p) {
    uint4 v;
    std::memcpy(&v, p, 16);
    return v;
}
inline void stq(uint8_t* p, const uint4& v) { std::memcpy(p, &v, 16); }
#else
__device__ __forceinline__ void sync_warp() { __syncwarp(); }
__device__ __forceinline__ uint4 ldq(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ void stq(uint8_t* p, const uint4& v) { *reinterpret_cast<uint4*>(p) = v; }
#endif

// c = a x b + c with the block scales of both operands. All 32 lanes of the warp execute it.
__device__ __forceinline__ void mma_nvf4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa,
                                         uint32_t sfb) {
#ifdef MX_EMU
    emu_mma_nvf4(c, a0, a1, a2, a3, b0, b1, sfa, sfb);
#else
    float d0, d1, d2, d3;
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, {%14}, {%15,%16}, {%17}, {%18,%19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "r"(sfa), "h"(z), "h"(z), "r"(sfb),
          "h"(z), "h"(z));
    c[0] = d0;
    c[1] = d1;
    c[2] = d2;
    c[3] = d3;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Probe: n instructions of one warp on given registers. a: [n][32][4], b: [n][32][2], sfa, sfb: [n][32],
// out: [n][32][4] (the accumulators start at 0). Grid 1, block 32.
__global__ void k_nv_probe(const uint32_t* a, const uint32_t* b, const uint32_t* sfa, const uint32_t* sfb, float* out, int n) {
    const int l = threadIdx.x;
    for (int i = 0; i < n; ++i) {
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t* pa = a + (static_cast<int64_t>(i) * 32 + l) * 4;
        const uint32_t* pb = b + (static_cast<int64_t>(i) * 32 + l) * 2;
        mma_nvf4(c, pa[0], pa[1], pa[2], pa[3], pb[0], pb[1], sfa[i * 32 + l], sfb[i * 32 + l]);
        for (int j = 0; j < 4; ++j) out[(static_cast<int64_t>(i) * 32 + l) * 4 + j] = c[j];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Quantisation of BF16 rows to NVFP4. X: row r at X + r * x_stride (BF16 values, 16-byte aligned rows).
// Q: [rows][K / 2] packed values, QS: [rows][K / 16] E4M3 block scales, amax: [rows] largest |x| of the row.
// Grid: rows. Block: kNvqThreads (one thread for each block of 16 values; K <= 16 * kNvqThreads).
inline constexpr int kNvqThreads = 160;
struct NvqArgs {
    const uint16_t* X;
    int64_t x_stride;
    int K;
    uint8_t* Q;
    uint8_t* QS;
    float* amax;
};
__global__ void k_nvq(NvqArgs p) {
#ifdef MX_EMU
    static float bm[kNvqThreads + 16];
#else
    __shared__ float bm[kNvqThreads + 16];
#endif
    const int64_t row = blockIdx.x;
    const int b = threadIdx.x, nb = p.K / 16;
    float x[16];
    float m = 0.0f;
    if (b < nb) {
        // 16 BF16 values = two 16-byte loads (the rows are 16-byte aligned).
        const uint8_t* src = reinterpret_cast<const uint8_t*>(p.X + row * p.x_stride + b * 16);
        const uint4 v0 = ldq(src), v1 = ldq(src + 16);
        const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            x[j] = mx::bf16_to_f32(static_cast<uint16_t>(w[j >> 1] >> (16 * (j & 1))));
            m = maxf(m, absf(x[j]));
        }
    }
    // Row maximum in two steps: 16 threads take the maximum of 10 block maxima each, then each thread reads 16.
    bm[b] = m;
    __syncthreads();
    if (b < 16) {
        float gm = 0.0f;
#pragma unroll
        for (int i = 0; i < kNvqThreads / 16; ++i) gm = maxf(gm, bm[b * (kNvqThreads / 16) + i]);
        bm[kNvqThreads + b] = gm;
    }
    __syncthreads();
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = maxf(amax, bm[kNvqThreads + i]);
    if (b == 0) p.amax[row] = amax;
    if (b >= nb) return;
    const NvRow r = nv_row(amax);
    uint8_t bytes[8];
    const uint32_t code = nv_quant_block(x, r, bytes);
    uint8_t* q = p.Q + row * (p.K / 2) + b * 8;
    stw(q, static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) | (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24));
    stw(q + 4, static_cast<uint32_t>(bytes[4]) | (static_cast<uint32_t>(bytes[5]) << 8) | (static_cast<uint32_t>(bytes[6]) << 16) | (static_cast<uint32_t>(bytes[7]) << 24));
    p.QS[row * nb + b] = static_cast<uint8_t>(code);
}

// MXFP8 activation quantisation, written back as BF16. X, Y: rows of K BF16 values (strides in values). Thread i
// of the launch does block i of 32 values. Grid: ceil(rows * K / 32 / 256), block 256.
__global__ void k_mxq(const uint16_t* X, int64_t x_stride, uint16_t* Y, int64_t y_stride, int64_t rows, int K) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int nb = K / 32;
    if (i >= rows * nb) return;
    const int64_t row = i / nb;
    const int b = static_cast<int>(i % nb);
    // 32 BF16 values = four 16-byte loads and four 16-byte stores (the rows are 16-byte aligned).
    const uint8_t* src = reinterpret_cast<const uint8_t*>(X + row * x_stride + b * 32);
    uint8_t* dst = reinterpret_cast<uint8_t*>(Y + row * y_stride + b * 32);
    uint32_t w[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 v = ldq(src + 16 * j);
        w[4 * j] = v.x;
        w[4 * j + 1] = v.y;
        w[4 * j + 2] = v.z;
        w[4 * j + 3] = v.w;
    }
    float x[32], y[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) x[j] = mx::bf16_to_f32(static_cast<uint16_t>(w[j >> 1] >> (16 * (j & 1))));
    mx_quant_block(x, y);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint4 v;
        v.x = static_cast<uint32_t>(mx::f32_to_bf16(y[8 * j])) | (static_cast<uint32_t>(mx::f32_to_bf16(y[8 * j + 1])) << 16);
        v.y = static_cast<uint32_t>(mx::f32_to_bf16(y[8 * j + 2])) | (static_cast<uint32_t>(mx::f32_to_bf16(y[8 * j + 3])) << 16);
        v.z = static_cast<uint32_t>(mx::f32_to_bf16(y[8 * j + 4])) | (static_cast<uint32_t>(mx::f32_to_bf16(y[8 * j + 5])) << 16);
        v.w = static_cast<uint32_t>(mx::f32_to_bf16(y[8 * j + 6])) | (static_cast<uint32_t>(mx::f32_to_bf16(y[8 * j + 7])) << 16);
        stq(dst + 16 * j, v);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Grouped native NVFP4 GEMM. Tile t (GemmTile, slot = expert id): rows row0 .. row0 + rows - 1 (rows <= 16 MT) of
// the output, with the weights of the expert. Output value:
//   C[r][n] = bf16(acc * ((amax[arow(r)] * tile scale) * post)),  acc = sum over the K steps of the instruction.
struct NvnArgs {
    const uint8_t* A;        // [arows][K / 2] packed activations
    const uint8_t* AS;       // [arows][K / 16] activation block scales
    const float* amax;       // [arows]
    const int32_t* rowidx;   // nullptr (arow(r) = r) or the activation row of each output row
    const uint8_t* W;        // [E][N][K / 2] stored weights
    const uint8_t* S;        // [E][N][K / 16] stored block scales
    int N, K;                // K is a multiple of 64
    uint16_t* C;             // BF16 output, row r at C + r * c_stride
    int64_t c_stride;
    float post;              // 1 / 1536
};

// Grid: (ceil(N / (8 * CT * WC)), tiles). Block: 32 * WC threads. No shared memory and no barrier: each warp
// makes 16 MT rows x 8 CT columns. U: K steps whose loads are issued before their instructions.
template <int WC, int CT, int MT, int U>
__global__ void k_nvn(NvnArgs p, const mx::GemmTile* tiles) {
    const mx::GemmTile t = tiles[blockIdx.y];
    const int row0 = t.row0, rows = t.rows, expert = t.slot;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tid = lane & 3;
    const int n0 = blockIdx.x * (8 * CT * WC) + warp * (8 * CT);
    if (n0 >= p.N) return;
    const int kb = p.K / 2, ks = p.K / 16;

    // Weight row of this lane in each column tile (a column after the last one: the last one; not written).
    const uint8_t* wp[CT];
    const uint8_t* wsp[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        int n = n0 + ct * 8 + g;
        n = n < p.N ? n : p.N - 1;
        const int64_t wrow = static_cast<int64_t>(expert) * p.N + n;
        wp[ct] = p.W + wrow * kb + 4 * tid;
        wsp[ct] = p.S + wrow * ks;
    }
    // Activation rows g and g + 8 of each row tile (a row after the last one: the last row; not written).
    const uint8_t* ap[MT][2];
    const uint8_t* asp[MT];
    int64_t arow[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int lr = m * 16 + g + 8 * h;
            lr = lr < rows ? lr : rows - 1;
            arow[m][h] = p.rowidx ? p.rowidx[row0 + lr] : row0 + lr;
            ap[m][h] = p.A + arow[m][h] * kb + 4 * tid;
        }
        asp[m] = p.AS + arow[m][tid == MXN_SFA_TID1 ? 1 : 0] * ks;
    }

    float acc[MT][CT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) acc[m][ct][0] = acc[m][ct][1] = acc[m][ct][2] = acc[m][ct][3] = 0.0f;

    const int steps = p.K / 64;
    int s = 0;
    for (; s + U <= steps; s += U) {
        uint32_t b0[U][CT], b1[U][CT], sb[U][CT];
        uint32_t a[U][MT][4], sa[U][MT];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int off = (s + u) * 32, so = (s + u) * 4;
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                b0[u][ct] = ldw(wp[ct] + off);
                b1[u][ct] = ldw(wp[ct] + off + 16);
                sb[u][ct] = ldw(wsp[ct] + so);
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                a[u][m][0] = ldw(ap[m][0] + off);
                a[u][m][1] = ldw(ap[m][1] + off);
                a[u][m][2] = ldw(ap[m][0] + off + 16);
                a[u][m][3] = ldw(ap[m][1] + off + 16);
                sa[u][m] = ldw(asp[m] + so);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int ct = 0; ct < CT; ++ct)
                    mma_nvf4(acc[m][ct], a[u][m][0], a[u][m][1], a[u][m][2], a[u][m][3], b0[u][ct], b1[u][ct], sa[u][m], sb[u][ct]);
    }
    for (; s < steps; ++s) {
        const int off = s * 32, so = s * 4;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const uint32_t a0 = ldw(ap[m][0] + off), a1 = ldw(ap[m][1] + off), a2 = ldw(ap[m][0] + off + 16), a3 = ldw(ap[m][1] + off + 16);
            const uint32_t sa = ldw(asp[m] + so);
#pragma unroll
            for (int ct = 0; ct < CT; ++ct)
                mma_nvf4(acc[m][ct], a0, a1, a2, a3, ldw(wp[ct] + off), ldw(wp[ct] + off + 16), sa, ldw(wsp[ct] + so));
        }
    }

    // Output: a lane holds columns 2 tid and 2 tid + 1 of rows g and g + 8 of each tile.
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lr = m * 16 + g + 8 * h;
            if (lr >= rows) continue;
            const float rs = (p.amax[arow[m][h]] * t.scale) * p.post;
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int n = n0 + ct * 8 + tid * 2;
                if (n >= p.N) continue;
                uint16_t* c = p.C + static_cast<int64_t>(row0 + lr) * p.c_stride + n;
                c[0] = mx::f32_to_bf16(acc[m][ct][2 * h] * rs);
                if (n + 1 < p.N) c[1] = mx::f32_to_bf16(acc[m][ct][2 * h + 1] * rs);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The same GEMM with staged weights. Measured on the card (node N6, read-only kernels; docs/idea-log-X1.md): the
// memory system gives its full rate only when one load instruction of a warp reads a full line of 128 bytes of
// each row that it reads. Here a load instruction of a warp reads 128 stored bytes (256 values, 4 K steps) of
// each of 4 weight rows (8 lanes for each row, 16 bytes for each lane) and stores them in the shared memory of
// the warp; the lanes then take their operand words from shared memory. The loads of chunk c + 1 are issued
// before the instructions of chunk c. The block scales of the weight rows of the warp are staged one time.
// The warps of a CTA do not share data: the only barrier is the barrier of the lanes of a warp.
// Conditions: W is 16-byte aligned, K is a multiple of 64 and K <= 2304. Same output values as k_nvn.
template <int WC, int CT>
struct NvsLayout {
    static constexpr int rows = 8 * CT;                 // weight rows of a warp
    static constexpr int scale_row = 144;               // bytes of the staged scales of one row (K <= 2304)
    static constexpr int warp_bytes = rows * (128 + scale_row);
    static constexpr int bytes = WC * warp_bytes;
};
template <int WC, int CT, int MT>
__global__ void k_nvs(NvnArgs p, const mx::GemmTile* tiles) {
    using L = NvsLayout<WC, CT>;
#ifdef MX_EMU
    static __align__(16) uint8_t smem[L::bytes];
#else
    __shared__ __align__(16) uint8_t smem[L::bytes];
#endif
    const mx::GemmTile t = tiles[blockIdx.y];
    const int row0 = t.row0, rows = t.rows, expert = t.slot;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tid = lane & 3;
    const int n0 = blockIdx.x * (8 * CT * WC) + warp * (8 * CT);
    if (n0 >= p.N) return;
    const int kb = p.K / 2, ks = p.K / 16;
    uint8_t* const sd = smem + warp * L::warp_bytes;
    uint8_t* const ss = sd + L::rows * 128;
    const uint8_t* const wbase = p.W + static_cast<int64_t>(expert) * p.N * kb;
    const uint8_t* const sbase = p.S + static_cast<int64_t>(expert) * p.N * ks;

    // Block scales of the weight rows of the warp: 32 lanes x 4 bytes of one row in one load instruction.
    const int sw = ks / 4;
#pragma unroll
    for (int rr = 0; rr < L::rows; ++rr) {
        int n = n0 + rr;
        n = n < p.N ? n : p.N - 1;
        for (int w = lane; w < sw; w += 32) stw(ss + rr * L::scale_row + 4 * w, ldw(sbase + static_cast<int64_t>(n) * ks + 4 * w));
    }
    // The weight rows of this lane in the load instructions: instruction i reads rows 4 i .. 4 i + 3.
    const uint8_t* lp[2 * CT];
    const int piece = lane & 7;
#pragma unroll
    for (int i = 0; i < 2 * CT; ++i) {
        int n = n0 + i * 4 + (lane >> 3);
        n = n < p.N ? n : p.N - 1;
        lp[i] = wbase + static_cast<int64_t>(n) * kb + piece * 16;
    }
    // Activation rows g and g + 8 of each row tile (as k_nvn).
    const uint8_t* ap[MT][2];
    const uint8_t* asp[MT];
    int64_t arow[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int lr = m * 16 + g + 8 * h;
            lr = lr < rows ? lr : rows - 1;
            arow[m][h] = p.rowidx ? p.rowidx[row0 + lr] : row0 + lr;
            ap[m][h] = p.A + arow[m][h] * kb + 4 * tid;
        }
        asp[m] = p.AS + arow[m][tid == MXN_SFA_TID1 ? 1 : 0] * ks;
    }
    float acc[MT][CT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) acc[m][ct][0] = acc[m][ct][1] = acc[m][ct][2] = acc[m][ct][3] = 0.0f;

    const int chunks = (kb + 127) / 128;
    uint4 v[2 * CT];
    {
        const int cb = kb < 128 ? kb : 128;
#pragma unroll
        for (int i = 0; i < 2 * CT; ++i)
            if (piece * 16 < cb) v[i] = ldq(lp[i]);
    }
    for (int c = 0; c < chunks; ++c) {
        const int cb = kb - c * 128 < 128 ? kb - c * 128 : 128;
#pragma unroll
        for (int i = 0; i < 2 * CT; ++i)
            if (piece * 16 < cb) stq(sd + (i * 4 + (lane >> 3)) * 128 + piece * 16, v[i]);
        sync_warp();
        if (c + 1 < chunks) {
            const int nb = kb - (c + 1) * 128 < 128 ? kb - (c + 1) * 128 : 128;
#pragma unroll
            for (int i = 0; i < 2 * CT; ++i)
                if (piece * 16 < nb) v[i] = ldq(lp[i] + (c + 1) * 128);
        }
        const int nsteps = cb / 32;
        for (int st = 0; st < nsteps; ++st) {
            const int s = c * 4 + st, off = s * 32, so = s * 4;
            uint32_t a[MT][4], sa[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                a[m][0] = ldw(ap[m][0] + off);
                a[m][1] = ldw(ap[m][1] + off);
                a[m][2] = ldw(ap[m][0] + off + 16);
                a[m][3] = ldw(ap[m][1] + off + 16);
                sa[m] = ldw(asp[m] + so);
            }
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const uint8_t* row = sd + (ct * 8 + g) * 128 + st * 32 + 4 * tid;
                const uint32_t b0 = ldw(row), b1 = ldw(row + 16);
                const uint32_t sb = ldw(ss + (ct * 8 + g) * L::scale_row + so);
#pragma unroll
                for (int m = 0; m < MT; ++m) mma_nvf4(acc[m][ct], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1, sa[m], sb);
            }
        }
        sync_warp();
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lr = m * 16 + g + 8 * h;
            if (lr >= rows) continue;
            const float rs = (p.amax[arow[m][h]] * t.scale) * p.post;
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int n = n0 + ct * 8 + tid * 2;
                if (n >= p.N) continue;
                uint16_t* cc = p.C + static_cast<int64_t>(row0 + lr) * p.c_stride + n;
                cc[0] = mx::f32_to_bf16(acc[m][ct][2 * h] * rs);
                if (n + 1 < p.N) cc[1] = mx::f32_to_bf16(acc[m][ct][2 * h + 1] * rs);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The same GEMM for many rows of each expert (prefill chunks). In k_nvn each warp loads the packed activation
// words of its row tiles from device memory: with 64 rows in a tile these loads are 3 times the weight bytes
// (each warp of each column range reads them again). Here the threads of the CTA copy the packed activations and
// their block scales of one chunk of 256 values (128 bytes of each of the 16 MT rows) to shared memory one time,
// and all warps take their operand words from there. The weight words come from device memory as in k_nvn; the
// loads of the 4 K steps of a chunk are issued before the instructions of the chunk.
// Two barriers of the CTA for each chunk. Same output values as k_nvn.
template <int MT>
struct NvpLayout {
    static constexpr int rows = 16 * MT;
    static constexpr int oScale = rows * 128;            // 16 bytes of block scales for each row and chunk
    static constexpr int oRow = oScale + rows * 16;      // activation row index of each tile row (int64)
    static constexpr int bytes = oRow + rows * 8;
};
template <int WC, int CT, int MT>
__global__ void k_nvp(NvnArgs p, const mx::GemmTile* tiles) {
    using L = NvpLayout<MT>;
    constexpr int NT = 32 * WC;
#ifdef MX_EMU
    static __align__(16) uint8_t smem[L::bytes];
#else
    __shared__ __align__(16) uint8_t smem[L::bytes];
#endif
    int64_t* const srow = reinterpret_cast<int64_t*>(smem + L::oRow);
    const mx::GemmTile t = tiles[blockIdx.y];
    const int row0 = t.row0, rows = t.rows, expert = t.slot;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tid = lane & 3;
    const int n0 = blockIdx.x * (8 * CT * WC) + warp * (8 * CT);
    const bool live = n0 < p.N;   // a warp after the last column still copies activations and keeps the barriers
    const int kb = p.K / 2, ks = p.K / 16;

    for (int lr = threadIdx.x; lr < L::rows; lr += NT) {
        const int r = lr < rows ? lr : rows - 1;
        srow[lr] = p.rowidx ? p.rowidx[row0 + r] : row0 + r;
    }
    __syncthreads();

    const uint8_t* wp[CT];
    const uint8_t* wsp[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        int n = n0 + ct * 8 + g;
        n = n < p.N ? n : p.N - 1;
        const int64_t wrow = static_cast<int64_t>(expert) * p.N + n;
        wp[ct] = p.W + wrow * kb + 4 * tid;
        wsp[ct] = p.S + wrow * ks;
    }
    float acc[MT][CT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) acc[m][ct][0] = acc[m][ct][1] = acc[m][ct][2] = acc[m][ct][3] = 0.0f;

    const int chunks = (kb + 127) / 128;
    for (int c = 0; c < chunks; ++c) {
        const int cb = kb - c * 128 < 128 ? kb - c * 128 : 128;
        // Activations of the chunk: 8 pieces of 16 bytes for each row; 4 scale words for each row.
        for (int x = threadIdx.x; x < L::rows * 8; x += NT) {
            const int lr = x >> 3, piece = x & 7;
            if (piece * 16 < cb) stq(smem + lr * 128 + piece * 16, ldq(p.A + srow[lr] * kb + c * 128 + piece * 16));
        }
        for (int x = threadIdx.x; x < L::rows * 4; x += NT) {
            const int lr = x >> 2, q = x & 3;
            if (q * 32 < cb) stw(smem + L::oScale + lr * 16 + q * 4, ldw(p.AS + srow[lr] * ks + c * 16 + q * 4));
        }
        const int nsteps = cb / 32;
        uint32_t b0[4][CT], b1[4][CT], sb[4][CT];
        if (live) {
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                if (st < nsteps) {
                    const int off = (c * 4 + st) * 32, so = (c * 4 + st) * 4;
#pragma unroll
                    for (int ct = 0; ct < CT; ++ct) {
                        b0[st][ct] = ldw(wp[ct] + off);
                        b1[st][ct] = ldw(wp[ct] + off + 16);
                        sb[st][ct] = ldw(wsp[ct] + so);
                    }
                }
            }
        }
        __syncthreads();
        if (live) {
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                if (st < nsteps) {
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const uint8_t* r0 = smem + (m * 16 + g) * 128 + st * 32 + 4 * tid;
                        const uint32_t a0 = ldw(r0), a1 = ldw(r0 + 8 * 128), a2 = ldw(r0 + 16), a3 = ldw(r0 + 8 * 128 + 16);
                        const uint32_t sa = ldw(smem + L::oScale + (m * 16 + g + (tid == MXN_SFA_TID1 ? 8 : 0)) * 16 + st * 4);
#pragma unroll
                        for (int ct = 0; ct < CT; ++ct) mma_nvf4(acc[m][ct], a0, a1, a2, a3, b0[st][ct], b1[st][ct], sa, sb[st][ct]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!live) return;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lr = m * 16 + g + 8 * h;
            if (lr >= rows) continue;
            const float rs = (p.amax[srow[lr]] * t.scale) * p.post;
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int n = n0 + ct * 8 + tid * 2;
                if (n >= p.N) continue;
                uint16_t* cc = p.C + static_cast<int64_t>(row0 + lr) * p.c_stride + n;
                cc[0] = mx::f32_to_bf16(acc[m][ct][2 * h] * rs);
                if (n + 1 < p.N) cc[1] = mx::f32_to_bf16(acc[m][ct][2 * h + 1] * rs);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Staged weights for K with K % 256 == 128 (the down GEMM: 576 stored bytes for each weight row). A row is then
// 4.5 lines of 128 bytes, and each second row starts in the middle of a line, so the chunks of k_nvs are half
// lines there. Two neighbour rows (2 p, 2 p + 1) together are whole lines (9 lines for K = 1152). Here a load
// instruction of a warp reads one full line of each of 4 row pairs:
//   line c (c < H) of a pair         = stored bytes 128 c .. of the even row (chunk c of the even row);
//   line H                           = last 64 bytes of the even row | first 64 bytes of the odd row;
//   line H + 1 + c (c < H)           = bytes 64 + 128 c .. of the odd row,
// with H = (K / 2 - 64) / 128 full chunks. Shared memory of a pair: `ev` (the line of the even row), `tail` (the
// last half chunk of the even row), `ring` (the two newest lines of the odd row: chunk c of the odd row is the
// second half of ring[c & 1] and the first half of ring[(c + 1) & 1]). Same output values as k_nvn.
template <int WC, int CT>
struct NvqLayout {
    static constexpr int pairs = 4 * CT;                 // row pairs of a warp
    static constexpr int pair_bytes = 128 + 64 + 256;    // ev, tail, ring
    static constexpr int scale_row = 144;
    static constexpr int warp_bytes = pairs * pair_bytes + 8 * CT * scale_row;
    static constexpr int bytes = WC * warp_bytes;
};
template <int WC, int CT, int MT>
__global__ void k_nvsp(NvnArgs p, const mx::GemmTile* tiles) {
    using L = NvqLayout<WC, CT>;
#ifdef MX_EMU
    static __align__(16) uint8_t smem[L::bytes];
#else
    __shared__ __align__(16) uint8_t smem[L::bytes];
#endif
    const mx::GemmTile t = tiles[blockIdx.y];
    const int row0 = t.row0, rows = t.rows, expert = t.slot;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tid = lane & 3;
    const int n0 = blockIdx.x * (8 * CT * WC) + warp * (8 * CT);
    if (n0 >= p.N) return;
    const int kb = p.K / 2, ks = p.K / 16;
    const int H = (kb - 64) / 128;
    uint8_t* const sd = smem + warp * L::warp_bytes;
    uint8_t* const ss = sd + L::pairs * L::pair_bytes;
    const uint8_t* const wbase = p.W + static_cast<int64_t>(expert) * p.N * kb;
    const uint8_t* const sbase = p.S + static_cast<int64_t>(expert) * p.N * ks;

    const int sw = ks / 4;
#pragma unroll
    for (int rr = 0; rr < 8 * CT; ++rr) {
        int n = n0 + rr;
        n = n < p.N ? n : p.N - 1;
        for (int w = lane; w < sw; w += 32) stw(ss + rr * L::scale_row + 4 * w, ldw(sbase + static_cast<int64_t>(n) * ks + 4 * w));
    }
    // The row pair of this lane in load instruction i (pairs 4 i .. 4 i + 3), and its place in shared memory.
    const uint8_t* lp[CT];
    uint8_t* sp[CT];
    const int piece = lane & 7;
#pragma unroll
    for (int i = 0; i < CT; ++i) {
        const int pr = i * 4 + (lane >> 3);
        int n = n0 + 2 * pr;
        n = n + 1 < p.N ? n : p.N - 2;
        lp[i] = wbase + static_cast<int64_t>(n) * kb + piece * 16;
        sp[i] = sd + pr * L::pair_bytes;
    }
    const uint8_t* ap[MT][2];
    const uint8_t* asp[MT];
    int64_t arow[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int lr = m * 16 + g + 8 * h;
            lr = lr < rows ? lr : rows - 1;
            arow[m][h] = p.rowidx ? p.rowidx[row0 + lr] : row0 + lr;
            ap[m][h] = p.A + arow[m][h] * kb + 4 * tid;
        }
        asp[m] = p.AS + arow[m][tid == MXN_SFA_TID1 ? 1 : 0] * ks;
    }
    float acc[MT][CT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) acc[m][ct][0] = acc[m][ct][1] = acc[m][ct][2] = acc[m][ct][3] = 0.0f;

    // Line H: to ring[0], and its first half to `tail`.
    uint4 ve[CT], vo[CT];
#pragma unroll
    for (int i = 0; i < CT; ++i) vo[i] = ldq(lp[i] + H * 128);
#pragma unroll
    for (int i = 0; i < CT; ++i) {
        stq(sp[i] + 192 + piece * 16, vo[i]);
        if (piece < 4) stq(sp[i] + 128 + piece * 16, vo[i]);
    }
    if (H > 0) {
#pragma unroll
        for (int i = 0; i < CT; ++i) {
            ve[i] = ldq(lp[i]);
            vo[i] = ldq(lp[i] + (H + 1) * 128);
        }
    }
    for (int c = 0; c <= H; ++c) {
        if (c < H) {
#pragma unroll
            for (int i = 0; i < CT; ++i) {
                stq(sp[i] + piece * 16, ve[i]);
                stq(sp[i] + 192 + ((c + 1) & 1) * 128 + piece * 16, vo[i]);
            }
        }
        sync_warp();
        if (c + 1 < H) {
#pragma unroll
            for (int i = 0; i < CT; ++i) {
                ve[i] = ldq(lp[i] + (c + 1) * 128);
                vo[i] = ldq(lp[i] + (H + 2 + c) * 128);
            }
        }
        const int nsteps = c < H ? 4 : 2;
        for (int st = 0; st < nsteps; ++st) {
            const int s = c * 4 + st, off = s * 32, so = s * 4;
            uint32_t a[MT][4], sa[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                a[m][0] = ldw(ap[m][0] + off);
                a[m][1] = ldw(ap[m][1] + off);
                a[m][2] = ldw(ap[m][0] + off + 16);
                a[m][3] = ldw(ap[m][1] + off + 16);
                sa[m] = ldw(asp[m] + so);
            }
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const uint8_t* pb = sd + (ct * 4 + (g >> 1)) * L::pair_bytes;
                const uint8_t* even = c < H ? pb + st * 32 : pb + 128 + st * 32;
                const uint8_t* odd = st < 2 ? pb + 192 + (c & 1) * 128 + 64 + st * 32 : pb + 192 + ((c + 1) & 1) * 128 + (st - 2) * 32;
                const uint8_t* row = ((g & 1) ? odd : even) + 4 * tid;
                const uint32_t b0 = ldw(row), b1 = ldw(row + 16);
                const uint32_t sb = ldw(ss + (ct * 8 + g) * L::scale_row + so);
#pragma unroll
                for (int m = 0; m < MT; ++m) mma_nvf4(acc[m][ct], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1, sa[m], sb);
            }
        }
        sync_warp();
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lr = m * 16 + g + 8 * h;
            if (lr >= rows) continue;
            const float rs = (p.amax[arow[m][h]] * t.scale) * p.post;
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int n = n0 + ct * 8 + tid * 2;
                if (n >= p.N) continue;
                uint16_t* cc = p.C + static_cast<int64_t>(row0 + lr) * p.c_stride + n;
                cc[0] = mx::f32_to_bf16(acc[m][ct][2 * h] * rs);
                if (n + 1 < p.N) cc[1] = mx::f32_to_bf16(acc[m][ct][2 * h + 1] * rs);
            }
        }
    }
}

}  // namespace mxn
