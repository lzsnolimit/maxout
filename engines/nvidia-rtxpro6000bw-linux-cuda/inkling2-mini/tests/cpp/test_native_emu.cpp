// Host test of the native kernels (kernels/native_nvfp4.cuh, node X1) with the CUDA emulation: the quantisation
// kernels against the host functions, and the grouped GEMM kernel k_nvn (each variant) against a host sum that
// uses the instruction model of src/engine/native_path.hpp in the same order of K steps.
// What it shows: index maps, operand registers, scale registers, tile plan and output map. What it cannot show:
// the bits of the real instruction (card check: tools/mx_bench_native --probe --check).
#include <cuda_runtime.h>   // tests/cpp/emu/cuda_runtime.h: the emulation

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#define MX_EMU 1
#include "engine/native_path.hpp"
#include "kernels/native_nvfp4.cuh"
#include "mini_test.hpp"

namespace {

// One warp of the emulated FP4 instruction: the 32 lanes give their registers, then the model runs one time.
struct NvWarp {
    mx_emu::Barrier bar, sync;
    uint32_t a[32][4], b[32][2], sfa[32], sfb[32];
    float c[32][4];
    uint64_t instructions = 0;
};
thread_local NvWarp* t_nv = nullptr;
thread_local int t_nv_lane = 0;
uint64_t g_nv_instructions = 0;

// Runs the threads of each CTA as host threads: the barrier of the CTA (__syncthreads), and for each warp the
// barrier of its lanes and the emulated instruction.
template <class F>
void launch_warps(dim3 grid, unsigned block, F&& kernel) {
    for (unsigned by = 0; by < grid.y; ++by)
        for (unsigned bx = 0; bx < grid.x; ++bx) {
            mx_emu::Cta cta;
            cta.sync.reset(static_cast<int>(block));
            std::vector<NvWarp> warps(block / 32);
            for (NvWarp& w : warps) {
                w.sync.reset(32);
                w.bar.reset(32, [&w] {
                    ++w.instructions;
                    mxn::nvf4_mma_model(w.a, w.b, w.sfa, w.sfb, w.c);
                });
            }
            std::vector<std::thread> th;
            for (unsigned t = 0; t < block; ++t)
                th.emplace_back([&, t] {
                    threadIdx = {t, 0, 0};
                    blockIdx = {bx, by, 0};
                    blockDim = dim3(block, 1, 1);
                    gridDim = grid;
                    mx_emu::t_cta = &cta;
                    t_nv = &warps[t / 32];
                    t_nv_lane = static_cast<int>(t % 32);
                    kernel();
                    t_nv->bar.leave();
                    t_nv->sync.leave();
                    cta.sync.leave();
                });
            for (std::thread& x : th) x.join();
            for (const NvWarp& w : warps) g_nv_instructions += w.instructions;
        }
}

uint64_t g_seed = 0xD1B54A32D192ED03ull;
uint32_t rnd32() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(g_seed >> 32);
}
uint16_t rnd_bf16(float gain) {
    const uint32_t r = rnd32();
    if (r % 37 == 0) return 0x0000u;
    if (r % 41 == 0) return 0x8000u;
    return mx::f32_to_bf16((static_cast<float>(r >> 8) / 8388608.0f - 1.0f) * gain);
}

void host_quant(const std::vector<uint16_t>& x, size_t rows, int64_t stride, int K, std::vector<uint8_t>& q, std::vector<uint8_t>& qs,
                std::vector<float>& amax) {
    q.assign(rows * (K / 2), 0);
    qs.assign(rows * (K / 16), 0);
    amax.assign(rows, 0.0f);
    for (size_t r = 0; r < rows; ++r) {
        float m = 0.0f;
        for (int k = 0; k < K; ++k) m = mxn::maxf(m, mxn::absf(mx::bf16_to_f32(x[r * stride + k])));
        amax[r] = m;
        const mxn::NvRow row = mxn::nv_row(m);
        for (int b = 0; b < K / 16; ++b) {
            float v[16];
            for (int j = 0; j < 16; ++j) v[j] = mx::bf16_to_f32(x[r * stride + b * 16 + j]);
            qs[r * (K / 16) + b] = static_cast<uint8_t>(mxn::nv_quant_block(v, row, &q[r * (K / 2) + b * 8]));
        }
    }
}

void test_quant_kernels() {
    for (int K : {64, 192, 1152, 2304}) {
        const size_t rows = K > 1000 ? 2 : 5;
        const int64_t stride = K + 16;
        std::vector<uint16_t> x(rows * stride);
        for (size_t r = 0; r < rows; ++r)
            for (int64_t k = 0; k < stride; ++k) x[r * stride + k] = r == 1 ? 0 : rnd_bf16(r == 2 ? 100.0f : 1.0f + static_cast<float>(k % 5));
        std::vector<uint8_t> q, qs, dq(rows * (K / 2), 0xEE), dqs(rows * (K / 16), 0xEE);
        std::vector<float> amax, da(rows, -1.0f);
        host_quant(x, rows, stride, K, q, qs, amax);
        const mxn::NvqArgs a{x.data(), stride, K, dq.data(), dqs.data(), da.data()};
        mx_emu::launch(dim3(static_cast<unsigned>(rows)), mxn::kNvqThreads, [&] { mxn::k_nvq(a); });
        CHECK(dq == q);
        CHECK(dqs == qs);
        CHECK(std::memcmp(da.data(), amax.data(), rows * 4) == 0);
        CHECK(amax[1] == 0.0f);
        // MXFP8 as BF16.
        std::vector<uint16_t> y(rows * stride, 0x7777);
        const int64_t blocks = static_cast<int64_t>(rows) * (K / 32);
        mx_emu::launch_serial(dim3(static_cast<unsigned>((blocks + 255) / 256)), 256, [&] { mxn::k_mxq(x.data(), stride, y.data(), stride, static_cast<int64_t>(rows), K); });
        for (size_t r = 0; r < rows; ++r) {
            for (int b = 0; b < K / 32; ++b) {
                float v[32], o[32];
                for (int j = 0; j < 32; ++j) v[j] = mx::bf16_to_f32(x[r * stride + b * 32 + j]);
                mxn::mx_quant_block(v, o);
                for (int j = 0; j < 32; ++j) CHECK(y[r * stride + b * 32 + j] == mx::f32_to_bf16(o[j]));
            }
            for (int64_t k = K; k < stride; ++k) CHECK(y[r * stride + k] == 0x7777);   // the gap between rows is not written
        }
    }
}

// The host sum of one output value: one instruction for each K step of 64 values, in ascending step.
float host_value(const uint8_t* qa, const uint8_t* sa, const uint8_t* qw, const uint8_t* sw, int K) {
    float c = 0.0f;
    for (int s = 0; s < K / 64; ++s) {
        double acc = 0.0;
        for (int k = 64 * s; k < 64 * s + 64; ++k)
            acc += static_cast<double>(mxn::nv_block_value(qa + (k / 16) * 8, sa[k / 16], k % 16)) *
                   static_cast<double>(mxn::nv_block_value(qw + (k / 16) * 8, sw[k / 16], k % 16));
        c = static_cast<float>(static_cast<double>(c) + acc);
    }
    return c;
}

void test_gemm(int E, int N, int K, int tokens, int topk, bool rowidx_on) {
    const int R = tokens * topk;
    std::vector<uint8_t> w(static_cast<size_t>(E) * N * (K / 2)), sc(static_cast<size_t>(E) * N * (K / 16));
    for (auto& b : w) b = static_cast<uint8_t>(rnd32());
    for (auto& b : sc) b = static_cast<uint8_t>(0x30 + rnd32() % 0x18);
    std::vector<float> outer(static_cast<size_t>(E));
    for (auto& o : outer) o = 0.01f * static_cast<float>(1 + rnd32() % 50);
    // Routing: topk different experts for each token, some experts with many rows.
    std::vector<int32_t> ids(static_cast<size_t>(R));
    for (int t = 0; t < tokens; ++t)
        for (int k = 0; k < topk; ++k) ids[static_cast<size_t>(t) * topk + k] = (t * (k == 0 ? 0 : 1) + k) % E;
    mx::ExpertRows rows;
    mx::sort_rows_by_expert(ids.data(), tokens, topk, E, rows);
    const int arows = rowidx_on ? tokens : R;
    std::vector<uint16_t> x(static_cast<size_t>(arows) * K);
    for (auto& v : x) v = rnd_bf16(2.0f);
    std::vector<uint8_t> q, qs;
    std::vector<float> amax;
    host_quant(x, static_cast<size_t>(arows), K, K, q, qs, amax);
    std::vector<uint16_t> want(static_cast<size_t>(R) * N);
    for (int e = 0; e < E; ++e)
        for (int r = rows.offs[static_cast<size_t>(e)]; r < rows.offs[static_cast<size_t>(e) + 1]; ++r) {
            const size_t ar = rowidx_on ? static_cast<size_t>(rows.rowtok[static_cast<size_t>(r)]) : static_cast<size_t>(r);
            for (int n = 0; n < N; ++n) {
                const size_t wrow = static_cast<size_t>(e) * N + n;
                const float acc = host_value(&q[ar * (K / 2)], &qs[ar * (K / 16)], &w[wrow * (K / 2)], &sc[wrow * (K / 16)], K);
                want[static_cast<size_t>(r) * N + n] = mx::f32_to_bf16(acc * ((amax[ar] * outer[static_cast<size_t>(e)]) * mxn::kNvInvEncoder));
            }
        }
    for (int v = 0; v < mxn::kNvnCount; ++v) {
        const mxn::NvnVariant& nv = mxn::kNvn[v];
        if (!mxn::nvn_shape_ok(v, N, K)) continue;
        std::vector<mx::GemmTile> tiles;
        mxn::make_native_tiles(rows.offs, outer.data(), 16 * nv.mt, tiles);
        const int64_t c_stride = N + 3;
        std::vector<uint16_t> c(static_cast<size_t>(R) * c_stride, 0x5A5A);
        const mxn::NvnArgs a{q.data(), qs.data(), amax.data(), rowidx_on ? rows.rowtok.data() : nullptr, w.data(), sc.data(), N, K, c.data(), c_stride,
                             mxn::kNvInvEncoder};
        const dim3 grid(static_cast<unsigned>((N + 8 * nv.ct * nv.wc - 1) / (8 * nv.ct * nv.wc)), static_cast<unsigned>(tiles.size()));
        const uint64_t before = g_nv_instructions;
        auto run = [&](auto kernel) { launch_warps(grid, 32 * nv.wc, [&] { kernel(a, tiles.data()); }); };
        switch (v) {
            case 0: run(mxn::k_nvn<4, 4, 1, 2>); break;
            case 1: run(mxn::k_nvn<8, 2, 1, 2>); break;
            case 2: run(mxn::k_nvn<4, 2, 1, 3>); break;
            case 3: run(mxn::k_nvn<8, 4, 1, 1>); break;
            case 4: run(mxn::k_nvn<4, 2, 2, 2>); break;
            case 5: run(mxn::k_nvn<4, 2, 4, 1>); break;
            case 6: run(mxn::k_nvn<8, 2, 4, 1>); break;
            case 7: run(mxn::k_nvn<4, 4, 2, 1>); break;
            case 8: run(mxn::k_nvn<4, 1, 8, 1>); break;
            case 9: run(mxn::k_nvn<8, 1, 4, 2>); break;
            case 10: run(mxn::k_nvs<8, 2, 1>); break;
            case 11: run(mxn::k_nvs<4, 4, 1>); break;
            case 12: run(mxn::k_nvs<8, 2, 4>); break;
            case 13: run(mxn::k_nvs<4, 2, 4>); break;
            case 14: run(mxn::k_nvs<8, 1, 4>); break;
            case 15: run(mxn::k_nvs<4, 2, 8>); break;
            case 16: run(mxn::k_nvs<8, 2, 2>); break;
            case 17: run(mxn::k_nvs<4, 4, 4>); break;
            case 18: run(mxn::k_nvp<8, 2, 4>); break;
            case 19: run(mxn::k_nvp<8, 2, 2>); break;
            case 20: run(mxn::k_nvp<4, 4, 4>); break;
            case 21: run(mxn::k_nvp<8, 4, 4>); break;
            case 22: run(mxn::k_nvp<8, 2, 8>); break;
            case 23: run(mxn::k_nvp<4, 2, 4>); break;
            case 24: run(mxn::k_nvp<8, 4, 2>); break;
            case 25: run(mxn::k_nvsp<8, 2, 1>); break;
            case 26: run(mxn::k_nvsp<8, 2, 2>); break;
            case 27: run(mxn::k_nvsp<8, 2, 4>); break;
            case 28: run(mxn::k_nvsp<4, 4, 1>); break;
            default: CHECK(false);
        }
        CHECK(g_nv_instructions > before);
        int64_t diff = 0;
        for (int r = 0; r < R; ++r) {
            for (int n = 0; n < N; ++n) diff += c[static_cast<size_t>(r) * c_stride + n] != want[static_cast<size_t>(r) * N + n] ? 1 : 0;
            for (int64_t n = N; n < c_stride; ++n) CHECK(c[static_cast<size_t>(r) * c_stride + n] == 0x5A5A);
        }
        CHECK(diff == 0);
        if (diff != 0) std::fprintf(stderr, "variant %s: %lld values differ (E %d N %d K %d tokens %d)\n", nv.name, static_cast<long long>(diff), E, N, K, tokens);
    }
}

// The probe kernel: n instructions of one warp on given registers, accumulators from 0.
void test_probe_kernel() {
    const int n = 3;
    std::vector<uint32_t> a(static_cast<size_t>(n) * 32 * 4), b(static_cast<size_t>(n) * 32 * 2), sfa(static_cast<size_t>(n) * 32), sfb(static_cast<size_t>(n) * 32);
    for (auto& v : a) v = rnd32();
    for (auto& v : b) v = rnd32();
    for (auto& v : sfa) v = 0x30303030u + (rnd32() & 0x0f0f0f0fu);
    for (auto& v : sfb) v = 0x30303030u + (rnd32() & 0x0f0f0f0fu);
    std::vector<float> out(static_cast<size_t>(n) * 32 * 4, -1.0f);
    launch_warps(dim3(1), 32, [&] { mxn::k_nv_probe(a.data(), b.data(), sfa.data(), sfb.data(), out.data(), n); });
    for (int i = 0; i < n; ++i) {
        float c[32][4] = {};
        mxn::nvf4_mma_model(reinterpret_cast<const uint32_t(*)[4]>(&a[static_cast<size_t>(i) * 128]), reinterpret_cast<const uint32_t(*)[2]>(&b[static_cast<size_t>(i) * 64]),
                            &sfa[static_cast<size_t>(i) * 32], &sfb[static_cast<size_t>(i) * 32], c);
        for (int l = 0; l < 32; ++l)
            for (int x = 0; x < 4; ++x) CHECK(out[(static_cast<size_t>(i) * 32 + l) * 4 + x] == c[l][x]);
    }
}

}  // namespace

namespace mxn {
void emu_syncwarp() { t_nv->sync.wait(); }
// The emulated instruction of one lane.
void emu_mma_nvf4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    NvWarp& w = *t_nv;
    const int l = t_nv_lane;
    w.a[l][0] = a0;
    w.a[l][1] = a1;
    w.a[l][2] = a2;
    w.a[l][3] = a3;
    w.b[l][0] = b0;
    w.b[l][1] = b1;
    w.sfa[l] = sfa;
    w.sfb[l] = sfb;
    for (int i = 0; i < 4; ++i) w.c[l][i] = c[i];
    w.bar.wait();
    for (int i = 0; i < 4; ++i) c[i] = w.c[l][i];
}
}  // namespace mxn

int main() {
    test_quant_kernels();
    test_probe_kernel();
    test_gemm(3, 40, 192, 9, 2, true);     // partial column tile, K with a rest step for U = 2
    test_gemm(4, 72, 128, 45, 3, true);    // experts with more than 16 and more than 64 rows
    test_gemm(2, 16, 64, 5, 2, false);     // no row index (the down GEMM)
    test_gemm(5, 264, 256, 3, 4, false);   // more than one CTA along the columns
    test_gemm(2, 24, 576, 6, 2, true);     // 2 full chunks of 256 values and a rest of 64 (the staged kernel)
    test_gemm(2, 18, 128, 5, 2, false);    // K % 256 == 128: the row-pair kernel with no full chunk
    test_gemm(3, 44, 384, 40, 2, false);   // one full chunk and the half chunk, part column tiles
    test_gemm(2, 16, 1152, 3, 2, false);   // the K of the down GEMM
    return test_result("test_native_emu");
}
