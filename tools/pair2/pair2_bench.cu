// pair2_bench: timeline of the prefill visit chain of TWO streams (pair mode) through the production launchers,
// on one CUDA stream (as ModelRunner::prefill_pair_with_taps runs it without INK4060_PF_PAIR2) against two CUDA
// streams with cross-stream orderings. No kernel change, no model file: synthetic weights with the production shapes
// (C 2304, 24 heads, 8 KV heads, rank 64, 128 experts), 1024-row chunks, a global KV context of P tokens.
//
// A visit of one stream is cut into 6 segments, in the launch order of ModelRunner::enqueue_48_visits:
//   0  AttnRes + controllers (3 roles) + input RMSNorms
//   1  q / k / v / rel / gate projections + sink row-dot + K / V ShortConv
//   2  rel table (only when the attention launch does not make the bias itself) + KV write
//   3  attention (+ ring commit on a local visit)
//   4  Wo + attention ShortConv + pre-MLP AttnRes
//   5  MLP controller role + MLP RMSNorm + router + top-k
// then the join (the batched MoE of the two streams would run here) and the MLP ShortConv of each stream.
//
//   pair2_bench time <P> <kind> <visits> <samples> <spec> [<spec> ...]
//       kind: g1 (global visit with controllers), g0 (global), l1 (local with controllers), l0 (local),
//             mix (the 48 visits of a chunk in their order).
//       spec: "serial", "free", or a list of orderings "B0:A2,A4:B2": segment 0 of stream B starts after segment 2
//             of stream A ended. A letter after an ordering limits it: g = global visits, x = global visits with
//             controllers, l = local visits, c = visits with controllers. A spec that starts with "il," enqueues one segment of each stream in
//             turn (default: as many segments of A as the orderings permit, then B).
//       Each spec is timed in turns with "serial"; then one timeline (end time of each segment) and a byte
//       comparison of all buffers of each stream against the serial run.
//   pair2_bench evcost <P>        cost of one cudaEventRecord + cudaStreamWaitEvent pair inside the chain
//   pair2_bench embed             host time of the embed lookup of 1024 rows and of its H2D copy
//
// Build: nvcc -O3 -std=c++20 -arch=sm_89 -I <repo>/kernels -I <repo>/src -o pair2_bench.exe pair2_bench.cu
#include "ink4060_phase4_kernels.cu"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace ink4060 {
// Not used here; defined in another translation unit of the engine.
void launch_gemv_q6_g32(const __nv_bfloat16*, const uint8_t*, const uint8_t*, const __half*, __nv_bfloat16*, float*, int, int, cudaStream_t) { std::abort(); }
void launch_gemv_q8_g32(const __nv_bfloat16*, const int8_t*, const __half*, __nv_bfloat16*, float*, int, int, cudaStream_t) { std::abort(); }
}  // namespace ink4060

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_));                        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

// The bench is in a namespace inside ink4060: its short names (C, Q, H ...) hide any name of the kernel file.
namespace ink4060 {
namespace p2b {
constexpr int C = 2304, Q = 3072, KV = 1024, H = 24, KVH = 8, DREL = 16, REXT = 1024, E = 128, KTOP = 8, RANK = 64;
constexpr int WIN = 1024, CODE = 3, ROWS = 1024, NSEG = 6;
constexpr float EPS = 1e-6f, QKC = 22.627416997969522f, RELC = 8.0f, FLOORP = 8192.0f, ALPHA = 0.1f, ROUTE = 8.0f;

struct Arena {
    uint8_t* base = nullptr;
    size_t cap = 0, off = 0;
    void* take(size_t n) {
        const size_t o = off;
        off += (n + 255) & ~static_cast<size_t>(255);
        if (off > cap) {
            std::printf("arena too small: need %zu of %zu\n", off, cap);
            std::exit(1);
        }
        return base + o;
    }
    template <typename T>
    T* arr(size_t n) { return static_cast<T*>(take(n * sizeof(T))); }
};

bool g_dry = false;   // sizing pass: no device memory, no fills
uint32_t g_lcg = 0x4060u;
inline uint32_t lcg() {
    g_lcg = g_lcg * 1664525u + 1013904223u;
    return g_lcg;
}
void fill_bf16(__nv_bfloat16* d, size_t n, float mean, float sd) {
    if (g_dry) return;
    std::vector<__nv_bfloat16> h(n);
    std::mt19937 g(lcg());
    std::normal_distribution<float> nd(mean, sd);
    for (auto& v : h) v = __float2bfloat16(nd(g));
    CK(cudaMemcpy(d, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
}
void fill_f32(float* d, size_t n, float sd) {
    if (g_dry) return;
    std::vector<float> h(n);
    std::mt19937 g(lcg());
    std::normal_distribution<float> nd(0.0f, sd);
    for (auto& v : h) v = nd(g);
    CK(cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
}
void fill_bytes(uint8_t* d, size_t n, uint8_t mask) {
    if (g_dry) return;
    std::vector<uint8_t> h(n);
    for (auto& v : h) v = static_cast<uint8_t>(lcg() >> 24) & mask;
    CK(cudaMemcpy(d, h.data(), n, cudaMemcpyHostToDevice));
}

struct Mat {
    uint8_t *lo4, *hi2;
    __half* sc;
    int N, K;
};
Mat make_mat(Arena& a, int N, int K) {
    Mat m{};
    m.N = N;
    m.K = K;
    const size_t nk = static_cast<size_t>(N) * K;
    m.lo4 = a.arr<uint8_t>(nk / 2);
    m.hi2 = a.arr<uint8_t>(nk / 4);
    m.sc = a.arr<__half>(nk / 32);
    fill_bytes(m.lo4, nk / 2, 0xff);
    fill_bytes(m.hi2, nk / 4, 0xff);
    if (g_dry) return m;
    std::vector<__half> h(nk / 32);
    for (auto& v : h) v = __float2half(0.001f + 0.019f * static_cast<float>(lcg() >> 8) / 16777216.0f);
    CK(cudaMemcpy(m.sc, h.data(), h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    return m;
}

// Weights of one visit (the same for both streams, as in the engine).
struct Wts {
    float *attn_q, *mlp_q, *qv[4], *gate_b;
    __nv_bfloat16 *nw[3], *mlp_norm, *down[4], *forget[4], *gain[4];
    Mat wq, wk, wv, wr, wg, wo;
    __nv_bfloat16 *sink_proj, *k_dynp, *v_dynp, *k_sw, *v_sw, *attn_sw, *mlp_sw;
    __nv_bfloat16 *q_scale, *rel_scale, *rel_proj, *moe_gate_w;
};
Wts make_wts(Arena& a) {
    Wts w{};
    w.attn_q = a.arr<float>(3 * C);
    fill_f32(w.attn_q, 3 * C, 0.05f);
    w.mlp_q = a.arr<float>(C);
    fill_f32(w.mlp_q, C, 0.05f);
    for (int r = 0; r < 4; ++r) {
        w.qv[r] = a.arr<float>(C);
        fill_f32(w.qv[r], C, 0.05f);
        w.down[r] = a.arr<__nv_bfloat16>(static_cast<size_t>(RANK) * 2 * C);
        fill_bf16(w.down[r], static_cast<size_t>(RANK) * 2 * C, 0.0f, 0.02f);
        w.forget[r] = a.arr<__nv_bfloat16>(static_cast<size_t>(C) * RANK);
        fill_bf16(w.forget[r], static_cast<size_t>(C) * RANK, 0.0f, 0.05f);
        w.gain[r] = a.arr<__nv_bfloat16>(static_cast<size_t>(C) * RANK);
        fill_bf16(w.gain[r], static_cast<size_t>(C) * RANK, 0.0f, 0.05f);
    }
    for (int r = 0; r < 3; ++r) {
        w.nw[r] = a.arr<__nv_bfloat16>(C);
        fill_bf16(w.nw[r], C, 1.0f, 0.05f);
    }
    w.mlp_norm = a.arr<__nv_bfloat16>(C);
    fill_bf16(w.mlp_norm, C, 1.0f, 0.05f);
    w.gate_b = a.arr<float>(E);
    fill_f32(w.gate_b, E, 0.1f);
    w.wq = make_mat(a, Q, C);
    w.wk = make_mat(a, KV, C);
    w.wv = make_mat(a, KV, C);
    w.wr = make_mat(a, H * DREL, C);
    w.wg = make_mat(a, Q, C);
    w.wo = make_mat(a, C, Q);
    auto bf = [&](size_t n, float mean, float sd) {
        auto* p = a.arr<__nv_bfloat16>(n);
        fill_bf16(p, n, mean, sd);
        return p;
    };
    w.sink_proj = bf(static_cast<size_t>(H) * C, 0.0f, 0.02f);
    w.k_dynp = bf(static_cast<size_t>(KVH) * 4 * C, 0.0f, 0.02f);
    w.v_dynp = bf(static_cast<size_t>(KVH) * 4 * C, 0.0f, 0.02f);
    w.k_sw = bf(static_cast<size_t>(KV) * 4, 0.25f, 0.1f);
    w.v_sw = bf(static_cast<size_t>(KV) * 4, 0.25f, 0.1f);
    w.attn_sw = bf(static_cast<size_t>(C) * 4, 0.25f, 0.1f);
    w.mlp_sw = bf(static_cast<size_t>(C) * 4, 0.25f, 0.1f);
    w.q_scale = bf(static_cast<size_t>(H) * 128, 0.0f, 0.3f);
    w.rel_scale = bf(static_cast<size_t>(H) * DREL, 0.0f, 0.3f);
    w.rel_proj = bf(static_cast<size_t>(DREL) * REXT + 16, 0.0f, 0.5f);
    w.moe_gate_w = bf(static_cast<size_t>(E) * C, 0.0f, 0.02f);
    return w;
}

// Buffers of one prefill stream. The phase union (uq / uk / uv, then sub-phase A1 and sub-phase A2 at the same
// offset) has the layout of ModelRunner::alloc_scratch, so the same buffers alias as in the engine.
struct St {
    // persistent across the visits of a chunk
    __nv_bfloat16 *blocks[4], *partial, *bank0, *bank1, *mlp_out;
    float* resid;
    // union
    __nv_bfloat16 *uq, *uk, *uv;
    float *ar_out, *msg, *gated;
    __nv_bfloat16 *zeta, *ctrl_in;
    __nv_bfloat16 *q_raw, *k_raw, *v_raw, *k_conv, *v_conv, *rel_raw, *rel_tab, *gate, *sink, *attn_out, *proj_out;
    float *k_dyn, *v_dyn, *scores;
    uint8_t* swa_chunk;
    // MoE input, picks, weights (outside the union in pair mode)
    __nv_bfloat16* x;
    int32_t* pick;
    float* wts;
    // KV and ShortConv state
    uint8_t *kv, *ring, *ring0;
    int32_t* bt;
    int32_t vram_blocks;
    float *k_st, *v_st, *attn_st, *mlp_st;
    // what a visit writes: state and outputs [dyn0, scr0), then the phase union [scr0, scr0 + scr_bytes)
    uint8_t *dyn0, *scr0;
    bool is_a;
    size_t dyn_bytes, scr_bytes, kv_bytes, ring_bytes;
};
// shared_tab: the rel table of the other stream (PAIR2_SHARED_T=1); this stream then has no table of its own.
St make_st(Arena& a, int P, __nv_bfloat16* shared_tab) {
    St s{};
    const size_t rc = static_cast<size_t>(ROWS) * C;
    for (auto& b : s.blocks) {
        b = a.arr<__nv_bfloat16>(rc);
        fill_bf16(b, rc, 0.0f, 1.0f);
    }
    s.partial = a.arr<__nv_bfloat16>(rc);
    fill_bf16(s.partial, rc, 0.0f, 1.0f);
    s.bank0 = a.arr<__nv_bfloat16>(rc);
    fill_bf16(s.bank0, rc, 0.0f, 1.0f);
    s.bank1 = a.arr<__nv_bfloat16>(rc);
    fill_bf16(s.bank1, rc, 0.0f, 1.0f);
    // KV: one global visit, identity block table; one local ring
    const size_t tok = static_cast<size_t>(KVH) * 104;
    const size_t nblk = (static_cast<size_t>(P) + ROWS + 15) / 16;
    s.kv_bytes = nblk * 16 * tok;
    s.kv = a.arr<uint8_t>(s.kv_bytes + 16);
    fill_bytes(s.kv, s.kv_bytes, 0x77);
    s.vram_blocks = static_cast<int32_t>(nblk);
    s.bt = a.arr<int32_t>(nblk);
    if (!g_dry) {
        std::vector<int32_t> bt(nblk);
        for (size_t i = 0; i < nblk; ++i) bt[i] = static_cast<int32_t>(i);
        CK(cudaMemcpy(s.bt, bt.data(), nblk * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    s.ring_bytes = static_cast<size_t>(WIN) * KVH * 144;
    s.ring0 = a.arr<uint8_t>(s.ring_bytes + 256);
    // everything below is written by the visits
    s.dyn0 = a.base + a.off;
    s.ring = a.arr<uint8_t>(s.ring_bytes + 256);
    s.mlp_out = a.arr<__nv_bfloat16>(rc);
    s.resid = a.arr<float>(rc);
    s.x = a.arr<__nv_bfloat16>(rc);
    s.pick = a.arr<int32_t>(static_cast<size_t>(ROWS) * KTOP);
    s.wts = a.arr<float>(static_cast<size_t>(ROWS) * KTOP);
    s.k_st = a.arr<float>(3 * KV);
    s.v_st = a.arr<float>(3 * KV);
    s.attn_st = a.arr<float>(3 * C);
    s.mlp_st = a.arr<float>(3 * C);
    s.scr0 = a.base + a.off;
    s.dyn_bytes = static_cast<size_t>(s.scr0 - s.dyn0);
    s.uq = a.arr<__nv_bfloat16>(rc);
    s.uk = a.arr<__nv_bfloat16>(rc);
    s.uv = a.arr<__nv_bfloat16>(rc);
    const size_t after_ukv = a.off;
    s.ar_out = a.arr<float>(3 * rc);
    s.msg = a.arr<float>(rc);
    s.gated = a.arr<float>(rc);
    s.zeta = a.arr<__nv_bfloat16>(static_cast<size_t>(ROWS) * RANK);
    s.ctrl_in = a.arr<__nv_bfloat16>(2 * rc);
    const size_t end_a1 = a.off;
    a.off = after_ukv;
    s.q_raw = a.arr<__nv_bfloat16>(static_cast<size_t>(ROWS) * Q);
    s.k_raw = a.arr<__nv_bfloat16>(static_cast<size_t>(ROWS) * KV);
    s.v_raw = a.arr<__nv_bfloat16>(static_cast<size_t>(ROWS) * KV);
    s.k_conv = a.arr<__nv_bfloat16>(static_cast<size_t>(ROWS) * KV);
    s.v_conv = a.arr<__nv_bfloat16>(static_cast<size_t>(ROWS) * KV);
    s.k_dyn = a.arr<float>(static_cast<size_t>(ROWS) * KVH * 4);
    s.v_dyn = a.arr<float>(static_cast<size_t>(ROWS) * KVH * 4);
    s.rel_raw = a.arr<__nv_bfloat16>(static_cast<size_t>(ROWS) * H * DREL);
    s.rel_tab = shared_tab ? shared_tab : a.arr<__nv_bfloat16>(static_cast<size_t>(ROWS) * H * REXT);
    s.gate = a.arr<__nv_bfloat16>(static_cast<size_t>(ROWS) * Q);
    s.sink = a.arr<__nv_bfloat16>(static_cast<size_t>(ROWS) * H);
    s.attn_out = a.arr<__nv_bfloat16>(static_cast<size_t>(ROWS) * Q);
    s.proj_out = a.arr<__nv_bfloat16>(rc);
    s.swa_chunk = a.arr<uint8_t>(static_cast<size_t>(ROWS) * KVH * 208);
    const size_t end_a2 = a.off;
    a.off = after_ukv;
    s.scores = a.arr<float>(static_cast<size_t>(ROWS) * E);
    a.off = std::max(end_a1, end_a2);
    s.scr_bytes = static_cast<size_t>((a.base + a.off) - s.scr0);
    return s;
}

struct Vis {
    bool global, ctrl, first, bank_copy;
    int blk, pib;   // AttnRes block of the physical layer, position in the block
};
// The 48 visits of the model: layers 0..5, core 6..17 three times (controllers on passes 1 and 2), 18..23;
// layers 5, 11, 17, 23 are global; an AttnRes block has 6 layers.
std::vector<Vis> chunk_visits() {
    std::vector<Vis> v;
    auto add = [&](int phys, int pass, bool core) {
        Vis x{};
        x.global = (phys % 6) == 5;
        x.ctrl = core && pass > 0;
        x.first = v.empty();
        x.bank_copy = x.ctrl && phys == 6;
        x.blk = phys / 6;
        x.pib = phys % 6;
        v.push_back(x);
    };
    for (int l = 0; l < 6; ++l) add(l, 0, false);
    for (int p = 0; p < 3; ++p)
        for (int l = 6; l < 18; ++l) add(l, p, true);
    for (int l = 18; l < 24; ++l) add(l, 0, false);
    return v;
}

Wts g_w;
cudaStream_t g_s[2];
bool g_ctrl_alt = false, g_two = false;

// One segment of one visit of one stream: the launches of ModelRunner::enqueue_48_visits (prefill chunk, rows > 16).
void seg(int sg, St& S, const Vis& v, int pos0, cudaStream_t st) {
    const size_t rc = static_cast<size_t>(ROWS) * C;
    const __nv_bfloat16* uq = S.uq;
    const __nv_bfloat16* uk = (v.ctrl || v.global) ? S.uk : S.uq;
    const __nv_bfloat16* uv = (v.ctrl || v.global) ? S.uv : S.uq;
    const RelInlineSrc rel_src{S.rel_raw, g_w.rel_scale, g_w.rel_proj, S.rel_tab, DREL, RELC};
    const RelInlineSrc* rel_inl = prefill_rel_inline_on(v.global) ? &rel_src : nullptr;
    switch (sg) {
    case 0: {
        if (v.bank_copy) {
            CK(cudaMemcpyAsync(S.bank0, S.blocks[2], rc * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(S.bank1, S.blocks[3], rc * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st));
        }
        AttnResBlocks arb{};
        int nb = 0;
        const void* part = nullptr;
        if (v.first) {
            nb = 0;
            part = S.blocks[0];
        } else if (v.pib == 0) {
            nb = v.blk;
            for (int b = 0; b < nb; ++b) arb.ptr[b] = S.blocks[b];
            part = S.blocks[v.blk];
        } else {
            nb = v.blk + 1;
            for (int b = 0; b < nb; ++b) arb.ptr[b] = S.blocks[b];
            part = S.partial;
        }
        const int nq = v.global ? 3 : 1;
        launch_attn_res_ar(arb, nb, part, 1, v.first ? nullptr : g_w.attn_q, S.ar_out, nq, ROWS, C, EPS, st);
        if (v.ctrl) {
            const float* hin[3] = {S.ar_out, v.global ? S.ar_out + rc : S.ar_out, v.global ? S.ar_out + 2 * rc : S.ar_out};
            __nv_bfloat16* uo[3] = {S.uq, S.uk, S.uv};
            for (int r = 0; r < 3; ++r) {
                launch_loop_messages_role(S.bank0, S.bank1, g_w.qv[r], S.msg, ROWS, C, EPS, st);
                launch_loop_gate(hin[r], S.msg, g_w.down[r], g_w.forget[r], g_w.gain[r], S.zeta, S.gated, ROWS, C, RANK, EPS,
                                 st, S.ctrl_in);
                launch_rms_norm_bf16(nullptr, S.gated, g_w.nw[r], uo[r], ROWS, C, EPS, st);
            }
        } else if (v.global) {
            launch_rms_norm_bf16(nullptr, S.ar_out, g_w.nw[0], S.uq, ROWS, C, EPS, st);
            launch_rms_norm_bf16(nullptr, S.ar_out + rc, g_w.nw[1], S.uk, ROWS, C, EPS, st);
            launch_rms_norm_bf16(nullptr, S.ar_out + 2 * rc, g_w.nw[2], S.uv, ROWS, C, EPS, st);
        } else {
            launch_rms_norm_bf16(nullptr, S.ar_out, g_w.nw[0], S.uq, ROWS, C, EPS, st);
        }
        break;
    }
    case 1: {
        const Q6LinearDesc d[5] = {{uq, g_w.wq.lo4, g_w.wq.hi2, g_w.wq.sc, S.q_raw, nullptr, Q},
                                   {uk, g_w.wk.lo4, g_w.wk.hi2, g_w.wk.sc, S.k_raw, nullptr, KV},
                                   {uv, g_w.wv.lo4, g_w.wv.hi2, g_w.wv.sc, S.v_raw, nullptr, KV},
                                   {uq, g_w.wr.lo4, g_w.wr.hi2, g_w.wr.sc, S.rel_raw, nullptr, H * DREL},
                                   {uq, g_w.wg.lo4, g_w.wg.hi2, g_w.wg.sc, S.gate, nullptr, Q}};
        if (!launch_gemm_q6_g32_m16_group(d, 5, ROWS, C, st) && !launch_gemm_q6_g32_prefill_group(d, 5, ROWS, C, st)) {
            for (const auto& j : d) launch_gemm_q6_g32_prefill(j.x, j.lo4, j.hi2, j.scales, j.out_bf16, nullptr, ROWS, j.N, C, st);
        }
        launch_rowdot_bf16(uq, g_w.sink_proj, S.sink, nullptr, ROWS, H, C, 0, st);
        if (v.global) {
            launch_rowdot_bf16(uk, g_w.k_dynp, nullptr, S.k_dyn, ROWS, KVH * 4, C, 2, st);
            launch_rowdot_bf16(uv, g_w.v_dynp, nullptr, S.v_dyn, ROWS, KVH * 4, C, 2, st);
            launch_sconv_batch(S.k_raw, S.k_st, g_w.k_sw, S.k_dyn, nullptr, nullptr, S.k_conv, ROWS, KVH, KV, 0, st);
            launch_sconv_batch(S.v_raw, S.v_st, g_w.v_sw, S.v_dyn, nullptr, nullptr, S.v_conv, ROWS, KVH, KV, 0, st);
        } else {
            launch_sconv_batch(S.k_raw, S.k_st, g_w.k_sw, nullptr, nullptr, nullptr, S.k_conv, ROWS, KVH, KV, 0, st);
            launch_sconv_batch(S.v_raw, S.v_st, g_w.v_sw, nullptr, nullptr, nullptr, S.v_conv, ROWS, KVH, KV, 0, st);
        }
        break;
    }
    case 2:
        if (!rel_inl) {
            launch_rel_table_prefill(S.rel_raw, g_w.rel_scale, g_w.rel_proj, pos0, S.rel_tab, ROWS, H, DREL, REXT,
                                     v.global ? 1 : 0, RELC, FLOORP, ALPHA, st, nullptr);
        }
        if (v.global) {
            launch_kv_write_paged_k8v4_prefill(S.k_conv, S.v_conv, S.kv, S.bt, pos0, ROWS, 0, 1, KVH, QKC, EPS, st, nullptr,
                                               S.vram_blocks, CODE, nullptr);
        } else {
            launch_kv_write_linear_k8v4_prefill(S.k_conv, S.v_conv, S.swa_chunk, ROWS, KVH, QKC, EPS, st, CODE);
        }
        break;
    case 3:
        if (v.global) {
            launch_attn_k8v4_prefill(S.q_raw, g_w.q_scale, S.rel_tab, S.sink, S.gate, S.kv, S.bt, nullptr, S.attn_out, pos0,
                                     ROWS, 1, 0, 1, WIN, H, KVH, REXT, QKC, FLOORP, ALPHA, st, nullptr, S.vram_blocks, CODE,
                                     nullptr, rel_inl);
        } else {
            launch_attn_k8v4_prefill(S.q_raw, g_w.q_scale, S.rel_tab, S.sink, S.gate, S.ring, nullptr, S.swa_chunk, S.attn_out,
                                     pos0, ROWS, 0, 0, 8, WIN, H, KVH, REXT, QKC, FLOORP, ALPHA, st, nullptr, 0, CODE, nullptr,
                                     rel_inl);
            launch_swa_commit_chunk_k8v4(S.swa_chunk, S.ring, pos0, ROWS, 0, WIN, KVH, st, CODE, nullptr);
        }
        break;
    case 4: {
        launch_gemm_q6_g32_prefill(S.attn_out, g_w.wo.lo4, g_w.wo.hi2, g_w.wo.sc, S.proj_out, nullptr, ROWS, C, Q, st);
        launch_sconv_batch(S.proj_out, S.attn_st, g_w.attn_sw, nullptr, v.pib == 0 ? nullptr : S.partial, S.resid, nullptr, ROWS,
                           0, C, 1, st);
        AttnResBlocks arb{};
        for (int b = 0; b <= v.blk; ++b) arb.ptr[b] = S.blocks[b];
        launch_attn_res_ar(arb, v.blk + 1, S.resid, 0, g_w.mlp_q, S.ar_out, 1, ROWS, C, EPS, st);
        break;
    }
    case 5:
        if (v.ctrl) {
            // PAIR2_CTRL_ALT=1, stream A on its own CUDA stream: scratch of the role outside the rel table, as the engine
            const bool alt = g_ctrl_alt && S.is_a && st == g_s[0] && g_two;
            float* msg = alt ? reinterpret_cast<float*>(S.uq) : S.msg;
            launch_loop_messages_role(S.bank0, S.bank1, g_w.qv[3], msg, ROWS, C, EPS, st);
            launch_loop_gate(S.ar_out, msg, g_w.down[3], g_w.forget[3], g_w.gain[3], alt ? S.uv : S.zeta, S.ar_out, ROWS, C, RANK,
                             EPS, st, alt ? S.gate : S.ctrl_in);
        }
        launch_rms_norm_bf16(nullptr, S.ar_out, g_w.mlp_norm, S.x, ROWS, C, EPS, st);
        launch_rowdot_bf16(S.x, g_w.moe_gate_w, nullptr, S.scores, ROWS, E, C, 1, st);
        launch_moe_topk(S.scores, g_w.gate_b, S.pick, S.wts, ROWS, E, KTOP, ROUTE, st);
        break;
    default:
        std::abort();
    }
}
// After the join: MLP ShortConv (the MoE output is replaced by the MoE input: same shape).
void tail(St& S, cudaStream_t st) {
    launch_sconv_batch(S.x, S.mlp_st, g_w.mlp_sw, nullptr, nullptr, S.resid, S.mlp_out, ROWS, 0, C, 2, st);
}

struct Spec {
    std::string text;
    bool serial = false, interleave = false, flush = false, serial_local = false;
    std::string order;   // host enqueue order "A0A1A2A3B0B1B2B3A4A5B4B5" (empty: A as far as the orderings permit, then B)
    int dep[2][NSEG];
    char cond[2][NSEG];
};
Spec parse_spec(const std::string& t) {
    Spec s{};
    s.text = t;
    for (auto& a : s.dep)
        for (auto& d : a) d = -1;
    for (auto& a : s.cond)
        for (auto& c : a) c = 0;
    if (t == "serial" || t == "serialfl") {
        s.serial = true;
        s.flush = t == "serialfl";
        return s;
    }
    if (t == "free") return s;
    size_t i = 0;
    while (i < t.size()) {
        size_t j = t.find(',', i);
        if (j == std::string::npos) j = t.size();
        const std::string tok = t.substr(i, j - i);
        i = j + 1;
        if (tok == "il") {
            s.interleave = true;
            continue;
        }
        if (tok == "fl") {   // cudaStreamQuery after the launches of each segment: sends the queued launches to the GPU
            s.flush = true;
            continue;
        }
        if (tok.size() == 2 + 4 * NSEG && tok[0] == 'o' && tok[1] == ':') {   // host enqueue order
            s.order = tok.substr(2);
            continue;
        }
        if (tok == "sl") {   // local visits on one CUDA stream
            s.serial_local = true;
            continue;
        }
        // "B0:A2" or "B0:A2g"
        if (tok.size() < 5 || tok[2] != ':' || (tok[0] != 'A' && tok[0] != 'B') || (tok[3] != 'A' && tok[3] != 'B') ||
            tok[0] == tok[3] || tok[1] < '0' || tok[1] >= '0' + NSEG || tok[4] < '0' || tok[4] >= '0' + NSEG) {
            std::printf("bad ordering '%s'\n", tok.c_str());
            std::exit(2);
        }
        const int st = tok[0] - 'A', sg = tok[1] - '0', osg = tok[4] - '0';
        s.dep[st][sg] = osg;
        s.cond[st][sg] = tok.size() > 5 ? tok[5] : 0;
    }
    return s;
}
inline int dep_of(const Spec& sp, int s, int sg, const Vis& v) {
    const int d = sp.dep[s][sg];
    if (d < 0) return -1;
    const char c = sp.cond[s][sg];
    if (c == 'g' && !v.global) return -1;
    if (c == 'x' && !(v.global && v.ctrl)) return -1;
    if (c == 'l' && v.global) return -1;
    if (c == 'c' && !v.ctrl) return -1;
    return d;
}

cudaEvent_t g_dep_ev[2][NSEG + 1], g_join_ev, g_tl_ev[2][NSEG + 2], g_t0, g_t1;
int g_spin_us = 0;

// One visit of the two streams. tl: record a timing event at the end of each segment.
// Each visit ends on stream 0 (MoE stand-in and the two MLP ShortConvs) with g_join_ev; stream B waits for it.
void run_visit(const Spec& sp, St* S, const Vis& v, int pos0, bool tl) {
    g_two = !(sp.serial || (sp.serial_local && !v.global));
    if (!g_two) {
        for (int s = 0; s < 2; ++s)
            for (int sg = 0; sg < NSEG; ++sg) {
                seg(sg, S[s], v, pos0, g_s[0]);
                if (sp.flush) (void)cudaStreamQuery(g_s[0]);
                if (tl) CK(cudaEventRecord(g_tl_ev[s][sg], g_s[0]));
            }
        if (g_spin_us > 0) launch_gpu_spin_us(g_spin_us, g_s[0]);
        if (tl) CK(cudaEventRecord(g_tl_ev[0][NSEG], g_s[0]));
        tail(S[0], g_s[0]);
        tail(S[1], g_s[0]);
        if (!sp.serial) CK(cudaEventRecord(g_join_ev, g_s[0]));
        if (tl) CK(cudaEventRecord(g_tl_ev[0][NSEG + 1], g_s[0]));
        return;
    }
    bool need[2][NSEG] = {};
    for (int s = 0; s < 2; ++s)
        for (int sg = 0; sg < NSEG; ++sg) {
            const int d = dep_of(sp, s, sg, v);
            if (d >= 0) need[1 - s][d] = true;
        }
    CK(cudaStreamWaitEvent(g_s[1], g_join_ev, 0));   // the end of the visit before (no-op for the first visit)
    int nx[2] = {0, 0};
    for (size_t i = 0; i + 1 < sp.order.size(); i += 2) {
        const int s = sp.order[i] - 'A', sg = sp.order[i + 1] - '0';
        if (s < 0 || s > 1 || sg != nx[s]) {
            std::printf("spec '%s': bad enqueue order\n", sp.text.c_str());
            std::exit(2);
        }
        const int d = dep_of(sp, s, sg, v);
        if (d >= 0 && nx[1 - s] <= d) {
            std::printf("spec '%s': the enqueue order has a wait before its event\n", sp.text.c_str());
            std::exit(2);
        }
        if (d >= 0) CK(cudaStreamWaitEvent(g_s[s], g_dep_ev[1 - s][d], 0));
        seg(sg, S[s], v, pos0, g_s[s]);
        if (need[s][sg]) CK(cudaEventRecord(g_dep_ev[s][sg], g_s[s]));
        if (tl) CK(cudaEventRecord(g_tl_ev[s][sg], g_s[s]));
        if (sp.flush) (void)cudaStreamQuery(g_s[s]);
        ++nx[s];
    }
    while (nx[0] < NSEG || nx[1] < NSEG) {
        bool progressed = false;
        for (int s = 0; s < 2; ++s) {
            int burst = sp.interleave ? 1 : NSEG;
            while (nx[s] < NSEG && burst > 0) {
                const int sg = nx[s];
                const int d = dep_of(sp, s, sg, v);
                if (d >= 0 && nx[1 - s] <= d) break;   // its event is not recorded yet
                if (d >= 0) CK(cudaStreamWaitEvent(g_s[s], g_dep_ev[1 - s][d], 0));
                seg(sg, S[s], v, pos0, g_s[s]);
                if (need[s][sg]) CK(cudaEventRecord(g_dep_ev[s][sg], g_s[s]));
                if (tl) CK(cudaEventRecord(g_tl_ev[s][sg], g_s[s]));
                if (sp.flush) (void)cudaStreamQuery(g_s[s]);
                ++nx[s];
                --burst;
                progressed = true;
            }
        }
        if (!progressed) {
            std::printf("spec '%s': the orderings have a cycle\n", sp.text.c_str());
            std::exit(2);
        }
    }
    // join: the batched MoE of the pair would run here on stream 0, then the MLP ShortConv of each stream
    CK(cudaEventRecord(g_dep_ev[1][NSEG], g_s[1]));
    if (sp.flush) (void)cudaStreamQuery(g_s[1]);
    CK(cudaStreamWaitEvent(g_s[0], g_dep_ev[1][NSEG], 0));
    if (g_spin_us > 0) launch_gpu_spin_us(g_spin_us, g_s[0]);
    if (tl) CK(cudaEventRecord(g_tl_ev[0][NSEG], g_s[0]));
    tail(S[0], g_s[0]);
    tail(S[1], g_s[0]);
    CK(cudaEventRecord(g_join_ev, g_s[0]));
    if (sp.flush) (void)cudaStreamQuery(g_s[0]);
    if (tl) {
        CK(cudaEventRecord(g_tl_ev[0][NSEG + 1], g_s[0]));
        CK(cudaEventRecord(g_tl_ev[1][NSEG + 1], g_s[0]));
    }
}
// All work of both streams is done when the returned event of stream 0 is done.
void join_all(const Spec& sp) {
    if (!sp.serial) {
        CK(cudaEventRecord(g_dep_ev[1][NSEG], g_s[1]));
        CK(cudaStreamWaitEvent(g_s[0], g_dep_ev[1][NSEG], 0));
    }
}
void sync_all() {
    CK(cudaStreamSynchronize(g_s[0]));
    CK(cudaStreamSynchronize(g_s[1]));
}

std::vector<Vis> kind_visits(const std::string& kind, int n) {
    std::vector<Vis> out;
    if (kind == "mix") return chunk_visits();
    Vis v{};
    v.global = kind[0] == 'g';
    v.ctrl = kind.size() > 1 && kind[1] == '1';
    v.blk = 1;
    v.pib = v.global ? 5 : 2;
    for (int i = 0; i < n; ++i) out.push_back(v);
    return out;
}

// GPU time and host time of one sequence of visits.
struct Tm {
    double gpu_ms, wall_ms, enq_ms;
};
Tm run_seq(const Spec& sp, St* S, const std::vector<Vis>& vis, int pos0) {
    sync_all();
    const auto h0 = std::chrono::steady_clock::now();
    CK(cudaEventRecord(g_t0, g_s[0]));
    for (const auto& v : vis) run_visit(sp, S, v, pos0, false);
    join_all(sp);
    CK(cudaEventRecord(g_t1, g_s[0]));
    const auto h1 = std::chrono::steady_clock::now();
    CK(cudaEventSynchronize(g_t1));
    const auto h2 = std::chrono::steady_clock::now();
    sync_all();
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, g_t0, g_t1));
    return {ms, std::chrono::duration<double, std::milli>(h2 - h0).count(), std::chrono::duration<double, std::milli>(h1 - h0).count()};
}

void reset(St* S) {
    for (int s = 0; s < 2; ++s) {
        CK(cudaMemset(S[s].dyn0, 0, S[s].dyn_bytes + S[s].scr_bytes));
        CK(cudaMemcpy(S[s].ring, S[s].ring0, S[s].ring_bytes, cudaMemcpyDeviceToDevice));
    }
}
uint64_t hash_dev(const void* p, size_t n) {
    static std::vector<uint8_t> h;
    h.resize(n + 8);
    CK(cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost));
    std::memset(h.data() + n, 0, 8);
    uint64_t x = 1469598103934665603ull;
    for (size_t i = 0; i < n; i += 8) {
        uint64_t w;
        std::memcpy(&w, h.data() + i, 8);
        x = (x ^ w) * 1099511628211ull;
        x ^= x >> 29;
    }
    return x;
}
struct Hashes {
    uint64_t dyn[2], kv[2], scr[2];
};
// Runs `vis` from the reset state and hashes everything that the visits wrote, for each stream.
Hashes run_hashed(const Spec& sp, St* S, const std::vector<Vis>& vis, int pos0) {
    reset(S);
    (void)run_seq(sp, S, vis, pos0);
    Hashes h{};
    for (int s = 0; s < 2; ++s) {
        h.dyn[s] = hash_dev(S[s].dyn0, S[s].dyn_bytes);
        h.kv[s] = hash_dev(S[s].kv, S[s].kv_bytes);
        h.scr[s] = hash_dev(S[s].scr0, S[s].scr_bytes);
    }
    return h;
}

const char* kSegName[NSEG + 2] = {"0 ar+ctrl", "1 qkv", "2 rel+kvw", "3 attn", "4 wo+ar", "5 ctrl+router", "join", "mlp sconv"};

void timeline(const Spec& sp, St* S, const Vis& v, int pos0) {
    const std::vector<Vis> warm(2, v);
    (void)run_seq(sp, S, warm, pos0);
    sync_all();
    CK(cudaEventRecord(g_t0, g_s[0]));
    run_visit(sp, S, v, pos0, true);
    join_all(sp);
    CK(cudaEventRecord(g_t1, g_s[0]));
    CK(cudaEventSynchronize(g_t1));
    sync_all();
    std::printf("P2B timeline %-6s '%s': end of each segment, ms after the start of the visit (stream A | stream B)\n",
                v.global ? (v.ctrl ? "g1" : "g0") : (v.ctrl ? "l1" : "l0"), sp.text.c_str());
    for (int sg = 0; sg < NSEG + 2; ++sg) {
        float a = 0.0f, b = 0.0f;
        CK(cudaEventElapsedTime(&a, g_t0, g_tl_ev[0][sg]));
        if (sg == NSEG || (sp.serial && sg > NSEG)) b = -1.0f;
        else CK(cudaEventElapsedTime(&b, g_t0, g_tl_ev[1][sg]));
        if (b < 0.0f) std::printf("P2B   %-14s A %8.3f |\n", kSegName[sg], a);
        else std::printf("P2B   %-14s A %8.3f | B %8.3f\n", kSegName[sg], a, b);
    }
    float tot = 0.0f;
    CK(cudaEventElapsedTime(&tot, g_t0, g_t1));
    std::printf("P2B   total %.3f ms\n", tot);
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int run_time(int argc, char** argv) {
    if (argc < 7) return 2;
    const int P = std::atoi(argv[2]);
    const std::string kind = argv[3];
    const int nvis = std::max(1, std::atoi(argv[4]));
    const int samples = std::max(1, std::atoi(argv[5]));
    if (const char* e = std::getenv("PAIR2_SPIN_US")) g_spin_us = std::atoi(e);
    if (P < 0 || P > 80000 || !(kind == "g1" || kind == "g0" || kind == "l1" || kind == "l0" || kind == "mix")) return 2;

    const bool shared_t = std::getenv("PAIR2_SHARED_T") && std::atoi(std::getenv("PAIR2_SHARED_T")) == 1;
    size_t need = 0;
    {
        g_dry = true;
        Arena d{};
        d.cap = ~static_cast<size_t>(0) >> 1;
        (void)make_wts(d);
        const St d0 = make_st(d, P, nullptr);
        (void)make_st(d, P, shared_t ? d0.rel_tab : nullptr);
        need = d.off + (size_t(6) << 20);
        g_dry = false;
    }
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t margin = static_cast<size_t>(std::getenv("PAIR2_MARGIN_MIB") ? std::atoi(std::getenv("PAIR2_MARGIN_MIB")) : 120) << 20;
    std::printf("P2B P=%d kind=%s visits=%d samples=%d spin=%d us shared_T=%d; arena %.1f MiB, free %.1f MiB, margin %.1f MiB\n", P,
                kind.c_str(), nvis, samples, g_spin_us, shared_t ? 1 : 0, need / 1048576.0, free_b / 1048576.0, margin / 1048576.0);
    if (free_b < need + margin) {
        std::printf("P2B NOT_ENOUGH_VRAM\n");
        return 3;
    }
    Arena a{};
    a.cap = need;
    CK(cudaMalloc(&a.base, a.cap));
    g_w = make_wts(a);
    St S[2];
    S[0] = make_st(a, P, nullptr);
    S[1] = make_st(a, P, shared_t ? S[0].rel_tab : nullptr);
    S[0].is_a = true;
    S[1].is_a = false;
    g_ctrl_alt = std::getenv("PAIR2_CTRL_ALT") && std::atoi(std::getenv("PAIR2_CTRL_ALT")) == 1;
    std::printf("P2B arena used %.1f MiB; rel bias in the attention launch: local %d, global %d\n", a.off / 1048576.0,
                prefill_rel_inline_on(false) ? 1 : 0, prefill_rel_inline_on(true) ? 1 : 0);
    // valid ring contents
    for (int s = 0; s < 2; ++s) {
        auto* rk = a.arr<__nv_bfloat16>(static_cast<size_t>(WIN) * KV);
        auto* rv = a.arr<__nv_bfloat16>(static_cast<size_t>(WIN) * KV);
        fill_bf16(rk, static_cast<size_t>(WIN) * KV, 0.0f, 1.0f);
        fill_bf16(rv, static_cast<size_t>(WIN) * KV, 0.0f, 1.0f);
        launch_kv_write_linear_k8v4_prefill(rk, rv, S[s].ring0, WIN, KVH, QKC, EPS, g_s[0], CODE);
        CK(cudaStreamSynchronize(g_s[0]));
        a.off -= 2 * ((static_cast<size_t>(WIN) * KV * 2 + 255) & ~static_cast<size_t>(255));
    }
    const std::vector<Vis> vis = kind_visits(kind, nvis);
    const Spec serial = parse_spec("serial");
    reset(S);
    // warm the clock
    {
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.5) (void)run_seq(serial, S, vis, P);
    }
    const Hashes ref = run_hashed(serial, S, vis, P);
    const Hashes ref2 = run_hashed(serial, S, vis, P);
    const bool ref_stable = ref.dyn[0] == ref2.dyn[0] && ref.dyn[1] == ref2.dyn[1] && ref.kv[0] == ref2.kv[0] && ref.kv[1] == ref2.kv[1];
    std::printf("P2B serial run twice from the reset state: %s\n", ref_stable ? "same bytes" : "DIFFERENT BYTES (bench not valid)");
    int rc_all = ref_stable ? 0 : 1;
    const double nv = static_cast<double>(vis.size());
    for (int i = 6; i < argc; ++i) {
        const Spec sp = parse_spec(argv[i]);
        std::vector<double> ts, tp, ws, wp, es, ep;
        (void)run_seq(sp, S, vis, P);
        for (int k = 0; k < samples; ++k) {
            const Tm a0 = run_seq(serial, S, vis, P);
            const Tm a1 = run_seq(sp, S, vis, P);
            ts.push_back(a0.gpu_ms);
            tp.push_back(a1.gpu_ms);
            ws.push_back(a0.wall_ms);
            wp.push_back(a1.wall_ms);
            es.push_back(a0.enq_ms);
            ep.push_back(a1.enq_ms);
        }
        const double s_min = *std::min_element(ts.begin(), ts.end()), p_min = *std::min_element(tp.begin(), tp.end());
        const double s_med = median(ts), p_med = median(tp);
        std::printf("P2B time %-4s P=%d '%s': serial min %.3f med %.3f | this min %.3f med %.3f ms per visit (both streams) | "
                    "gain min %.3f med %.3f ms per visit (%.2f %%) | wall med %.3f -> %.3f | host enqueue med %.3f -> %.3f\n",
                    kind.c_str(), P, sp.text.c_str(), s_min / nv, s_med / nv, p_min / nv, p_med / nv, (s_min - p_min) / nv,
                    (s_med - p_med) / nv, 100.0 * (s_med - p_med) / s_med, median(ws) / nv, median(wp) / nv, median(es) / nv,
                    median(ep) / nv);
        if (kind == "mix")
            std::printf("P2B   mix: visit chain of one chunk of each of the two streams, without the MoE: serial %.2f ms -> %.2f ms "
                        "(gain %.2f ms for the pair = %.2f ms for each 1024-row chunk)\n",
                        s_med, p_med, s_med - p_med, (s_med - p_med) / 2.0);
        const Hashes h = run_hashed(sp, S, vis, P);
        // State and outputs of each stream (ShortConv state, ring, residual, MoE input, picks, weights, block output)
        // and its KV must be equal. The scratch union is information: with a shared rel table its last writer can differ.
        bool same = true;
        for (int s = 0; s < 2; ++s) same = same && h.dyn[s] == ref.dyn[s] && h.kv[s] == ref.kv[s];
        std::printf("P2B bits %-4s '%s': stream A %s, stream B %s (state + outputs %s/%s, KV %s/%s; scratch union %s/%s)\n", kind.c_str(),
                    sp.text.c_str(), (h.dyn[0] == ref.dyn[0] && h.kv[0] == ref.kv[0]) ? "IDENTICAL" : "DIFFERENT",
                    (h.dyn[1] == ref.dyn[1] && h.kv[1] == ref.kv[1]) ? "IDENTICAL" : "DIFFERENT", h.dyn[0] == ref.dyn[0] ? "=" : "x",
                    h.dyn[1] == ref.dyn[1] ? "=" : "x", h.kv[0] == ref.kv[0] ? "=" : "x", h.kv[1] == ref.kv[1] ? "=" : "x",
                    h.scr[0] == ref.scr[0] ? "=" : "x", h.scr[1] == ref.scr[1] ? "=" : "x");
        if (!same) rc_all = 1;
        if (!std::getenv("PAIR2_TIMELINE")) {
        } else if (kind != "mix") {
            timeline(sp, S, vis[0], P);
        } else {
            for (const char* k : {"g1", "l1"}) {
                Vis v{};
                v.global = k[0] == 'g';
                v.ctrl = true;
                v.blk = 1;
                v.pib = v.global ? 5 : 2;
                timeline(sp, S, v, P);
            }
        }
        std::fflush(stdout);
    }
    if (kind != "mix" && std::getenv("PAIR2_TIMELINE")) timeline(serial, S, vis[0], P);
    std::printf("P2B_DONE time %s\n", rc_all ? "BITS_FAIL" : "BITS_OK");
    return rc_all;
}

int run_evcost(int argc, char** argv) {
    const int P = argc > 2 ? std::atoi(argv[2]) : 4096;
    size_t need = 0;
    {
        g_dry = true;
        Arena d{};
        d.cap = ~static_cast<size_t>(0) >> 1;
        (void)make_wts(d);
        (void)make_st(d, P, nullptr);
        (void)make_st(d, P, nullptr);
        need = d.off + (size_t(2) << 20);
        g_dry = false;
    }
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    if (free_b < need + (size_t(120) << 20)) {
        std::printf("P2B NOT_ENOUGH_VRAM need %.1f MiB free %.1f MiB\n", need / 1048576.0, free_b / 1048576.0);
        return 3;
    }
    Arena a{};
    a.cap = need;
    CK(cudaMalloc(&a.base, a.cap));
    g_w = make_wts(a);
    St S[2];
    S[0] = make_st(a, P, nullptr);
    S[1] = make_st(a, P, nullptr);
    for (int s = 0; s < 2; ++s) CK(cudaMemset(S[s].ring0, 0x33, S[s].ring_bytes));
    reset(S);
    Vis v{};
    v.global = false;
    v.ctrl = true;
    v.blk = 1;
    v.pib = 2;
    const Spec serial = parse_spec("serial");
    const std::vector<Vis> vis(8, v);
    for (int i = 0; i < 40; ++i) (void)run_seq(serial, S, vis, P);
    // The serial chain of stream A and B on stream 0; variant: K (record on stream 1, wait on stream 0) pairs for each visit.
    for (int K : {0, 4, 16}) {
        std::vector<double> t, e;
        for (int k = 0; k < 9; ++k) {
            sync_all();
            const auto h0 = std::chrono::steady_clock::now();
            CK(cudaEventRecord(g_t0, g_s[0]));
            for (const auto& x : vis) {
                for (int s = 0; s < 2; ++s)
                    for (int sg = 0; sg < NSEG; ++sg) {
                        seg(sg, S[s], x, P, g_s[0]);
                        if (s * NSEG + sg < K) {
                            CK(cudaEventRecord(g_dep_ev[1][sg], g_s[1]));
                            CK(cudaStreamWaitEvent(g_s[0], g_dep_ev[1][sg], 0));
                        }
                    }
                for (int j = 12; j < K; ++j) {
                    CK(cudaEventRecord(g_dep_ev[1][0], g_s[1]));
                    CK(cudaStreamWaitEvent(g_s[0], g_dep_ev[1][0], 0));
                }
                tail(S[0], g_s[0]);
                tail(S[1], g_s[0]);
            }
            CK(cudaEventRecord(g_t1, g_s[0]));
            const auto h1 = std::chrono::steady_clock::now();
            CK(cudaEventSynchronize(g_t1));
            sync_all();
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, g_t0, g_t1));
            t.push_back(ms / vis.size());
            e.push_back(std::chrono::duration<double, std::milli>(h1 - h0).count() / vis.size());
        }
        std::printf("P2B evcost l1 chain, %2d event pairs for each visit: GPU min %.4f med %.4f ms per visit; host enqueue med %.4f ms\n", K,
                    *std::min_element(t.begin(), t.end()), median(t), median(e));
    }
    std::printf("P2B_DONE evcost\n");
    return 0;
}

int run_embed() {
    const size_t vocab = 200058, rows = 1024;
    std::vector<uint16_t> table(vocab * C);
    for (size_t i = 0; i < table.size(); i += 97) table[i] = static_cast<uint16_t>(i);
    uint16_t* pinned = nullptr;
    CK(cudaMallocHost(&pinned, rows * C * 2));
    uint16_t* dev = nullptr;
    CK(cudaMalloc(&dev, rows * C * 2));
    std::vector<int32_t> tok(rows);
    std::vector<double> tl, tc;
    for (int rep = 0; rep < 24; ++rep) {
        for (auto& t : tok) t = static_cast<int32_t>(lcg() % vocab);
        const auto h0 = std::chrono::steady_clock::now();
        for (size_t r = 0; r < rows; ++r) std::memcpy(pinned + r * C, table.data() + static_cast<size_t>(tok[r]) * C, C * 2);
        const auto h1 = std::chrono::steady_clock::now();
        CK(cudaMemcpyAsync(dev, pinned, rows * C * 2, cudaMemcpyHostToDevice, g_s[0]));
        CK(cudaStreamSynchronize(g_s[0]));
        const auto h2 = std::chrono::steady_clock::now();
        tl.push_back(std::chrono::duration<double, std::milli>(h1 - h0).count());
        tc.push_back(std::chrono::duration<double, std::milli>(h2 - h1).count());
    }
    std::printf("P2B embed: lookup of %zu random rows (%.1f MB) from a %.0f MiB table: min %.3f med %.3f max %.3f ms; H2D copy + sync: "
                "min %.3f med %.3f ms\n",
                rows, rows * C * 2 / 1e6, table.size() * 2 / 1048576.0, *std::min_element(tl.begin(), tl.end()), median(tl),
                *std::max_element(tl.begin(), tl.end()), *std::min_element(tc.begin(), tc.end()), median(tc));
    std::printf("P2B_DONE embed\n");
    return 0;
}
}  // namespace p2b
}  // namespace ink4060
using namespace ink4060::p2b;

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    CK(cudaFree(0));
    for (auto& s : g_s) CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (auto& a : g_dep_ev)
        for (auto& e : a) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&g_join_ev, cudaEventDisableTiming));
    for (auto& a : g_tl_ev)
        for (auto& e : a) CK(cudaEventCreate(&e));
    CK(cudaEventCreate(&g_t0));
    CK(cudaEventCreate(&g_t1));
    int rc = 2;
    if (mode == "time") rc = run_time(argc, argv);
    else if (mode == "evcost") rc = run_evcost(argc, argv);
    else if (mode == "embed") rc = run_embed();
    if (rc == 2) std::printf("usage: pair2_bench time <P> <g1|g0|l1|l0|mix> <visits> <samples> <spec> [<spec> ...] | evcost [P] | embed\n");
    return rc;
}
