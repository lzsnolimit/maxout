// Card test and isolated benchmark of the round kernels of node D1, on synthetic inputs (no checkpoint).
// Compiled as CUDA (cmake/d1.cmake). Usage: test_round_fused_card [--reps N] [--no-bench] [--no-check]
//   check  each kernel against the kernel of the present round path that it replaces, bit for bit, for rounds
//          of 1 to 16 rows with the shapes of the model. Exit code 1 when a value is different.
//   bench  time of one launch sequence on the device: N sequences are queued without a wait between them, then
//          one synchronisation (us_min: a multiple of the host time of a direct launch, about 2.05 us), and the
//          same sequences as one recorded launch graph (us_graph: the mode of a round in the engine).
//          Run it under the exclusive card lock. Lines "launch": time of one launch in a sequence. Lines
//          "chain": the tensor-core instruction alone.
//          Lines "split": each small kernel of the present round path alone (the split of the round time by
//          kernel family). Lines "ab": a present kernel against its new kernel.
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "core/numeric.hpp"
#include "kernels/ref_kernels.cuh"
#include "engine/fast_path.cuh"
#include "kernels/fast_nodes_elem.cuh"
#include "kernels/decode_round.cuh"
#include "engine/round_fused.cuh"

namespace {

using namespace mx;
constexpr int D = Model::kHidden, G = Model::kGateRank;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
uint64_t g_seed = 0x452821E638D01377ull;
uint32_t rnd32() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(g_seed >> 32);
}
float rndf(float scale) { return (static_cast<float>(rnd32() >> 8) / 8388608.0f - 1.0f) * scale; }

std::vector<void*> g_allocs;
template <class T>
T* dev(size_t n) {
    void* p = nullptr;
    cu(cudaMalloc(&p, (n ? n : 1) * sizeof(T)), "cudaMalloc");
    cu(cudaMemset(p, 0, (n ? n : 1) * sizeof(T)), "cudaMemset");
    g_allocs.push_back(p);
    return static_cast<T*>(p);
}
uint16_t* dev_bf16(size_t n, float scale) {
    std::vector<uint16_t> h(n);
    for (auto& x : h) x = f32_to_bf16(rndf(scale));
    uint16_t* p = dev<uint16_t>(n);
    cu(cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice), "copy");
    return p;
}
float* dev_f32(size_t n, float scale) {
    std::vector<float> h(n);
    for (auto& x : h) x = rndf(scale);
    float* p = dev<float>(n);
    cu(cudaMemcpy(p, h.data(), n * 4, cudaMemcpyHostToDevice), "copy");
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    cu(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "copy to host");
    return h;
}

__global__ void k_empty() {}
__global__ void k_small(const float* in, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = in[i] * 2.0f;
}

// Time of one launch in a sequence of n launches of one stream: queued one by one, and as one recorded graph.
void bench_launch(const float* in, float* out) {
    cudaStream_t st;
    cu(cudaStreamCreate(&st), "cudaStreamCreate");
    const int n = 1000, reps = 20;
    for (int kind = 0; kind < 2; ++kind) {
        auto queue = [&] {
            for (int i = 0; i < n; ++i) {
                if (kind == 0) k_empty<<<1, 32, 0, st>>>();
                else k_small<<<16, 256, 0, st>>>(in, out);
            }
        };
        queue();
        cu(cudaStreamSynchronize(st), "sync");
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) queue();
        cu(cudaStreamSynchronize(st), "sync");
        const double direct = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (reps * n);
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        cu(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
        queue();
        cu(cudaStreamEndCapture(st, &g), "cudaStreamEndCapture");
        cu(cudaGraphInstantiate(&ex, g, 0), "cudaGraphInstantiate");
        cu(cudaGraphLaunch(ex, st), "cudaGraphLaunch");
        cu(cudaStreamSynchronize(st), "sync");
        t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) cu(cudaGraphLaunch(ex, st), "cudaGraphLaunch");
        cu(cudaStreamSynchronize(st), "sync");
        const double graph = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (reps * n);
        std::printf("launch kernel=%s sequence=%d us_per_launch_direct=%.3f us_per_launch_graph=%.3f\n", kind == 0 ? "empty" : "small_16x256", n, direct, graph);
        cudaGraphExecDestroy(ex);
        cudaGraphDestroy(g);
    }
    cudaStreamDestroy(st);
}

constexpr int kMaxT = 128;

// Buffers of one looped layer application for up to kMaxT rows.
struct Bufs {
    uint16_t *bank0, *bank1, *src[6], *addend;
    float *query4, *query3, *dest[3], *msg[4], *mixf;
    uint16_t *c_down[4], *c_gain[4], *c_forget[4], *normw[4];
    uint16_t *pair3, *chid3, *pair, *chid;
    float *cgain3, *cforget3, *cgain, *cforget;
    uint16_t *xin_old[3], *xin_new[3], *mlp_old, *mlp_new;
    // attention projections and the other small kernels
    uint16_t *wq, *wgate, *wk, *wv, *wr, *wsink, *wdk, *wdv, *wo, *router_w;
    uint16_t *b_q, *b_gate, *b_k, *b_v, *b_r, *b_sink, *b_dynk, *b_dynv, *b_qc, *b_rc, *b_rel, *b_ao, *b_kc, *b_vc, *attn_out, *x2;
    uint16_t *q_scale, *r_scale, *rel_proj, *taps_d, *taps_kv, *state_d, *state_kv, *kcache, *vcache, *down8;
    float *tau, *b_rlog, *router_b, *gamma, *scratch;
    int32_t *ids, *src2dst;
    int64_t *row_pos, *row_off;
};

Bufs make_bufs() {
    Bufs b{};
    const size_t n = static_cast<size_t>(kMaxT) * D;
    const float qs = 1.0f / std::sqrt(static_cast<float>(D));
    b.bank0 = dev_bf16(n, 2.0f);
    b.bank1 = dev_bf16(n, 1.5f);
    for (auto& s : b.src) s = dev_bf16(n, 2.0f);
    b.addend = dev_bf16(n, 1.0f);
    b.query4 = dev_f32(4 * static_cast<size_t>(D), qs);
    b.query3 = dev_f32(4 * static_cast<size_t>(D), qs);
    for (auto& d : b.dest) d = dev_f32(n, 1.5f);
    for (auto& m : b.msg) m = dev<float>(n);
    b.mixf = dev_f32(n, 1.5f);
    for (int st = 0; st < 4; ++st) {
        b.c_down[st] = dev_bf16(static_cast<size_t>(G) * 2 * D, 0.03f);
        b.c_gain[st] = dev_bf16(static_cast<size_t>(D) * G, 0.2f);
        b.c_forget[st] = dev_bf16(static_cast<size_t>(D) * G, 0.2f);
        b.normw[st] = dev_bf16(D, 1.0f);
    }
    b.pair3 = dev<uint16_t>(3 * 16 * 2 * static_cast<size_t>(D));
    b.chid3 = dev<uint16_t>(3 * 16 * static_cast<size_t>(G));
    b.cgain3 = dev<float>(3 * 16 * static_cast<size_t>(D));
    b.cforget3 = dev<float>(3 * 16 * static_cast<size_t>(D));
    b.pair = dev_bf16(2 * n, 1.0f);
    b.chid = dev_bf16(static_cast<size_t>(kMaxT) * G, 1.0f);
    b.cgain = dev<float>(n);
    b.cforget = dev<float>(n);
    for (int st = 0; st < 3; ++st) {
        b.xin_old[st] = dev<uint16_t>(n);
        b.xin_new[st] = dev<uint16_t>(n);
    }
    b.mlp_old = dev<uint16_t>(n);
    b.mlp_new = dev<uint16_t>(n);

    const int H = Model::kHeads, KH = Model::kKvHeads, DR = Model::kDRel, E = Model::kRelExtent, Q = Model::kQDim, KV = Model::kKvDim;
    b.wq = dev_bf16(static_cast<size_t>(Q) * D, 0.03f);
    b.wgate = dev_bf16(static_cast<size_t>(Q) * D, 0.03f);
    b.wk = dev_bf16(static_cast<size_t>(KV) * D, 0.03f);
    b.wv = dev_bf16(static_cast<size_t>(KV) * D, 0.03f);
    b.wr = dev_bf16(static_cast<size_t>(H) * DR * D, 0.03f);
    b.wsink = dev_bf16(static_cast<size_t>(H) * D, 0.03f);
    b.wdk = dev_bf16(static_cast<size_t>(KH) * 4 * D, 0.03f);
    b.wdv = dev_bf16(static_cast<size_t>(KH) * 4 * D, 0.03f);
    b.wo = dev_bf16(static_cast<size_t>(D) * Q, 0.03f);
    b.router_w = dev_bf16(static_cast<size_t>(Model::kExperts) * D, 0.03f);
    b.b_q = dev_bf16(static_cast<size_t>(kMaxT) * Q, 1.0f);
    b.b_gate = dev_bf16(static_cast<size_t>(kMaxT) * Q, 1.0f);
    b.b_k = dev_bf16(static_cast<size_t>(kMaxT) * KV, 1.0f);
    b.b_v = dev_bf16(static_cast<size_t>(kMaxT) * KV, 1.0f);
    b.b_r = dev_bf16(static_cast<size_t>(kMaxT) * H * DR, 1.0f);
    b.b_sink = dev_bf16(static_cast<size_t>(kMaxT) * H, 1.0f);
    b.b_dynk = dev_bf16(static_cast<size_t>(kMaxT) * KH * 4, 0.3f);
    b.b_dynv = dev_bf16(static_cast<size_t>(kMaxT) * KH * 4, 0.3f);
    b.b_qc = dev_bf16(static_cast<size_t>(kMaxT) * Q, 1.0f);
    b.b_rc = dev_bf16(static_cast<size_t>(kMaxT) * H * DR, 1.0f);
    b.b_rel = dev_bf16(static_cast<size_t>(kMaxT) * H * E, 1.0f);
    b.b_ao = dev_bf16(static_cast<size_t>(kMaxT) * Q, 1.0f);
    b.b_kc = dev_bf16(static_cast<size_t>(kMaxT) * KV, 1.0f);
    b.b_vc = dev_bf16(static_cast<size_t>(kMaxT) * KV, 1.0f);
    b.attn_out = dev_bf16(n, 1.0f);
    b.x2 = dev_bf16(n, 1.0f);
    b.q_scale = dev_bf16(static_cast<size_t>(H) * Model::kHeadDim, 1.0f);
    b.r_scale = dev_bf16(static_cast<size_t>(H) * DR, 1.0f);
    b.rel_proj = dev_bf16(static_cast<size_t>(DR) * E, 0.3f);
    b.taps_d = dev_bf16(static_cast<size_t>(D) * 4, 0.3f);
    b.taps_kv = dev_bf16(static_cast<size_t>(KV) * 4, 0.3f);
    b.state_d = dev_bf16(3 * static_cast<size_t>(D), 1.0f);
    b.state_kv = dev_bf16(3 * static_cast<size_t>(KV), 1.0f);
    b.kcache = dev_bf16(static_cast<size_t>(Model::kWindow) * KV, 1.0f);
    b.vcache = dev_bf16(static_cast<size_t>(Model::kWindow) * KV, 1.0f);
    b.down8 = dev_bf16(static_cast<size_t>(kMaxT) * 8 * D, 1.0f);
    b.tau = dev_f32(kMaxT, 1.0f);
    b.b_rlog = dev_f32(static_cast<size_t>(kMaxT) * Model::kExperts, 2.0f);
    b.router_b = dev_f32(Model::kExperts, 0.1f);
    b.gamma = dev<float>(static_cast<size_t>(kMaxT) * 8);
    b.scratch = dev<float>(static_cast<size_t>(kMaxT) * H * Model::kWindow);
    b.ids = dev<int32_t>(static_cast<size_t>(kMaxT) * 8);
    b.src2dst = dev<int32_t>(static_cast<size_t>(kMaxT) * 8);
    b.row_pos = dev<int64_t>(kMaxT);
    b.row_off = dev<int64_t>(kMaxT);
    std::vector<int32_t> ident(static_cast<size_t>(kMaxT) * 8);
    for (size_t i = 0; i < ident.size(); ++i) ident[i] = static_cast<int32_t>(i);
    cu(cudaMemcpy(b.src2dst, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice), "copy");
    std::vector<int64_t> pos(kMaxT, 650);
    cu(cudaMemcpy(b.row_pos, pos.data(), pos.size() * 8, cudaMemcpyHostToDevice), "copy");
    return b;
}

void ref_gemm(FastPath& fast, const uint16_t* A, int64_t a_stride, const uint16_t* W, int M, int N, int K, void* C, int64_t c_stride, bool out_bf16) {
    mxk::GemmArgs p{A, a_stride, nullptr, W, M, N, K, C, c_stride, out_bf16 ? 1 : 0, 0, 1.0f};
    if (fast.dense(p) > 0) return;
    const int warps = 4, cols = MXK_GEMM_COLS * warps;
    mxk::k_gemm_mma<<<dim3(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>((M + 15) / 16)), 32 * warps>>>(p);
}

// The message mix of the present path (RefEngine::Impl::forward: mix({bank0, bank1}, nullptr, msg_query, 4, ...)).
void old_msg_mix(const Bufs& b, int T) {
    mxk::MixArgs a{};
    a.n = 2;
    a.src[0] = b.bank0;
    a.src[1] = b.bank1;
    a.query = b.query4;
    for (int q = 0; q < 4; ++q) a.out[q] = b.msg[q];
    a.D = D;
    a.eps = 1e-6f;
    a.norm_eps = Model::kRmsEps;
    mxn::k_fast_mix<<<dim3(static_cast<unsigned>(T), 4), mxn::kMixThreads>>>(a);
}
// One controller of the present path (RefEngine::Impl::blend): 5 launches.
void old_blend(FastPath& fast, const Bufs& b, int st, const float* dest, uint16_t* out, int T) {
    mxn::k_fast_pair_rms<<<static_cast<unsigned>(T), mxn::kMixThreads>>>(dest, b.msg[st], b.pair, D, 1e-6f);
    ref_gemm(fast, b.pair, 2 * D, b.c_down[st], T, G, 2 * D, b.chid, G, true);
    ref_gemm(fast, b.chid, G, b.c_gain[st], T, D, G, b.cgain, D, false);
    ref_gemm(fast, b.chid, G, b.c_forget[st], T, D, G, b.cforget, D, false);
    mxn::k_fast_blend_norm<<<static_cast<unsigned>(T), mxn::kMixThreads>>>(dest, b.msg[st], b.cgain, b.cforget, b.normw[st], out, D, Model::kRmsEps);
}
// The 3 controllers of the attention inputs of a round (RefEngine::Impl::n1_blend3 with fused launches): 4 launches. T <= 16.
void old_blend3(const Bufs& b, int T) {
    const int64_t R3 = 16;
    mxd::Pair3Args p{};
    mxd::Blend3Args q{};
    for (int st = 0; st < 3; ++st) {
        p.dest[st] = q.dest[st] = b.dest[st];
        p.msg[st] = q.msg[st] = b.msg[st];
        p.out[st] = b.pair3 + st * R3 * 2 * D;
        q.gain[st] = b.cgain3 + st * R3 * D;
        q.forget[st] = b.cforget3 + st * R3 * D;
        q.w[st] = b.normw[st];
        q.out[st] = b.xin_old[st];
    }
    p.D = q.D = D;
    p.eps = 1e-6f;
    q.eps = Model::kRmsEps;
    mxd::k_dec_pair3<<<dim3(static_cast<unsigned>(T), 3), 256>>>(p);
    const int warps = 4;
    {
        mxd::MGemmArgs m{};
        int tiles = 0;
        for (int st = 0; st < 3; ++st) {
            m.job[m.jobs++] = mxd::MGemmJob{b.pair3 + st * R3 * 2 * D, b.c_down[st], b.chid3 + st * R3 * G, 2 * D, G, G, 2 * D, 1, tiles};
            tiles += mxd::mgemm_tiles(G);
        }
        m.M = T;
        mxd::k_dec_mgemm<<<static_cast<unsigned>((tiles + warps - 1) / warps), 32 * warps>>>(m);
    }
    {
        mxd::MGemmArgs m{};
        int tiles = 0;
        for (int st = 0; st < 3; ++st) {
            m.job[m.jobs++] = mxd::MGemmJob{b.chid3 + st * R3 * G, b.c_gain[st], b.cgain3 + st * R3 * D, G, D, D, G, 0, tiles};
            tiles += mxd::mgemm_tiles(D);
            m.job[m.jobs++] = mxd::MGemmJob{b.chid3 + st * R3 * G, b.c_forget[st], b.cforget3 + st * R3 * D, G, D, D, G, 0, tiles};
            tiles += mxd::mgemm_tiles(D);
        }
        m.M = T;
        mxd::k_dec_mgemm<<<static_cast<unsigned>((tiles + warps - 1) / warps), 32 * warps>>>(m);
    }
    mxd::k_dec_blend3<<<dim3(static_cast<unsigned>(T), 3), 256>>>(q);
}
const uint16_t* g_zero = nullptr;   // kFuMaxK zeros on the device
// One GEMM with k_fu_mgemm and a given tile shape (rows 0: the shape rule), one warp per CTA.
void fu_gemm(const uint16_t* A, int64_t a_stride, const uint16_t* W, int M, int N, int K, void* C, int64_t c_stride, bool out_bf16, int rows, int cols) {
    mxu::FuGemmArgs q{};
    q.zero = g_zero;
    q.M = M;
    if (rows == 0) {
        const mxu::FuTile t = mxu::fu_tile_shape(M, N, K);
        rows = t.rows;
        cols = t.cols;
    }
    q.jobs = 1;
    q.job[0] = mxu::FuGemmJob{A, W, C, a_stride, c_stride, N, K, out_bf16 ? 1 : 0, rows, cols, 0, mxu::fu_div_up(N, cols)};
    mxu::k_fu_mgemm<<<static_cast<unsigned>(mxu::fu_gemm_tiles(M, N, rows, cols)), 32>>>(q);
}

struct Shape {
    const char* name;
    const uint16_t *A, *W;
    int N, K;
    bool bf16;
};
std::vector<Shape> shapes(const Bufs& b) {
    return {{"ctrl_down_k4608_n64", b.pair, b.c_down[3], G, 2 * D, true},
            {"ctrl_gain_k64_n2304", b.chid, b.c_gain[3], D, G, false},
            {"wo_k3072_n2304", b.b_ao, b.wo, D, Model::kQDim, true},
            {"router_k2304_n128", b.x2, b.router_w, Model::kExperts, D, false},
            {"proj_q_k2304_n3072", b.x2, b.wq, Model::kQDim, D, true}};
}

int check(FastPath& fast, RoundFused& fu, const Bufs& b, uint32_t* c_old, uint32_t* c_new) {
    int bad = 0;
    // Inputs of the GEMM shapes that are outputs of other kernels: random values.
    for (int T : {1, 2, 3, 5, 8, 13, 16}) {
        for (const Shape& sh : shapes(b)) {
            const size_t n = static_cast<size_t>(T) * sh.N;
            cu(cudaMemset(c_old, 0xee, n * 4), "memset");
            cu(cudaMemset(c_new, 0xee, n * 4), "memset");
            ref_gemm(fast, sh.A, sh.K, sh.W, T, sh.N, sh.K, c_old, sh.N, sh.bf16);
            const mxk::GemmArgs p{sh.A, sh.K, nullptr, sh.W, T, sh.N, sh.K, c_new, sh.N, sh.bf16 ? 1 : 0, 0, 1.0f};
            const int l = fu.dense(p);
            cu(cudaDeviceSynchronize(), "check kernels");
            const auto o = host(c_old, n), f = host(c_new, n);
            size_t diffs = 0, zeros = 0;
            for (size_t i = 0; i < n; ++i) {
                diffs += o[i] != f[i];
                zeros += (o[i] & (sh.bf16 ? 0x7fffu : 0x7fffffffu)) == 0;
            }
            const mxu::FuTile t = mxu::fu_tile_shape(T, sh.N, sh.K);
            const bool ok = l == 1 && diffs == 0 && zeros < n / 2 + 1;
            std::printf("check dense %s rows=%d tile=%dx%d values=%zu diffs=%zu zero_values=%zu %s\n", sh.name, T, t.rows, t.cols, sh.bf16 ? n : n, diffs, zeros,
                        ok ? "SAME" : "DIFF");
            bad += ok ? 0 : 1;
        }
    }
    // q clip, r clip and relative logits: with and without tau.
    {
        const int H = Model::kHeads, DR = Model::kDRel, En = Model::kRelExtent, HD = Model::kHeadDim;
        const size_t nq = static_cast<size_t>(kMaxT) * Model::kQDim, nr = static_cast<size_t>(kMaxT) * H * DR, ne = static_cast<size_t>(kMaxT) * H * En;
        uint16_t *qc2 = dev<uint16_t>(nq), *rc2 = dev<uint16_t>(nr), *rel2 = dev<uint16_t>(ne);
        for (int T : {1, 3, 16, 128}) {
            for (int with_tau = 0; with_tau < 2; ++with_tau) {
                const float* tau = with_tau ? b.tau : nullptr;
                const int64_t rows = static_cast<int64_t>(T) * H;
                const unsigned clip_blocks = static_cast<unsigned>((rows + 127) / 128);
                mxn::k_fast_l2_clip<<<clip_blocks, 128>>>(b.b_q, b.q_scale, tau, b.b_qc, T, H, HD, Model::kQkClip, Model::kRmsEps);
                mxn::k_fast_l2_clip<<<clip_blocks, 128>>>(b.b_r, b.r_scale, tau, b.b_rc, T, H, DR, Model::kRelClip, Model::kRmsEps);
                mxn::k_fast_rel_logits<<<dim3(static_cast<unsigned>((En + 255) / 256), static_cast<unsigned>((rows + mxn::kRelRows - 1) / mxn::kRelRows)), 256>>>(
                    b.b_rc, b.rel_proj, b.b_rel, rows, En);
                const int l = fu.qr(b.b_q, b.q_scale, b.b_r, b.r_scale, tau, qc2, rc2, b.rel_proj, rel2, T, H, HD, DR, En, Model::kQkClip, Model::kRelClip, Model::kRmsEps);
                cu(cudaDeviceSynchronize(), "check qr");
                const bool ok = l == 1 && host(b.b_qc, static_cast<size_t>(rows) * HD) == host(qc2, static_cast<size_t>(rows) * HD) &&
                                host(b.b_rc, static_cast<size_t>(rows) * DR) == host(rc2, static_cast<size_t>(rows) * DR) &&
                                host(b.b_rel, static_cast<size_t>(rows) * En) == host(rel2, static_cast<size_t>(rows) * En);
                std::printf("check qr rows=%d tau=%d %s\n", T, with_tau, ok ? "SAME" : "DIFF");
                bad += ok ? 0 : 1;
            }
        }
    }
    // Router: random logits, and logits with equal selection values.
    for (int pass = 0; pass < 2; ++pass) {
        const int T = kMaxT, En = Model::kExperts;
        std::vector<float> h(static_cast<size_t>(T) * En), hb(En);
        for (auto& x : h) x = rndf(4.0f);
        for (auto& x : hb) x = rndf(0.2f);
        if (pass == 1) {
            for (auto& x : hb) x = 0.25f;
            for (int t = 0; t < T; ++t)
                for (int e = 0; e < En; ++e) h[static_cast<size_t>(t) * En + e] = static_cast<float>((e * 7 + t) % 11) * 0.5f - 2.0f;
        }
        float* bias = dev<float>(En);
        int32_t* ids2 = dev<int32_t>(static_cast<size_t>(T) * 8);
        float* gamma2 = dev<float>(static_cast<size_t>(T) * 8);
        cu(cudaMemcpy(b.b_rlog, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "copy");
        cu(cudaMemcpy(bias, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice), "copy");
        mxk::k_route<<<(T + 63) / 64, 64>>>(b.b_rlog, bias, b.ids, b.gamma, T, En, Model::kRouteScale);
        const int l = fu.route(b.b_rlog, bias, ids2, gamma2, T, En, Model::kRouteScale);
        cu(cudaDeviceSynchronize(), "check route");
        const auto i1 = host(b.ids, static_cast<size_t>(T) * 8), i2 = host(ids2, static_cast<size_t>(T) * 8);
        const auto g1 = host(b.gamma, static_cast<size_t>(T) * 8), g2 = host(gamma2, static_cast<size_t>(T) * 8);
        const bool ok = l == 1 && i1 == i2 && std::memcmp(g1.data(), g2.data(), g1.size() * 4) == 0;
        std::printf("check route rows=%d ties=%d %s\n", T, pass, ok ? "SAME" : "DIFF");
        bad += ok ? 0 : 1;
    }
    return bad;
}

double time_us(const std::function<void()>& f, int reps) {
    for (int i = 0; i < 3; ++i) f();
    cu(cudaDeviceSynchronize(), "warm");
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    cu(cudaDeviceSynchronize(), "bench");
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}
// The same sequences as one recorded launch graph (the mode of a round in the engine): no host step between
// two launches. The file is compiled with the per-thread default stream, so the launches can be recorded.
double graph_us(const std::function<void()>& f, int reps) {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ex = nullptr;
    cu(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    for (int i = 0; i < reps; ++i) f();
    cu(cudaStreamEndCapture(cudaStreamPerThread, &g), "cudaStreamEndCapture");
    cu(cudaGraphInstantiate(&ex, g, 0), "cudaGraphInstantiate");
    cu(cudaGraphLaunch(ex, cudaStreamPerThread), "cudaGraphLaunch");
    cu(cudaStreamSynchronize(cudaStreamPerThread), "warm");
    double best = 1e30;
    for (int r = 0; r < 3; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        cu(cudaGraphLaunch(ex, cudaStreamPerThread), "cudaGraphLaunch");
        cu(cudaStreamSynchronize(cudaStreamPerThread), "bench");
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
        best = us < best ? us : best;
    }
    cudaGraphExecDestroy(ex);
    cudaGraphDestroy(g);
    return best;
}
void line(const char* kind, const char* name, int T, int launches, const std::function<void()>& f, int reps) {
    double best = 1e30;
    for (int r = 0; r < 2; ++r) {
        const double us = time_us(f, reps);
        best = us < best ? us : best;
    }
    const double gr = graph_us(f, reps < 100 ? reps : 100);
    std::printf("%s name=%s rows=%d launches=%d us_min=%.2f us_graph=%.2f\n", kind, name, T, launches, best, gr);
}

// The tensor-core instruction alone: `steps` instructions of one warp in a chain (the accumulator of one is the
// input of the next), operands in registers, no load. The time per instruction is the floor of a GEMM chain.
__global__ void k_mma_chain(int steps, float* out) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t a = 0x3f803f80u, w = 0x3c003c00u;   // BF16 pairs: 1.0 and 0.0078125
    for (int s = 0; s < steps; ++s) mxk::mma_bf16(acc, a, a, a, a, w, w);
    if (threadIdx.x == 0) out[blockIdx.x] = acc[0];
}
void bench_chain(float* out) {
    for (int warps : {1, 8}) {
        for (int ctas : {1, 188}) {
            const int steps = 28800;
            auto run = [&](int n) {
                k_mma_chain<<<static_cast<unsigned>(ctas), 32 * static_cast<unsigned>(warps)>>>(n, out);
                cu(cudaDeviceSynchronize(), "chain");
            };
            run(steps);
            double best = 1e30;
            for (int r = 0; r < 5; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                run(steps);
                const double a = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                const auto t1 = std::chrono::steady_clock::now();
                run(16);
                const double b = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count();
                best = a - b < best ? a - b : best;
            }
            std::printf("chain warps_per_cta=%d ctas=%d ns_per_instruction=%.2f us_for_288=%.2f us_for_144=%.2f\n", warps, ctas, 1000.0 * best / (steps - 16),
                        best / (steps - 16) * 288, best / (steps - 16) * 144);
        }
    }
}

void bench(FastPath& fast, RoundFused& fu, const Bufs& b, uint32_t* c_old, uint32_t* c_new, int reps) {
    const int H = Model::kHeads, KH = Model::kKvHeads, DR = Model::kDRel, E = Model::kRelExtent, Q = Model::kQDim, KV = Model::kKvDim, HD = Model::kHeadDim;
    bench_launch(b.mixf, b.cgain);
    bench_chain(b.cgain);
    line("split", "empty_kernel", 1, 1, [&] { k_empty<<<1, 32>>>(); }, reps);
    for (int T : {1, 4, 16}) {
        // Mixes.
        auto mixargs = [&](int n, int Qn, bool norm, bool add) {
            mxk::MixArgs a{};
            a.n = n;
            for (int i = 0; i < n; ++i) a.src[i] = b.src[i];
            a.addend = add ? b.addend : nullptr;
            a.query = b.query3;
            for (int q = 0; q < Qn; ++q) {
                a.normw[q] = norm ? b.normw[q] : nullptr;
                a.out[q] = norm ? static_cast<void*>(b.xin_old[q % 3]) : static_cast<void*>(b.msg[q]);
            }
            a.D = D;
            a.eps = 1e-6f;
            a.norm_eps = Model::kRmsEps;
            return a;
        };
        line("split", "mix_msg_n2_q4", T, 1, [&] { old_msg_mix(b, T); }, reps);
        {
            const mxk::MixArgs a = mixargs(4, 1, false, true);
            line("split", "mix_mlp_n4_q1_f32", T, 1, [&] { mxn::k_fast_mix<<<dim3(T, 1), mxn::kMixThreads>>>(a); }, reps);
        }
        {
            const mxk::MixArgs a = mixargs(4, 1, true, true);
            line("split", "mix_mlp_n4_q1_norm", T, 1, [&] { mxn::k_fast_mix<<<dim3(T, 1), mxn::kMixThreads>>>(a); }, reps);
        }
        {
            const mxk::MixArgs a = mixargs(5, 3, true, false);
            line("split", "mix_next_n5_q3_norm", T, 1, [&] { mxn::k_fast_mix<<<dim3(T, 3), mxn::kMixThreads>>>(a); }, reps);
        }
        {
            const mxk::MixArgs a = mixargs(5, 1, false, false);
            line("split", "mix_next_n5_q1_f32", T, 1, [&] { mxn::k_fast_mix<<<dim3(T, 1), mxn::kMixThreads>>>(a); }, reps);
        }
        // Controllers.
        line("split", "ctrl3_pair3_down3_gf6_blend3", T, 4, [&] { old_blend3(b, T); }, reps);
        line("split", "ctrl1_pair_down_gain_forget_blend", T, 5, [&] { old_blend(fast, b, 3, b.mixf, b.mlp_old, T); }, reps);
        line("split", "ctrl1_pair", T, 1, [&] { mxn::k_fast_pair_rms<<<static_cast<unsigned>(T), mxn::kMixThreads>>>(b.mixf, b.msg[3], b.pair, D, 1e-6f); }, reps);
        line("split", "ctrl1_down_gemm_k4608_n64", T, 1, [&] { ref_gemm(fast, b.pair, 2 * D, b.c_down[3], T, G, 2 * D, b.chid, G, true); }, reps);
        line("split", "ctrl1_gain_gemm_k64_n2304", T, 1, [&] { ref_gemm(fast, b.chid, G, b.c_gain[3], T, D, G, b.cgain, D, false); }, reps);
        line("split", "ctrl1_blend", T, 1,
             [&] { mxn::k_fast_blend_norm<<<static_cast<unsigned>(T), mxn::kMixThreads>>>(b.mixf, b.msg[3], b.cgain, b.cforget, b.normw[3], b.mlp_old, D, Model::kRmsEps); },
             reps);
        // Attention projections.
        {
            auto proj = [&](bool global) {
                mxd::MGemmArgs q{};
                int tiles = 0;
                auto add = [&](const uint16_t* A, const uint16_t* W, int N, uint16_t* C) {
                    q.job[q.jobs++] = mxd::MGemmJob{A, W, C, D, N, N, D, 1, tiles};
                    tiles += mxd::mgemm_tiles(N);
                };
                add(b.xin_old[0], b.wq, Q, b.b_q);
                add(b.xin_old[0], b.wgate, Q, b.b_gate);
                add(b.xin_old[1], b.wk, KV, b.b_k);
                add(b.xin_old[2], b.wv, KV, b.b_v);
                add(b.xin_old[0], b.wr, H * DR, b.b_r);
                add(b.xin_old[0], b.wsink, H, b.b_sink);
                if (global) {
                    add(b.xin_old[1], b.wdk, KH * 4, b.b_dynk);
                    add(b.xin_old[2], b.wdv, KH * 4, b.b_dynv);
                }
                q.M = T;
                mxd::k_dec_mgemm<<<static_cast<unsigned>((tiles + 3) / 4), 128>>>(q);
            };
            line("split", "proj_mgemm_local_6jobs", T, 1, [&] { proj(false); }, reps);
            auto down3 = [&](bool fu_kernel) {
                const int64_t R3 = 16;
                if (fu_kernel) {
                    mxu::FuGemmArgs q{};
                    q.zero = g_zero;
                    q.M = T;
                    int tiles = 0;
                    for (int st = 0; st < 3; ++st) RoundFused::add_job(q, &tiles, b.pair3 + st * R3 * 2 * D, 2 * D, b.c_down[st], G, 2 * D, b.chid3 + st * R3 * G, G, true);
                    mxu::k_fu_mgemm<<<static_cast<unsigned>(tiles), 32>>>(q);
                } else {
                    mxd::MGemmArgs m{};
                    int tiles = 0;
                    for (int st = 0; st < 3; ++st) {
                        m.job[m.jobs++] = mxd::MGemmJob{b.pair3 + st * R3 * 2 * D, b.c_down[st], b.chid3 + st * R3 * G, 2 * D, G, G, 2 * D, 1, tiles};
                        tiles += mxd::mgemm_tiles(G);
                    }
                    m.M = T;
                    mxd::k_dec_mgemm<<<static_cast<unsigned>((tiles + 3) / 4), 128>>>(m);
                }
            };
            auto gf6 = [&](bool fu_kernel) {
                const int64_t R3 = 16;
                if (fu_kernel) {
                    mxu::FuGemmArgs q{};
                    q.zero = g_zero;
                    q.M = T;
                    int tiles = 0;
                    for (int st = 0; st < 3; ++st) {
                        RoundFused::add_job(q, &tiles, b.chid3 + st * R3 * G, G, b.c_gain[st], D, G, b.cgain3 + st * R3 * D, D, false);
                        RoundFused::add_job(q, &tiles, b.chid3 + st * R3 * G, G, b.c_forget[st], D, G, b.cforget3 + st * R3 * D, D, false);
                    }
                    mxu::k_fu_mgemm<<<static_cast<unsigned>(tiles), 32>>>(q);
                } else {
                    mxd::MGemmArgs m{};
                    int tiles = 0;
                    for (int st = 0; st < 3; ++st) {
                        m.job[m.jobs++] = mxd::MGemmJob{b.chid3 + st * R3 * G, b.c_gain[st], b.cgain3 + st * R3 * D, G, D, D, G, 0, tiles};
                        tiles += mxd::mgemm_tiles(D);
                        m.job[m.jobs++] = mxd::MGemmJob{b.chid3 + st * R3 * G, b.c_forget[st], b.cforget3 + st * R3 * D, G, D, D, G, 0, tiles};
                        tiles += mxd::mgemm_tiles(D);
                    }
                    m.M = T;
                    mxd::k_dec_mgemm<<<static_cast<unsigned>((tiles + 3) / 4), 128>>>(m);
                }
            };
            line("ab", "ctrl3_down3_present", T, 1, [&] { down3(false); }, reps);
            line("ab", "ctrl3_down3_fu", T, 1, [&] { down3(true); }, reps);
            line("ab", "ctrl3_gf6_present", T, 1, [&] { gf6(false); }, reps);
            line("ab", "ctrl3_gf6_fu", T, 1, [&] { gf6(true); }, reps);

            line("split", "proj_mgemm_global_8jobs", T, 1, [&] { proj(true); }, reps);
        }
        const int64_t rows = static_cast<int64_t>(T) * H;
        const unsigned clip_blocks = static_cast<unsigned>((rows + 127) / 128);
        line("split", "qr_clip_q", T, 1, [&] { mxn::k_fast_l2_clip<<<clip_blocks, 128>>>(b.b_q, b.q_scale, nullptr, b.b_qc, T, H, HD, Model::kQkClip, Model::kRmsEps); }, reps);
        line("split", "qr_clip_r", T, 1, [&] { mxn::k_fast_l2_clip<<<clip_blocks, 128>>>(b.b_r, b.r_scale, nullptr, b.b_rc, T, H, DR, Model::kRelClip, Model::kRmsEps); }, reps);
        line("split", "qr_rel_logits", T, 1,
             [&] {
                 mxn::k_fast_rel_logits<<<dim3(static_cast<unsigned>((E + 255) / 256), static_cast<unsigned>((rows + mxn::kRelRows - 1) / mxn::kRelRows)), 256>>>(
                     b.b_rc, b.rel_proj, b.b_rel, rows, E);
             },
             reps);
        line("ab", "qr_present_3_launches", T, 3,
             [&] {
                 mxn::k_fast_l2_clip<<<clip_blocks, 128>>>(b.b_q, b.q_scale, nullptr, b.b_qc, T, H, HD, Model::kQkClip, Model::kRmsEps);
                 mxn::k_fast_l2_clip<<<clip_blocks, 128>>>(b.b_r, b.r_scale, nullptr, b.b_rc, T, H, DR, Model::kRelClip, Model::kRmsEps);
                 mxn::k_fast_rel_logits<<<dim3(static_cast<unsigned>((E + 255) / 256), static_cast<unsigned>((rows + mxn::kRelRows - 1) / mxn::kRelRows)), 256>>>(
                     b.b_rc, b.rel_proj, b.b_rel, rows, E);
             },
             reps);
        line("ab", "qr_fu", T, 1,
             [&] { fu.qr(b.b_q, b.q_scale, b.b_r, b.r_scale, nullptr, b.b_qc, b.b_rc, b.rel_proj, b.b_rel, T, H, HD, DR, E, Model::kQkClip, Model::kRelClip, Model::kRmsEps); },
             reps);
        line("split", "wo_gemm_k3072_n2304", T, 1, [&] { ref_gemm(fast, b.b_ao, Q, b.wo, T, D, Q, b.attn_out, D, true); }, reps);
        // K/V, attention, convolutions.
        {
            mxd::DecKvArgs a{};
            a.x[0] = b.b_k;
            a.x[1] = b.b_v;
            a.state[0] = a.state[1] = b.state_kv;
            a.taps[0] = a.taps[1] = b.taps_kv;
            a.out[0] = b.b_kc;
            a.out[1] = b.b_vc;
            a.cache[0] = b.kcache;
            a.cache[1] = b.vcache;
            a.row_pos = b.row_pos;
            a.state_off = a.cache_off = b.row_off;
            a.cap = Model::kWindow;
            a.KH = KH;
            a.threshold = Model::kQkClip;
            a.eps = Model::kRmsEps;
            line("split", "kv_conv_finish_write", T, 1, [&] { mxd::k_dec_kv<<<dim3(static_cast<unsigned>(2 * KH), static_cast<unsigned>(T)), 128>>>(a); }, reps);
        }
        {
            mxk::AttnArgs a{};
            a.q = b.b_qc;
            a.rel = b.b_rel;
            a.gate = b.b_gate;
            a.sink = b.b_sink;
            a.kc = b.b_kc;
            a.vc = b.b_vc;
            a.kcache = b.kcache;
            a.vcache = b.vcache;
            a.scratch = b.scratch;
            a.out = b.b_ao;
            a.cap = Model::kWindow;
            a.maxkeys = Model::kWindow;
            a.window = Model::kWindow;
            a.extent = E;
            a.H = H;
            a.KH = KH;
            a.scaling = 1.0f / std::sqrt(static_cast<float>(HD));
            line("split", "attention_local_pos650", T, 1,
                 [&] { mxd::k_dec_attn_blk<mxd::kDecGroup><<<dim3(static_cast<unsigned>(KH), static_cast<unsigned>(T)), 128>>>(a, b.row_pos, b.row_off); }, reps);
        }
        {
            const int64_t total = static_cast<int64_t>(T) * D;
            mxk::ConvArgs a{b.x2, b.state_d, b.taps_d, nullptr, HD, nullptr, nullptr, b.attn_out, T, D};
            line("split", "sconv_attn", T, 1, [&] { mxd::k_dec_sconv<<<static_cast<unsigned>((total + 255) / 256), 256>>>(a, b.state_d, b.row_off); }, reps);
            mxk::ConvArgs c{b.x2, b.state_d, b.taps_d, nullptr, HD, b.attn_out, b.src[0], b.src[1], T, D};
            line("split", "combine_sconv_mlp", T, 1,
                 [&] { mxd::k_dec_combine_sconv<<<static_cast<unsigned>((total + 255) / 256), 256>>>(b.down8, b.src2dst, c, b.state_d, b.row_off); }, reps);
        }
        // Router.
        line("split", "router_gemm_k2304_n128", T, 1, [&] { ref_gemm(fast, b.x2, D, b.router_w, T, Model::kExperts, D, b.b_rlog, Model::kExperts, false); }, reps);
        {
            std::vector<float> h(static_cast<size_t>(kMaxT) * Model::kExperts);
            for (auto& x : h) x = rndf(2.0f);
            cu(cudaMemcpy(b.b_rlog, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "copy");
            line("split", "route_top8", T, 1, [&] { mxk::k_route<<<(T + 63) / 64, 64>>>(b.b_rlog, b.router_b, b.ids, b.gamma, T, Model::kExperts, Model::kRouteScale); }, reps);
        }
        // A/B: the dense GEMMs of a round, present kernel against k_fu_mgemm (shape rule, and other tile shapes).
        for (const Shape& sh : shapes(b)) {
            char name[96];
            std::snprintf(name, sizeof(name), "%s_present", sh.name);
            line("ab", name, T, 1, [&] { ref_gemm(fast, sh.A, sh.K, sh.W, T, sh.N, sh.K, c_old, sh.N, sh.bf16); }, reps);
            const mxu::FuTile t = mxu::fu_tile_shape(T, sh.N, sh.K);
            std::snprintf(name, sizeof(name), "%s_fu_rule_%dx%d", sh.name, t.rows, t.cols);
            line("ab", name, T, 1, [&] { fu_gemm(sh.A, sh.K, sh.W, T, sh.N, sh.K, c_new, sh.N, sh.bf16, 0, 0); }, reps);
            const int alt[][2] = {{16, 8}, {16, 2}, {4, 4}, {4, 1}, {1, 8}, {1, 1}};
            for (const auto& a : alt) {
                if ((a[0] == t.rows && a[1] == t.cols) || (a[0] < 16 && a[0] >= 2 * T && a[0] > 1) || (T == 1 && a[0] != 1 && a[0] != 16)) continue;
                std::snprintf(name, sizeof(name), "%s_fu_%dx%d", sh.name, a[0], a[1]);
                line("ab", name, T, 1, [&] { fu_gemm(sh.A, sh.K, sh.W, T, sh.N, sh.K, c_new, sh.N, sh.bf16, a[0], a[1]); }, reps);
            }
        }
        line("ab", "route_present", T, 1, [&] { mxk::k_route<<<(T + 63) / 64, 64>>>(b.b_rlog, b.router_b, b.ids, b.gamma, T, Model::kExperts, Model::kRouteScale); }, reps);
        line("ab", "route_fu", T, 1, [&] { fu.route(b.b_rlog, b.router_b, b.ids, b.gamma, T, Model::kExperts, Model::kRouteScale); }, reps);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int reps = 300;
    bool do_bench = true, do_check = true;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (k == "--no-bench") do_bench = false;
        else if (k == "--no-check") do_check = false;
        else {
            std::fprintf(stderr, "usage: test_round_fused_card [--reps N] [--no-bench] [--no-check]\n");
            return 2;
        }
    }
    int bad = 0;
    try {
        FastPath fast;
        fast.init(static_cast<int64_t>(kMaxT) * 8, Model::kExperts);
        {
            RoundFused fu;
            g_zero = fu.zeros();
            const Bufs b = make_bufs();
            uint32_t* c_old = dev<uint32_t>(static_cast<size_t>(kMaxT) * Model::kQDim);
            uint32_t* c_new = dev<uint32_t>(static_cast<size_t>(kMaxT) * Model::kQDim);
            if (do_check) bad = check(fast, fu, b, c_old, c_new);
            if (do_bench && reps > 0) bench(fast, fu, b, c_old, c_new, reps);
            cu(cudaDeviceSynchronize(), "end");
            cu(cudaGetLastError(), "kernels");
        }
        for (void* p : g_allocs) cudaFree(p);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_round_fused_card: error: %s\n", e.what());
        return 1;
    }
    std::printf("test_round_fused_card: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
