// Bit identity of the drafter (DSpark) fast paths against the kernels they replace, through the public launchers:
//   - block attention: launch_dspark_block_attn, fast kernel vs reference kernel (incl. the non-finite fallback)
//   - Markov Q8 top-1: fast per-group kernel and persistent kernel vs reference, 1..4 streams
//   - 17..32-row Q6 linear: launch_dspark_q6_m32 (one and two warps per tile) vs launch_gemm_q6_g32_prefill
//   - gathered-row ingest kernels vs the per-sequence kernels
//   - switches: overrides, INK4060_REFERENCE_KERNELS master override, launch counters
#include "ink4060_kernels.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace ink4060;

#define CUDA_CHECK(call)                                                                       \
    do {                                                                                       \
        cudaError_t e_ = (call);                                                               \
        if (e_ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)
#define CHECK(cond)                                                                            \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "CHECK failed: %s at %s:%d\n", #cond, __FILE__, __LINE__);    \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

static std::mt19937_64 g_rng(0xD5BA11ULL);
static float rn() { return std::normal_distribution<float>(0.0f, 1.0f)(g_rng); }
static float ru(float a, float b) { return std::uniform_real_distribution<float>(a, b)(g_rng); }
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return uint16_t(u >> 16); }
static uint16_t f2h(float f) { __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }

template <typename T>
static T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
static __nv_bfloat16* upload_bf16(size_t n, float scale) {
    std::vector<uint16_t> h(n);
    for (auto& v : h) v = f2bf(rn() * scale);
    return reinterpret_cast<__nv_bfloat16*>(upload(h));
}
static bool same(const void* a, const void* b, size_t n) {
    std::vector<uint8_t> x(n), y(n);
    CUDA_CHECK(cudaMemcpy(x.data(), a, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y.data(), b, n, cudaMemcpyDeviceToHost));
    return std::memcmp(x.data(), y.data(), n) == 0;
}

static constexpr int H = 24, KVH = 8, HD = 128, KVW = KVH * HD, B = 8, WIN = 1024;

static int test_block_attn(cudaStream_t st) {
    const size_t tok = size_t(KVH) * 144, blk = 16 * tok;
    const int nblocks = 300;
    __nv_bfloat16* q = upload_bf16(size_t(B) * H * HD, 1.0f);
    __nv_bfloat16* bk = upload_bf16(size_t(B) * KVW, 1.0f);
    __nv_bfloat16* bv = upload_bf16(size_t(B) * KVW, 1.0f);
    const size_t ring_n = size_t(2) * WIN * 2 * KVW;
    std::vector<uint16_t> hring(ring_n);
    for (auto& v : hring) v = f2bf(rn());
    __nv_bfloat16* ring = reinterpret_cast<__nv_bfloat16*>(upload(hring));
    std::vector<uint8_t> hs(size_t(nblocks) * blk);
    for (size_t t = 0; t < size_t(nblocks) * 16; ++t) {
        uint8_t* p = hs.data() + t * tok;
        for (int i = 0; i < KVH * 64; ++i) p[i] = uint8_t(g_rng());
        for (int i = 0; i < KVH * 4; ++i) { const uint16_t h = f2h(ru(0.05f, 0.4f)); std::memcpy(p + KVH * 64 + 2 * i, &h, 2); }
        for (int i = 0; i < KVH * 64; ++i) p[KVH * 72 + i] = uint8_t(g_rng());
        for (int i = 0; i < KVH * 4; ++i) { const uint16_t h = f2h(ru(0.05f, 0.4f)); std::memcpy(p + KVH * 136 + 2 * i, &h, 2); }
    }
    uint8_t* slab = upload(hs);
    std::vector<int32_t> bt(nblocks);
    for (int i = 0; i < nblocks; ++i) bt[i] = (i * 37) % nblocks;
    int32_t* btab = upload(bt);
    DecodeStepMeta* meta = nullptr;
    CUDA_CHECK(cudaMalloc(&meta, sizeof(DecodeStepMeta)));
    const size_t po_n = size_t(B) * H * kAttnMaxSplits * 128, pml_n = size_t(B) * H * kAttnMaxSplits;
    float* po[2]; float2* pml[2]; __nv_bfloat16* out[2];
    for (int v = 0; v < 2; ++v) {
        CUDA_CHECK(cudaMalloc(&po[v], po_n * 4));
        CUDA_CHECK(cudaMalloc(&pml[v], pml_n * 8));
        CUDA_CHECK(cudaMalloc(&out[v], size_t(B) * H * HD * 2));
    }
    struct Case { int local, ctx_start, pos0, bs, meta; };
    std::vector<Case> cs;
    for (int m = 0; m < 2; ++m)
        for (int loc = 0; loc < 2; ++loc) {
            cs.push_back({loc, 0, 4700, 8, m});   // 4700 global keys, 1024 local
            cs.push_back({loc, 16, 1100, 8, m});
            for (int p : {0, 1, 9, 33, 1025}) cs.push_back({loc, 0, p, 8, m});
            cs.push_back({loc, 0, 700, 1, m});
            cs.push_back({loc, 0, 2000, 5, m});
        }
    auto run_case = [&](const Case& c) {
        DecodeStepMeta hm{c.pos0, c.ctx_start};
        CUDA_CHECK(cudaMemcpy(meta, &hm, sizeof(hm), cudaMemcpyHostToDevice));
        for (int v = 0; v < 2; ++v) {
            CUDA_CHECK(cudaMemset(po[v], 0xA5, po_n * 4));
            CUDA_CHECK(cudaMemset(pml[v], 0xA5, pml_n * 8));
            CUDA_CHECK(cudaMemset(out[v], 0xA5, size_t(B) * H * HD * 2));
        }
        const uint64_t f0 = dspark_attn_fast_launches();
        for (int v = 0; v < 2; ++v) {
            set_dspark_attn_fast_override(v);
            const void* ctx = c.local ? static_cast<const void*>(ring) : static_cast<const void*>(slab);
            launch_dspark_block_attn(q, bk, bv, ctx, c.local ? nullptr : btab, po[v], pml[v], out[v], c.ctx_start, c.pos0,
                                     c.bs, c.local, 1, WIN, H, KVH, st, c.meta ? meta : nullptr);
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        CHECK(dspark_attn_fast_launches() == f0 + 1);
        CHECK(same(po[0], po[1], po_n * 4));
        CHECK(same(pml[0], pml[1], pml_n * 8));
        CHECK(same(out[0], out[1], size_t(B) * H * HD * 2));
    };
    for (const Case& c : cs) run_case(c);
    // rising scores on local layer 1 (every key a new maximum), then +inf / NaN keys (reference fallback)
    {
        const int pos0 = 3000;
        std::vector<uint16_t> hq(size_t(B) * H * HD);
        CUDA_CHECK(cudaMemcpy(hq.data(), q, hq.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<uint16_t> hr = hring;
        for (int slot = 0; slot < WIN; ++slot) {
            const int kp = pos0 - WIN + ((slot - (pos0 - WIN) % WIN) % WIN + WIN) % WIN;
            const float sc = 0.02f * float(kp - (pos0 - WIN));
            for (int kvh = 0; kvh < KVH; ++kvh)
                for (int d = 0; d < HD; ++d) {
                    uint32_t u = uint32_t(hq[size_t(kvh * 3) * HD + d]) << 16;
                    float f; std::memcpy(&f, &u, 4);
                    hr[(size_t(1) * WIN + slot) * 2 * KVW + kvh * HD + d] = f2bf(f * sc + 0.1f * rn());
                }
        }
        CUDA_CHECK(cudaMemcpy(ring, hr.data(), ring_n * 2, cudaMemcpyHostToDevice));
        run_case({1, 0, pos0, 8, 1});
        run_case({1, 0, pos0, 8, 0});
        const float sp[3] = {INFINITY, NAN, -INFINITY};
        for (int k = 0; k < 3; ++k) {
            std::vector<uint16_t> h2 = hr;
            h2[(size_t(1) * WIN + (pos0 - 300) % WIN) * 2 * KVW + (k == 1 ? KVW : 0) + 2 * HD + 7] = f2bf(sp[k]);
            CUDA_CHECK(cudaMemcpy(ring, h2.data(), ring_n * 2, cudaMemcpyHostToDevice));
            run_case({1, 0, pos0, 8, 1});
        }
    }
    // switches: override 0 and the master override keep the reference kernel
    {
        const uint64_t f0 = dspark_attn_fast_launches();
        set_dspark_attn_fast_override(1);
        set_reference_kernels_override(1);
        launch_dspark_block_attn(q, bk, bv, ring, nullptr, po[0], pml[0], out[0], 0, 500, 8, 1, 0, WIN, H, KVH, st, nullptr);
        set_reference_kernels_override(-1);
        set_dspark_attn_fast_override(0);
        launch_dspark_block_attn(q, bk, bv, ring, nullptr, po[0], pml[0], out[0], 0, 500, 8, 1, 0, WIN, H, KVH, st, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(st));
        CHECK(dspark_attn_fast_launches() == f0);
        set_dspark_attn_fast_override(-1);
    }
    std::printf("[PASS] DSpark block attention: fast kernel == reference (part_o, part_ml, out) for %zu shapes + rising + inf/NaN fallback\n",
                cs.size());
    return 0;
}

static int test_markov(cudaStream_t st) {
    for (int V : {200058, 4117}) {
        const int R = 256, nb = (V + 31) / 32;
        std::vector<int8_t> hc(size_t(V) * R);
        for (auto& c : hc) c = int8_t(int(g_rng() % 255u) - 127);
        std::vector<uint16_t> hsc(size_t(V) * 8);
        for (auto& x : hsc) x = f2h(ru(0.002f, 0.03f));
        std::vector<float> hb(V);
        for (auto& x : hb) x = ru(-0.5f, 0.5f);
        int8_t* codes = upload(hc);
        __half* sc = reinterpret_cast<__half*>(upload(hsc));
        float* bias = upload(hb);
        __nv_bfloat16* lat[4]; float* base[4]; float* pv[2][4]; int32_t* pi[2][4]; int32_t* out[2][4];
        for (int s = 0; s < 4; ++s) {
            for (auto& x : hb) x = ru(-6.0f, 6.0f);
            hb[g_rng() % V] += 9.0f;
            base[s] = upload(hb);
            lat[s] = upload_bf16(R, 0.5f);
            for (int v = 0; v < 2; ++v) {
                CUDA_CHECK(cudaMalloc(&pv[v][s], nb * 4));
                CUDA_CHECK(cudaMalloc(&pi[v][s], nb * 4));
                CUDA_CHECK(cudaMalloc(&out[v][s], 4));
            }
        }
        auto run = [&](int v, int n) {
            launch_dspark_markov_q8_multi_top1(n, lat[0], lat[1], lat[2], lat[3], codes, sc, base[0], base[1], base[2], base[3],
                                               bias, pv[v][0], pi[v][0], pv[v][1], pi[v][1], pv[v][2], pi[v][2], pv[v][3],
                                               pi[v][3], out[v][0], out[v][1], out[v][2], out[v][3], V, R, 30.0f, st);
        };
        for (int n = 1; n <= 4; ++n) {
            for (int persist = 0; persist < 2; ++persist) {
                set_dspark_markov_fast_override(0);
                run(0, n);
                for (int s = 0; s < 4; ++s) {
                    CUDA_CHECK(cudaMemset(pv[1][s], 0x5A, nb * 4));
                    CUDA_CHECK(cudaMemset(pi[1][s], 0x5A, nb * 4));
                    CUDA_CHECK(cudaMemset(out[1][s], 0x5A, 4));
                }
                const uint64_t f0 = dspark_markov_fast_launches();
                set_dspark_markov_fast_override(1);
                set_dspark_markov_persist_override(persist);
                run(1, n);
                CUDA_CHECK(cudaStreamSynchronize(st));
                CHECK(dspark_markov_fast_launches() == f0 + 1);
                for (int s = 0; s < n; ++s) {
                    CHECK(same(pv[0][s], pv[1][s], nb * 4));
                    CHECK(same(pi[0][s], pi[1][s], nb * 4));
                    CHECK(same(out[0][s], out[1][s], 4));
                }
            }
        }
        // master override: no fast launch
        const uint64_t f0 = dspark_markov_fast_launches();
        set_dspark_markov_fast_override(1);
        set_reference_kernels_override(1);
        run(0, 4);
        run(0, 1);
        set_reference_kernels_override(-1);
        CUDA_CHECK(cudaStreamSynchronize(st));
        CHECK(dspark_markov_fast_launches() == f0);
        set_dspark_markov_fast_override(-1);
        set_dspark_markov_persist_override(-1);
        for (int s = 0; s < 4; ++s) {
            cudaFree(lat[s]); cudaFree(base[s]);
            for (int v = 0; v < 2; ++v) { cudaFree(pv[v][s]); cudaFree(pi[v][s]); cudaFree(out[v][s]); }
        }
        cudaFree(codes); cudaFree(sc); cudaFree(bias);
    }
    std::printf("[PASS] DSpark Markov Q8 top-1: fast and persistent kernels == reference (vocab 200058 / 4117, 1..4 streams)\n");
    return 0;
}

struct Q6W { int N, K; uint8_t* lo4; uint8_t* hi2; __half* sc; };
static Q6W make_q6(int N, int K) {
    std::vector<uint8_t> lo(size_t(N) * K / 2), hi(size_t(N) * K / 4);
    for (auto& b : lo) b = uint8_t(g_rng());
    for (auto& b : hi) b = uint8_t(g_rng());
    std::vector<uint16_t> sc(size_t(N) * K / 32);
    for (auto& s : sc) s = f2h(ru(0.002f, 0.03f));
    return {N, K, upload(lo), upload(hi), reinterpret_cast<__half*>(upload(sc))};
}

static int test_q6_m32(cudaStream_t st) {
    const Q6W ws[2] = {make_q6(2304, 9216), make_q6(1004, 8192)};  // drafter down; 1004: partial n8 tile
    __nv_bfloat16* x = upload_bf16(size_t(32) * 9216, 1.0f);
    __nv_bfloat16* ob[2]; float* of[2];
    for (int v = 0; v < 2; ++v) { CUDA_CHECK(cudaMalloc(&ob[v], size_t(32) * 2304 * 2)); CUDA_CHECK(cudaMalloc(&of[v], size_t(32) * 2304 * 4)); }
    int checked = 0;
    for (const Q6W& w : ws)
        for (int split = 0; split < 2; ++split)
            for (int rows : {17, 24, 32})
                for (int fp = 0; fp < 2; ++fp) {
                    for (int v = 0; v < 2; ++v) {
                        CUDA_CHECK(cudaMemset(ob[v], 0x77, size_t(32) * w.N * 2));
                        CUDA_CHECK(cudaMemset(of[v], 0x77, size_t(32) * w.N * 4));
                    }
                    set_dense_pf_wide_override(0);   // reference = the 64x64-tile kernel, not the wide-tile kernel
                    launch_gemm_q6_g32_prefill(x, w.lo4, w.hi2, w.sc, fp ? nullptr : ob[0], fp ? of[0] : nullptr, rows, w.N, w.K, st);
                    set_dense_pf_wide_override(-1);
                    set_dspark_linear_m32_split(split);
                    const uint64_t c0 = dspark_linear_m32_launches();
                    CHECK(launch_dspark_q6_m32(x, w.lo4, w.hi2, w.sc, fp ? nullptr : ob[1], fp ? of[1] : nullptr, rows, w.N, w.K, st));
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    CHECK(dspark_linear_m32_launches() == c0 + 1);
                    CHECK(same(ob[0], ob[1], size_t(32) * w.N * 2));
                    CHECK(same(of[0], of[1], size_t(32) * w.N * 4));
                    ++checked;
                }
    set_dspark_linear_m32_split(1);
    // not applicable: rows outside 17..32, N > 4096, K % 256 != 0, override 0, master override
    const uint64_t c0 = dspark_linear_m32_launches();
    CHECK(!launch_dspark_q6_m32(x, ws[0].lo4, ws[0].hi2, ws[0].sc, ob[1], nullptr, 16, ws[0].N, ws[0].K, st));
    CHECK(!launch_dspark_q6_m32(x, ws[0].lo4, ws[0].hi2, ws[0].sc, ob[1], nullptr, 33, ws[0].N, ws[0].K, st));
    CHECK(!launch_dspark_q6_m32(x, ws[0].lo4, ws[0].hi2, ws[0].sc, ob[1], nullptr, 32, 9216, ws[0].K, st));
    CHECK(!launch_dspark_q6_m32(x, ws[0].lo4, ws[0].hi2, ws[0].sc, ob[1], nullptr, 32, ws[0].N, 9216 + 32, st));
    CHECK(!launch_dspark_q6_m32(x, ws[0].lo4, ws[0].hi2, ws[0].sc, ob[1], nullptr, 32, ws[0].N, 2304, st));
    set_dspark_linear_m32_override(0);
    CHECK(!launch_dspark_q6_m32(x, ws[0].lo4, ws[0].hi2, ws[0].sc, ob[1], nullptr, 32, ws[0].N, ws[0].K, st));
    set_dspark_linear_m32_override(1);
    set_reference_kernels_override(1);
    CHECK(!launch_dspark_q6_m32(x, ws[0].lo4, ws[0].hi2, ws[0].sc, ob[1], nullptr, 32, ws[0].N, ws[0].K, st));
    set_reference_kernels_override(-1);
    set_dspark_linear_m32_override(-1);
    CHECK(dspark_linear_m32_launches() == c0);
    std::printf("[PASS] DSpark 17..32-row Q6 linear == launch_gemm_q6_g32_prefill (%d cases, bf16 + fp32 outputs)\n", checked);
    return 0;
}

static int test_ingest_rows(cudaStream_t st) {
    const int C = 2304, NT = 4, NS = 4, MAXB = 200;
    const size_t tok = size_t(KVH) * 144, blk = 16 * tok;
    __nv_bfloat16* taps = upload_bf16(size_t(NS) * 4 * NT * C, 1.0f);
    __nv_bfloat16* wnorm = upload_bf16(C, 0.3f);
    __nv_bfloat16* knorm = upload_bf16(HD, 0.3f);
    std::vector<float> ha(NT);
    for (auto& a : ha) a = ru(0.1f, 0.5f);
    float* alpha = upload(ha);
    __nv_bfloat16* k = upload_bf16(size_t(16) * KVW, 1.0f);
    __nv_bfloat16* v = upload_bf16(size_t(16) * KVW, 1.0f);
    __nv_bfloat16* kk[2];
    __nv_bfloat16* mixo[2];
    for (int i = 0; i < 2; ++i) { CUDA_CHECK(cudaMalloc(&kk[i], size_t(16) * KVW * 2)); CUDA_CHECK(cudaMalloc(&mixo[i], size_t(16) * C * 2)); }
    const size_t ring_n = size_t(2) * WIN * 2 * KVW;
    __nv_bfloat16* ring[2][NS];
    int32_t* bt[NS];
    for (int s = 0; s < NS; ++s) {
        for (int i = 0; i < 2; ++i) { CUDA_CHECK(cudaMalloc(&ring[i][s], ring_n * 2)); CUDA_CHECK(cudaMemset(ring[i][s], 0, ring_n * 2)); }
        std::vector<int32_t> h(MAXB);
        for (int i = 0; i < MAXB; ++i) h[i] = s * MAXB + (i * 13) % MAXB;
        bt[s] = upload(h);
    }
    uint8_t* slab[2];
    for (int i = 0; i < 2; ++i) { CUDA_CHECK(cudaMalloc(&slab[i], size_t(NS) * MAXB * blk)); CUDA_CHECK(cudaMemset(slab[i], 0, size_t(NS) * MAXB * blk)); }
    const int cnt[NS] = {3, 1, 4, 2}, pos0[NS] = {5000, 6001, 2047, 4096}, cstart[NS] = {3200, 4208, 0, 2304};
    // per-sequence kernels, stream by stream (the ingest_context_taps launches)
    CUDA_CHECK(cudaMemcpy(kk[0], k, size_t(16) * KVW * 2, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(kk[1], k, size_t(16) * KVW * 2, cudaMemcpyDeviceToDevice));
    int off = 0;
    for (int s = 0; s < NS; ++s) {
        launch_dspark_mix_rmsnorm(taps + size_t(s) * 4 * NT * C, alpha, wnorm, mixo[0] + size_t(off) * C, cnt[s], NT, C, 1e-6f, st);
        __nv_bfloat16* ks = kk[0] + size_t(off) * KVW;
        launch_dspark_qk_norm_rope(nullptr, ks, nullptr, knorm, pos0[s], cnt[s], 0, KVH, HD, 1e6f, 1e-6f, st);
        launch_dspark_kv_write_local_bf16(ks, v + size_t(off) * KVW, ring[0][s], pos0[s], cnt[s], 1, WIN, KVH, HD, st);
        launch_dspark_kv_write_global_q8(ks, v + size_t(off) * KVW, slab[0], bt[s], pos0[s] - cstart[s], cnt[s], KVH, HD, st);
        off += cnt[s];
    }
    // gathered rows
    DsparkIngestRows rows{};
    DsparkMixRows mix{};
    int r = 0;
    for (int s = 0; s < NS; ++s) {
        rows.ring[s] = ring[1][s];
        rows.btab[s] = bt[s];
        for (int j = 0; j < cnt[s]; ++j, ++r) {
            rows.pos[r] = pos0[s] + j;
            rows.rel_pos[r] = pos0[s] - cstart[s] + j;
            rows.stream[r] = s;
            mix.src[r] = taps + size_t(s) * 4 * NT * C + size_t(j) * NT * C;
            mix.dst[r] = mixo[1] + size_t(r) * C;
        }
    }
    rows.n = mix.n = r;
    launch_dspark_mix_rmsnorm_rows(mix, alpha, wnorm, NT, C, 1e-6f, st);
    launch_dspark_k_norm_rope_rows(kk[1], knorm, rows, KVH, HD, 1e6f, 1e-6f, st);
    launch_dspark_kv_write_local_bf16_rows(kk[1], v, rows, 1, WIN, KVH, HD, st);
    launch_dspark_kv_write_global_q8_rows(kk[1], v, slab[1], rows, KVH, st);
    DsparkMixRows none{};
    launch_dspark_mix_rmsnorm_rows(none, alpha, wnorm, NT, C, 1e-6f, st);  // n = 0: no launch
    DsparkIngestRows none_rows{};
    launch_dspark_k_norm_rope_rows(kk[1], knorm, none_rows, KVH, HD, 1e6f, 1e-6f, st);
    launch_dspark_kv_write_local_bf16_rows(kk[1], v, none_rows, 1, WIN, KVH, HD, st);
    launch_dspark_kv_write_global_q8_rows(kk[1], v, slab[1], none_rows, KVH, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaGetLastError());
    CHECK(same(mixo[0], mixo[1], size_t(r) * C * 2));
    CHECK(same(kk[0], kk[1], size_t(r) * KVW * 2));
    CHECK(same(slab[0], slab[1], size_t(NS) * MAXB * blk));
    for (int s = 0; s < NS; ++s) CHECK(same(ring[0][s], ring[1][s], ring_n * 2));
    std::printf("[PASS] DSpark gathered-row ingest kernels (mix, K norm + RoPE, local / global KV write) == per-sequence kernels\n");
    return 0;
}

int main() {
    int dev = 0, major = 0, minor = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreate(&st));
    if (test_ingest_rows(st) != 0) return 1;
    if (major != 8 || minor != 9) {
        std::printf("[SKIP] DSpark fast kernels are enabled on compute capability 8.9 only (this device %d.%d)\n", major, minor);
        return 0;
    }
    if (test_block_attn(st) != 0) return 1;
    if (test_markov(st) != 0) return 1;
    if (test_q6_m32(st) != 0) return 1;
    std::printf("[PASS] all DSpark fast-path bit tests\n");
    return 0;
}
