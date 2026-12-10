// Bit-identity tests of the decode-round fast paths (perf/decfix) against the reference launches that they
// replace. Each case runs the same launcher twice, with set_decfix_override(0) (reference path) and with the fast
// path selected, and compares every output buffer bit for bit (unwritten regions included). The launch counters
// (decfix_launches) check that the reference run used no fast kernel and that the fast run used exactly the
// expected number.
//
//   ink4060_test_decfix            all suites (CTest)
//   ink4060_test_decfix --bench    adds a timing table reference vs fast
#include "ink4060_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace ink4060;

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(err__));                                               \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

namespace {

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    uint32_t next_u32() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<uint32_t>(s);
    }
    int next_int(int lo, int hi) { return lo + static_cast<int>(next_u32() % static_cast<uint32_t>(hi - lo + 1)); }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xffffffu) / 16777216.0f);
    }
};

template <typename T>
int upload(T** d, const std::vector<T>& h) {
    CUDA_CHECK(cudaMalloc(d, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(*d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return 0;
}

std::vector<__nv_bfloat16> rand_bf(Rng& rng, size_t n, float lo, float hi) {
    std::vector<__nv_bfloat16> v(n);
    for (auto& x : v) x = __float2bfloat16_rn(rng.next_f32(lo, hi));
    return v;
}

__global__ void expf_probe_kernel(float* out) {
    out[0] = expf(0.0f);
    out[1] = expf(-0.0f);
}

double elapsed_us(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    return static_cast<double>(ms) * 1000.0;
}

// ---------------------------------------------------------------------------------------------------------
// Local (SWA) verify attention: attn_local_k4v4_verify_fast_kernel against attn_k8v4_local_multi_kernel<3>
// ---------------------------------------------------------------------------------------------------------
constexpr int H = 24, KVH = 8, REXT = 1024, WIN = 1024, QW = H * 128;
constexpr size_t TOK = static_cast<size_t>(KVH) * 144;
constexpr float QK_CLIP = 22.627417f, FLOOR_POS = 8192.0f, ALPHA = 0.1f;

// Random k4v4 token bytes with finite fp16 group scales. scale_mode 0: scales in [0.004, 0.06] (flat softmax,
// many keys contribute); 1: scales up to about 2 (peaked softmax, the running maximum changes often at the start);
// 2: random bit patterns with a cleared exponent MSB (as test_multi_stream_fusion_bit_identity), with zero and
// subnormal scales.
void fill_tokens(Rng& rng, std::vector<uint8_t>& buf, int scale_mode) {
    const size_t ntok = buf.size() / TOK;
    for (auto& b : buf) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (size_t t = 0; t < ntok; ++t) {
        for (int which = 0; which < 2; ++which) {
            uint8_t* sc = buf.data() + t * TOK + (which ? static_cast<size_t>(KVH) * 136 : static_cast<size_t>(KVH) * 64);
            for (int i = 0; i < KVH * 4; ++i) {
                uint16_t bits;
                if (scale_mode == 2) {
                    bits = static_cast<uint16_t>(rng.next_u32() & 0x3fffu);
                    if ((rng.next_u32() & 31u) == 0) bits = 0;
                } else {
                    const float v = (scale_mode == 0) ? rng.next_f32(0.004f, 0.06f) : rng.next_f32(0.05f, 2.0f);
                    const __half hv = __float2half(v);
                    std::memcpy(&bits, &hv, 2);
                }
                std::memcpy(sc + 2 * i, &bits, 2);
            }
        }
    }
}

struct LocalCase {
    int ns;
    int rows[4];
    int pos0[4];
    bool use_meta;
    bool use_rel;
    int visit;
    int scale_mode;
};

struct LocalRig {
    static constexpr int kVisits = 3, kMaxRows = 8, kMaxStreams = 4, kRowsTotal = kMaxRows * kMaxStreams;
    __nv_bfloat16 *d_q = nullptr, *d_qs = nullptr, *d_sink = nullptr, *d_gate = nullptr, *d_rel = nullptr;
    __nv_bfloat16* d_out[2] = {};
    uint8_t *d_ring = nullptr, *d_chunk = nullptr;
    DecodeStepMeta* d_meta = nullptr;
    size_t ring_bytes = static_cast<size_t>(kVisits) * WIN * TOK;
    size_t out_n = static_cast<size_t>(kRowsTotal) * QW;

    int init() {
        CUDA_CHECK(cudaMalloc(&d_q, out_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_qs, QW * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sink, static_cast<size_t>(kRowsTotal) * H * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_gate, out_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_rel, static_cast<size_t>(kRowsTotal) * H * REXT * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ring, ring_bytes * kMaxStreams));
        CUDA_CHECK(cudaMalloc(&d_chunk, static_cast<size_t>(kRowsTotal) * TOK));
        CUDA_CHECK(cudaMalloc(&d_meta, kMaxStreams * sizeof(DecodeStepMeta)));
        for (int k = 0; k < 2; ++k) CUDA_CHECK(cudaMalloc(&d_out[k], out_n * sizeof(__nv_bfloat16)));
        return 0;
    }
    void free_all() {
        cudaFree(d_q); cudaFree(d_qs); cudaFree(d_sink); cudaFree(d_gate); cudaFree(d_rel);
        cudaFree(d_ring); cudaFree(d_chunk); cudaFree(d_meta);
        for (int k = 0; k < 2; ++k) cudaFree(d_out[k]);
    }
    int fill(Rng& rng, int scale_mode) {
        auto q = rand_bf(rng, out_n, -1.0f, 1.0f);
        auto qs = rand_bf(rng, QW, 0.5f, 1.5f);
        auto sink = rand_bf(rng, static_cast<size_t>(kRowsTotal) * H, -2.0f, 2.0f);
        auto gate = rand_bf(rng, out_n, -3.0f, 3.0f);
        auto rel = rand_bf(rng, static_cast<size_t>(kRowsTotal) * H * REXT, -2.0f, 2.0f);
        std::vector<uint8_t> ring(ring_bytes * kMaxStreams), chunk(static_cast<size_t>(kRowsTotal) * TOK);
        fill_tokens(rng, ring, scale_mode);
        fill_tokens(rng, chunk, scale_mode);
        CUDA_CHECK(cudaMemcpy(d_q, q.data(), q.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qs, qs.data(), qs.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sink, sink.data(), sink.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gate, gate.data(), gate.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rel, rel.data(), rel.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ring, ring.data(), ring.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_chunk, chunk.data(), chunk.size(), cudaMemcpyHostToDevice));
        return 0;
    }
    AttnLocalMultiArgs args(const LocalCase& c, int which) const {
        AttnLocalMultiArgs la{};
        int ro = 0;
        for (int s = 0; s < c.ns; ++s) {
            la.q_raw[s] = d_q + static_cast<size_t>(ro) * QW;
            la.rel_tab[s] = c.use_rel ? d_rel + static_cast<size_t>(ro) * H * REXT : nullptr;
            la.sink[s] = d_sink + static_cast<size_t>(ro) * H;
            la.gate[s] = d_gate + static_cast<size_t>(ro) * QW;
            la.ring[s] = d_ring + s * ring_bytes;
            la.chunk[s] = d_chunk + static_cast<size_t>(ro) * TOK;
            la.out[s] = d_out[which] + static_cast<size_t>(ro) * QW;
            la.meta[s] = c.use_meta ? d_meta + s : nullptr;
            la.pos0[s] = c.use_meta ? 0 : c.pos0[s];
            la.rows[s] = c.rows[s];
            ro += c.rows[s];
        }
        return la;
    }
    int launch(const LocalCase& c, int which, cudaStream_t stream) const {
        const AttnLocalMultiArgs la = args(c, which);
        launch_attn_k8v4_local_multi(la, c.ns, d_qs, c.visit, 8, WIN, H, KVH, REXT, QK_CLIP, FLOOR_POS, ALPHA, 3, stream);
        CUDA_CHECK(cudaGetLastError());
        return 0;
    }
};

int test_local_attention(cudaStream_t stream, bool bench) {
    {
        float* d_p = nullptr;
        float h_p[2] = {};
        CUDA_CHECK(cudaMalloc(&d_p, 2 * sizeof(float)));
        expf_probe_kernel<<<1, 1, 0, stream>>>(d_p);
        CUDA_CHECK(cudaMemcpy(h_p, d_p, sizeof(h_p), cudaMemcpyDeviceToHost));
        cudaFree(d_p);
        CHECK(h_p[0] == 1.0f && h_p[1] == 1.0f);   // the fast kernels use 1.0f for expf(+-0)
    }
    LocalRig rig;
    if (rig.init()) return 1;
    Rng rng;
    std::vector<LocalCase> cases;
    // positions: start of a sequence, inside the first window, around the window size (first wrap of the ring),
    // around multiples of the window, around the 8-key tile boundaries, production context lengths
    const int pos_list[] = {0, 1, 2, 5, 7, 8, 9, 15, 16, 17, 37, 300, 1015, 1016, 1017, 1019, 1020, 1021, 1022, 1023,
                            1024, 1025, 1027, 1031, 1032, 1100, 2047, 2048, 2049, 4093, 8191, 8192, 74000, 74999, 75000,
                            75001, 150003, 299990, 1048000};
    const int n_pos = static_cast<int>(sizeof(pos_list) / sizeof(pos_list[0]));
    // the production shape: 4 streams x 4 rows, every position of the list in stream 0, device meta, rel table
    for (int i = 0; i < n_pos; ++i) {
        LocalCase c{4, {4, 4, 4, 4}, {pos_list[i], pos_list[(i + 7) % n_pos], pos_list[(i + 13) % n_pos],
                                      pos_list[(i + 29) % n_pos]}, true, true, i % LocalRig::kVisits, i % 3};
        cases.push_back(c);
    }
    // the shapes of a single-stream verify launch and of the fused rounds (1..8 rows, 1..4 streams): positions around
    // the window size and the tile boundaries, and production context lengths
    {
        const int shapes[][5] = {{1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 6}, {1, 7}, {1, 8}, {2, 1, 1}, {2, 2, 2}, {2, 3, 4},
                                 {2, 4, 4}, {2, 2, 1}, {2, 5, 3}, {2, 8, 8}, {3, 1, 1, 1}, {3, 1, 2, 1}, {3, 4, 4, 4},
                                 {3, 2, 2, 2}, {3, 5, 5, 6}, {4, 1, 1, 1, 1}, {4, 2, 2, 2, 2}, {4, 4, 4, 4, 4}, {4, 4, 4, 5, 3}};
        int i = 0;
        for (const auto& sh : shapes) {
            for (int rep = 0; rep < 6; ++rep, ++i) {
                LocalCase c{};
                c.ns = sh[0];
                for (int s = 0; s < c.ns; ++s) {
                    c.rows[s] = sh[1 + s];
                    c.pos0[s] = pos_list[(i * 5 + s * 11 + rep * 3) % n_pos];
                }
                c.use_meta = (i & 1) != 0;
                c.use_rel = (i % 5) != 0;
                c.visit = i % LocalRig::kVisits;
                c.scale_mode = i % 3;
                cases.push_back(c);
            }
        }
    }
    // random stream counts, row counts 1..4 (fused path) and 1..8, host positions, no rel table
    for (int i = 0; i < 160; ++i) {
        LocalCase c{};
        c.ns = rng.next_int(1, 4);
        const int max_rows = (i % 4 == 3) ? 8 : 4;
        for (int s = 0; s < c.ns; ++s) {
            c.rows[s] = rng.next_int(1, max_rows);
            c.pos0[s] = (rng.next_u32() & 1u) ? pos_list[rng.next_int(0, n_pos - 1)] : rng.next_int(0, 5000);
        }
        c.use_meta = (rng.next_u32() & 3u) != 0;
        c.use_rel = (rng.next_u32() & 7u) != 0;
        c.visit = rng.next_int(0, LocalRig::kVisits - 1);
        c.scale_mode = i % 3;
        cases.push_back(c);
    }

    const int rpb_list[] = {4, 1, 2, 3, 8};
    std::vector<__nv_bfloat16> o_ref(rig.out_n), o_fast(rig.out_n);
    int n_checked = 0, last_mode = -1, n_narrow = 0, n_rowfit = 0;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const LocalCase& c = cases[ci];
        if (c.scale_mode != last_mode || ci % 16 == 0) {
            if (rig.fill(rng, c.scale_mode)) return 1;
            last_mode = c.scale_mode;
        }
        DecodeStepMeta h_meta[4] = {};
        int total_rows = 0;
        for (int s = 0; s < c.ns; ++s) {
            h_meta[s] = {c.pos0[s], c.pos0[s] + c.rows[s]};
            total_rows += c.rows[s];
        }
        CUDA_CHECK(cudaMemcpy(rig.d_meta, h_meta, sizeof(h_meta), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(rig.d_out[0], 0xA5, rig.out_n * sizeof(__nv_bfloat16)));
        set_decfix_override(0);
        const uint64_t n0 = decfix_launches(0);
        if (rig.launch(c, 0, stream)) return 1;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(decfix_launches(0) == n0);
        if (ci % 8 == 0) {
            // master switch: the reference kernel runs with the fast path selected
            set_decfix_override(kDecfixLocalAttn);
            set_reference_kernels_override(1);
            const uint64_t w0 = decfix_local_wide2_launches();
            const uint64_t nn0 = decfix_local_narrow_launches(), nr0 = decfix_local_rowfit_launches();
            if (rig.launch(c, 1, stream)) return 1;
            CUDA_CHECK(cudaStreamSynchronize(stream));
            set_reference_kernels_override(-1);
            CHECK(decfix_launches(0) == n0);
            CHECK(decfix_local_wide2_launches() == w0);
            CHECK(decfix_local_narrow_launches() == nn0 && decfix_local_rowfit_launches() == nr0);
        }
        CUDA_CHECK(cudaMemcpy(o_ref.data(), rig.d_out[0], rig.out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        // the reference must have written every row (guards against an empty comparison)
        const uint16_t fill = 0xA5A5u;
        size_t untouched = 0;
        for (size_t i = 0; i < static_cast<size_t>(total_rows) * QW; ++i) {
            uint16_t b;
            std::memcpy(&b, &o_ref[i], 2);
            untouched += (b == fill);
        }
        CHECK(untouched < static_cast<size_t>(total_rows) * QW / 64);
        // rows per block and warp layout: the default, then the other block shapes on a part of the cases
        // layouts: default (wide V2), split, unsplit, wide (before perf/node-d6)
        // (all layouts and block shapes also for every case with more than 4 rows: rows per block 8 = layout 0)
        int case_max_rows = 0;
        for (int s = 0; s < c.ns; ++s) case_max_rows = std::max(case_max_rows, c.rows[s]);
        const int n_rpb = (ci % 4 == 0 || case_max_rows > 4) ? 20 : ((ci % 4 == 2) ? 2 : 1);
        for (int rj = 0; rj < n_rpb; ++rj) {
            const int ri = (n_rpb == 2) ? 0 : rj % 5;
            // -1 = default (wide V2), 3 = wide V2 selected explicitly
            const int layout = (n_rpb == 2) ? (rj == 0 ? -1 : 2) : (rj < 5 ? (rj == 1 ? 3 : -1) : (rj < 10 ? 1 : (rj < 15 ? 0 : 2)));
            CUDA_CHECK(cudaMemset(rig.d_out[1], 0xA5, rig.out_n * sizeof(__nv_bfloat16)));
            set_decfix_override(kDecfixLocalAttn);
            set_decfix_local_rows_per_block(rpb_list[ri]);
            set_decfix_local_split(layout);
            const uint64_t n1 = decfix_launches(0);
            const uint64_t w1 = decfix_local_wide2_launches();
            const uint64_t nn1 = decfix_local_narrow_launches();
            if (rig.launch(c, 1, stream)) return 1;
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(decfix_launches(0) == n1 + 1);
            const bool v2_expected = (layout == -1 || layout == 3) && std::min(rpb_list[ri], case_max_rows) <= 4;
            CHECK(decfix_local_wide2_launches() == w1 + (v2_expected ? 1u : 0u));
            CHECK(decfix_local_narrow_launches() == nn1);   // a selected rows-per-block value keeps its kernel
            CUDA_CHECK(cudaMemcpy(o_fast.data(), rig.d_out[1], rig.out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            if (std::memcmp(o_ref.data(), o_fast.data(), rig.out_n * sizeof(__nv_bfloat16)) != 0) {
                size_t bad = 0, first = rig.out_n;
                for (size_t i = 0; i < rig.out_n; ++i) {
                    if (std::memcmp(&o_ref[i], &o_fast[i], 2) != 0) {
                        if (first == rig.out_n) first = i;
                        ++bad;
                    }
                }
                std::fprintf(stderr, "FAIL local attention case %zu rpb %d layout %d: %zu words differ, first at row %zu head %zu dim %zu "
                             "(ns %d rows %d %d %d %d pos %d %d %d %d meta %d rel %d visit %d mode %d)\n",
                             ci, rpb_list[ri], layout, bad, first / QW, (first % QW) / 128, first % 128, c.ns, c.rows[0], c.rows[1],
                             c.rows[2], c.rows[3], c.pos0[0], c.pos0[1], c.pos0[2], c.pos0[3], c.use_meta ? 1 : 0,
                             c.use_rel ? 1 : 0, c.visit, c.scale_mode);
                return 1;
            }
            ++n_checked;
        }
        set_decfix_local_rows_per_block(0);
        set_decfix_local_split(-1);
        // narrow kernel (INK4060_LOCAL_NARROW): the default mask 3, each bit alone, and 0 = the wide kernel V2; every case
        const int plan = decfix_local_plan_rpb(c.rows, c.ns, KVH);
        {
            int blocks1 = 0, blocks2 = 0;   // the rule, computed here: 8 KV heads, 34 SMs on the tested device
            for (int s = 0; s < c.ns; ++s) {
                blocks1 += KVH * c.rows[s];
                blocks2 += KVH * ((c.rows[s] + 1) / 2);
            }
            cudaDeviceProp prop{};
            CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
            CHECK(plan == (blocks1 <= prop.multiProcessorCount ? 1 : (blocks2 <= prop.multiProcessorCount ? 2 : 0)));
        }
        const int nmask_list[] = {-1, 1, 2, 0, 3};
        for (int mi = 0; mi < 5; ++mi) {
            const int nmask = nmask_list[mi];
            const int eff = (nmask < 0) ? 3 : nmask;
            CUDA_CHECK(cudaMemset(rig.d_out[1], 0xA5, rig.out_n * sizeof(__nv_bfloat16)));
            set_decfix_override(kDecfixLocalAttn);
            set_decfix_local_narrow(nmask);
            const uint64_t n1 = decfix_launches(0), w1 = decfix_local_wide2_launches();
            const uint64_t nn1 = decfix_local_narrow_launches(), nr1 = decfix_local_rowfit_launches();
            if (rig.launch(c, 1, stream)) return 1;
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const bool fit = (eff & 1) != 0 && plan != 0;
            const bool narrow = fit || (eff & 2) != 0;
            CHECK(decfix_launches(0) == n1 + 1);
            CHECK(decfix_local_narrow_launches() == nn1 + (narrow ? 1u : 0u));
            CHECK(decfix_local_rowfit_launches() == nr1 + (fit ? 1u : 0u));
            CHECK(decfix_local_wide2_launches() == w1 + (narrow ? 0u : 1u));
            CUDA_CHECK(cudaMemcpy(o_fast.data(), rig.d_out[1], rig.out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            if (std::memcmp(o_ref.data(), o_fast.data(), rig.out_n * sizeof(__nv_bfloat16)) != 0) {
                size_t bad = 0, first = rig.out_n;
                for (size_t i = 0; i < rig.out_n; ++i) {
                    if (std::memcmp(&o_ref[i], &o_fast[i], 2) != 0) {
                        if (first == rig.out_n) first = i;
                        ++bad;
                    }
                }
                std::fprintf(stderr, "FAIL local attention case %zu narrow mask %d (rows for each block %d): %zu words differ, first at "
                             "row %zu head %zu dim %zu (ns %d rows %d %d %d %d pos %d %d %d %d meta %d rel %d visit %d mode %d)\n",
                             ci, nmask, plan, bad, first / QW, (first % QW) / 128, first % 128, c.ns, c.rows[0], c.rows[1],
                             c.rows[2], c.rows[3], c.pos0[0], c.pos0[1], c.pos0[2], c.pos0[3], c.use_meta ? 1 : 0,
                             c.use_rel ? 1 : 0, c.visit, c.scale_mode);
                return 1;
            }
            ++n_narrow;
            n_rowfit += fit ? 1 : 0;
        }
        set_decfix_local_narrow(-1);
        if (ci % 8 == 5) {
            // a bias table that is shorter than the window: the dot of the narrow kernel keeps the test of each key
            for (int which = 0; which < 2; ++which) {
                CUDA_CHECK(cudaMemset(rig.d_out[which], 0xA5, rig.out_n * sizeof(__nv_bfloat16)));
                set_decfix_override(which ? kDecfixLocalAttn : 0);
                const AttnLocalMultiArgs la = rig.args(c, which);
                launch_attn_k8v4_local_multi(la, c.ns, rig.d_qs, c.visit, 8, WIN, H, KVH, REXT / 2, QK_CLIP, FLOOR_POS, ALPHA, 3,
                                             stream);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(o_ref.data(), rig.d_out[0], rig.out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o_fast.data(), rig.d_out[1], rig.out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            if (std::memcmp(o_ref.data(), o_fast.data(), rig.out_n * sizeof(__nv_bfloat16)) != 0) {
                std::fprintf(stderr, "FAIL local attention case %zu, narrow kernel with a bias extent of half the window\n", ci);
                return 1;
            }
            ++n_narrow;
        }
    }
    CHECK(n_rowfit > 100);   // the row-adaptive block shapes ran (1 and 2 rows for each block)
    // Equal and zero scores: q = +-0 gives scores = +-0 + bias, and the bias has 4 values (+0, -0, 1, -1). So the running
    // maximum has ties and zeros of both signs in each tile (prefix maximum by shuffles and the "no maximum moved" flag
    // of the narrow kernel against the serial fold of the reference).
    int n_ties = 0;
    {
        if (rig.fill(rng, 0)) return 1;
        std::vector<__nv_bfloat16> zq(rig.out_n), zrel(static_cast<size_t>(LocalRig::kRowsTotal) * H * REXT);
        const float vals[4] = {0.0f, -0.0f, 1.0f, -1.0f};
        for (auto& x : zq) x = __float2bfloat16_rn((rng.next_u32() & 1u) ? 0.0f : -0.0f);
        for (auto& x : zrel) x = __float2bfloat16_rn(vals[rng.next_u32() & 3u]);
        CUDA_CHECK(cudaMemcpy(rig.d_q, zq.data(), zq.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(rig.d_rel, zrel.data(), zrel.size() * 2, cudaMemcpyHostToDevice));
        const int zshapes[][5] = {{1, 1}, {1, 4}, {1, 5}, {1, 8}, {2, 4, 4}, {3, 4, 4, 4}, {4, 4, 4, 4, 4}};
        const int zpos[] = {5, 1021, 20000};
        for (const auto& sh : zshapes) {
            for (int zp : zpos) {
                LocalCase c{};
                c.ns = sh[0];
                DecodeStepMeta h_meta[4] = {};
                for (int s = 0; s < c.ns; ++s) {
                    c.rows[s] = sh[1 + s];
                    c.pos0[s] = zp + 3 * s;
                    h_meta[s] = {c.pos0[s], c.pos0[s] + c.rows[s]};
                }
                c.use_meta = true;
                c.use_rel = true;
                CUDA_CHECK(cudaMemcpy(rig.d_meta, h_meta, sizeof(h_meta), cudaMemcpyHostToDevice));
                for (int which = 0; which < 2; ++which) {
                    CUDA_CHECK(cudaMemset(rig.d_out[which], 0xA5, rig.out_n * sizeof(__nv_bfloat16)));
                    set_decfix_override(which ? kDecfixLocalAttn : 0);
                    if (rig.launch(c, which, stream)) return 1;
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(o_ref.data(), rig.d_out[0], rig.out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(o_fast.data(), rig.d_out[1], rig.out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                if (std::memcmp(o_ref.data(), o_fast.data(), rig.out_n * sizeof(__nv_bfloat16)) != 0) {
                    std::fprintf(stderr, "FAIL local attention with equal and zero scores: %d streams, rows %d, position %d\n", c.ns,
                                 c.rows[0], zp);
                    return 1;
                }
                ++n_ties;
            }
        }
    }
    // routing: the reference kernel must run for the configurations outside the verified one
    {
        LocalCase c{2, {4, 4, 0, 0}, {5000, 77, 0, 0}, true, true, 0, 0};
        set_decfix_override(kDecfixLocalAttn);
        const uint64_t n0 = decfix_launches(0);
        AttnLocalMultiArgs la = rig.args(c, 1);
        la.chunk[1] = nullptr;   // no chunk: reference
        launch_attn_k8v4_local_multi(la, c.ns, rig.d_qs, 0, 8, WIN, H, KVH, REXT, QK_CLIP, FLOOR_POS, ALPHA, 3, stream);
        la = rig.args(c, 1);
        la.ring[0] += 8;         // ring not 16 B aligned: reference
        launch_attn_k8v4_local_multi(la, c.ns, rig.d_qs, 0, 8, WIN, H, KVH, REXT, QK_CLIP, FLOOR_POS, ALPHA, 3, stream);
        la = rig.args(c, 1);     // k8v4 tokens (208 B): reference
        launch_attn_k8v4_local_multi(la, c.ns, rig.d_qs, 0, 8, WIN / 2, H, KVH, REXT, QK_CLIP, FLOOR_POS, ALPHA, 0, stream);
        la = rig.args(c, 1);     // odd kv_heads count (V pieces not 16 B aligned): reference
        launch_attn_k8v4_local_multi(la, c.ns, rig.d_qs, 0, 8, WIN, 21, 7, REXT, QK_CLIP, FLOOR_POS, ALPHA, 3, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(decfix_launches(0) == n0);
    }
    set_decfix_override(-1);
    std::printf("[PASS] decfix local attention pipeline bit-identical to attn_k8v4_local_multi_kernel | %zu cases, %d "
                "comparisons (rows per block 4/1/2/3/8; wide V2, wide, split and unsplit warp layouts), fast and wide V2 launches counted, "
                "4 fallback routes | narrow kernel: %d comparisons (masks default, 1, 2, 0, 3), %d with 1 or 2 rows for each block, %d cases with "
                "equal and zero scores\n",
                cases.size(), n_checked, n_narrow, n_rowfit, n_ties);

    if (bench) {
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        LocalCase c{4, {4, 4, 4, 4}, {74000, 74100, 74200, 74300}, true, true, 1, 0};
        DecodeStepMeta h_meta[4] = {};
        for (int s = 0; s < 4; ++s) h_meta[s] = {c.pos0[s], c.pos0[s] + 4};
        CUDA_CHECK(cudaMemcpy(rig.d_meta, h_meta, sizeof(h_meta), cudaMemcpyHostToDevice));
        const int reps = 200;
        const int modes[] = {0, 4, 34, 2, 1, 14, 12, 24};
        for (int m : modes) {
            set_decfix_override(m == 0 ? 0 : kDecfixLocalAttn);
            set_decfix_local_rows_per_block(m % 10);
            set_decfix_local_split(m >= 30 ? 2 : (m >= 20 ? 0 : (m >= 10 ? 1 : -1)));
            for (int i = 0; i < 20; ++i) rig.launch(c, 1, stream);
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int i = 0; i < reps; ++i) rig.launch(c, 1, stream);
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            const double us = elapsed_us(e0, e1) / reps;
            if (m == 0) std::printf("[BENCH] local attention 4 streams x 4 rows, window 1024: reference %.1f us/launch\n", us);
            else std::printf("[BENCH] local attention 4 streams x 4 rows, window 1024: fast rows/block %d%s: %.1f us/launch\n",
                             m % 10, m >= 30 ? " wide" : (m >= 20 ? " unsplit" : (m >= 10 ? " split" : " default (wide V2 for <= 4)")), us);
        }
        set_decfix_local_split(-1);
        set_decfix_local_rows_per_block(0);
        // narrow kernel against the wide kernel V2 for the production shapes (eager launches, visit 1)
        const int bshapes[][5] = {{1, 1}, {1, 4}, {1, 5}, {1, 8}, {2, 4, 4}, {3, 4, 4, 4}, {4, 4, 4, 4, 4}};
        for (const auto& sh : bshapes) {
            LocalCase bc{sh[0], {sh[1], sh[2], sh[3], sh[4]}, {74000, 74100, 74200, 74300}, true, true, 1, 0};
            for (int s = 0; s < 4; ++s) h_meta[s] = {bc.pos0[s], bc.pos0[s] + bc.rows[s]};
            CUDA_CHECK(cudaMemcpy(rig.d_meta, h_meta, sizeof(h_meta), cudaMemcpyHostToDevice));
            double us_m[4] = {};
            for (int m = 0; m < 4; ++m) {
                set_decfix_override(kDecfixLocalAttn);
                set_decfix_local_narrow(m);
                for (int i = 0; i < 20; ++i) rig.launch(bc, 1, stream);
                CUDA_CHECK(cudaEventRecord(e0, stream));
                for (int i = 0; i < reps; ++i) rig.launch(bc, 1, stream);
                CUDA_CHECK(cudaEventRecord(e1, stream));
                CUDA_CHECK(cudaEventSynchronize(e1));
                us_m[m] = elapsed_us(e0, e1) / reps;
            }
            std::printf("[BENCH] local attention %d streams x (%d, %d, %d, %d) rows: wide V2 %.1f, narrow mask 1 %.1f, mask 2 %.1f, "
                        "mask 3 (default) %.1f us/launch\n", bc.ns, bc.rows[0], bc.rows[1], bc.rows[2], bc.rows[3], us_m[0], us_m[1],
                        us_m[2], us_m[3]);
        }
        set_decfix_local_narrow(-1);
        set_decfix_override(-1);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    rig.free_all();
    return 0;
}

// Scores that production does not have (its scores are finite): NaN, -inf, and chains whose maximum is a zero of each
// sign. The narrow kernel (INK4060_LOCAL_NARROW masks default, 1, 2, 3) against the wide kernel V2 (mask 0) and against
// the reference kernel, bit for bit, for all launch shapes of the test above.
//   - Zero maximum: each K nibble is 7 (a positive value) and the Q vector of a head is all -0 or all +0, so the dot of
//     each key of the head is a zero of that sign. The bias then gives the score: -0 only for a -0 dot with a -0 bias,
//     +0 for the other zeros, a negative value for a negative bias.
//       kind 0: dots -0, bias -0 / -1 / -2: the maximum of each chain is -0;
//       kind 1: dots +0, bias +0 / -0 / -1 / -2: the maximum is +0;
//       kind 2: the sign of the dot by head, bias +0 / -0 / -1 / -2: zero maxima of both signs in one chain;
//       kind 3: the sign of the dot by head, bias +0 / -0: each score is a zero.
//   - Random data with special bias values: kind 4 NaN (1 of 64 keys); kind 5 -inf (1 of 8); kind 6 -inf (7 of 8);
//     kind 7 the whole bias of 1 of 4 heads is -inf (each score of the chain is -inf) and 1 of 16 keys elsewhere;
//     kind 8 NaN (1 of 128) and -inf (1 of 8).
// Each difference is printed (kind, shape, position, mask, the pair, the first word). The test fails if one exists.
int test_local_special(cudaStream_t stream) {
    LocalRig rig;
    if (rig.init()) return 1;
    Rng rng;
    rng.s = 0x243f6a8885a308d3ULL;
    const size_t rel_n = static_cast<size_t>(LocalRig::kRowsTotal) * H * REXT;
    std::vector<__nv_bfloat16> q(rig.out_n), rel(rel_n);
    std::vector<uint8_t> ring(rig.ring_bytes * LocalRig::kMaxStreams), chunk(static_cast<size_t>(LocalRig::kRowsTotal) * TOK);
    const float kNan = std::numeric_limits<float>::quiet_NaN(), kNinf = -std::numeric_limits<float>::infinity();
    const __nv_bfloat16 bf_nan = __float2bfloat16_rn(kNan), bf_ninf = __float2bfloat16_rn(kNinf);
    {
        uint16_t b_nan, b_ninf, b_nz;
        const __nv_bfloat16 bf_nz = __float2bfloat16_rn(-0.0f);
        std::memcpy(&b_nan, &bf_nan, 2);
        std::memcpy(&b_ninf, &bf_ninf, 2);
        std::memcpy(&b_nz, &bf_nz, 2);
        CHECK((b_nan & 0x7f80u) == 0x7f80u && (b_nan & 0x007fu) != 0);   // the table values are what the names say
        CHECK(b_ninf == 0xff80u && b_nz == 0x8000u);
    }
    const int shapes[][5] = {{1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 6}, {1, 7}, {1, 8}, {2, 1, 1}, {2, 2, 2}, {2, 3, 4},
                             {2, 4, 4}, {2, 2, 1}, {2, 5, 3}, {2, 8, 8}, {3, 1, 1, 1}, {3, 1, 2, 1}, {3, 4, 4, 4},
                             {3, 2, 2, 2}, {3, 5, 5, 6}, {4, 1, 1, 1, 1}, {4, 2, 2, 2, 2}, {4, 4, 4, 4, 4}, {4, 4, 4, 5, 3}};
    const int spos[] = {5, 1021, 20000};   // window not full; first wrap of the ring; full window
    const char* kind_name[] = {"zero max -0", "zero max +0", "zero max of both signs", "zero scores only", "NaN", "-inf (1 of 8)",
                               "-inf (7 of 8)", "-inf chains", "NaN and -inf"};
    const int n_kinds = 9;
    const int nmask_list[] = {0, -1, 1, 2, 3};   // 0 = the wide kernel V2 (first), then the narrow kernel
    std::vector<__nv_bfloat16> o_ref(rig.out_n), o_wide(rig.out_n), o_nar(rig.out_n);
    int n_diff = 0, n_cmp = 0, idx = 0;
    size_t nan_words[n_kinds] = {};
    uint64_t narrow_launches = 0;
    auto first_diff = [&](const std::vector<__nv_bfloat16>& x, const std::vector<__nv_bfloat16>& y, size_t* bad, uint16_t* wx, uint16_t* wy) {
        size_t first = rig.out_n;
        *bad = 0;
        for (size_t i = 0; i < rig.out_n; ++i) {
            if (std::memcmp(&x[i], &y[i], 2) != 0) {
                if (first == rig.out_n) {
                    first = i;
                    std::memcpy(wx, &x[i], 2);
                    std::memcpy(wy, &y[i], 2);
                }
                ++*bad;
            }
        }
        return first;
    };
    for (int kind = 0; kind < n_kinds; ++kind) {
        if (rig.fill(rng, kind % 3)) return 1;   // Q scale, sink, gate (and random Q, tokens, bias for the kinds from 4)
        if (kind < 4) {
            fill_tokens(rng, ring, 0);
            fill_tokens(rng, chunk, 0);
            for (size_t t = 0; t < ring.size() / TOK; ++t) std::memset(ring.data() + t * TOK, 0xFF, static_cast<size_t>(KVH) * 64);
            for (size_t t = 0; t < chunk.size() / TOK; ++t) std::memset(chunk.data() + t * TOK, 0xFF, static_cast<size_t>(KVH) * 64);
            for (size_t rh = 0; rh < rig.out_n / 128; ++rh) {
                const bool neg = (kind == 0) || (kind >= 2 && (rng.next_u32() & 1u));
                for (int d = 0; d < 128; ++d) q[rh * 128 + d] = __float2bfloat16_rn(neg ? -0.0f : 0.0f);
            }
            const float zv[4][4] = {{-0.0f, -1.0f, -2.0f, -0.0f}, {0.0f, -0.0f, -1.0f, -2.0f}, {0.0f, -0.0f, -1.0f, -2.0f},
                                    {0.0f, -0.0f, 0.0f, -0.0f}};
            for (auto& x : rel) x = __float2bfloat16_rn(zv[kind][rng.next_u32() & 3u]);
            CUDA_CHECK(cudaMemcpy(rig.d_q, q.data(), q.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(rig.d_ring, ring.data(), ring.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(rig.d_chunk, chunk.data(), chunk.size(), cudaMemcpyHostToDevice));
        } else {
            for (size_t rh = 0; rh < rel_n / REXT; ++rh) {
                const bool whole = (kind == 7) && (rng.next_u32() & 3u) == 0;
                for (int d = 0; d < REXT; ++d) {
                    const uint32_t r = rng.next_u32();
                    __nv_bfloat16 v = __float2bfloat16_rn(rng.next_f32(-2.0f, 2.0f));
                    if (kind == 4 && (r & 63u) == 0) v = bf_nan;
                    if (kind == 5 && (r & 7u) == 0) v = bf_ninf;
                    if (kind == 6 && (r & 7u) != 0) v = bf_ninf;
                    if (kind == 7 && (whole || (r & 15u) == 0)) v = bf_ninf;
                    if (kind == 8 && (r & 7u) == 0) v = bf_ninf;
                    if (kind == 8 && ((r >> 8) & 127u) == 0) v = bf_nan;
                    rel[rh * REXT + d] = v;
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(rig.d_rel, rel.data(), rel.size() * 2, cudaMemcpyHostToDevice));
        for (const auto& sh : shapes) {
            for (int sp : spos) {
                LocalCase c{};
                c.ns = sh[0];
                DecodeStepMeta h_meta[4] = {};
                int total_rows = 0;
                for (int s = 0; s < c.ns; ++s) {
                    c.rows[s] = sh[1 + s];
                    c.pos0[s] = sp + 3 * s;
                    h_meta[s] = {c.pos0[s], c.pos0[s] + c.rows[s]};
                    total_rows += c.rows[s];
                }
                c.use_meta = (idx & 1) != 0;
                c.use_rel = true;
                c.visit = idx % LocalRig::kVisits;
                ++idx;
                CUDA_CHECK(cudaMemcpy(rig.d_meta, h_meta, sizeof(h_meta), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemset(rig.d_out[0], 0xA5, rig.out_n * sizeof(__nv_bfloat16)));
                set_decfix_override(0);
                if (rig.launch(c, 0, stream)) return 1;
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(o_ref.data(), rig.d_out[0], rig.out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < static_cast<size_t>(total_rows) * QW; ++i) {
                    uint16_t b;
                    std::memcpy(&b, &o_ref[i], 2);
                    nan_words[kind] += ((b & 0x7f80u) == 0x7f80u && (b & 0x007fu) != 0) ? 1 : 0;
                }
                for (int mi = 0; mi < 5; ++mi) {
                    const int nmask = nmask_list[mi];
                    std::vector<__nv_bfloat16>& o = (mi == 0) ? o_wide : o_nar;
                    CUDA_CHECK(cudaMemset(rig.d_out[1], 0xA5, rig.out_n * sizeof(__nv_bfloat16)));
                    set_decfix_override(kDecfixLocalAttn);
                    set_decfix_local_narrow(nmask);
                    const uint64_t n1 = decfix_launches(0), nn1 = decfix_local_narrow_launches(), w1 = decfix_local_wide2_launches();
                    if (rig.launch(c, 1, stream)) return 1;
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CHECK(decfix_launches(0) == n1 + 1);
                    if (mi == 0) CHECK(decfix_local_wide2_launches() == w1 + 1 && decfix_local_narrow_launches() == nn1);
                    narrow_launches += decfix_local_narrow_launches() - nn1;
                    CUDA_CHECK(cudaMemcpy(o.data(), rig.d_out[1], rig.out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                    for (int pair = 0; pair < (mi == 0 ? 1 : 2); ++pair) {
                        // mask 0: wide against reference; a narrow mask: narrow against reference, narrow against wide
                        const std::vector<__nv_bfloat16>& other = (pair == 0) ? o_ref : o_wide;
                        ++n_cmp;
                        size_t bad = 0;
                        uint16_t wx = 0, wy = 0;
                        const size_t first = first_diff(o, other, &bad, &wx, &wy);
                        if (bad != 0) {
                            ++n_diff;
                            std::fprintf(stderr, "DIFF local attention special scores: kind %d (%s), %d streams, rows %d %d %d %d, position %d, "
                                         "meta %d, visit %d: %s (narrow mask %d) against %s: %zu words differ, first at row %zu head %zu dim %zu "
                                         "(0x%04x against 0x%04x)\n",
                                         kind, kind_name[kind], c.ns, c.rows[0], c.rows[1], c.rows[2], c.rows[3], sp, c.use_meta ? 1 : 0,
                                         c.visit, mi == 0 ? "wide kernel V2" : "narrow kernel", nmask, pair == 0 ? "the reference kernel" : "the wide kernel V2",
                                         bad, first / QW, (first % QW) / 128, first % 128, wx, wy);
                        }
                    }
                }
                set_decfix_local_narrow(-1);
            }
        }
    }
    set_decfix_override(-1);
    rig.free_all();
    CHECK(narrow_launches > 1000);                       // the narrow kernel ran
    CHECK(nan_words[4] > 0 && nan_words[8] > 0);         // the NaN kinds gave NaN outputs in the reference
    std::printf("[%s] decfix local attention, special scores (zero maximum of each sign, NaN, -inf): %d comparisons of the narrow "
                "kernel (masks default, 1, 2, 3) and the wide kernel V2 against the reference kernel and against each other, 24 "
                "shapes x 3 positions x 9 kinds, %d differ | NaN words in the reference output by kind:",
                n_diff == 0 ? "PASS" : "FAIL", n_cmp, n_diff);
    for (int kind = 0; kind < n_kinds; ++kind) std::printf(" %zu", nan_words[kind]);
    std::printf("\n");
    CHECK(n_diff == 0);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// Global KV write and SWA ring commit of all streams in one launch against the per-stream launches
// ---------------------------------------------------------------------------------------------------------
int test_kv_multi(cudaStream_t stream) {
    Rng rng;
    rng.s = 0x2545f4914f6cdd1dULL;
    const int NGV = 2, NBLK = 64, KVW = KVH * 128, MAXR = 8, NS = 4;
    const size_t max_tok = static_cast<size_t>(KVH) * 208;
    const size_t slab_bytes = static_cast<size_t>(NBLK) * NGV * 16 * max_tok;
    const size_t ring_bytes = static_cast<size_t>(2) * WIN * max_tok;   // 2 local visits
    uint8_t *d_slab[2], *d_ring[2], *d_chunk;
    __nv_bfloat16 *d_k, *d_v;
    int32_t* d_bt;
    DecodeStepMeta* d_meta;
    for (int k = 0; k < 2; ++k) {
        CUDA_CHECK(cudaMalloc(&d_slab[k], slab_bytes));
        CUDA_CHECK(cudaMalloc(&d_ring[k], ring_bytes * NS));
    }
    CUDA_CHECK(cudaMalloc(&d_chunk, static_cast<size_t>(NS) * MAXR * max_tok));
    CUDA_CHECK(cudaMalloc(&d_k, static_cast<size_t>(NS) * MAXR * KVW * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_v, static_cast<size_t>(NS) * MAXR * KVW * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_bt, static_cast<size_t>(NS) * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_meta, NS * sizeof(DecodeStepMeta)));
    std::vector<uint8_t> init_slab(slab_bytes), init_ring(ring_bytes * NS), h_chunk(static_cast<size_t>(NS) * MAXR * max_tok);
    std::vector<uint8_t> a_slab(slab_bytes), b_slab(slab_bytes), a_ring(ring_bytes * NS), b_ring(ring_bytes * NS);
    int n_write = 0, n_commit = 0;
    for (int ci = 0; ci < 60; ++ci) {
        const int code = (ci % 3 == 0) ? 3 : ((ci % 3 == 1) ? 1 : 0);   // k3v3 global / k4v4 / k8v4 tokens
        const int ns = rng.next_int(1, NS);
        const bool use_meta = (ci & 1) != 0;
        const float amp = (ci % 5 == 0) ? 40.0f : 1.5f;   // large rows reach the qk clip
        auto hk = rand_bf(rng, static_cast<size_t>(NS) * MAXR * KVW, -amp, amp);
        auto hv = rand_bf(rng, static_cast<size_t>(NS) * MAXR * KVW, -amp, amp);
        if (ci % 7 == 3) {   // a zero row (zero amax, zero norm)
            for (int i = 0; i < KVW; ++i) hk[i] = hv[i] = __float2bfloat16_rn(0.0f);
        }
        for (auto& b : init_slab) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& b : init_ring) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& b : h_chunk) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        // disjoint shuffled KV blocks: 16 blocks (256 positions) per stream
        std::vector<int32_t> perm(NBLK), h_bt(static_cast<size_t>(NS) * 16);
        for (int i = 0; i < NBLK; ++i) perm[i] = i;
        for (int i = NBLK - 1; i > 0; --i) std::swap(perm[i], perm[rng.next_u32() % static_cast<uint32_t>(i + 1)]);
        for (size_t i = 0; i < h_bt.size(); ++i) h_bt[i] = perm[i];
        DecodeStepMeta h_meta[NS] = {};
        int rows[NS] = {}, pos0[NS] = {}, lpos0[NS] = {};
        for (int st = 0; st < ns; ++st) {
            rows[st] = rng.next_int(1, (ci % 4 == 0) ? MAXR : 4);
            pos0[st] = rng.next_int(0, 256 - rows[st]);
            lpos0[st] = (rng.next_u32() & 1u) ? rng.next_int(1016, 1030) : rng.next_int(0, 300000);
            h_meta[st] = {pos0[st], pos0[st] + rows[st]};
        }
        CUDA_CHECK(cudaMemcpy(d_k, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_chunk, h_chunk.data(), h_chunk.size(), cudaMemcpyHostToDevice));
        for (int k = 0; k < 2; ++k) {
            CUDA_CHECK(cudaMemcpy(d_slab[k], init_slab.data(), slab_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ring[k], init_ring.data(), init_ring.size(), cudaMemcpyHostToDevice));
        }
        const int gvi = ci % NGV, lvi = ci % 2;
        const size_t ltok = static_cast<size_t>(KVH) * ((code & 1) ? 144 : 208);
        // ---- global KV write
        CUDA_CHECK(cudaMemcpy(d_meta, h_meta, sizeof(h_meta), cudaMemcpyHostToDevice));
        KvWriteMultiArgs wa{};
        for (int st = 0; st < ns; ++st) {
            wa.k_raw[st] = d_k + static_cast<size_t>(st) * MAXR * KVW;
            wa.v_raw[st] = d_v + static_cast<size_t>(st) * MAXR * KVW;
            wa.block_table[st] = d_bt + st * 16;
            wa.meta[st] = use_meta ? d_meta + st : nullptr;
            wa.pos0[st] = use_meta ? 0 : pos0[st];
            wa.rows[st] = rows[st];
            launch_kv_write_paged_k8v4_prefill(wa.k_raw[st], wa.v_raw[st], d_slab[0], wa.block_table[st], wa.pos0[st], rows[st],
                                               gvi, NGV, KVH, QK_CLIP, 1e-6f, stream, nullptr, 0, code, wa.meta[st]);
        }
        set_decfix_override(0);
        uint64_t n0 = decfix_launches(1);
        CHECK(!launch_kv_write_paged_k8v4_multi(wa, ns, d_slab[1], nullptr, 0, gvi, NGV, KVH, QK_CLIP, 1e-6f, code, stream));
        CHECK(decfix_launches(1) == n0);
        // master switch: no fused launch with the fast path selected
        set_decfix_override(kDecfixKvMulti);
        set_reference_kernels_override(1);
        const bool forced_ran = launch_kv_write_paged_k8v4_multi(wa, ns, d_slab[1], nullptr, 0, gvi, NGV, KVH, QK_CLIP, 1e-6f, code, stream);
        set_reference_kernels_override(-1);
        CHECK(!forced_ran && decfix_launches(1) == n0);
        set_decfix_override(kDecfixKvMulti);
        CHECK(launch_kv_write_paged_k8v4_multi(wa, ns, d_slab[1], nullptr, 0, gvi, NGV, KVH, QK_CLIP, 1e-6f, code, stream));
        CHECK(decfix_launches(1) == n0 + 1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(a_slab.data(), d_slab[0], slab_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b_slab.data(), d_slab[1], slab_bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(a_slab.data(), b_slab.data(), slab_bytes) != 0) {
            std::fprintf(stderr, "FAIL KV write multi: case %d code %d streams %d\n", ci, code, ns);
            return 1;
        }
        CHECK(std::memcmp(a_slab.data(), init_slab.data(), slab_bytes) != 0);   // the reference wrote tokens
        ++n_write;
        // ---- SWA ring commit (local positions)
        for (int st = 0; st < ns; ++st) h_meta[st] = {lpos0[st], lpos0[st] + rows[st]};
        CUDA_CHECK(cudaMemcpy(d_meta, h_meta, sizeof(h_meta), cudaMemcpyHostToDevice));
        SwaCommitMultiArgs ca{};
        for (int st = 0; st < ns; ++st) {
            ca.chunk[st] = d_chunk + static_cast<size_t>(st) * MAXR * max_tok;
            ca.ring[st] = d_ring[1] + st * ring_bytes;
            ca.meta[st] = use_meta ? d_meta + st : nullptr;
            ca.pos0[st] = use_meta ? 0 : lpos0[st];
            ca.rows[st] = rows[st];
            launch_swa_commit_chunk_k8v4(ca.chunk[st], d_ring[0] + st * ring_bytes, ca.pos0[st], rows[st], lvi, WIN, KVH, stream,
                                         code, ca.meta[st]);
        }
        n0 = decfix_launches(1);
        CHECK(launch_swa_commit_chunk_k8v4_multi(ca, ns, lvi, WIN, KVH, code, stream));
        CHECK(decfix_launches(1) == n0 + 1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(a_ring.data(), d_ring[0], a_ring.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b_ring.data(), d_ring[1], b_ring.size(), cudaMemcpyDeviceToHost));
        if (std::memcmp(a_ring.data(), b_ring.data(), a_ring.size()) != 0) {
            std::fprintf(stderr, "FAIL SWA commit multi: case %d code %d streams %d tok %zu\n", ci, code, ns, ltok);
            return 1;
        }
        CHECK(std::memcmp(a_ring.data(), init_ring.data(), a_ring.size()) != 0);
        ++n_commit;
        // more rows than the window: the multi launcher must refuse (the per-stream launcher keeps the last rows)
        if (ci == 0) {
            SwaCommitMultiArgs big = ca;
            big.rows[0] = WIN + 1;
            n0 = decfix_launches(1);
            CHECK(!launch_swa_commit_chunk_k8v4_multi(big, ns, lvi, WIN, KVH, code, stream));
            CHECK(decfix_launches(1) == n0);
        }
    }
    set_decfix_override(-1);
    for (int k = 0; k < 2; ++k) { cudaFree(d_slab[k]); cudaFree(d_ring[k]); }
    cudaFree(d_chunk); cudaFree(d_k); cudaFree(d_v); cudaFree(d_bt); cudaFree(d_meta);
    std::printf("[PASS] decfix multi-stream launches bit-identical to the per-stream launches | global KV write (k3v3, k4v4, "
                "k8v4 tokens): %d slab comparisons | SWA ring commit: %d ring comparisons | off-switch and refusal routes\n",
                n_write, n_commit);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// MoE m16 kernels (NVFP4 and NF3, W13 and W2): per-item scale tables against the per-group table build
// ---------------------------------------------------------------------------------------------------------
template <typename T>
int fetch(std::vector<T>& h, const T* d, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(h.data(), d, h.size() * sizeof(T), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return 0;
}

int test_moe_scale_tables(cudaStream_t stream, bool bench) {
    set_moe2_override(0);   // this test is about the m16 kernels (test_moe2 has the moe2 kernels)
    Rng rng;
    rng.s = 0x51ed270b1f3a9cc7ULL;
    const int E = 24, top_k = 8, M = 1152, C = 2304, max_rows = 16;
    const size_t pairs_max = static_cast<size_t>(max_rows) * top_k;
    const size_t act_n = pairs_max * M, w2_n = pairs_max * C;
    // every non-NaN E4M3 scale byte: zero, subnormal, negative and the largest values included
    auto any_e4m3 = [&]() -> uint8_t {
        const uint8_t b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        return (b & 0x7fu) == 0x7fu ? static_cast<uint8_t>(b - 1u) : b;
    };
    std::vector<uint8_t> c13(static_cast<size_t>(E) * 2 * M * (C / 2)), s13(static_cast<size_t>(E) * 2 * M * (C / 16));
    std::vector<uint8_t> c2(static_cast<size_t>(E) * C * (M / 2)), s2(static_cast<size_t>(E) * C * (M / 16));
    for (auto& b : c13) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& b : s13) b = any_e4m3();
    for (auto& b : c2) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& b : s2) b = any_e4m3();
    const size_t g13 = static_cast<size_t>(E) * 2 * M * (C / 32), g2 = static_cast<size_t>(E) * C * (M / 32);
    std::vector<uint32_t> lo13(g13 * 2), hi13(g13), lo2(g2 * 2), hi2(g2);
    std::vector<uint8_t> sc13(g13), sc2(g2);
    for (auto& v : lo13) v = rng.next_u32();
    for (auto& v : hi13) v = rng.next_u32();
    for (auto& v : lo2) v = rng.next_u32();
    for (auto& v : hi2) v = rng.next_u32();
    for (auto& v : sc13) v = any_e4m3();
    for (auto& v : sc2) v = any_e4m3();
    std::vector<float> amax(E), outer(E);
    for (int e = 0; e < E; ++e) {
        amax[e] = 0.5f + 0.05f * e;
        outer[e] = 0.01f + 0.001f * e;
    }
    const std::vector<float> den = {16.0f};
    uint8_t *d_c13, *d_s13, *d_c2, *d_s2, *d_sc13, *d_sc2;
    uint32_t *d_lo13, *d_hi13, *d_lo2, *d_hi2;
    float *d_amax, *d_outer, *d_den;
    int32_t *d_pick, *d_items, *d_members, *d_icnt;
    __nv_bfloat16 *d_x, *d_act, *d_o[2];
    if (upload(&d_c13, c13) || upload(&d_s13, s13) || upload(&d_c2, c2) || upload(&d_s2, s2) || upload(&d_lo13, lo13) ||
        upload(&d_hi13, hi13) || upload(&d_lo2, lo2) || upload(&d_hi2, hi2) || upload(&d_sc13, sc13) || upload(&d_sc2, sc2) ||
        upload(&d_amax, amax) || upload(&d_outer, outer) || upload(&d_den, den)) return 1;
    CUDA_CHECK(cudaMalloc(&d_pick, pairs_max * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_items, 3 * (E + pairs_max) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_members, pairs_max * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_icnt, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(max_rows) * C * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_act, act_n * sizeof(__nv_bfloat16)));
    for (int k = 0; k < 2; ++k) CUDA_CHECK(cudaMalloc(&d_o[k], w2_n * sizeof(__nv_bfloat16)));
    std::vector<__nv_bfloat16> a(w2_n), b(w2_n);
    auto run = [&](int what, int k, int max_items) {
        // what: 0 NVFP4 W13, 1 NVFP4 W2, 2 NF3 W13, 3 NF3 W2
        if (what == 0) launch_moe_nvfp4_w13_swiglu_m16(d_x, d_items, d_icnt, d_members, d_c13, d_s13, d_amax, d_den, d_o[k], max_items, top_k, M, C, 4.0f, 25.0f, stream);
        else if (what == 1) launch_moe_nvfp4_w2_m16(d_act, d_items, d_icnt, d_members, d_c2, d_s2, d_amax, d_den, d_o[k], max_items, C, M, stream);
        else if (what == 2) launch_moe_nf3_w13_swiglu_m16(d_x, d_items, d_icnt, d_members, d_lo13, d_hi13, d_sc13, d_outer, d_o[k], max_items, top_k, M, C, 4.0f, 25.0f, stream);
        else launch_moe_nf3_w2_m16(d_act, d_items, d_icnt, d_members, d_lo2, d_hi2, d_sc2, d_outer, d_o[k], max_items, C, M, stream);
    };
    static const char* kNames[4] = {"NVFP4 W13", "NVFP4 W2", "NF3 W13", "NF3 W2"};
    int n_cmp = 0, n_items_total = 0;
    for (int ci = 0; ci < 12; ++ci) {
        const int rows = (ci < 4) ? 16 : rng.next_int(9, 16);
        // skewed routing: a few popular experts (items of many rows) and many rare ones (items of 1..2 rows)
        const int hot = 2 + ci % 5;
        std::vector<int32_t> pick(pairs_max, 0);
        for (int r = 0; r < rows; ++r) {
            bool used[E] = {};
            for (int kk = 0; kk < top_k; ++kk) {
                int e;
                do {
                    e = (rng.next_u32() % 3u == 0u) ? rng.next_int(0, hot - 1) : rng.next_int(0, E - 1);
                } while (used[e]);
                used[e] = true;
                pick[static_cast<size_t>(r) * top_k + kk] = e;
            }
        }
        auto hx = rand_bf(rng, static_cast<size_t>(max_rows) * C, -0.5f, 0.5f);
        auto hact = rand_bf(rng, act_n, -0.5f, 0.5f);
        CUDA_CHECK(cudaMemcpy(d_pick, pick.data(), pick.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_act, hact.data(), hact.size() * 2, cudaMemcpyHostToDevice));
        launch_moe_plan(d_pick, d_items, d_members, d_icnt, rows, top_k, E, 16, stream);
        const int max_items = std::min(rows * top_k, E + (rows * top_k + 15) / 16);
        std::vector<int32_t> h_icnt(1);
        if (fetch(h_icnt, d_icnt, stream)) return 1;
        n_items_total += h_icnt[0];
        for (int what = 0; what < 4; ++what) {
            {
                // master switch: no scale-table kernel with the table variant of all 4 kernels selected
                set_decfix_override(kDecfixMoeTab);
                set_decfix_moe_tab_mask(15);
                set_reference_kernels_override(1);
                const uint64_t m0 = decfix_launches(2);
                run(what, 1, max_items);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamSynchronize(stream));
                set_reference_kernels_override(-1);
                CHECK(decfix_launches(2) == m0);
            }
            for (int k = 0; k < 2; ++k) {
                CUDA_CHECK(cudaMemset(d_o[k], 0xA5, w2_n * sizeof(__nv_bfloat16)));
                set_decfix_override(k == 0 ? 0 : kDecfixMoeTab);
                set_decfix_moe_tab_mask(15);   // the table variant of all 4 kernels
                const uint64_t n0 = decfix_launches(2);
                run(what, k, max_items);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CHECK(decfix_launches(2) == n0 + static_cast<uint64_t>(k));
            }
            if (fetch(a, d_o[0], stream) || fetch(b, d_o[1], stream)) return 1;
            if (std::memcmp(a.data(), b.data(), w2_n * sizeof(__nv_bfloat16)) != 0) {
                size_t bad = 0;
                for (size_t i = 0; i < w2_n; ++i) bad += (std::memcmp(&a[i], &b[i], 2) != 0);
                std::fprintf(stderr, "FAIL MoE scale tables: case %d %s rows %d items %d: %zu words differ\n", ci, kNames[what],
                             rows, h_icnt[0], bad);
                return 1;
            }
            // the reference wrote the outputs of all pairs (guards against an empty comparison)
            size_t untouched = 0;
            const size_t n_out = static_cast<size_t>(rows) * top_k * ((what & 1) ? C : M);
            for (size_t i = 0; i < n_out; ++i) {
                uint16_t w;
                std::memcpy(&w, &a[i], 2);
                untouched += (w == 0xA5A5u);
            }
            CHECK(untouched < n_out / 64);
            ++n_cmp;
        }
    }
    {
        // default selection: only NVFP4 W13 and NF3 W2 use the table
        set_decfix_moe_tab_mask(-1);
        set_decfix_override(kDecfixMoeTab);
        const int max_items = std::min(16 * top_k, E + (16 * top_k + 15) / 16);
        for (int what = 0; what < 4; ++what) {
            const uint64_t n0 = decfix_launches(2);
            run(what, 1, max_items);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(decfix_launches(2) == n0 + ((what == 0 || what == 3) ? 1u : 0u));
        }
    }
    set_decfix_override(-1);
    std::printf("[PASS] decfix MoE m16 per-item scale tables bit-identical to the per-group tables | NVFP4 + NF3, W13 + W2: %d "
                "comparisons, %d items, all non-NaN E4M3 scale bytes\n", n_cmp, n_items_total);

    if (bench) {
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        const int rows = 16, reps = 60;
        const int max_items = std::min(rows * top_k, E + (rows * top_k + 15) / 16);
        std::vector<int32_t> h_icnt(1);
        if (fetch(h_icnt, d_icnt, stream)) return 1;
        const double item_bytes[4] = {4478976.0 * 2 / 3, 4478976.0 / 3, 3234816.0 * 2 / 3, 3234816.0 / 3};
        for (int what = 0; what < 4; ++what) {
            for (int k = 0; k < 2; ++k) {
                set_decfix_override(k == 0 ? 0 : kDecfixMoeTab);
                set_decfix_moe_tab_mask(15);
                for (int i = 0; i < 10; ++i) run(what, 1, max_items);
                CUDA_CHECK(cudaEventRecord(e0, stream));
                for (int i = 0; i < reps; ++i) run(what, 1, max_items);
                CUDA_CHECK(cudaEventRecord(e1, stream));
                CUDA_CHECK(cudaEventSynchronize(e1));
                const double us = elapsed_us(e0, e1) / reps;
                std::printf("[BENCH] MoE %-9s m16, 16 rows, %d items: %s %7.1f us/launch (%.1f GB/s)\n", kNames[what], h_icnt[0],
                            k ? "item tables" : "reference  ", us, h_icnt[0] * item_bytes[what] / (us * 1e3));
            }
        }
        set_decfix_moe_tab_mask(-1);
        set_decfix_override(-1);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    set_moe2_override(-1);
    cudaFree(d_c13); cudaFree(d_s13); cudaFree(d_c2); cudaFree(d_s2); cudaFree(d_sc13); cudaFree(d_sc2);
    cudaFree(d_lo13); cudaFree(d_hi13); cudaFree(d_lo2); cudaFree(d_hi2); cudaFree(d_amax); cudaFree(d_outer); cudaFree(d_den);
    cudaFree(d_pick); cudaFree(d_items); cudaFree(d_members); cudaFree(d_icnt); cudaFree(d_x); cudaFree(d_act);
    for (int k = 0; k < 2; ++k) cudaFree(d_o[k]);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// moe2 kernels (perf/node-moe2: W2 stage and NF3 experts) against the m16 kernels that they replace
// ---------------------------------------------------------------------------------------------------------
int test_moe2(cudaStream_t stream) {
    Rng rng;
    rng.s = 0x2b7e151628aed2a6ULL;
    const int E = 20, top_k = 8, MF = 1152, CF = 2304, max_rows = 16;
    const size_t pairs_max = static_cast<size_t>(max_rows) * top_k;
    const size_t out_n = pairs_max * CF;
    auto any_e4m3 = [&]() -> uint8_t {   // every non-NaN E4M3 scale byte
        const uint8_t b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        return (b & 0x7fu) == 0x7fu ? static_cast<uint8_t>(b - 1u) : b;
    };
    // one weight set of the full shape (N = K = 2304) serves every (N, K) of the cases: they read a prefix
    const size_t wn = static_cast<size_t>(E) * CF * CF;
    std::vector<uint8_t> codes(wn / 2), sc_nv(wn / 16), sc_nf(wn / 32);
    std::vector<uint32_t> lo(wn / 16), hi(wn / 32);
    for (auto& b : codes) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& b : sc_nv) b = any_e4m3();
    for (auto& b : sc_nf) b = any_e4m3();
    for (auto& v : lo) v = rng.next_u32();
    for (auto& v : hi) v = rng.next_u32();
    std::vector<float> amax(E), outer(E);
    for (int e = 0; e < E; ++e) {
        amax[e] = 0.5f + 0.05f * e;
        outer[e] = 0.01f + 0.001f * e;
    }
    const std::vector<float> den = {16.0f};
    uint8_t *d_codes, *d_scnv, *d_scnf;
    uint32_t *d_lo, *d_hi;
    float *d_amax, *d_outer, *d_den;
    int32_t *d_pick, *d_items, *d_members, *d_icnt;
    __nv_bfloat16 *d_x, *d_o[2];
    if (upload(&d_codes, codes) || upload(&d_scnv, sc_nv) || upload(&d_scnf, sc_nf) || upload(&d_lo, lo) || upload(&d_hi, hi) ||
        upload(&d_amax, amax) || upload(&d_outer, outer) || upload(&d_den, den)) return 1;
    CUDA_CHECK(cudaMalloc(&d_pick, pairs_max * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_items, 3 * (E + pairs_max) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_members, pairs_max * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_icnt, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_x, out_n * sizeof(__nv_bfloat16)));
    for (int k = 0; k < 2; ++k) CUDA_CHECK(cudaMalloc(&d_o[k], out_n * sizeof(__nv_bfloat16)));
    {
        auto hx = rand_bf(rng, out_n, -0.5f, 0.5f);
        CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    }
    static const char* kNames[4] = {"NVFP4 W13", "NVFP4 W2", "NF3 W13", "NF3 W2"};
    static const int kBit[4] = {8, 1, 2, 4};
    // what: 0 NVFP4 W13, 1 NVFP4 W2, 2 NF3 W13, 3 NF3 W2. N outputs for each row or pair, K inputs.
    // mis: 1 = scales moved by 2 bytes (NVFP4) / lo2 by 8 bytes (NF3), 2 = hi1 by 4 bytes, 3 = NF3 scales by 1 byte
    auto run = [&](int what, int k, int max_items, int N, int K, int mis) {
        const uint8_t* snv = d_scnv + (mis == 1 ? 2 : 0);
        const uint32_t* plo = d_lo + (mis == 1 ? 2 : 0);
        const uint32_t* phi = d_hi + (mis == 2 ? 1 : 0);
        const uint8_t* snf = d_scnf + (mis == 3 ? 1 : 0);
        if (what == 0) launch_moe_nvfp4_w13_swiglu_m16(d_x, d_items, d_icnt, d_members, d_codes, snv, d_amax, d_den, d_o[k], max_items, top_k, N / 2, K, 4.0f, 25.0f, stream);
        else if (what == 1) launch_moe_nvfp4_w2_m16(d_x, d_items, d_icnt, d_members, d_codes, snv, d_amax, d_den, d_o[k], max_items, N, K, stream);
        else if (what == 2) launch_moe_nf3_w13_swiglu_m16(d_x, d_items, d_icnt, d_members, plo, phi, snf, d_outer, d_o[k], max_items, top_k, N / 2, K, 4.0f, 25.0f, stream);
        else launch_moe_nf3_w2_m16(d_x, d_items, d_icnt, d_members, plo, phi, snf, d_outer, d_o[k], max_items, N, K, stream);
    };
    std::vector<__nv_bfloat16> a(out_n), b(out_n);
    auto same_out = [&](int k, bool& same) -> int {
        if (fetch(a, d_o[0], stream) || fetch(b, d_o[k], stream)) return 1;
        same = std::memcmp(a.data(), b.data(), out_n * sizeof(__nv_bfloat16)) == 0;
        return 0;
    };

    // (N, K) of the stage: production shape, N tails (warps without columns, half a warp), short K (3 batches of 4
    // groups, or a batch of 8 plus a batch of 4 in the NVFP4 W13 kernel; one batch of 4 groups)
    struct Shape { int N, K; };
    const Shape shapes13[] = {{2 * MF, CF}, {2248, CF}, {2296, 384}, {2 * MF, 128}};
    const Shape shapes2[] = {{CF, MF}, {2248, MF}, {2296, 384}, {CF, 128}};
    int n_cmp = 0, n_items_total = 0;
    for (int ci = 0; ci < 22; ++ci) {
        // cases 0..15: items of exactly ci + 1 rows; 16..21: the planner on skewed routing with 16, 16, 9..16, 1..8 rows
        const int rows = ci < 16 ? max_rows : (ci < 18 ? 16 : (ci < 20 ? rng.next_int(9, 16) : rng.next_int(1, 8)));
        int n_items = 0;
        if (ci < 16) {
            const int r = ci + 1;
            n_items = std::min(E - 1, static_cast<int>(pairs_max) / r);
            std::vector<int32_t> items, members(pairs_max), ex(E - 1);
            for (int i = 0; i < E - 1; ++i) ex[i] = i;
            for (size_t i = 0; i < pairs_max; ++i) members[i] = static_cast<int32_t>(i);
            for (int i = E - 2; i > 0; --i) std::swap(ex[i], ex[rng.next_int(0, i)]);
            for (int i = static_cast<int>(pairs_max) - 1; i > 0; --i) std::swap(members[i], members[rng.next_int(0, i)]);
            for (int i = 0; i < n_items; ++i) {
                items.push_back(ex[i]);
                items.push_back(i * r);
                items.push_back(r);
            }
            CUDA_CHECK(cudaMemcpy(d_items, items.data(), items.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_members, members.data(), members.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_icnt, &n_items, sizeof(int32_t), cudaMemcpyHostToDevice));
        } else {
            const int hot = 2 + ci % 5;
            std::vector<int32_t> pick(pairs_max, 0);
            for (int r = 0; r < rows; ++r) {
                bool used[E] = {};
                for (int kk = 0; kk < top_k; ++kk) {
                    int e;
                    do {
                        e = (rng.next_u32() % 3u == 0u) ? rng.next_int(0, hot - 1) : rng.next_int(0, E - 2);
                    } while (used[e]);
                    used[e] = true;
                    pick[static_cast<size_t>(r) * top_k + kk] = e;
                }
            }
            CUDA_CHECK(cudaMemcpy(d_pick, pick.data(), pick.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            launch_moe_plan(d_pick, d_items, d_members, d_icnt, rows, top_k, E, 16, stream);
            std::vector<int32_t> h_icnt(1);
            if (fetch(h_icnt, d_icnt, stream)) return 1;
            n_items = h_icnt[0];
        }
        n_items_total += n_items;
        const int max_items = std::min(rows * top_k, E + (rows * top_k + 15) / 16);
        for (int what = 0; what < 4; ++what) {
            for (int si = 0; si < 4; ++si) {
                if (si > 0 && ci % 5 != what) continue;   // the other shapes on a part of the cases
                const Shape sh = (what & 1) ? shapes2[si] : shapes13[si];
                for (int k = 0; k < 2; ++k) CUDA_CHECK(cudaMemset(d_o[k], 0xA5, out_n * sizeof(__nv_bfloat16)));
                set_moe2_override(0);   // 0: the m16 kernel; 1: the moe2 kernel
                const uint64_t n0 = moe2_launches();
                run(what, 0, max_items, sh.N, sh.K, 0);
                CHECK(moe2_launches() == n0);
                set_moe2_override(kBit[what]);
                run(what, 1, max_items, sh.N, sh.K, 0);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CHECK(moe2_launches() == n0 + 1);
                bool same = false;
                if (same_out(1, same)) return 1;
                if (!same) {
                    size_t bad = 0;
                    for (size_t i = 0; i < out_n; ++i) bad += (std::memcmp(&a[i], &b[i], 2) != 0);
                    std::fprintf(stderr, "FAIL moe2: case %d %s N %d K %d items %d: %zu words differ\n", ci, kNames[what], sh.N, sh.K,
                                 n_items, bad);
                    return 1;
                }
                ++n_cmp;
                if (ci < 16) {   // the reference wrote the outputs of the pairs of the plan
                    size_t untouched = 0;
                    const size_t n_out = static_cast<size_t>(n_items) * (ci + 1) * ((what & 1) ? sh.N : sh.N / 2);
                    for (size_t i = 0; i < out_n; ++i) {
                        uint16_t w;
                        std::memcpy(&w, &a[i], 2);
                        untouched += (w == 0xA5A5u);
                    }
                    CHECK(out_n - untouched > n_out - n_out / 64);
                }
            }
        }
    }
    // selection: bits, master switch, shapes and alignments that the wide loads do not take
    {
        const int max_items = std::min(16 * top_k, E + (16 * top_k + 15) / 16);
        for (int what = 0; what < 4; ++what) {
            const Shape sh = (what & 1) ? shapes2[0] : shapes13[0];
            set_moe2_override(15 & ~kBit[what]);   // every bit but its own: the m16 kernel
            uint64_t n0 = moe2_launches();
            run(what, 0, max_items, sh.N, sh.K, 0);
            CHECK(moe2_launches() == n0);
            set_moe2_override(15);
            set_reference_kernels_override(1);   // master switch
            run(what, 1, max_items, sh.N, sh.K, 0);
            set_reference_kernels_override(-1);
            CHECK(moe2_launches() == n0);
            run(what, 1, max_items, sh.N, 1120, 0);   // K not a multiple of 128: the m16 kernel
            CHECK(moe2_launches() == n0);
            // weight planes without the alignment of the wide loads: the m16 kernel
            for (int mis = 1; mis <= ((what < 2) ? 1 : 3); ++mis) {
                run(what, 1, max_items, sh.N, sh.K, mis);
                CHECK(moe2_launches() == n0);
            }
            run(what, 1, max_items, sh.N, sh.K, 0);
            CHECK(moe2_launches() == n0 + 1);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));
            // default selection (no INK4060_MOE2 in the environment of the test): all but NVFP4 W13
            set_moe2_override(-1);
            n0 = moe2_launches();
            run(what, 1, max_items, sh.N, sh.K, 0);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(moe2_launches() == n0 + ((what == 0) ? 0u : 1u));
        }
    }
    set_moe2_override(-1);
    std::printf("[PASS] moe2 kernels bit-identical to the m16 kernels | NVFP4 + NF3, W13 + W2, items of 1..16 rows, N tails, "
                "short K: %d comparisons, %d items, all non-NaN E4M3 scale bytes | selection, master switch, fallbacks\n",
                n_cmp, n_items_total);
    cudaFree(d_codes); cudaFree(d_scnv); cudaFree(d_scnf); cudaFree(d_lo); cudaFree(d_hi); cudaFree(d_amax); cudaFree(d_outer);
    cudaFree(d_den); cudaFree(d_pick); cudaFree(d_items); cudaFree(d_members); cudaFree(d_icnt); cudaFree(d_x);
    for (int k = 0; k < 2; ++k) cudaFree(d_o[k]);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") bench = true;
    }
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    if (test_local_attention(stream, bench) != 0) return 1;
    if (test_local_special(stream) != 0) return 1;
    if (test_kv_multi(stream) != 0) return 1;
    if (test_moe_scale_tables(stream, bench) != 0) return 1;
    if (test_moe2(stream) != 0) return 1;
    cudaStreamDestroy(stream);
    std::printf("ALL DECFIX TESTS PASSED\n");
    return 0;
}
