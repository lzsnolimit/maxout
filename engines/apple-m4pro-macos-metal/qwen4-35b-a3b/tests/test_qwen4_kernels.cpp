#include "cache/metal_backend.hpp"
#include "cache/qwen4_kv_pool.hpp"
#include "core/qwen4_config.hpp"
#include "core/qwen4_hlo_config.hpp"
#include "core/sampling.hpp"
#include "core/spec_draft.hpp"
#include "engine/qwen4_ops.hpp"
#include "engine/qwen4_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace qwen4;

namespace {

int g_failures = 0;

void check_close(const char* name, const std::vector<float>& got, const std::vector<float>& ref, float tol) {
    float max_err = 0.0f;
    size_t worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        float e = std::fabs(got[i] - ref[i]);
        if (e > max_err) {
            max_err = e;
            worst = i;
        }
    }
    if (max_err > tol || std::isnan(max_err)) {
        std::fprintf(stderr, "[FAIL] %s: max_err=%.6f > tol=%.6f (idx=%zu got=%.6f ref=%.6f)\n",
                     name, max_err, tol, worst, got[worst], ref[worst]);
        ++g_failures;
    } else {
        std::printf("[PASS] %s: max_err=%.6f <= %.6f\n", name, max_err, tol);
    }
}

void test_affine_linear(int bits, int group_size, int M, int N, int K) {
    std::mt19937 rng(42 + bits * 100 + M * 7);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int packed_k = (K * bits) / 32;
    const int groups = K / group_size;

    auto* x_dev = static_cast<bf16_t*>(metal_alloc_shared(static_cast<size_t>(M) * K * sizeof(bf16_t)));
    auto* w_dev = static_cast<uint32_t*>(metal_alloc_shared(static_cast<size_t>(N) * packed_k * sizeof(uint32_t)));
    auto* s_dev = static_cast<bf16_t*>(metal_alloc_shared(static_cast<size_t>(N) * groups * sizeof(bf16_t)));
    auto* b_dev = static_cast<bf16_t*>(metal_alloc_shared(static_cast<size_t>(N) * groups * sizeof(bf16_t)));
    auto* y_f32 = static_cast<float*>(metal_alloc_shared(static_cast<size_t>(M) * N * sizeof(float)));

    std::vector<float> x_ref(static_cast<size_t>(M) * K);
    for (int i = 0; i < M * K; ++i) {
        x_dev[i] = f32_to_bf16(dist(rng));
        x_ref[i] = bf16_to_f32(x_dev[i]);
    }

    std::vector<float> w_ref(static_cast<size_t>(N) * K);
    std::memset(w_dev, 0, static_cast<size_t>(N) * packed_k * sizeof(uint32_t));
    const uint32_t qmax = (1u << bits) - 1u;

    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < groups; ++g) {
            bf16_t sb = f32_to_bf16(0.02f + 0.01f * std::fabs(dist(rng)));
            bf16_t bb = f32_to_bf16(-0.1f * dist(rng));
            s_dev[n * groups + g] = sb;
            b_dev[n * groups + g] = bb;
            float sc = bf16_to_f32(sb);
            float bi = bf16_to_f32(bb);
            for (int i = 0; i < group_size; ++i) {
                int k = g * group_size + i;
                uint32_t q = rng() & qmax;
                w_ref[static_cast<size_t>(n) * K + k] = static_cast<float>(q) * sc + bi;
                int bit_pos = k * bits;
                int u_idx = bit_pos >> 5;
                int bit_off = bit_pos & 31;
                w_dev[static_cast<size_t>(n) * packed_k + u_idx] |= (q << bit_off);
                if (bit_off + bits > 32) {
                    w_dev[static_cast<size_t>(n) * packed_k + u_idx + 1] |= (q >> (32 - bit_off));
                }
            }
        }
    }

    QuantLinear ql{};
    ql.weight = w_dev;
    ql.scales = s_dev;
    ql.biases = b_dev;
    ql.E = 1;
    ql.N = N;
    ql.K = K;
    ql.bits = bits;
    ql.group_size = group_size;
    ql.packed_k_u32 = packed_k;
    ql.groups_per_row = groups;

    metal_begin_step_batch();
    op_linear(nullptr, y_f32, x_dev, ql, M, true);
    metal_end_step_batch();
    std::string err;
    if (!metal_sync(&err)) {
        std::fprintf(stderr, "[FAIL] metal_sync: %s\n", err.c_str());
        ++g_failures;
    }

    std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(x_ref[static_cast<size_t>(m) * K + k]) *
                       static_cast<double>(w_ref[static_cast<size_t>(n) * K + k]);
            }
            ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
    std::vector<float> got(y_f32, y_f32 + static_cast<size_t>(M) * N);
    char label[128];
    std::snprintf(label, sizeof(label), "affine_linear_q%d_g%d_M%d_N%d_K%d", bits, group_size, M, N, K);
    // MMA uses fp16 dequant tile so tol is ~0.08; GEMV accumulates in fp32 so tol is ~2e-3.
    const bool uses_mma = (M >= 9) ||
                          (!HloConfig::get().ref_mode && M >= 7 && N >= 1024 && (bits == 8 || bits == 6));
    check_close(label, got, ref, uses_mma ? 0.08f : 2e-3f);

    metal_free_shared(x_dev);
    metal_free_shared(w_dev);
    metal_free_shared(s_dev);
    metal_free_shared(b_dev);
    metal_free_shared(y_f32);
}

void test_gdn_recurrence() {
    const int T = 4, Hk = 16, Dk = 128, Hv = 32, Dv = 128;
    const int C = 2 * Hk * Dk + Hv * Dv;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

    auto* conv = static_cast<bf16_t*>(metal_alloc_shared(static_cast<size_t>(T) * C * sizeof(bf16_t)));
    auto* g_dev = static_cast<float*>(metal_alloc_shared(static_cast<size_t>(T) * Hv * sizeof(float)));
    auto* b_dev = static_cast<float*>(metal_alloc_shared(static_cast<size_t>(T) * Hv * sizeof(float)));
    auto* st_dev = static_cast<float*>(metal_alloc_shared(static_cast<size_t>(Hv) * Dv * Dk * sizeof(float)));
    auto* y_dev = static_cast<bf16_t*>(metal_alloc_shared(static_cast<size_t>(T) * Hv * Dv * sizeof(bf16_t)));

    for (int i = 0; i < T * C; ++i) conv[i] = f32_to_bf16(dist(rng));
    for (int i = 0; i < T * Hv; ++i) {
        g_dev[i] = 0.85f + 0.1f * std::fabs(dist(rng));
        b_dev[i] = 0.3f + 0.2f * std::fabs(dist(rng));
    }
    std::vector<float> st_ref(static_cast<size_t>(Hv) * Dv * Dk);
    for (size_t i = 0; i < st_ref.size(); ++i) {
        st_ref[i] = dist(rng) * 0.1f;
        st_dev[i] = st_ref[i];
    }

    metal_begin_step_batch();
    op_gdn_recurrence(y_dev, st_dev, conv, g_dev, b_dev, T, Hk, Dk, Hv, Dv);
    metal_end_step_batch();
    (void)metal_sync(nullptr);

    std::vector<float> y_ref(static_cast<size_t>(T) * Hv * Dv, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int hv = 0; hv < Hv; ++hv) {
            int hk = hv / (Hv / Hk);
            const bf16_t* row = conv + static_cast<size_t>(t) * C;
            const bf16_t* qp = row + hk * Dk;
            const bf16_t* kp = row + Hk * Dk + hk * Dk;
            const bf16_t* vp = row + 2 * Hk * Dk + hv * Dv;
            float gt = g_dev[t * Hv + hv];
            float bt = b_dev[t * Hv + hv];
            for (int dv = 0; dv < Dv; ++dv) {
                float* sp = st_ref.data() + (static_cast<size_t>(hv) * Dv + dv) * Dk;
                float kv_mem = 0.0f;
                for (int dk = 0; dk < Dk; ++dk) {
                    sp[dk] *= gt;
                    kv_mem += sp[dk] * bf16_to_f32(kp[dk]);
                }
                float delta = (bf16_to_f32(vp[dv]) - kv_mem) * bt;
                float out = 0.0f;
                for (int dk = 0; dk < Dk; ++dk) {
                    sp[dk] += bf16_to_f32(kp[dk]) * delta;
                    out += sp[dk] * bf16_to_f32(qp[dk]);
                }
                y_ref[static_cast<size_t>(t) * Hv * Dv + hv * Dv + dv] = out;
            }
        }
    }

    std::vector<float> y_got(static_cast<size_t>(T) * Hv * Dv);
    for (size_t i = 0; i < y_got.size(); ++i) y_got[i] = bf16_to_f32(y_dev[i]);
    check_close("gdn_recurrence_y", y_got, y_ref, 5e-3f);
    std::vector<float> st_got(st_dev, st_dev + st_ref.size());
    check_close("gdn_recurrence_state", st_got, st_ref, 1e-4f);

    metal_free_shared(conv);
    metal_free_shared(g_dev);
    metal_free_shared(b_dev);
    metal_free_shared(st_dev);
    metal_free_shared(y_dev);
}

void test_qsa_indexer_radix_topk() {
    const int T = 2, max_blocks = 1200, block_topk = 512, compress_ratio = 4;
    const int idx_q_heads = 4, idx_head_dim = 128;
    const int pos_offset = max_blocks * compress_ratio - T;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    auto* iq = static_cast<bf16_t*>(metal_alloc_shared(static_cast<size_t>(T) * idx_q_heads * idx_head_dim * sizeof(bf16_t)));
    auto* pk = static_cast<bf16_t*>(metal_alloc_shared(static_cast<size_t>(max_blocks) * idx_head_dim * sizeof(bf16_t)));
    auto* sc = static_cast<float*>(metal_alloc_shared(static_cast<size_t>(T) * max_blocks * sizeof(float)));
    auto* sel = static_cast<int32_t*>(metal_alloc_shared(static_cast<size_t>(T) * block_topk * sizeof(int32_t)));

    for (int i = 0; i < T * idx_q_heads * idx_head_dim; ++i) iq[i] = f32_to_bf16(dist(rng));
    for (int i = 0; i < max_blocks * idx_head_dim; ++i) pk[i] = f32_to_bf16(dist(rng));

    metal_begin_step_batch();
    op_qsa_indexer_select(sel, sc, iq, pk, T, pos_offset, max_blocks, idx_q_heads, idx_head_dim, compress_ratio, block_topk);
    metal_end_step_batch();
    (void)metal_sync(nullptr);

    // CPU reference for row 0
    const int valid0 = (pos_offset + 1) / compress_ratio;
    std::vector<std::pair<float, int>> cpu_sc(valid0);
    for (int b = 0; b < valid0; ++b) {
        float tot = 0.0f;
        for (int h = 0; h < idx_q_heads; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < idx_head_dim; ++d) {
                dot += bf16_to_f32(iq[h * idx_head_dim + d]) * bf16_to_f32(pk[b * idx_head_dim + d]);
            }
            tot += std::max(dot, 0.0f);
        }
        cpu_sc[b] = {tot / std::sqrt(static_cast<float>(idx_head_dim)), b};
    }
    std::stable_sort(cpu_sc.begin(), cpu_sc.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    std::vector<int> ref_sel;
    for (int i = valid0 - block_topk; i < valid0; ++i) ref_sel.push_back(cpu_sc[i].second);
    std::sort(ref_sel.begin(), ref_sel.end());

    int mismatches = 0;
    for (int i = 0; i < block_topk; ++i) {
        if (sel[i] != ref_sel[i]) ++mismatches;
    }
    if (mismatches > 1) {
        std::fprintf(stderr, "[FAIL] qsa_indexer_radix_topk: %d / %d mismatches\n", mismatches, block_topk);
        ++g_failures;
    } else {
        std::printf("[PASS] qsa_indexer_radix_topk: %d / %d mismatches\n", mismatches, block_topk);
    }

    metal_free_shared(iq);
    metal_free_shared(pk);
    metal_free_shared(sc);
    metal_free_shared(sel);
}

void test_moe_router_and_grouped() {
    const int M = 16, E = 256, top_k = 8, inter = 512, hidden = 2048, bits = 4, gs = 64;
    const int pk_h = (hidden * bits) / 32;
    const int g_h = hidden / gs;
    const int pk_i = (inter * bits) / 32;
    const int g_i = inter / gs;
    const int total_pairs = M * top_k;
    const int max_tiles = std::min(total_pairs, E + (total_pairs + 31) / 32);

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> sdist(0.01f, 0.04f);

    float* logits = static_cast<float*>(metal_alloc_shared(size_t(M) * E * sizeof(float)));
    int32_t* topk_ids = static_cast<int32_t*>(metal_alloc_shared(size_t(total_pairs) * sizeof(int32_t)));
    float* topk_w = static_cast<float*>(metal_alloc_shared(size_t(total_pairs) * sizeof(float)));
    for (int i = 0; i < M * E; ++i) logits[i] = dist(rng);

    metal_begin_step_batch();
    op_moe_router_topk(topk_ids, topk_w, logits, M, E, top_k, true);
    metal_end_step_batch();
    (void)metal_sync(nullptr);

    // Verify router topk against CPU reference
    int router_mismatch = 0;
    for (int m = 0; m < M; ++m) {
        std::vector<float> p(E);
        float mx = -1e30f;
        for (int e = 0; e < E; ++e) mx = std::max(mx, logits[m * E + e]);
        float s = 0.0f;
        for (int e = 0; e < E; ++e) { p[e] = std::exp(logits[m * E + e] - mx); s += p[e]; }
        for (int e = 0; e < E; ++e) p[e] /= s;
        std::vector<int> idx(E);
        for (int e = 0; e < E; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                          [&](int a, int b) { return p[a] > p[b] || (p[a] == p[b] && a < b); });
        float ws = 0.0f;
        for (int k = 0; k < top_k; ++k) ws += p[idx[k]];
        for (int k = 0; k < top_k; ++k) {
            if (topk_ids[m * top_k + k] != idx[k] || std::fabs(topk_w[m * top_k + k] - p[idx[k]] / ws) > 1e-4f) {
                ++router_mismatch;
            }
        }
    }
    if (router_mismatch == 0) {
        std::printf("[PASS] moe_router_topk_M16_E256: 0 mismatches\n");
    } else {
        std::printf("[FAIL] moe_router_topk_M16_E256: %d mismatches\n", router_mismatch);
        ++g_failures;
    }

    // Allocate tiny dummy MoE weights (only 16 unique experts populated for speed, mask topk_ids % 16)
    const int E_test = 16;
    for (int i = 0; i < total_pairs; ++i) topk_ids[i] = topk_ids[i] % E_test;
    bf16_t* x = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * hidden * sizeof(bf16_t)));
    for (int i = 0; i < M * hidden; ++i) x[i] = f32_to_bf16(dist(rng) * 0.25f);

    uint32_t* gw = static_cast<uint32_t*>(metal_alloc_shared(size_t(E_test) * inter * pk_h * sizeof(uint32_t)));
    bf16_t* gs_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(E_test) * inter * g_h * sizeof(bf16_t)));
    bf16_t* gb_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(E_test) * inter * g_h * sizeof(bf16_t)));
    uint32_t* uw = static_cast<uint32_t*>(metal_alloc_shared(size_t(E_test) * inter * pk_h * sizeof(uint32_t)));
    bf16_t* us_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(E_test) * inter * g_h * sizeof(bf16_t)));
    bf16_t* ub_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(E_test) * inter * g_h * sizeof(bf16_t)));
    uint32_t* dw = static_cast<uint32_t*>(metal_alloc_shared(size_t(E_test) * hidden * pk_i * sizeof(uint32_t)));
    bf16_t* ds_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(E_test) * hidden * g_i * sizeof(bf16_t)));
    bf16_t* db_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(E_test) * hidden * g_i * sizeof(bf16_t)));

    for (size_t i = 0; i < size_t(E_test) * inter * pk_h; ++i) { gw[i] = rng(); uw[i] = rng(); }
    for (size_t i = 0; i < size_t(E_test) * inter * g_h; ++i) {
        float sc = sdist(rng);
        gs_b[i] = f32_to_bf16(sc); gb_b[i] = f32_to_bf16(-7.5f * sc);
        us_b[i] = f32_to_bf16(sc); ub_b[i] = f32_to_bf16(-7.5f * sc);
    }
    for (size_t i = 0; i < size_t(E_test) * hidden * pk_i; ++i) dw[i] = rng();
    for (size_t i = 0; i < size_t(E_test) * hidden * g_i; ++i) {
        float sc = sdist(rng);
        ds_b[i] = f32_to_bf16(sc); db_b[i] = f32_to_bf16(-7.5f * sc);
    }

    QuantLinear ql_g{gw, gs_b, gb_b, nullptr, E_test, inter, hidden, bits, gs, pk_h, g_h};
    QuantLinear ql_u{uw, us_b, ub_b, nullptr, E_test, inter, hidden, bits, gs, pk_h, g_h};
    QuantLinear ql_d{dw, ds_b, db_b, nullptr, E_test, hidden, inter, bits, gs, pk_i, g_i};

    bf16_t* sh_out = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * hidden * sizeof(bf16_t)));
    bf16_t* sh_gate = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * sizeof(bf16_t)));
    for (int i = 0; i < M * hidden; ++i) sh_out[i] = f32_to_bf16(0.05f);
    for (int i = 0; i < M; ++i) sh_gate[i] = f32_to_bf16(0.1f);

    bf16_t* out_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * hidden * sizeof(bf16_t)));
    bf16_t* out_grp = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * hidden * sizeof(bf16_t)));
    bf16_t* inter_sc = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_pairs) * inter * sizeof(bf16_t)));
    bf16_t* down_sc = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_pairs) * hidden * sizeof(bf16_t)));
    int32_t* sp = static_cast<int32_t*>(metal_alloc_shared(size_t(total_pairs) * sizeof(int32_t)));
    int32_t* eo = static_cast<int32_t*>(metal_alloc_shared(size_t(E_test + 1) * sizeof(int32_t)));
    int32_t* tm = static_cast<int32_t*>(metal_alloc_shared(size_t(max_tiles) * 3 * sizeof(int32_t)));
    int32_t* tc = static_cast<int32_t*>(metal_alloc_shared(sizeof(int32_t)));

    metal_begin_step_batch();
    op_moe_gate_up_swiglu(inter_sc, x, topk_ids, ql_g, ql_u, M, top_k);
    op_moe_down_combine(out_ref, inter_sc, topk_ids, topk_w, ql_d, sh_out, sh_gate, M, top_k);
    metal_end_step_batch();
    (void)metal_sync(nullptr);

    metal_begin_step_batch();
    op_moe_prefill_grouped(out_grp, inter_sc, down_sc, sp, eo, tm, tc,
                           x, topk_ids, topk_w, ql_g, ql_u, ql_d, sh_out, sh_gate, M, E_test, top_k);
    metal_end_step_batch();
    (void)metal_sync(nullptr);

    std::vector<float> got_v(M * hidden), ref_v(M * hidden);
    for (int i = 0; i < M * hidden; ++i) {
        got_v[i] = bf16_to_f32(out_grp[i]);
        ref_v[i] = bf16_to_f32(out_ref[i]);
    }
    check_close("moe_prefill_grouped_vs_decode", got_v, ref_v, 0.08f);

    // Also verify M=4 and M=6 expert-coalesced grouped decode paths against ungrouped decode!
    for (int Md : {4, 6}) {
        metal_begin_step_batch();
        op_moe_gate_up_swiglu(inter_sc, x, topk_ids, ql_g, ql_u, Md, top_k);
        op_moe_down_combine(out_ref, inter_sc, topk_ids, topk_w, ql_d, sh_out, sh_gate, Md, top_k);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        metal_begin_step_batch();
        op_moe_prefill_grouped(out_grp, inter_sc, down_sc, sp, eo, tm, tc,
                               x, topk_ids, topk_w, ql_g, ql_u, ql_d, sh_out, sh_gate, Md, E_test, top_k);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        std::vector<float> gd(Md * hidden), rd(Md * hidden);
        for (int i = 0; i < Md * hidden; ++i) {
            gd[i] = bf16_to_f32(out_grp[i]);
            rd[i] = bf16_to_f32(out_ref[i]);
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "moe_grouped_decode_M%d_vs_ref", Md);
        check_close(lbl, gd, rd, 0.002f);
    }

    metal_free_shared(logits); metal_free_shared(topk_ids); metal_free_shared(topk_w);
    metal_free_shared(x); metal_free_shared(gw); metal_free_shared(gs_b); metal_free_shared(gb_b);
    metal_free_shared(uw); metal_free_shared(us_b); metal_free_shared(ub_b);
    metal_free_shared(dw); metal_free_shared(ds_b); metal_free_shared(db_b);
    metal_free_shared(sh_out); metal_free_shared(sh_gate);
    metal_free_shared(out_ref); metal_free_shared(out_grp);
    metal_free_shared(inter_sc); metal_free_shared(down_sc);
    metal_free_shared(sp); metal_free_shared(eo); metal_free_shared(tm); metal_free_shared(tc);
}

void test_argmax_2stage() {
    const int M = 4, V = 248320;
    float* logits = static_cast<float*>(metal_alloc_shared(size_t(M) * V * sizeof(float)));
    int32_t* out_ids = static_cast<int32_t*>(metal_alloc_shared(size_t(M) * sizeof(int32_t)));
    float* pv = static_cast<float*>(metal_alloc_shared(size_t(M) * 64 * sizeof(float)));
    int32_t* pi = static_cast<int32_t*>(metal_alloc_shared(size_t(M) * 64 * sizeof(int32_t)));
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    for (int i = 0; i < M * V; ++i) logits[i] = dist(rng);
    int expected[4] = {17, 123456, 248319, 65535};
    for (int m = 0; m < M; ++m) logits[m * V + expected[m]] = 12.5f;

    metal_begin_step_batch();
    op_argmax(out_ids, pv, pi, logits, M, V);
    metal_end_step_batch();
    (void)metal_sync(nullptr);

    int bad = 0;
    for (int m = 0; m < M; ++m) if (out_ids[m] != expected[m]) ++bad;
    if (bad == 0) std::printf("[PASS] argmax_2stage_M4_V248320\n");
    else { std::printf("[FAIL] argmax_2stage_M4_V248320 (%d bad)\n", bad); ++g_failures; }

    metal_free_shared(logits); metal_free_shared(out_ids);
    metal_free_shared(pv); metal_free_shared(pi);
}

void bench_mma_and_moe() {
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const int M = 512, N = 4096, K = 2048, bits = 8, gs = 64;
    const int pk = (K * bits) / 32, ng = K / gs;
    bf16_t* x = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * K * sizeof(bf16_t)));
    bf16_t* y = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * N * sizeof(bf16_t)));
    uint32_t* w = static_cast<uint32_t*>(metal_alloc_shared(size_t(N) * pk * sizeof(uint32_t)));
    bf16_t* sc = static_cast<bf16_t*>(metal_alloc_shared(size_t(N) * ng * sizeof(bf16_t)));
    bf16_t* bi = static_cast<bf16_t*>(metal_alloc_shared(size_t(N) * ng * sizeof(bf16_t)));
    std::memset(x, 0, size_t(M) * K * sizeof(bf16_t));
    std::memset(w, 0, size_t(N) * pk * sizeof(uint32_t));
    std::memset(sc, 0, size_t(N) * ng * sizeof(bf16_t));
    std::memset(bi, 0, size_t(N) * ng * sizeof(bf16_t));
    QuantLinear ql{w, sc, bi, nullptr, 1, N, K, bits, gs, pk, ng};

    for (int it = 0; it < 3; ++it) {
        metal_begin_step_batch();
        op_linear(y, nullptr, x, ql, M, false);
        metal_end_step_batch();
        (void)metal_sync(nullptr);
    }
    double t0 = now_ms();
    metal_begin_step_batch();
    for (int it = 0; it < 20; ++it) {
        op_linear(y, nullptr, x, ql, M, false);
    }
    metal_end_step_batch();
    (void)metal_sync(nullptr);
    double dt = (now_ms() - t0) / 20.0;
    double tflops = (2.0 * M * N * K) / (dt * 1e9);
    std::printf("[BENCH] affine_gemm_mma (M=%d, N=%d, K=%d, q8): %.3f ms (%.2f TFLOP/s)\n", M, N, K, dt, tflops);

    // Bench MoE grouped MMA M=512, E=256 (reuse 16 experts via modulo to save alloc), top_k=8
    const int E = 32, top_k = 8, inter = 512, hidden = 2048;
    const int pk_h = (hidden * 4) / 32, g_h = hidden / 64;
    const int pk_i = (inter * 4) / 32, g_i = inter / 64;
    const int total_pairs = M * top_k;
    const int max_tiles = E + (total_pairs + 15) / 16;
    uint32_t* gw = static_cast<uint32_t*>(metal_alloc_shared(size_t(E) * inter * pk_h * sizeof(uint32_t)));
    bf16_t* gs_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(E) * inter * g_h * sizeof(bf16_t)));
    bf16_t* gb_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(E) * inter * g_h * sizeof(bf16_t)));
    uint32_t* uw = static_cast<uint32_t*>(metal_alloc_shared(size_t(E) * inter * pk_h * sizeof(uint32_t)));
    bf16_t* us_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(E) * inter * g_h * sizeof(bf16_t)));
    bf16_t* ub_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(E) * inter * g_h * sizeof(bf16_t)));
    uint32_t* dw = static_cast<uint32_t*>(metal_alloc_shared(size_t(E) * hidden * pk_i * sizeof(uint32_t)));
    bf16_t* ds_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(E) * hidden * g_i * sizeof(bf16_t)));
    bf16_t* db_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(E) * hidden * g_i * sizeof(bf16_t)));
    int32_t* topk_ids = static_cast<int32_t*>(metal_alloc_shared(size_t(total_pairs) * sizeof(int32_t)));
    float* topk_w = static_cast<float*>(metal_alloc_shared(size_t(total_pairs) * sizeof(float)));
    for (int i = 0; i < total_pairs; ++i) { topk_ids[i] = i % E; topk_w[i] = 0.125f; }
    bf16_t* inter_sc = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_pairs) * inter * sizeof(bf16_t)));
    bf16_t* down_sc = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_pairs) * hidden * sizeof(bf16_t)));
    bf16_t* sh_out = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * hidden * sizeof(bf16_t)));
    bf16_t* sh_gate = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * sizeof(bf16_t)));
    int32_t* sp = static_cast<int32_t*>(metal_alloc_shared(size_t(total_pairs) * sizeof(int32_t)));
    int32_t* eo = static_cast<int32_t*>(metal_alloc_shared(size_t(E + 1) * sizeof(int32_t)));
    int32_t* tm = static_cast<int32_t*>(metal_alloc_shared(size_t(max_tiles) * 3 * sizeof(int32_t)));
    int32_t* tc = static_cast<int32_t*>(metal_alloc_shared(sizeof(int32_t)));
    QuantLinear ql_g{gw, gs_b, gb_b, nullptr, E, inter, hidden, 4, 64, pk_h, g_h};
    QuantLinear ql_u{uw, us_b, ub_b, nullptr, E, inter, hidden, 4, 64, pk_h, g_h};
    QuantLinear ql_d{dw, ds_b, db_b, nullptr, E, hidden, inter, 4, 64, pk_i, g_i};

    for (int it = 0; it < 2; ++it) {
        metal_begin_step_batch();
        op_moe_prefill_grouped(y, inter_sc, down_sc, sp, eo, tm, tc, x, topk_ids, topk_w,
                               ql_g, ql_u, ql_d, sh_out, sh_gate, M, E, top_k);
        metal_end_step_batch();
        (void)metal_sync(nullptr);
    }
    t0 = now_ms();
    metal_begin_step_batch();
    for (int it = 0; it < 10; ++it) {
        op_moe_prefill_grouped(y, inter_sc, down_sc, sp, eo, tm, tc, x, topk_ids, topk_w,
                               ql_g, ql_u, ql_d, sh_out, sh_gate, M, E, top_k);
    }
    metal_end_step_batch();
    (void)metal_sync(nullptr);
    double dt_moe = (now_ms() - t0) / 10.0;
    double moe_tflops = (3.0 * 2.0 * total_pairs * inter * hidden) / (dt_moe * 1e9);
    std::printf("[BENCH] moe_grouped_mma (M=%d, pairs=%d): %.3f ms (%.2f TFLOP/s, x40=%.1f ms)\n",
                M, total_pairs, dt_moe, moe_tflops, dt_moe * 40.0);

    metal_free_shared(x); metal_free_shared(y); metal_free_shared(w); metal_free_shared(sc); metal_free_shared(bi);
    metal_free_shared(gw); metal_free_shared(gs_b); metal_free_shared(gb_b);
    metal_free_shared(uw); metal_free_shared(us_b); metal_free_shared(ub_b);
    metal_free_shared(dw); metal_free_shared(ds_b); metal_free_shared(db_b);
    metal_free_shared(topk_ids); metal_free_shared(topk_w);
    metal_free_shared(inter_sc); metal_free_shared(down_sc); metal_free_shared(sh_out); metal_free_shared(sh_gate);
    metal_free_shared(sp); metal_free_shared(eo); metal_free_shared(tm); metal_free_shared(tc);
}

void test_kv_pool_and_prefix_cache(bool test_500k) {
    Qwen4Config cfg;
    Qwen4KvPool pool;
    std::string err;
    const int cap = test_500k ? 500000 : 4096;
    if (!pool.init(cfg, cap, &err)) {
        std::fprintf(stderr, "[FAIL] kv_pool_init(%d): %s\n", cap, err.c_str());
        ++g_failures;
        return;
    }
    const int expected_pages = (cap + Qwen4KvPool::kPageTokens - 1) / Qwen4KvPool::kPageTokens;
    if (pool.num_pages != expected_pages || pool.capacity_tokens() < cap) {
        std::fprintf(stderr, "[FAIL] kv_pool geometry: pages=%d want=%d cap=%d\n",
                     pool.num_pages, expected_pages, pool.capacity_tokens());
        ++g_failures;
        return;
    }
    std::printf("[PASS] kv_pool_init(%d): pages=%d cap=%d tokens total=%.3f GiB\n",
                cap, pool.num_pages, pool.capacity_tokens(),
                static_cast<double>(pool.total_bytes) / (1024.0 * 1024.0 * 1024.0));

    // Alloc + retain + CoW copy + release accounting
    std::vector<int32_t> p1;
    if (!pool.alloc_pages(4, p1) || pool.used_page_count() != 4) {
        std::fprintf(stderr, "[FAIL] kv_pool alloc_pages\n");
        ++g_failures;
        return;
    }
    // Stamp sentinel into p1[3] across all QSA layers and verify CoW copy_page_sync
    const size_t kv_pe = pool.kv_page_elems();
    const size_t pk_pe = pool.pk_page_elems();
    for (int l = 0; l < pool.num_qsa_layers; ++l) {
        pool.k_layers[l][static_cast<size_t>(p1[3]) * kv_pe + 7] = f32_to_bf16(3.5f + l);
        pool.v_layers[l][static_cast<size_t>(p1[3]) * kv_pe + 11] = f32_to_bf16(-2.25f - l);
        pool.pk_layers[l][static_cast<size_t>(p1[3]) * pk_pe + 5] = f32_to_bf16(1.75f + l);
    }
    pool.retain_pages(p1);
    if (pool.ref_count(p1[3]) != 2) {
        std::fprintf(stderr, "[FAIL] kv_pool retain_pages ref_count=%u\n", pool.ref_count(p1[3]));
        ++g_failures;
        return;
    }
    std::vector<int32_t> fresh;
    pool.alloc_pages(1, fresh);
    if (!pool.copy_page_sync(fresh[0], p1[3], &err)) {
        std::fprintf(stderr, "[FAIL] kv_pool copy_page_sync: %s\n", err.c_str());
        ++g_failures;
        return;
    }
    for (int l = 0; l < pool.num_qsa_layers; ++l) {
        if (pool.k_layers[l][static_cast<size_t>(fresh[0]) * kv_pe + 7] != f32_to_bf16(3.5f + l) ||
            pool.v_layers[l][static_cast<size_t>(fresh[0]) * kv_pe + 11] != f32_to_bf16(-2.25f - l) ||
            pool.pk_layers[l][static_cast<size_t>(fresh[0]) * pk_pe + 5] != f32_to_bf16(1.75f + l)) {
            std::fprintf(stderr, "[FAIL] kv_pool copy_page_sync data mismatch at layer %d\n", l);
            ++g_failures;
            return;
        }
    }
    pool.release_pages(fresh);
    pool.release_pages(p1);
    pool.release_pages(p1);
    if (pool.used_page_count() != 0) {
        std::fprintf(stderr, "[FAIL] kv_pool leak: used_pages=%d\n", pool.used_page_count());
        ++g_failures;
        return;
    }

    // HybridPrefixCache insert, longest lookup, LRU eviction, zero leaks
    Qwen4HybridPrefixCache pcache;
    pcache.init(&pool, 2);
    for (int e = 0; e < 3; ++e) {
        HybridPrefixEntry ent;
        ent.tokens.resize(32);
        for (int i = 0; i < 32; ++i) ent.tokens[i] = e * 100 + i;
        pool.alloc_pages(2, ent.pages);
        pcache.insert(ent);
        pool.release_pages(ent.pages);
    }
    if (pcache.size() != 2 || pool.used_page_count() != 4) {
        std::fprintf(stderr, "[FAIL] prefix_cache LRU eviction: size=%zu used_pages=%d\n",
                     pcache.size(), pool.used_page_count());
        ++g_failures;
        return;
    }
    std::vector<int32_t> query(40, 0);
    for (int i = 0; i < 32; ++i) query[i] = 200 + i;
    HybridPrefixEntry hit;
    int matched = pcache.lookup_longest(query.data(), 40, hit);
    if (matched != 32 || hit.pages.size() != 2) {
        std::fprintf(stderr, "[FAIL] prefix_cache lookup_longest: matched=%d\n", matched);
        ++g_failures;
        return;
    }
    pool.release_pages(hit.pages);
    pcache.clear();
    if (pool.used_page_count() != 0) {
        std::fprintf(stderr, "[FAIL] prefix_cache clear leak: used_pages=%d\n", pool.used_page_count());
        ++g_failures;
        return;
    }

    // Verify LRU pressure eviction (evict_until_free_tokens) prevents pool wedging!
    {
        Qwen4HybridPrefixCache p2;
        p2.init(&pool, 16);
        const int chunk_pages = std::max(2, pool.num_pages / 8);
        for (int e = 0; e < 4; ++e) {
            HybridPrefixEntry ent;
            ent.tokens.resize(static_cast<size_t>(chunk_pages) * Qwen4KvPool::kPageTokens);
            for (size_t i = 0; i < ent.tokens.size(); ++i) ent.tokens[i] = e * 100000 + static_cast<int32_t>(i);
            pool.alloc_pages(chunk_pages, ent.pages);
            p2.insert(ent);
            pool.release_pages(ent.pages);
        }
        p2.evict_until_free_tokens(pool.capacity_tokens());
        if (p2.size() != 0 || p2.node_count() != 0 || pool.used_page_count() != 0) {
            std::fprintf(stderr, "[FAIL] prefix_cache evict_until_free_tokens: size=%zu nodes=%zu used=%d\n",
                         p2.size(), p2.node_count(), pool.used_page_count());
            ++g_failures;
            return;
        }
    }

    // Verify Page-Granularity Hybrid Prefix Trie:
    //   1) Shared ancestor pages are deduplicated (retained ONCE across sibling branches),
    //   2) Deepest matching checkpoint is returned even when query diverges after checkpoint,
    //   3) Internal checkpoint LRU eviction drops only recurrent state while keeping shared KV pages alive,
    //   4) Leaf branch eviction frees only unique tail pages and preserves sibling branches with 0 leaks.
    {
        Qwen4HybridPrefixCache trie;
        trie.init(&pool, 3);

        // Shared 32-token (2-page) prefix A
        std::vector<int32_t> tok_a(32);
        for (int i = 0; i < 32; ++i) tok_a[i] = 500 + i;
        HybridPrefixEntry ea;
        ea.tokens = tok_a;
        ea.ple_token_history[0] = 11;
        pool.alloc_pages(2, ea.pages);
        trie.insert(ea);

        // Branch B: A + 16 tokens (total 3 pages) sharing A's exact physical pages
        HybridPrefixEntry eb;
        eb.tokens = tok_a;
        for (int i = 0; i < 16; ++i) eb.tokens.push_back(700 + i);
        eb.pages = ea.pages;
        pool.retain_pages(ea.pages);
        pool.alloc_pages(1, eb.pages);
        eb.ple_token_history[0] = 22;
        trie.insert(eb);

        // Release caller handles; Trie alone should hold exactly 3 unique physical pages (2 shared + 1 tail)
        pool.release_pages(ea.pages);
        pool.release_pages(eb.pages);
        if (trie.node_count() != 3 || pool.used_page_count() != 3 || trie.size() != 2) {
            std::fprintf(stderr, "[FAIL] prefix_trie dedup: nodes=%zu used=%d ckpts=%zu (expected 3,3,2)\n",
                         trie.node_count(), pool.used_page_count(), trie.size());
            ++g_failures;
            return;
        }

        // Branch C: A + 16 different tokens with distinct caller pages -> Trie deduplicates A's 2 pages!
        HybridPrefixEntry ec;
        ec.tokens = tok_a;
        for (int i = 0; i < 16; ++i) ec.tokens.push_back(900 + i);
        pool.alloc_pages(3, ec.pages);
        ec.ple_token_history[0] = 33;
        trie.insert(ec);
        pool.release_pages(ec.pages);

        if (trie.node_count() != 4 || pool.used_page_count() != 4 || trie.size() != 3) {
            std::fprintf(stderr, "[FAIL] prefix_trie branch_c: nodes=%zu used=%d ckpts=%zu (expected 4,4,3)\n",
                         trie.node_count(), pool.used_page_count(), trie.size());
            ++g_failures;
            return;
        }

        // Lookup matching B + extra tokens -> must match all 48 tokens of B (and touch B hotter than C)!
        std::vector<int32_t> qb = eb.tokens;
        qb.push_back(9999);
        HybridPrefixEntry hb;
        int mb = trie.lookup_longest(qb.data(), static_cast<int>(qb.size()), hb);
        if (mb != 48 || hb.ple_token_history[0] != 22 || hb.pages.size() != 3) {
            std::fprintf(stderr, "[FAIL] prefix_trie lookup B: matched=%d hist=%d\n", mb, hb.ple_token_history[0]);
            ++g_failures;
            return;
        }
        pool.release_pages(hb.pages);

        // Evict one LRU leaf (C, since B was just touched!) -> frees C's 1 unique page, A+B (3 pages) stay intact!
        if (!trie.evict_lru_one() || trie.node_count() != 3 || pool.used_page_count() != 3 || trie.size() != 2) {
            std::fprintf(stderr, "[FAIL] prefix_trie evict_lru_one: nodes=%zu used=%d ckpts=%zu (expected 3,3,2)\n",
                         trie.node_count(), pool.used_page_count(), trie.size());
            ++g_failures;
            return;
        }
        trie.clear();

        // Linear chain A (2 pages) -> B (3 pages) -> D (4 pages) with max_entries=2:
        // inserting D must evict an internal checkpoint while keeping ALL 4 KV pages alive!
        trie.init(&pool, 2);
        ea.pages.clear();
        pool.alloc_pages(2, ea.pages);
        trie.insert(ea);
        pool.release_pages(ea.pages);
        if (trie.size() != 1 || trie.node_count() != 2) {
            std::fprintf(stderr, "[FAIL] prefix_trie insert A: ckpts=%zu nodes=%zu (expected 1,2)\n",
                         trie.size(), trie.node_count());
            ++g_failures;
            return;
        }

        eb.pages.clear();
        pool.alloc_pages(3, eb.pages);
        trie.insert(eb);
        pool.release_pages(eb.pages);
        if (trie.size() != 2 || trie.node_count() != 3) {
            std::fprintf(stderr, "[FAIL] prefix_trie insert B: ckpts=%zu nodes=%zu (expected 2,3)\n",
                         trie.size(), trie.node_count());
            ++g_failures;
            return;
        }

        HybridPrefixEntry ed;
        ed.tokens = eb.tokens;
        for (int i = 0; i < 16; ++i) ed.tokens.push_back(1100 + i);
        pool.alloc_pages(4, ed.pages);
        ed.ple_token_history[0] = 44;
        trie.insert(ed);
        pool.release_pages(ed.pages);

        if (trie.node_count() != 4 || pool.used_page_count() != 4 || trie.size() != 2) {
            std::fprintf(stderr, "[FAIL] prefix_trie internal_ckpt_evict: nodes=%zu used=%d ckpts=%zu (expected 4,4,2)\n",
                         trie.node_count(), pool.used_page_count(), trie.size());
            ++g_failures;
            return;
        }
        // Verify A's internal checkpoint was evicted while D's 64-token prefix and all 4 KV pages stay intact!
        std::vector<int32_t> qa_only = ea.tokens;
        qa_only.push_back(7777);
        HybridPrefixEntry ha_check;
        if (trie.lookup_longest(qa_only.data(), static_cast<int>(qa_only.size()), ha_check) != 0) {
            pool.release_pages(ha_check.pages);
            std::fprintf(stderr, "[FAIL] prefix_trie expected A internal checkpoint to be evicted!\n");
            ++g_failures;
            return;
        }
        // Also verify pinned-prefix protection in evict_until_free_tokens()!
        std::vector<int32_t> qd = ed.tokens;
        qd.push_back(4242);
        HybridPrefixEntry hd;
        int md = trie.lookup_longest(qd.data(), static_cast<int>(qd.size()), hd);
        if (md != 64 || hd.ple_token_history[0] != 44 || hd.pages.size() != 4) {
            std::fprintf(stderr, "[FAIL] prefix_trie lookup D: matched=%d hist=%d\n", md, hd.ple_token_history[0]);
            ++g_failures;
            return;
        }
        // While `hd` pins all 4 pages (ref_count == 2), evictable_token_capacity must be 0 and eviction must not wipe D!
        if (trie.evictable_token_capacity() != 0) {
            std::fprintf(stderr, "[FAIL] prefix_trie pinned evictable_token_capacity=%d (expected 0)\n",
                         trie.evictable_token_capacity());
            pool.release_pages(hd.pages);
            ++g_failures;
            return;
        }
        trie.evict_until_free_tokens(pool.capacity_tokens());
        if (trie.node_count() != 4 || trie.size() != 2) {
            std::fprintf(stderr, "[FAIL] prefix_trie evict_until_free_tokens wiped pinned branch: nodes=%zu ckpts=%zu\n",
                         trie.node_count(), trie.size());
            pool.release_pages(hd.pages);
            ++g_failures;
            return;
        }
        pool.release_pages(hd.pages);

        trie.clear();
        if (trie.node_count() != 0 || trie.size() != 0 || pool.used_page_count() != 0) {
            std::fprintf(stderr, "[FAIL] prefix_trie clear leak: nodes=%zu ckpts=%zu used=%d\n",
                         trie.node_count(), trie.size(), pool.used_page_count());
            ++g_failures;
            return;
        }
    }

    // 4. Multi-turn 2-agent no-thrashing regression test:
    //    Two concurrent 20-turn agents sharing a 32-token system prefix under a tight checkpoint budget (max_entries=6).
    //    Verifies that interior linear-chain checkpoints are evicted first, BOTH agents keep 100% tip hit rate
    //    every turn (zero ping-pong cache misses!), and the shared system branch point stays protected.
    {
        Qwen4HybridPrefixCache mt;
        mt.init(&pool, 6);

        // Shared 32-token (2-page) system prefix
        std::vector<int32_t> sys_toks(32);
        for (int i = 0; i < 32; ++i) sys_toks[i] = 10000 + i;
        HybridPrefixEntry esys;
        esys.tokens = sys_toks;
        pool.alloc_pages(2, esys.pages);
        esys.ple_token_history[0] = 777;
        mt.insert(esys);
        pool.release_pages(esys.pages);

        std::vector<int32_t> conv_a = sys_toks;
        std::vector<int32_t> conv_b = sys_toks;
        for (int turn = 1; turn <= 20; ++turn) {
            // Advance agent A by 1 page (16 tokens)
            for (int i = 0; i < 16; ++i) conv_a.push_back(20000 + turn * 100 + i);
            std::vector<int32_t> qa = conv_a;
            qa.push_back(99999);
            HybridPrefixEntry ha;
            const int ma = mt.lookup_longest(qa.data(), static_cast<int>(qa.size()), ha);
            const int expected_a = (turn == 1) ? 32 : static_cast<int>(conv_a.size()) - 16;
            if (ma != expected_a) {
                if (ma > 0) pool.release_pages(ha.pages);
                std::fprintf(stderr, "[FAIL] prefix_trie mt turn=%d agent A matched=%d expected=%d\n",
                             turn, ma, expected_a);
                ++g_failures;
                return;
            }
            HybridPrefixEntry ea_new;
            ea_new.tokens = conv_a;
            ea_new.pages = ha.pages;
            std::vector<int32_t> extra_a;
            pool.alloc_pages(1, extra_a);
            ea_new.pages.push_back(extra_a[0]);
            ea_new.ple_token_history[0] = 100 + turn;
            mt.insert(ea_new);
            pool.release_pages(ea_new.pages);

            // Advance agent B by 1 page (16 tokens)
            for (int i = 0; i < 16; ++i) conv_b.push_back(50000 + turn * 100 + i);
            std::vector<int32_t> qb = conv_b;
            qb.push_back(88888);
            HybridPrefixEntry hb;
            const int mb = mt.lookup_longest(qb.data(), static_cast<int>(qb.size()), hb);
            const int expected_b = (turn == 1) ? 32 : static_cast<int>(conv_b.size()) - 16;
            if (mb != expected_b) {
                if (mb > 0) pool.release_pages(hb.pages);
                std::fprintf(stderr, "[FAIL] prefix_trie mt turn=%d agent B matched=%d expected=%d\n",
                             turn, mb, expected_b);
                ++g_failures;
                return;
            }
            HybridPrefixEntry eb_new;
            eb_new.tokens = conv_b;
            eb_new.pages = hb.pages;
            std::vector<int32_t> extra_b;
            pool.alloc_pages(1, extra_b);
            eb_new.pages.push_back(extra_b[0]);
            eb_new.ple_token_history[0] = 200 + turn;
            mt.insert(eb_new);
            pool.release_pages(eb_new.pages);

            if (mt.size() > 6) {
                std::fprintf(stderr, "[FAIL] prefix_trie mt ckpt_count=%zu exceeded max_entries=6\n", mt.size());
                ++g_failures;
                return;
            }
        }

        // Verify shared system branching checkpoint (tier 2) was NEVER evicted!
        std::vector<int32_t> q_new_agent = sys_toks;
        q_new_agent.push_back(777777);
        HybridPrefixEntry h_sys;
        const int m_sys = mt.lookup_longest(q_new_agent.data(), static_cast<int>(q_new_agent.size()), h_sys);
        if (m_sys != 32 || h_sys.ple_token_history[0] != 777) {
            if (m_sys > 0) pool.release_pages(h_sys.pages);
            std::fprintf(stderr, "[FAIL] prefix_trie mt shared system branch evicted: matched=%d hist=%d\n",
                         m_sys, h_sys.ple_token_history[0]);
            ++g_failures;
            return;
        }
        pool.release_pages(h_sys.pages);

        mt.clear();
        if (mt.node_count() != 0 || mt.size() != 0 || pool.used_page_count() != 0) {
            std::fprintf(stderr, "[FAIL] prefix_trie mt clear leak: nodes=%zu ckpts=%zu used=%d\n",
                         mt.node_count(), mt.size(), pool.used_page_count());
            ++g_failures;
            return;
        }
    }
    std::printf("[PASS] kv_pool_cow_and_prefix_trie: 0 leaks (dedup + sparse ckpt + LRU branch + multi-turn no-thrash)\n");
}

void test_paged_qsa_vs_contiguous() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    const int n_q = 16, n_kv = 2, D = 256, rot = 64;
    const int idx_qh = 4, idx_D = 128, comp = 4, btopk = 512;
    const float theta = 10000000.0f, eps = 1e-6f;

    // Prefill 67 tokens (4 pages + 3 tail tokens -> non-4-aligned!) then decode 10 tokens
    // crossing both pos%4==3 pooling boundary AND 16-token page boundary!
    const int L_pre = 67;
    const int L_dec = 10;
    const int L_tot = L_pre + L_dec;
    const int max_seq = 128;
    const int n_pages = 16;

    auto* q_proj = static_cast<bf16_t*>(metal_alloc_shared(size_t(L_tot) * n_q * 2 * D * sizeof(bf16_t)));
    auto* k_proj = static_cast<bf16_t*>(metal_alloc_shared(size_t(L_tot) * n_kv * D * sizeof(bf16_t)));
    auto* v_proj = static_cast<bf16_t*>(metal_alloc_shared(size_t(L_tot) * n_kv * D * sizeof(bf16_t)));
    auto* idx_qk = static_cast<bf16_t*>(metal_alloc_shared(size_t(L_tot) * (idx_qh + 1) * idx_D * sizeof(bf16_t)));
    auto* q_sc = static_cast<float*>(metal_alloc_shared(size_t(D) * sizeof(float)));
    auto* k_sc = static_cast<float*>(metal_alloc_shared(size_t(D) * sizeof(float)));
    auto* iq_sc = static_cast<float*>(metal_alloc_shared(size_t(idx_D) * sizeof(float)));
    auto* ik_sc = static_cast<float*>(metal_alloc_shared(size_t(idx_D) * sizeof(float)));

    for (size_t i = 0; i < size_t(L_tot) * n_q * 2 * D; ++i) q_proj[i] = f32_to_bf16(dist(rng));
    for (size_t i = 0; i < size_t(L_tot) * n_kv * D; ++i) {
        k_proj[i] = f32_to_bf16(dist(rng));
        v_proj[i] = f32_to_bf16(dist(rng));
    }
    for (size_t i = 0; i < size_t(L_tot) * (idx_qh + 1) * idx_D; ++i) idx_qk[i] = f32_to_bf16(dist(rng));
    for (int i = 0; i < D; ++i) { q_sc[i] = 1.0f + 0.1f * dist(rng); k_sc[i] = 1.0f + 0.1f * dist(rng); }
    for (int i = 0; i < idx_D; ++i) { iq_sc[i] = 1.0f + 0.1f * dist(rng); ik_sc[i] = 1.0f + 0.1f * dist(rng); }

    // Contiguous buffers
    auto* c_k = static_cast<bf16_t*>(metal_alloc_shared(size_t(max_seq) * n_kv * D * sizeof(bf16_t)));
    auto* c_v = static_cast<bf16_t*>(metal_alloc_shared(size_t(max_seq) * n_kv * D * sizeof(bf16_t)));
    auto* c_ik = static_cast<bf16_t*>(metal_alloc_shared(size_t(max_seq) * idx_D * sizeof(bf16_t)));
    auto* c_pk = static_cast<bf16_t*>(metal_alloc_shared(size_t(max_seq / comp) * idx_D * sizeof(bf16_t)));
    // Paged buffers (scrambled physical page IDs to prove non-identity block_table works!)
    const size_t kv_pool_bytes = size_t(n_pages) * 16 * n_kv * D * sizeof(bf16_t);
    const size_t pk_pool_bytes = size_t(n_pages) * 4 * idx_D * sizeof(bf16_t);
    auto* p_k = static_cast<bf16_t*>(metal_alloc_shared(kv_pool_bytes));
    auto* p_v = static_cast<bf16_t*>(metal_alloc_shared(kv_pool_bytes));
    auto* p_pk = static_cast<bf16_t*>(metal_alloc_shared(pk_pool_bytes));
    auto* p_tail = static_cast<bf16_t*>(metal_alloc_shared(4ULL * idx_D * sizeof(bf16_t)));
    auto* p_chunk_ik = static_cast<bf16_t*>(metal_alloc_shared(size_t(L_pre + 4) * idx_D * sizeof(bf16_t)));
    auto* bt = static_cast<int32_t*>(metal_alloc_shared(size_t(n_pages) * sizeof(int32_t)));
    const int32_t perm[8] = {13, 2, 11, 5, 14, 0, 9, 7};
    for (int i = 0; i < 8; ++i) bt[i] = perm[i];
    std::memset(p_tail, 0, 4ULL * idx_D * sizeof(bf16_t));

    auto* q_buf = static_cast<bf16_t*>(metal_alloc_shared(size_t(L_pre) * n_q * D * sizeof(bf16_t)));
    auto* g_buf = static_cast<bf16_t*>(metal_alloc_shared(size_t(L_pre) * n_q * D * sizeof(bf16_t)));
    auto* iq_buf = static_cast<bf16_t*>(metal_alloc_shared(size_t(L_pre) * idx_qh * idx_D * sizeof(bf16_t)));
    auto* out_c = static_cast<bf16_t*>(metal_alloc_shared(size_t(L_pre) * n_q * D * sizeof(bf16_t)));
    auto* out_p = static_cast<bf16_t*>(metal_alloc_shared(size_t(L_pre) * n_q * D * sizeof(bf16_t)));

    // 1. Prefill L_pre tokens: contiguous vs paged
    metal_begin_step_batch();
    op_qsa_qkv_prep(q_buf, g_buf, c_k, c_v, iq_buf, c_ik, q_proj, k_proj, v_proj, idx_qk,
                    q_sc, k_sc, iq_sc, L_pre, 0, n_q, n_kv, D, rot, idx_qh, idx_D, theta, eps);
    op_qsa_pool_index_keys(c_pk, c_ik, ik_sc, 0, L_pre / comp, comp, idx_D, theta, eps);
    op_qsa_prefill_attn(out_c, q_buf, g_buf, c_k, c_v, nullptr, L_pre, 0, n_q, n_kv, D, comp, btopk, false);
    metal_end_step_batch();
    (void)metal_sync(nullptr);

    metal_begin_step_batch();
    op_qsa_qkv_prep_paged(q_buf, g_buf, p_k, p_v, kv_pool_bytes, iq_buf, p_chunk_ik, p_tail, bt, 8,
                          q_proj, k_proj, v_proj, idx_qk, q_sc, k_sc, iq_sc,
                          L_pre, 0, n_q, n_kv, D, rot, idx_qh, idx_D, theta, eps);
    op_qsa_pool_index_keys_paged(p_pk, pk_pool_bytes, p_tail, p_chunk_ik, bt, 8, ik_sc,
                                 0, L_pre, comp, idx_D, theta, eps);
    op_qsa_prefill_attn_paged(out_p, q_buf, g_buf, p_k, p_v, kv_pool_bytes, bt, 8, nullptr,
                              L_pre, 0, n_q, n_kv, D, comp, btopk, false);
    metal_end_step_batch();
    (void)metal_sync(nullptr);

    std::vector<float> vc(size_t(L_pre) * n_q * D), vp(size_t(L_pre) * n_q * D);
    for (size_t i = 0; i < vc.size(); ++i) { vc[i] = bf16_to_f32(out_c[i]); vp[i] = bf16_to_f32(out_p[i]); }
    check_close("qsa_prefill_paged_vs_contiguous_L67", vp, vc, 1e-3f);

    // 2. Decode L_dec tokens step by step (crossing pos=68 pool boundary and pos=80 page boundary)
    float max_dec_err = 0.0f;
    for (int step = 0; step < L_dec; ++step) {
        const int pos = L_pre + step;
        const bf16_t* qp = q_proj + size_t(pos) * n_q * 2 * D;
        const bf16_t* kp = k_proj + size_t(pos) * n_kv * D;
        const bf16_t* vp_in = v_proj + size_t(pos) * n_kv * D;
        const bf16_t* iqk = idx_qk + size_t(pos) * (idx_qh + 1) * idx_D;

        metal_begin_step_batch();
        op_qsa_qkv_prep(q_buf, g_buf, c_k, c_v, iq_buf, c_ik, qp, kp, vp_in, iqk,
                        q_sc, k_sc, iq_sc, 1, pos, n_q, n_kv, D, rot, idx_qh, idx_D, theta, eps);
        if ((pos + 1) % comp == 0) {
            op_qsa_pool_index_keys(c_pk, c_ik, ik_sc, pos / comp, 1, comp, idx_D, theta, eps);
        }
        op_qsa_decode_attn(out_c, q_buf, g_buf, c_k, c_v, nullptr, pos + 1, n_q, n_kv, D, comp, btopk);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        metal_begin_step_batch();
        op_qsa_qkv_prep_paged(q_buf, g_buf, p_k, p_v, kv_pool_bytes, iq_buf, p_chunk_ik, p_tail, bt, 8,
                              qp, kp, vp_in, iqk, q_sc, k_sc, iq_sc,
                              1, pos, n_q, n_kv, D, rot, idx_qh, idx_D, theta, eps);
        op_qsa_pool_index_keys_paged(p_pk, pk_pool_bytes, p_tail, p_chunk_ik, bt, 8, ik_sc,
                                     pos, 1, comp, idx_D, theta, eps);
        op_qsa_decode_attn_paged(out_p, q_buf, g_buf, p_k, p_v, kv_pool_bytes, bt, 8, nullptr,
                                 pos + 1, n_q, n_kv, D, comp, btopk);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        for (int i = 0; i < n_q * D; ++i) {
            max_dec_err = std::max(max_dec_err, std::fabs(bf16_to_f32(out_p[i]) - bf16_to_f32(out_c[i])));
        }
    }
    if (max_dec_err > 1e-6f) {
        std::fprintf(stderr, "[FAIL] qsa_decode_paged_vs_contiguous_10steps: max_err=%.6f\n", max_dec_err);
        ++g_failures;
    } else {
        std::printf("[PASS] qsa_decode_paged_vs_contiguous_10steps: max_err=%.6f <= 0.000001\n", max_dec_err);
    }

    // 3. Verify pooled indexer keys in paged pool match contiguous c_pk bit-for-bit across all 19 blocks!
    const int n_blocks = L_tot / comp;
    float max_pk_err = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const int pid = bt[b / 4];
        const int b_in_p = b % 4;
        const bf16_t* p_row = p_pk + (size_t(pid) * 4 + b_in_p) * idx_D;
        const bf16_t* c_row = c_pk + size_t(b) * idx_D;
        for (int d = 0; d < idx_D; ++d) {
            max_pk_err = std::max(max_pk_err, std::fabs(bf16_to_f32(p_row[d]) - bf16_to_f32(c_row[d])));
        }
    }
    if (max_pk_err > 1e-6f) {
        std::fprintf(stderr, "[FAIL] qsa_pooled_idx_keys_paged_vs_contiguous: max_err=%.6f\n", max_pk_err);
        ++g_failures;
    } else {
        std::printf("[PASS] qsa_pooled_idx_keys_paged_vs_contiguous (%d blocks): max_err=%.6f <= 0.000001\n",
                    n_blocks, max_pk_err);
    }

    metal_free_shared(q_proj); metal_free_shared(k_proj); metal_free_shared(v_proj); metal_free_shared(idx_qk);
    metal_free_shared(q_sc); metal_free_shared(k_sc); metal_free_shared(iq_sc); metal_free_shared(ik_sc);
    metal_free_shared(c_k); metal_free_shared(c_v); metal_free_shared(c_ik); metal_free_shared(c_pk);
    metal_free_shared(p_k); metal_free_shared(p_v); metal_free_shared(p_pk);
    metal_free_shared(p_tail); metal_free_shared(p_chunk_ik); metal_free_shared(bt);
    metal_free_shared(q_buf); metal_free_shared(g_buf); metal_free_shared(iq_buf);
    metal_free_shared(out_c); metal_free_shared(out_p);
}

void test_multistream_single_dispatch() {
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    const int W = 8;

    // 1. GDN conv + recurrence multi vs single-stream loop
    {
        const int Hk = 16, Dk = 128, Hv = 32, Dv = 128, K = 4;
        const int C = 2 * Hk * Dk + Hv * Dv;  // 8192
        const int V = Hv * Dv;                // 4096

        auto* mixed = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * C * sizeof(bf16_t)));
        auto* conv_w = static_cast<bf16_t*>(metal_alloc_shared(size_t(C) * K * sizeof(bf16_t)));
        auto* g_in = static_cast<float*>(metal_alloc_shared(size_t(W) * Hv * sizeof(float)));
        auto* b_in = static_cast<float*>(metal_alloc_shared(size_t(W) * Hv * sizeof(float)));
        auto* conv_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * C * sizeof(bf16_t)));
        auto* conv_got = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * C * sizeof(bf16_t)));
        auto* y_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * V * sizeof(bf16_t)));
        auto* y_got = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * V * sizeof(bf16_t)));

        for (size_t i = 0; i < size_t(W) * C; ++i) mixed[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(C) * K; ++i) conv_w[i] = f32_to_bf16(dist(rng));
        for (int i = 0; i < W * Hv; ++i) {
            g_in[i] = -0.1f - std::fabs(dist(rng));
            b_in[i] = 0.2f + std::fabs(dist(rng));
        }

        bf16_t* cs_ref[8]; bf16_t* cs_got[8];
        float* ss_ref[8]; float* ss_got[8];
        for (int s = 0; s < W; ++s) {
            cs_ref[s] = static_cast<bf16_t*>(metal_alloc_shared(size_t(K - 1) * C * sizeof(bf16_t)));
            cs_got[s] = static_cast<bf16_t*>(metal_alloc_shared(size_t(K - 1) * C * sizeof(bf16_t)));
            ss_ref[s] = static_cast<float*>(metal_alloc_shared(size_t(Hv) * Dv * Dk * sizeof(float)));
            ss_got[s] = static_cast<float*>(metal_alloc_shared(size_t(Hv) * Dv * Dk * sizeof(float)));
            for (size_t i = 0; i < size_t(K - 1) * C; ++i) {
                bf16_t v = f32_to_bf16(dist(rng));
                cs_ref[s][i] = v; cs_got[s][i] = v;
            }
            for (size_t i = 0; i < size_t(Hv) * Dv * Dk; ++i) {
                float v = dist(rng);
                ss_ref[s][i] = v; ss_got[s][i] = v;
            }
        }

        metal_begin_step_batch();
        for (int s = 0; s < W; ++s) {
            op_gdn_conv_silu(conv_ref + size_t(s) * C, cs_ref[s], mixed + size_t(s) * C, conv_w, 1, C, K);
            op_gdn_recurrence(y_ref + size_t(s) * V, ss_ref[s], conv_ref + size_t(s) * C,
                              g_in + size_t(s) * Hv, b_in + size_t(s) * Hv, 1, Hk, Dk, Hv, Dv);
        }
        op_gdn_conv_silu_multi(conv_got, cs_got, W, mixed, conv_w, C, K);
        op_gdn_recurrence_multi(y_got, ss_got, W, conv_got, g_in, b_in, Hk, Dk, Hv, Dv);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        std::vector<float> vr(size_t(W) * V), vg(size_t(W) * V);
        for (size_t i = 0; i < vr.size(); ++i) { vr[i] = bf16_to_f32(y_ref[i]); vg[i] = bf16_to_f32(y_got[i]); }
        check_close("gdn_multi_W8_vs_single", vg, vr, 1e-6f);

        for (int s = 0; s < W; ++s) {
            metal_free_shared(cs_ref[s]); metal_free_shared(cs_got[s]);
            metal_free_shared(ss_ref[s]); metal_free_shared(ss_got[s]);
        }
        metal_free_shared(mixed); metal_free_shared(conv_w); metal_free_shared(g_in); metal_free_shared(b_in);
        metal_free_shared(conv_ref); metal_free_shared(conv_got); metal_free_shared(y_ref); metal_free_shared(y_got);
    }

    // 2. Paged QSA multi (W=8, distinct positions including pos%4==3 pooling!) vs single-stream paged QSA
    {
        const int n_q = 16, n_kv = 2, D = 256, rot = 64, idx_qh = 4, idx_D = 128, comp = 4, btopk = 512;
        const float theta = 10000000.0f, eps = 1e-6f;
        const int bt_stride = 8;
        const int n_pages = W * 4;
        const size_t kv_pool_bytes = size_t(n_pages) * 16 * n_kv * D * sizeof(bf16_t);
        const size_t pk_pool_bytes = size_t(n_pages) * 4 * idx_D * sizeof(bf16_t);

        auto* k_ref = static_cast<bf16_t*>(metal_alloc_shared(kv_pool_bytes));
        auto* v_ref = static_cast<bf16_t*>(metal_alloc_shared(kv_pool_bytes));
        auto* pk_ref = static_cast<bf16_t*>(metal_alloc_shared(pk_pool_bytes));
        auto* k_got = static_cast<bf16_t*>(metal_alloc_shared(kv_pool_bytes));
        auto* v_got = static_cast<bf16_t*>(metal_alloc_shared(kv_pool_bytes));
        auto* pk_got = static_cast<bf16_t*>(metal_alloc_shared(pk_pool_bytes));
        for (size_t i = 0; i < kv_pool_bytes / sizeof(bf16_t); ++i) {
            bf16_t kv = f32_to_bf16(dist(rng)), vv = f32_to_bf16(dist(rng));
            k_ref[i] = kv; k_got[i] = kv;
            v_ref[i] = vv; v_got[i] = vv;
        }
        std::memset(pk_ref, 0, pk_pool_bytes);
        std::memset(pk_got, 0, pk_pool_bytes);

        auto* bt_multi = static_cast<int32_t*>(metal_alloc_shared(size_t(W) * bt_stride * sizeof(int32_t)));
        int pos_arr[8] = {3, 15, 19, 27, 31, 35, 43, 47};  // every pos%4==3 triggers inline pooling!
        int kv_len_arr[8];
        int use_sparse_arr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int s = 0; s < W; ++s) {
            kv_len_arr[s] = pos_arr[s] + 1;
            for (int p = 0; p < 4; ++p) bt_multi[s * bt_stride + p] = s * 4 + p;
        }

        auto* q_proj = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * n_q * 2 * D * sizeof(bf16_t)));
        auto* k_proj = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * n_kv * D * sizeof(bf16_t)));
        auto* v_proj = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * n_kv * D * sizeof(bf16_t)));
        auto* idx_qk = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * (idx_qh + 1) * idx_D * sizeof(bf16_t)));
        auto* q_sc = static_cast<float*>(metal_alloc_shared(size_t(D) * sizeof(float)));
        auto* k_sc = static_cast<float*>(metal_alloc_shared(size_t(D) * sizeof(float)));
        auto* iq_sc = static_cast<float*>(metal_alloc_shared(size_t(idx_D) * sizeof(float)));
        auto* ik_sc = static_cast<float*>(metal_alloc_shared(size_t(idx_D) * sizeof(float)));
        for (size_t i = 0; i < size_t(W) * n_q * 2 * D; ++i) q_proj[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(W) * n_kv * D; ++i) { k_proj[i] = f32_to_bf16(dist(rng)); v_proj[i] = f32_to_bf16(dist(rng)); }
        for (size_t i = 0; i < size_t(W) * (idx_qh + 1) * idx_D; ++i) idx_qk[i] = f32_to_bf16(dist(rng));
        for (int i = 0; i < D; ++i) { q_sc[i] = 1.0f; k_sc[i] = 1.0f; }
        for (int i = 0; i < idx_D; ++i) { iq_sc[i] = 1.0f; ik_sc[i] = 1.0f; }

        bf16_t* tail_ref[8]; bf16_t* tail_got[8];
        for (int s = 0; s < W; ++s) {
            tail_ref[s] = static_cast<bf16_t*>(metal_alloc_shared(4ULL * idx_D * sizeof(bf16_t)));
            tail_got[s] = static_cast<bf16_t*>(metal_alloc_shared(4ULL * idx_D * sizeof(bf16_t)));
            for (int i = 0; i < 4 * idx_D; ++i) {
                bf16_t v = f32_to_bf16(dist(rng));
                tail_ref[s][i] = v; tail_got[s][i] = v;
            }
        }
        auto* q_buf_r = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * n_q * D * sizeof(bf16_t)));
        auto* g_buf_r = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * n_q * D * sizeof(bf16_t)));
        auto* iq_buf_r = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * idx_qh * idx_D * sizeof(bf16_t)));
        auto* q_buf_g = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * n_q * D * sizeof(bf16_t)));
        auto* g_buf_g = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * n_q * D * sizeof(bf16_t)));
        auto* iq_buf_g = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * idx_qh * idx_D * sizeof(bf16_t)));
        auto* ik_chunk = static_cast<bf16_t*>(metal_alloc_shared(8ULL * idx_D * sizeof(bf16_t)));
        auto* out_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * n_q * D * sizeof(bf16_t)));
        auto* out_got = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * n_q * D * sizeof(bf16_t)));
        auto* part_o = static_cast<float*>(metal_alloc_shared(size_t(W) * n_q * 16 * D * sizeof(float)));
        auto* part_ml = static_cast<float*>(metal_alloc_shared(size_t(W) * n_q * 16 * 2 * sizeof(float)));

        metal_begin_step_batch();
        for (int s = 0; s < W; ++s) {
            op_qsa_qkv_prep_paged(q_buf_r + size_t(s) * n_q * D, g_buf_r + size_t(s) * n_q * D,
                                  k_ref, v_ref, kv_pool_bytes,
                                  iq_buf_r + size_t(s) * idx_qh * idx_D, ik_chunk, tail_ref[s],
                                  bt_multi + s * bt_stride, 4,
                                  q_proj + size_t(s) * n_q * 2 * D, k_proj + size_t(s) * n_kv * D,
                                  v_proj + size_t(s) * n_kv * D, idx_qk + size_t(s) * (idx_qh + 1) * idx_D,
                                  q_sc, k_sc, iq_sc, 1, pos_arr[s], n_q, n_kv, D, rot, idx_qh, idx_D, theta, eps);
            op_qsa_pool_index_keys_paged(pk_ref, pk_pool_bytes, tail_ref[s], ik_chunk,
                                         bt_multi + s * bt_stride, 4, ik_sc,
                                         pos_arr[s], 1, comp, idx_D, theta, eps);
            op_qsa_decode_attn_paged(out_ref + size_t(s) * n_q * D,
                                     q_buf_r + size_t(s) * n_q * D, g_buf_r + size_t(s) * n_q * D,
                                     k_ref, v_ref, kv_pool_bytes, bt_multi + s * bt_stride, 4,
                                     nullptr, kv_len_arr[s], n_q, n_kv, D, comp, btopk);
        }
        op_qsa_qkv_prep_paged_multi(q_buf_g, g_buf_g, k_got, v_got, kv_pool_bytes, pk_got, pk_pool_bytes,
                                    iq_buf_g, bt_multi, bt_stride, q_proj, k_proj, v_proj, idx_qk,
                                    q_sc, k_sc, iq_sc, ik_sc, tail_got, pos_arr, W,
                                    n_q, n_kv, D, rot, idx_qh, idx_D, theta, eps);
        op_qsa_decode_attn_paged_multi(out_got, part_o, part_ml, q_buf_g, g_buf_g,
                                       k_got, v_got, kv_pool_bytes, bt_multi, bt_stride, nullptr,
                                       kv_len_arr, use_sparse_arr, W, n_q, n_kv, D, comp, btopk);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        std::vector<float> vr(size_t(W) * n_q * D), vg(size_t(W) * n_q * D);
        for (size_t i = 0; i < vr.size(); ++i) { vr[i] = bf16_to_f32(out_ref[i]); vg[i] = bf16_to_f32(out_got[i]); }
        check_close("qsa_paged_multi_W8_attn_vs_single", vg, vr, 1e-6f);

        std::vector<float> pkr(pk_pool_bytes / sizeof(bf16_t)), pkg(pk_pool_bytes / sizeof(bf16_t));
        for (size_t i = 0; i < pkr.size(); ++i) { pkr[i] = bf16_to_f32(pk_ref[i]); pkg[i] = bf16_to_f32(pk_got[i]); }
        check_close("qsa_paged_multi_W8_inline_pool_vs_single", pkg, pkr, 1e-6f);

        for (int s = 0; s < W; ++s) { metal_free_shared(tail_ref[s]); metal_free_shared(tail_got[s]); }
        metal_free_shared(k_ref); metal_free_shared(v_ref); metal_free_shared(pk_ref);
        metal_free_shared(k_got); metal_free_shared(v_got); metal_free_shared(pk_got);
        metal_free_shared(bt_multi); metal_free_shared(q_proj); metal_free_shared(k_proj);
        metal_free_shared(v_proj); metal_free_shared(idx_qk);
        metal_free_shared(q_sc); metal_free_shared(k_sc); metal_free_shared(iq_sc); metal_free_shared(ik_sc);
        metal_free_shared(q_buf_r); metal_free_shared(g_buf_r); metal_free_shared(iq_buf_r);
        metal_free_shared(q_buf_g); metal_free_shared(g_buf_g); metal_free_shared(iq_buf_g);
        metal_free_shared(ik_chunk); metal_free_shared(out_ref); metal_free_shared(out_got);
        metal_free_shared(part_o); metal_free_shared(part_ml);
    }

    // 3. Long-context Sparse QSA (kv_len > 2048 -> Top-512 block indexer!) W=8 multi-stream vs single-stream exact parity!
    {
        const int n_q = 16, n_kv = 2, D = 256, idx_qh = 4, idx_D = 128, comp = 4, btopk = 512;
        const int kv_len = 2563;  // 640 complete blocks (> 512!) + 3 tail tokens!
        const int comp_blks = kv_len / comp;  // 640
        const int pages_per_stream = (kv_len + 15) / 16;  // 161
        const int bt_stride = 256;
        const int score_stride = 1024;
        const int total_pages = pages_per_stream;  // share physical KV pages across streams with distinct permutations!
        const size_t kv_pool_bytes = size_t(total_pages) * 16 * n_kv * D * sizeof(bf16_t);
        const size_t pk_pool_bytes = size_t(total_pages) * 4 * idx_D * sizeof(bf16_t);

        auto* k_pool = static_cast<bf16_t*>(metal_alloc_shared(kv_pool_bytes));
        auto* v_pool = static_cast<bf16_t*>(metal_alloc_shared(kv_pool_bytes));
        auto* pk_pool = static_cast<bf16_t*>(metal_alloc_shared(pk_pool_bytes));
        for (size_t i = 0; i < kv_pool_bytes / sizeof(bf16_t); ++i) {
            k_pool[i] = f32_to_bf16(dist(rng));
            v_pool[i] = f32_to_bf16(dist(rng));
        }
        for (size_t i = 0; i < pk_pool_bytes / sizeof(bf16_t); ++i) {
            pk_pool[i] = f32_to_bf16(dist(rng));
        }

        auto* bt_multi = static_cast<int32_t*>(metal_alloc_shared(size_t(W) * bt_stride * sizeof(int32_t)));
        int kv_len_arr[8], cb_arr[8], sp_arr[8];
        for (int s = 0; s < W; ++s) {
            kv_len_arr[s] = kv_len - s * 17;  // distinct lengths all > 2048!
            cb_arr[s] = kv_len_arr[s] / comp;
            sp_arr[s] = 1;
            for (int p = 0; p < pages_per_stream; ++p) {
                bt_multi[s * bt_stride + p] = (p + s * 19) % total_pages;
            }
        }

        auto* q_in = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * n_q * D * sizeof(bf16_t)));
        auto* g_in = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * n_q * D * sizeof(bf16_t)));
        auto* iq_in = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * idx_qh * idx_D * sizeof(bf16_t)));
        for (size_t i = 0; i < size_t(W) * n_q * D; ++i) { q_in[i] = f32_to_bf16(dist(rng)); g_in[i] = f32_to_bf16(dist(rng)); }
        for (size_t i = 0; i < size_t(W) * idx_qh * idx_D; ++i) iq_in[i] = f32_to_bf16(dist(rng));

        auto* sel_ref = static_cast<int32_t*>(metal_alloc_shared(size_t(W) * btopk * sizeof(int32_t)));
        auto* sel_got = static_cast<int32_t*>(metal_alloc_shared(size_t(W) * btopk * sizeof(int32_t)));
        auto* sc_ref = static_cast<float*>(metal_alloc_shared(size_t(W) * score_stride * sizeof(float)));
        auto* sc_got = static_cast<float*>(metal_alloc_shared(size_t(W) * score_stride * sizeof(float)));
        auto* out_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * n_q * D * sizeof(bf16_t)));
        auto* out_got = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * n_q * D * sizeof(bf16_t)));
        auto* part_o = static_cast<float*>(metal_alloc_shared(size_t(W) * n_q * 16 * D * sizeof(float)));
        auto* part_ml = static_cast<float*>(metal_alloc_shared(size_t(W) * n_q * 16 * 2 * sizeof(float)));

        metal_begin_step_batch();
        for (int s = 0; s < W; ++s) {
            op_qsa_indexer_select_paged(sel_ref + size_t(s) * btopk, sc_ref + size_t(s) * score_stride,
                                        iq_in + size_t(s) * idx_qh * idx_D, pk_pool, pk_pool_bytes,
                                        bt_multi + s * bt_stride, pages_per_stream,
                                        1, kv_len_arr[s] - 1, cb_arr[s], idx_qh, idx_D, comp, btopk);
            op_qsa_decode_attn_paged(out_ref + size_t(s) * n_q * D,
                                     q_in + size_t(s) * n_q * D, g_in + size_t(s) * n_q * D,
                                     k_pool, v_pool, kv_pool_bytes, bt_multi + s * bt_stride, pages_per_stream,
                                     sel_ref + size_t(s) * btopk, kv_len_arr[s], n_q, n_kv, D, comp, btopk);
        }
        op_qsa_indexer_select_paged_multi(sel_got, sc_got, score_stride, iq_in, pk_pool, pk_pool_bytes,
                                          bt_multi, bt_stride, cb_arr, sp_arr, W, idx_qh, idx_D, comp, btopk);
        op_qsa_decode_attn_paged_multi(out_got, part_o, part_ml, q_in, g_in, k_pool, v_pool, kv_pool_bytes,
                                       bt_multi, bt_stride, sel_got, kv_len_arr, sp_arr, W, n_q, n_kv, D, comp, btopk);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        int sel_mismatch = 0;
        for (int i = 0; i < W * btopk; ++i) {
            if (sel_ref[i] != sel_got[i]) ++sel_mismatch;
        }
        if (sel_mismatch > 0) {
            std::fprintf(stderr, "[FAIL] qsa_sparse_indexer_multi_W8: %d / %d mismatches\n", sel_mismatch, W * btopk);
            ++g_failures;
        } else {
            std::printf("[PASS] qsa_sparse_indexer_multi_W8 (%d blocks): 0 / %d mismatches\n", comp_blks, W * btopk);
        }

        std::vector<float> vr(size_t(W) * n_q * D), vg(size_t(W) * n_q * D);
        for (size_t i = 0; i < vr.size(); ++i) { vr[i] = bf16_to_f32(out_ref[i]); vg[i] = bf16_to_f32(out_got[i]); }
        check_close("qsa_sparse_gqa8_paged_multi_W8_vs_single", vg, vr, 1e-6f);

        metal_free_shared(k_pool); metal_free_shared(v_pool); metal_free_shared(pk_pool);
        metal_free_shared(bt_multi); metal_free_shared(q_in); metal_free_shared(g_in); metal_free_shared(iq_in);
        metal_free_shared(sel_ref); metal_free_shared(sel_got); metal_free_shared(sc_ref); metal_free_shared(sc_got);
        metal_free_shared(out_ref); metal_free_shared(out_got); metal_free_shared(part_o); metal_free_shared(part_ml);
    }
}

void test_paged_qsa_q8_vs_bf16() {
    Qwen4Config cfg;
    const int n_q = cfg.num_attention_heads;     // 16
    const int n_kv = cfg.num_key_value_heads;    // 2
    const int D = cfg.head_dim;                  // 256
    const int rot = cfg.rotary_dim();            // 64
    const int idx_qh = cfg.indexer_n_heads;      // 4
    const int idx_D = cfg.indexer_head_dim;      // 128
    const int comp = cfg.indexer_compress_ratio; // 4
    const int btopk = cfg.indexer_block_topk();  // 512

    Qwen4KvPool pool_bf16, pool_q8;
    std::string err;
    if (!pool_bf16.init(cfg, 256, KvQuantMode::kBf16, &err) ||
        !pool_q8.init(cfg, 256, KvQuantMode::kQ8, &err)) {
        std::fprintf(stderr, "[FAIL] qsa_q8 pool init: %s\n", err.c_str());
        ++g_failures;
        return;
    }
    // Verify Q8 pool is ~45.5% smaller than BF16 pool (180 vs 330 KiB/page).
    const double ratio = static_cast<double>(pool_q8.total_bytes) / static_cast<double>(pool_bf16.total_bytes);
    if (ratio < 0.50 || ratio > 0.56) {
        std::fprintf(stderr, "[FAIL] qsa_q8 pool compression ratio=%.4f (expected ~0.5455)\n", ratio);
        ++g_failures;
        return;
    }

    const int T = 67;
    const int n_pages = (T + 16 + 15) / 16;  // room for T prefill + decode steps
    std::vector<int32_t> pages_bf16, pages_q8;
    pool_bf16.alloc_pages(n_pages, pages_bf16);
    pool_q8.alloc_pages(n_pages, pages_q8);

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    auto* bt_bf16 = static_cast<int32_t*>(metal_alloc_shared(size_t(n_pages) * sizeof(int32_t)));
    auto* bt_q8 = static_cast<int32_t*>(metal_alloc_shared(size_t(n_pages) * sizeof(int32_t)));
    for (int i = 0; i < n_pages; ++i) {
        bt_bf16[i] = pages_bf16[i];
        bt_q8[i] = pages_q8[i];
    }

    const int total_T = T + 4;
    auto* q_proj = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_T) * n_q * 2 * D * sizeof(bf16_t)));
    auto* k_proj = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_T) * n_kv * D * sizeof(bf16_t)));
    auto* v_proj = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_T) * n_kv * D * sizeof(bf16_t)));
    auto* iqk = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_T) * (idx_qh + 1) * idx_D * sizeof(bf16_t)));
    auto* q_sc = static_cast<float*>(metal_alloc_shared(size_t(D) * sizeof(float)));
    auto* k_sc = static_cast<float*>(metal_alloc_shared(size_t(D) * sizeof(float)));
    auto* iq_sc = static_cast<float*>(metal_alloc_shared(size_t(idx_D) * sizeof(float)));
    auto* ik_sc = static_cast<float*>(metal_alloc_shared(size_t(idx_D) * sizeof(float)));
    for (size_t i = 0; i < size_t(total_T) * n_q * 2 * D; ++i) q_proj[i] = f32_to_bf16(dist(rng));
    for (size_t i = 0; i < size_t(total_T) * n_kv * D; ++i) {
        k_proj[i] = f32_to_bf16(dist(rng));
        v_proj[i] = f32_to_bf16(dist(rng));
    }
    for (size_t i = 0; i < size_t(total_T) * (idx_qh + 1) * idx_D; ++i) iqk[i] = f32_to_bf16(dist(rng));
    for (int i = 0; i < D; ++i) { q_sc[i] = 0.8f + 0.4f * dist(rng); k_sc[i] = 0.8f + 0.4f * dist(rng); }
    for (int i = 0; i < idx_D; ++i) { iq_sc[i] = 1.0f; ik_sc[i] = 1.0f; }

    auto* q_out = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_T) * n_q * D * sizeof(bf16_t)));
    auto* g_out = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_T) * n_q * D * sizeof(bf16_t)));
    auto* iq_out = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_T) * idx_qh * idx_D * sizeof(bf16_t)));
    auto* ik_chunk = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_T + 4) * idx_D * sizeof(bf16_t)));
    auto* tail_bf16 = static_cast<bf16_t*>(metal_alloc_shared(4ULL * idx_D * sizeof(bf16_t)));
    auto* tail_q8 = static_cast<bf16_t*>(metal_alloc_shared(4ULL * idx_D * sizeof(bf16_t)));
    auto* out_bf16 = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_T) * n_q * D * sizeof(bf16_t)));
    auto* out_q8 = static_cast<bf16_t*>(metal_alloc_shared(size_t(total_T) * n_q * D * sizeof(bf16_t)));
    std::memset(tail_bf16, 0, 4ULL * idx_D * sizeof(bf16_t));
    std::memset(tail_q8, 0, 4ULL * idx_D * sizeof(bf16_t));

    // 1. Prefill T=67 tokens into both BF16 and Q8 pools
    metal_begin_step_batch();
    op_qsa_qkv_prep_paged(q_out, g_out, pool_bf16.k_layers[0], pool_bf16.v_layers[0], pool_bf16.kv_layer_bytes(),
                          iq_out, ik_chunk, tail_bf16, bt_bf16, n_pages, q_proj, k_proj, v_proj, iqk,
                          q_sc, k_sc, iq_sc, T, 0, n_q, n_kv, D, rot, idx_qh, idx_D, cfg.rope_theta, cfg.rms_norm_eps, false);
    op_qsa_prefill_attn_paged(out_bf16, q_out, g_out, pool_bf16.k_layers[0], pool_bf16.v_layers[0], pool_bf16.kv_layer_bytes(),
                              bt_bf16, n_pages, nullptr, T, 0, n_q, n_kv, D, comp, btopk, false, false);
    op_qsa_qkv_prep_paged(q_out, g_out, pool_q8.k_layers[0], pool_q8.v_layers[0], pool_q8.kv_layer_bytes(),
                          iq_out, ik_chunk, tail_q8, bt_q8, n_pages, q_proj, k_proj, v_proj, iqk,
                          q_sc, k_sc, iq_sc, T, 0, n_q, n_kv, D, rot, idx_qh, idx_D, cfg.rope_theta, cfg.rms_norm_eps, true);
    op_qsa_prefill_attn_paged(out_q8, q_out, g_out, pool_q8.k_layers[0], pool_q8.v_layers[0], pool_q8.kv_layer_bytes(),
                              bt_q8, n_pages, nullptr, T, 0, n_q, n_kv, D, comp, btopk, false, true);
    metal_end_step_batch();
    (void)metal_sync(nullptr);

    std::vector<float> pf_ref(size_t(T) * n_q * D), pf_got(size_t(T) * n_q * D);
    for (size_t i = 0; i < pf_ref.size(); ++i) {
        pf_ref[i] = bf16_to_f32(out_bf16[i]);
        pf_got[i] = bf16_to_f32(out_q8[i]);
    }
    check_close("qsa_prefill_paged_q8_vs_bf16_L67", pf_got, pf_ref, 0.02f);

    // 2. Single-stream decode 4 steps + Multi-stream (W=2) decode check against single-stream Q8
    for (int st = 0; st < 4; ++st) {
        const int pos = T + st;
        metal_begin_step_batch();
        op_qsa_qkv_prep_paged(q_out, g_out, pool_bf16.k_layers[0], pool_bf16.v_layers[0], pool_bf16.kv_layer_bytes(),
                              iq_out, ik_chunk, tail_bf16, bt_bf16, n_pages,
                              q_proj + size_t(pos) * n_q * 2 * D, k_proj + size_t(pos) * n_kv * D,
                              v_proj + size_t(pos) * n_kv * D, iqk + size_t(pos) * (idx_qh + 1) * idx_D,
                              q_sc, k_sc, iq_sc, 1, pos, n_q, n_kv, D, rot, idx_qh, idx_D, cfg.rope_theta, cfg.rms_norm_eps, false);
        op_qsa_decode_attn_paged(out_bf16, q_out, g_out, pool_bf16.k_layers[0], pool_bf16.v_layers[0], pool_bf16.kv_layer_bytes(),
                                 bt_bf16, n_pages, nullptr, pos + 1, n_q, n_kv, D, comp, btopk, false);
        op_qsa_qkv_prep_paged(q_out, g_out, pool_q8.k_layers[0], pool_q8.v_layers[0], pool_q8.kv_layer_bytes(),
                              iq_out, ik_chunk, tail_q8, bt_q8, n_pages,
                              q_proj + size_t(pos) * n_q * 2 * D, k_proj + size_t(pos) * n_kv * D,
                              v_proj + size_t(pos) * n_kv * D, iqk + size_t(pos) * (idx_qh + 1) * idx_D,
                              q_sc, k_sc, iq_sc, 1, pos, n_q, n_kv, D, rot, idx_qh, idx_D, cfg.rope_theta, cfg.rms_norm_eps, true);
        op_qsa_decode_attn_paged(out_q8, q_out, g_out, pool_q8.k_layers[0], pool_q8.v_layers[0], pool_q8.kv_layer_bytes(),
                                 bt_q8, n_pages, nullptr, pos + 1, n_q, n_kv, D, comp, btopk, true);
        metal_end_step_batch();
        (void)metal_sync(nullptr);
    }
    std::vector<float> dec_ref(size_t(n_q) * D), dec_got(size_t(n_q) * D);
    for (size_t i = 0; i < dec_ref.size(); ++i) {
        dec_ref[i] = bf16_to_f32(out_bf16[i]);
        dec_got[i] = bf16_to_f32(out_q8[i]);
    }
    check_close("qsa_decode_paged_q8_vs_bf16_4steps", dec_got, dec_ref, 0.02f);

    // 3. Multi-stream Q8 decode (W=2 sharing the same Q8 pages) vs single-stream Q8
    auto* bt_m = static_cast<int32_t*>(metal_alloc_shared(2ULL * n_pages * sizeof(int32_t)));
    for (int s = 0; s < 2; ++s) {
        for (int i = 0; i < n_pages; ++i) bt_m[s * n_pages + i] = bt_q8[i];
    }
    auto* q_m = static_cast<bf16_t*>(metal_alloc_shared(2ULL * n_q * D * sizeof(bf16_t)));
    auto* g_m = static_cast<bf16_t*>(metal_alloc_shared(2ULL * n_q * D * sizeof(bf16_t)));
    auto* out_m = static_cast<bf16_t*>(metal_alloc_shared(2ULL * n_q * D * sizeof(bf16_t)));
    auto* part_o = static_cast<float*>(metal_alloc_shared(2ULL * n_q * 16 * D * sizeof(float)));
    auto* part_ml = static_cast<float*>(metal_alloc_shared(2ULL * n_q * 16 * 2 * sizeof(float)));
    std::memcpy(q_m, q_out, size_t(n_q) * D * sizeof(bf16_t));
    std::memcpy(q_m + size_t(n_q) * D, q_out, size_t(n_q) * D * sizeof(bf16_t));
    std::memcpy(g_m, g_out, size_t(n_q) * D * sizeof(bf16_t));
    std::memcpy(g_m + size_t(n_q) * D, g_out, size_t(n_q) * D * sizeof(bf16_t));
    int kv_lens[2] = {T + 4, T + 4};
    int use_sp[2] = {0, 0};
    metal_begin_step_batch();
    op_qsa_decode_attn_paged_multi(out_m, part_o, part_ml, q_m, g_m,
                                   pool_q8.k_layers[0], pool_q8.v_layers[0], pool_q8.kv_layer_bytes(),
                                   bt_m, n_pages, nullptr, kv_lens, use_sp, 2, n_q, n_kv, D, comp, btopk, true);
    metal_end_step_batch();
    (void)metal_sync(nullptr);
    std::vector<float> dm0(size_t(n_q) * D), dm1(size_t(n_q) * D);
    for (size_t i = 0; i < dm0.size(); ++i) {
        dm0[i] = bf16_to_f32(out_m[i]);
        dm1[i] = bf16_to_f32(out_m[size_t(n_q) * D + i]);
    }
    check_close("qsa_decode_paged_multi_q8_vs_single", dm0, dec_got, 1e-6f);
    check_close("qsa_decode_paged_multi_q8_stream1", dm1, dec_got, 1e-6f);

    // 4. Verify copy_page_sync on Q8 pool copies full 272 B/head page bit-exact!
    std::vector<int32_t> cp_dst;
    pool_q8.alloc_pages(1, cp_dst);
    if (!pool_q8.copy_page_sync(cp_dst[0], pages_q8[0], &err)) {
        std::fprintf(stderr, "[FAIL] qsa_q8 copy_page_sync: %s\n", err.c_str());
        ++g_failures;
    } else {
        const size_t pb = pool_q8.kv_page_bytes();
        const auto* src_k = reinterpret_cast<const uint8_t*>(pool_q8.k_layers[0]) + size_t(pages_q8[0]) * pb;
        const auto* dst_k = reinterpret_cast<const uint8_t*>(pool_q8.k_layers[0]) + size_t(cp_dst[0]) * pb;
        if (std::memcmp(src_k, dst_k, pb) != 0) {
            std::fprintf(stderr, "[FAIL] qsa_q8 copy_page_sync byte mismatch\n");
            ++g_failures;
        } else {
            std::printf("[PASS] qsa_kv_pool_q8_cow_copy: %.2f%% size of BF16 (%.3f MiB vs %.3f MiB)\n",
                        100.0 * ratio,
                        static_cast<double>(pool_q8.total_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(pool_bf16.total_bytes) / (1024.0 * 1024.0));
        }
    }
    pool_q8.release_pages(cp_dst);
    pool_q8.release_pages(pages_q8);
    pool_bf16.release_pages(pages_bf16);

    metal_free_shared(bt_bf16); metal_free_shared(bt_q8); metal_free_shared(bt_m);
    metal_free_shared(q_proj); metal_free_shared(k_proj); metal_free_shared(v_proj); metal_free_shared(iqk);
    metal_free_shared(q_sc); metal_free_shared(k_sc); metal_free_shared(iq_sc); metal_free_shared(ik_sc);
    metal_free_shared(q_out); metal_free_shared(g_out); metal_free_shared(iq_out); metal_free_shared(ik_chunk);
    metal_free_shared(tail_bf16); metal_free_shared(tail_q8);
    metal_free_shared(out_bf16); metal_free_shared(out_q8);
    metal_free_shared(q_m); metal_free_shared(g_m); metal_free_shared(out_m);
    metal_free_shared(part_o); metal_free_shared(part_ml);
}

void test_multi_mtp_verify2_exact() {
    // 1. Verify GDN conv_silu_multi_verify2 + gdn_recurrence_multi_verify2 + ple_dilated_conv_add_multi_verify2
    //    for W=6 against two sequential single-token steps:
    //    - anchor outputs [0..W-1] == step 0 exact (max_err == 0)
    //    - draft outputs [W..2W-1] == step 1 exact (max_err == 0)
    //    - mutated states after verify2 == post-anchor states exact (max_err == 0 -> ZERO rollback on reject!)
    const int W = 6, W2 = 2 * W;
    const int Hk = 16, Dk = 128, Hv = 32, Dv = 128;
    const int C = 2 * Hk * Dk + Hv * Dv;  // 8192
    const int K = 4;
    const int ple_D = 3, ple_S = (K - 1) * ple_D;  // 9

    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> gdist(0.85f, 0.99f);
    std::uniform_real_distribution<float> bdist(0.05f, 0.45f);

    bf16_t* qkv_v2 = static_cast<bf16_t*>(metal_alloc_shared(size_t(W2) * C * sizeof(bf16_t)));
    bf16_t* conv_v2 = static_cast<bf16_t*>(metal_alloc_shared(size_t(W2) * C * sizeof(bf16_t)));
    bf16_t* conv_ref0 = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * C * sizeof(bf16_t)));
    bf16_t* conv_ref1 = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * C * sizeof(bf16_t)));
    bf16_t* conv_w = static_cast<bf16_t*>(metal_alloc_shared(size_t(C) * K * sizeof(bf16_t)));
    float* g_v2 = static_cast<float*>(metal_alloc_shared(size_t(W2) * Hv * sizeof(float)));
    float* b_v2 = static_cast<float*>(metal_alloc_shared(size_t(W2) * Hv * sizeof(float)));
    bf16_t* y_v2 = static_cast<bf16_t*>(metal_alloc_shared(size_t(W2) * Hv * Dv * sizeof(bf16_t)));
    bf16_t* y_ref0 = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * Hv * Dv * sizeof(bf16_t)));
    bf16_t* y_ref1 = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * Hv * Dv * sizeof(bf16_t)));

    bf16_t* ple_h_v2 = static_cast<bf16_t*>(metal_alloc_shared(size_t(W2) * C * sizeof(bf16_t)));
    bf16_t* ple_h_ref0 = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * C * sizeof(bf16_t)));
    bf16_t* ple_h_ref1 = static_cast<bf16_t*>(metal_alloc_shared(size_t(W) * C * sizeof(bf16_t)));
    bf16_t* ple_g_v2 = static_cast<bf16_t*>(metal_alloc_shared(size_t(W2) * C * sizeof(bf16_t)));
    bf16_t* ple_n_v2 = static_cast<bf16_t*>(metal_alloc_shared(size_t(W2) * C * sizeof(bf16_t)));
    bf16_t* ple_w = static_cast<bf16_t*>(metal_alloc_shared(size_t(C) * K * sizeof(bf16_t)));

    const size_t gconv_elems = size_t(K - 1) * C;
    const size_t gssm_elems = size_t(Hv) * Dv * Dk;
    const size_t pconv_elems = size_t(ple_S) * C;
    std::vector<bf16_t*> gconv_v2(W), gconv_r0(W), gconv_r1(W), pconv_v2(W), pconv_r0(W), pconv_r1(W);
    std::vector<float*> gssm_v2(W), gssm_r0(W), gssm_r1(W);
    for (int s = 0; s < W; ++s) {
        gconv_v2[s] = static_cast<bf16_t*>(metal_alloc_shared(gconv_elems * sizeof(bf16_t)));
        gconv_r0[s] = static_cast<bf16_t*>(metal_alloc_shared(gconv_elems * sizeof(bf16_t)));
        gconv_r1[s] = static_cast<bf16_t*>(metal_alloc_shared(gconv_elems * sizeof(bf16_t)));
        gssm_v2[s] = static_cast<float*>(metal_alloc_shared(gssm_elems * sizeof(float)));
        gssm_r0[s] = static_cast<float*>(metal_alloc_shared(gssm_elems * sizeof(float)));
        gssm_r1[s] = static_cast<float*>(metal_alloc_shared(gssm_elems * sizeof(float)));
        pconv_v2[s] = static_cast<bf16_t*>(metal_alloc_shared(pconv_elems * sizeof(bf16_t)));
        pconv_r0[s] = static_cast<bf16_t*>(metal_alloc_shared(pconv_elems * sizeof(bf16_t)));
        pconv_r1[s] = static_cast<bf16_t*>(metal_alloc_shared(pconv_elems * sizeof(bf16_t)));
        for (size_t i = 0; i < gconv_elems; ++i) gconv_v2[s][i] = gconv_r0[s][i] = gconv_r1[s][i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < gssm_elems; ++i) gssm_v2[s][i] = gssm_r0[s][i] = gssm_r1[s][i] = dist(rng);
        for (size_t i = 0; i < pconv_elems; ++i) pconv_v2[s][i] = pconv_r0[s][i] = pconv_r1[s][i] = f32_to_bf16(dist(rng));
    }
    for (size_t i = 0; i < size_t(W2) * C; ++i) {
        qkv_v2[i] = f32_to_bf16(dist(rng));
        ple_h_v2[i] = f32_to_bf16(dist(rng));
        ple_g_v2[i] = f32_to_bf16(dist(rng));
        ple_n_v2[i] = f32_to_bf16(dist(rng));
    }
    std::memcpy(ple_h_ref0, ple_h_v2, size_t(W) * C * sizeof(bf16_t));
    std::memcpy(ple_h_ref1, ple_h_v2 + size_t(W) * C, size_t(W) * C * sizeof(bf16_t));
    for (size_t i = 0; i < size_t(C) * K; ++i) {
        conv_w[i] = f32_to_bf16(dist(rng));
        ple_w[i] = f32_to_bf16(dist(rng));
    }
    for (size_t i = 0; i < size_t(W2) * Hv; ++i) {
        g_v2[i] = gdist(rng);
        b_v2[i] = bdist(rng);
    }

    // Run Verify-2 fused kernels (anchor committed in-place, draft read-only!)
    metal_begin_step_batch();
    op_ple_dilated_conv_add_multi_verify2(ple_h_v2, pconv_v2.data(), W, ple_g_v2, ple_n_v2, ple_w, C, K, ple_D);
    op_gdn_conv_silu_multi_verify2(conv_v2, gconv_v2.data(), W, qkv_v2, conv_w, C, K);
    op_gdn_recurrence_multi_verify2(y_v2, gssm_v2.data(), W, conv_v2, g_v2, b_v2, Hk, Dk, Hv, Dv);
    metal_end_step_batch();
    (void)metal_sync(nullptr);

    // Run reference: r0 = anchor only (1 step); r1 = anchor state + draft (step 1)
    metal_begin_step_batch();
    op_ple_dilated_conv_add_multi(ple_h_ref0, pconv_r0.data(), W, ple_g_v2, ple_n_v2, ple_w, C, K, ple_D);
    op_gdn_conv_silu_multi(conv_ref0, gconv_r0.data(), W, qkv_v2, conv_w, C, K);
    op_gdn_recurrence_multi(y_ref0, gssm_r0.data(), W, conv_ref0, g_v2, b_v2, Hk, Dk, Hv, Dv);
    metal_end_step_batch();
    (void)metal_sync(nullptr);

    for (int s = 0; s < W; ++s) {
        std::memcpy(pconv_r1[s], pconv_r0[s], pconv_elems * sizeof(bf16_t));
        std::memcpy(gconv_r1[s], gconv_r0[s], gconv_elems * sizeof(bf16_t));
        std::memcpy(gssm_r1[s], gssm_r0[s], gssm_elems * sizeof(float));
    }
    metal_begin_step_batch();
    op_ple_dilated_conv_add_multi(ple_h_ref1, pconv_r1.data(), W,
                                  ple_g_v2 + size_t(W) * C, ple_n_v2 + size_t(W) * C, ple_w, C, K, ple_D);
    op_gdn_conv_silu_multi(conv_ref1, gconv_r1.data(), W, qkv_v2 + size_t(W) * C, conv_w, C, K);
    op_gdn_recurrence_multi(y_ref1, gssm_r1.data(), W, conv_ref1, g_v2 + size_t(W) * Hv, b_v2 + size_t(W) * Hv,
                            Hk, Dk, Hv, Dv);
    metal_end_step_batch();
    (void)metal_sync(nullptr);

    auto bf16_vec = [](const bf16_t* p, size_t n) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = bf16_to_f32(p[i]);
        return v;
    };
    check_close("verify2_W6_ple_anchor_out", bf16_vec(ple_h_v2, size_t(W) * C), bf16_vec(ple_h_ref0, size_t(W) * C), 1e-6f);
    check_close("verify2_W6_ple_draft_out", bf16_vec(ple_h_v2 + size_t(W) * C, size_t(W) * C), bf16_vec(ple_h_ref1, size_t(W) * C), 1e-6f);
    check_close("verify2_W6_gdn_conv_anchor", bf16_vec(conv_v2, size_t(W) * C), bf16_vec(conv_ref0, size_t(W) * C), 1e-6f);
    check_close("verify2_W6_gdn_conv_draft", bf16_vec(conv_v2 + size_t(W) * C, size_t(W) * C), bf16_vec(conv_ref1, size_t(W) * C), 1e-6f);
    check_close("verify2_W6_gdn_y_anchor", bf16_vec(y_v2, size_t(W) * Hv * Dv), bf16_vec(y_ref0, size_t(W) * Hv * Dv), 1e-6f);
    check_close("verify2_W6_gdn_y_draft", bf16_vec(y_v2 + size_t(W) * Hv * Dv, size_t(W) * Hv * Dv), bf16_vec(y_ref1, size_t(W) * Hv * Dv), 1e-6f);

    float max_pconv_err = 0.0f, max_gconv_err = 0.0f, max_gssm_err = 0.0f;
    for (int s = 0; s < W; ++s) {
        for (size_t i = 0; i < pconv_elems; ++i)
            max_pconv_err = std::max(max_pconv_err, std::fabs(bf16_to_f32(pconv_v2[s][i]) - bf16_to_f32(pconv_r0[s][i])));
        for (size_t i = 0; i < gconv_elems; ++i)
            max_gconv_err = std::max(max_gconv_err, std::fabs(bf16_to_f32(gconv_v2[s][i]) - bf16_to_f32(gconv_r0[s][i])));
        for (size_t i = 0; i < gssm_elems; ++i)
            max_gssm_err = std::max(max_gssm_err, std::fabs(gssm_v2[s][i] - gssm_r0[s][i]));
    }
    if (max_pconv_err <= 1e-6f && max_gconv_err <= 1e-6f && max_gssm_err <= 1e-6f) {
        std::printf("[PASS] verify2_W6_readonly_states_exact: pconv=%.6f gconv=%.6f gssm=%.6f\n",
                    max_pconv_err, max_gconv_err, max_gssm_err);
    } else {
        std::printf("[FAIL] verify2_W6_readonly_states_exact: pconv=%.6f gconv=%.6f gssm=%.6f\n",
                    max_pconv_err, max_gconv_err, max_gssm_err);
        ++g_failures;
    }

    for (int s = 0; s < W; ++s) {
        metal_free_shared(gconv_v2[s]); metal_free_shared(gconv_r0[s]); metal_free_shared(gconv_r1[s]);
        metal_free_shared(gssm_v2[s]); metal_free_shared(gssm_r0[s]); metal_free_shared(gssm_r1[s]);
        metal_free_shared(pconv_v2[s]); metal_free_shared(pconv_r0[s]); metal_free_shared(pconv_r1[s]);
    }
    metal_free_shared(qkv_v2); metal_free_shared(conv_v2); metal_free_shared(conv_ref0); metal_free_shared(conv_ref1);
    metal_free_shared(conv_w); metal_free_shared(g_v2); metal_free_shared(b_v2);
    metal_free_shared(y_v2); metal_free_shared(y_ref0); metal_free_shared(y_ref1);
    metal_free_shared(ple_h_v2); metal_free_shared(ple_h_ref0); metal_free_shared(ple_h_ref1);
    metal_free_shared(ple_g_v2); metal_free_shared(ple_n_v2); metal_free_shared(ple_w);

    // 2. Verify M=12 smallm_mma / 16x64_k64 paths (narrow N=256 gemv_multi_m12 + wide N=8192 16x64_k64 Q8 & Q6!)
    test_affine_linear(8, 64, 12, 256, 2048);
    test_affine_linear(8, 64, 12, 8192, 512);
    test_affine_linear(6, 64, 12, 8192, 512);
}

void test_qsa_indexer_300k_streaming_topk() {
    // Verify BOTH single-stream paged (T=16, 75000 blocks = 300K tokens) and heterogeneous multi-stream
    // (W=4: 300K + 3x66K, mixing streaming per=74 > 32 and cached per=17 <= 32 in ONE dispatch!)
    const int idx_qh = 4, idx_D = 128, comp = 4, btopk = 512;
    const int n_blk_300k = 75000;   // 300,000 tokens -> 18,750 pages
    const int n_blk_66k = 16512;    // 66,048 tokens -> 4,128 pages
    const int num_pages_300k = n_blk_300k / 4;  // 18,750
    const int T = 16;

    std::mt19937 rng(300000);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    // Build a compact pk_pool of 256 distinct pages mapped across 18,750 logical pages (tests high block indices > 32768!)
    const int phys_pages = 256;
    const size_t pk_elems = size_t(phys_pages) * 4ULL * idx_D;
    auto* pk_pool = static_cast<bf16_t*>(metal_alloc_shared(pk_elems * sizeof(bf16_t)));
    for (size_t i = 0; i < pk_elems; ++i) pk_pool[i] = f32_to_bf16(dist(rng));

    // Plant 600 distinct high-scoring blocks (> 32768, up to 74999) + intentional ties near the 512th cutoff!
    // Use 4 special physical pages (252..255) with amplified positive keys so their blocks win Top-512.
    for (int p = 252; p < 256; ++p) {
        for (int s = 0; s < 4; ++s) {
            const float amp = 0.8f + 0.05f * float((p - 252) * 4 + s);
            for (int d = 0; d < idx_D; ++d) {
                pk_pool[(size_t(p) * 4ULL + size_t(s)) * idx_D + size_t(d)] = f32_to_bf16(amp);
            }
        }
    }

    auto* bt_single = static_cast<int32_t*>(metal_alloc_shared(size_t(num_pages_300k) * sizeof(int32_t)));
    for (int p = 0; p < num_pages_300k; ++p) {
        bt_single[p] = (p * 13 + 7) % 252;
    }
    // Place 160 high-scoring pages strictly ABOVE block 32768 (pages 9000..18749 -> blocks 36000..74999)!
    for (int i = 0; i < 160; ++i) {
        bt_single[9000 + i * 60] = 252 + (i % 4);
    }

    auto* iq = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * idx_qh * idx_D * sizeof(bf16_t)));
    for (size_t i = 0; i < size_t(T) * idx_qh * idx_D; ++i) iq[i] = f32_to_bf16(0.2f + 0.1f * dist(rng));

    auto* sc = static_cast<float*>(metal_alloc_shared(size_t(T) * n_blk_300k * sizeof(float)));
    auto* sel = static_cast<int32_t*>(metal_alloc_shared(size_t(T) * btopk * sizeof(int32_t)));

    // 1. Single-stream paged prefill at pos = 300,000 - T (valid_blocks = 74996..75000)
    const int pos_offset = n_blk_300k * comp - T;
    op_qsa_indexer_select_paged(sel, sc, iq, pk_pool, pk_elems * sizeof(bf16_t),
                                bt_single, num_pages_300k, T, pos_offset, n_blk_300k,
                                idx_qh, idx_D, comp, btopk);
    (void)metal_sync(nullptr);

    // Verify row 0 and row T-1 against exact CPU sort of the GPU-produced scores (tests streaming radix topk + ties!)
    int mm_single = 0;
    int above_32k_cnt = 0;
    for (int t : {0, T - 1}) {
        const int valid_b = (pos_offset + t + 1) / comp;
        const float* sc_row = sc + size_t(t) * n_blk_300k;
        std::vector<std::pair<uint32_t, int>> cpu_sc(valid_b);
        for (int b = 0; b < valid_b; ++b) {
            float s = sc_row[b];
            uint32_t k = std::isnan(s) ? 0xFFFFFFFFu : [&]() {
                float mx = s > 0.0f ? s : 0.0f;
                uint32_t u = 0;
                std::memcpy(&u, &mx, sizeof(u));
                return u;
            }();
            cpu_sc[b] = {k, b};
        }
        std::sort(cpu_sc.begin(), cpu_sc.end());
        std::vector<int> ref_sel;
        ref_sel.reserve(btopk);
        for (int i = valid_b - btopk; i < valid_b; ++i) ref_sel.push_back(cpu_sc[i].second);
        std::sort(ref_sel.begin(), ref_sel.end());
        for (int i = 0; i < btopk; ++i) {
            int g = sel[size_t(t) * btopk + size_t(i)];
            if (g != ref_sel[i]) ++mm_single;
            if (t == T - 1 && g >= 32768) ++above_32k_cnt;
        }
    }
    if (mm_single == 0 && above_32k_cnt >= 500) {
        std::printf("[PASS] qsa_indexer_300k_single_paged (75000 blks): 0 / %d mismatches (above_32k=%d/512)\n",
                    2 * btopk, above_32k_cnt);
    } else {
        std::fprintf(stderr, "[FAIL] qsa_indexer_300k_single_paged: %d mismatches, above_32k=%d\n",
                     mm_single, above_32k_cnt);
        ++g_failures;
    }

    // 2. Heterogeneous W=4 multi-stream: Stream 0 = 300K (75000 blks, streaming), Streams 1..3 = 66K (16512 blks, cached)
    const int W = 4;
    const int bt_stride = num_pages_300k;
    const int score_stride = n_blk_300k;
    auto* bt_multi = static_cast<int32_t*>(metal_alloc_shared(size_t(W) * bt_stride * sizeof(int32_t)));
    for (int s = 0; s < W; ++s) {
        std::memcpy(bt_multi + size_t(s) * bt_stride, bt_single, size_t(bt_stride) * sizeof(int32_t));
    }
    int cb_arr[4] = {n_blk_300k, n_blk_66k, n_blk_66k - 17, n_blk_66k - 33};
    int sp_arr[4] = {1, 1, 1, 1};
    op_qsa_indexer_select_paged_multi(sel, sc, score_stride, iq, pk_pool, pk_elems * sizeof(bf16_t),
                                      bt_multi, bt_stride, cb_arr, sp_arr, W,
                                      idx_qh, idx_D, comp, btopk);
    (void)metal_sync(nullptr);

    int mm_multi = 0;
    int s0_above_32k = 0;
    for (int s = 0; s < W; ++s) {
        const int valid_b = cb_arr[s];
        const float* sc_row = sc + size_t(s) * score_stride;
        std::vector<std::pair<uint32_t, int>> cpu_sc(valid_b);
        for (int b = 0; b < valid_b; ++b) {
            float sv = sc_row[b];
            uint32_t k = std::isnan(sv) ? 0xFFFFFFFFu : [&]() {
                float mx = sv > 0.0f ? sv : 0.0f;
                uint32_t u = 0;
                std::memcpy(&u, &mx, sizeof(u));
                return u;
            }();
            cpu_sc[b] = {k, b};
        }
        std::sort(cpu_sc.begin(), cpu_sc.end());
        std::vector<int> ref_sel;
        ref_sel.reserve(btopk);
        for (int i = valid_b - btopk; i < valid_b; ++i) ref_sel.push_back(cpu_sc[i].second);
        std::sort(ref_sel.begin(), ref_sel.end());
        for (int i = 0; i < btopk; ++i) {
            int g = sel[size_t(s) * btopk + size_t(i)];
            if (g != ref_sel[i]) ++mm_multi;
            if (s == 0 && g >= 32768) ++s0_above_32k;
        }
    }
    if (mm_multi == 0 && s0_above_32k >= 500) {
        std::printf("[PASS] qsa_indexer_300k_hetero_multi_W4 (300K+3x66K): 0 / %d mismatches (s0_above_32k=%d/512)\n",
                    W * btopk, s0_above_32k);
    } else {
        std::fprintf(stderr, "[FAIL] qsa_indexer_300k_hetero_multi_W4: %d mismatches, s0_above_32k=%d\n",
                     mm_multi, s0_above_32k);
        ++g_failures;
    }

    metal_free_shared(pk_pool);
    metal_free_shared(bt_single);
    metal_free_shared(bt_multi);
    metal_free_shared(iq);
    metal_free_shared(sc);
    metal_free_shared(sel);
}

void test_pass3_hlo_kernels() {
    // 1. Dense Q8 Prefill v2 (qwen4_gemm_mma_q8_v2_kernel): M=64, N=2048, K=2048 (full_sg_m + fast_bf4!)
    test_affine_linear(8, 64, 64, 2048, 2048);
    // 2. Narrow-N Q8 Prefill MMA (M=64, N=260, K=2048)
    test_affine_linear(8, 64, 64, 260, 2048);
    // 3. Narrow-N BF16 Prefill MMA (qwen4_gemm_mma_bf16_32x32_k64_kernel): moe_gate shape M=64, N=256, K=2048 (out_f32=true)
    {
        const int M = 64, N = 256, K = 2048;
        std::mt19937 rng(991);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        auto* x_dev = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * K * sizeof(bf16_t)));
        auto* w_dev = static_cast<bf16_t*>(metal_alloc_shared(size_t(N) * K * sizeof(bf16_t)));
        auto* y_f32 = static_cast<float*>(metal_alloc_shared(size_t(M) * N * sizeof(float)));
        std::vector<float> x_ref(size_t(M) * K), w_ref(size_t(N) * K);
        for (size_t i = 0; i < x_ref.size(); ++i) { x_dev[i] = f32_to_bf16(dist(rng)); x_ref[i] = bf16_to_f32(x_dev[i]); }
        for (size_t i = 0; i < w_ref.size(); ++i) { w_dev[i] = f32_to_bf16(dist(rng)); w_ref[i] = bf16_to_f32(w_dev[i]); }
        QuantLinear ql{};
        ql.bf16_weight = w_dev;
        ql.E = 1; ql.N = N; ql.K = K; ql.bits = 0; ql.group_size = 0;
        metal_begin_step_batch();
        op_linear(nullptr, y_f32, x_dev, ql, M, true);
        metal_end_step_batch();
        (void)metal_sync(nullptr);
        std::vector<float> ref(size_t(M) * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += double(x_ref[size_t(m) * K + k]) * double(w_ref[size_t(n) * K + k]);
                ref[size_t(m) * N + n] = float(acc);
            }
        }
        std::vector<float> got(y_f32, y_f32 + size_t(M) * N);
        check_close("p3_bf16_32x32_k64_M64_N256_K2048", got, ref, 2e-2f);
        metal_free_shared(x_dev);
        metal_free_shared(w_dev);
        metal_free_shared(y_f32);
    }
}

void test_pass5_prefill_kernels() {
    // 1. P3A: Strided GDN conv_silu + qk_norm_gates + gated_rmsnorm + HC vec4 kernels
    {
        const int T = 64, Hk = 16, Dk = 128, Hv = 32, Dv = 128, K = 4;
        const int C = 2 * Hk * Dk + Hv * Dv;  // 8192
        const int fused_stride = C + Hv * Dv + 2 * Hv;  // 12352
        std::mt19937 rng(5001);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

        auto* fused = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * fused_stride * sizeof(bf16_t)));
        auto* conv_w = static_cast<bf16_t*>(metal_alloc_shared(size_t(C) * K * sizeof(bf16_t)));
        auto* conv_st = static_cast<bf16_t*>(metal_alloc_shared(size_t(K - 1) * C * sizeof(bf16_t)));
        auto* conv_out = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        auto* g_out = static_cast<float*>(metal_alloc_shared(size_t(T) * Hv * sizeof(float)));
        auto* b_out = static_cast<float*>(metal_alloc_shared(size_t(T) * Hv * sizeof(float)));
        auto* A_log = static_cast<float*>(metal_alloc_shared(size_t(Hv) * sizeof(float)));
        auto* dt_bias = static_cast<float*>(metal_alloc_shared(size_t(Hv) * sizeof(float)));
        auto* y_io = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * Hv * Dv * sizeof(bf16_t)));
        auto* norm_w = static_cast<float*>(metal_alloc_shared(size_t(Dv) * sizeof(float)));

        for (size_t i = 0; i < size_t(T) * fused_stride; ++i) fused[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(C) * K; ++i) conv_w[i] = f32_to_bf16(dist(rng));
        std::vector<bf16_t> st_init(size_t(K - 1) * C);
        for (size_t i = 0; i < st_init.size(); ++i) { st_init[i] = f32_to_bf16(dist(rng)); conv_st[i] = st_init[i]; }
        for (int i = 0; i < Hv; ++i) { A_log[i] = -1.5f + 0.2f * dist(rng); dt_bias[i] = 0.3f * dist(rng); }
        for (size_t i = 0; i < size_t(T) * Hv * Dv; ++i) y_io[i] = f32_to_bf16(dist(rng));
        for (int i = 0; i < Dv; ++i) norm_w[i] = 0.8f + 0.3f * dist(rng);

        // Save y_init for gated_rmsnorm ref
        std::vector<float> y_init(size_t(T) * Hv * Dv);
        for (size_t i = 0; i < y_init.size(); ++i) y_init[i] = bf16_to_f32(y_io[i]);

        metal_begin_step_batch();
        op_gdn_conv_silu(conv_out, conv_st, fused, conv_w, T, C, K, fused_stride);
        op_gdn_qk_norm_gates(conv_out, g_out, b_out, fused + C + Hv * Dv, fused + C + Hv * Dv + Hv,
                             A_log, dt_bias, T, Hk, Dk, Hv, Dv, fused_stride);
        op_gdn_gated_rmsnorm(y_io, fused + C, norm_w, T, Hv, Dv, false, 1e-6f, fused_stride);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        // CPU ref for strided conv_silu + state save
        std::vector<float> conv_ref(size_t(T) * C, 0.0f);
        auto get_in = [&](int t, int c) -> float {
            if (t < 0) return bf16_to_f32(st_init[size_t(t + (K - 1)) * C + c]);
            return bf16_to_f32(fused[size_t(t) * fused_stride + c]);
        };
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < C; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += get_in(t - (K - 1) + k, c) * bf16_to_f32(conv_w[size_t(c) * K + k]);
                conv_ref[size_t(t) * C + c] = acc / (1.0f + std::exp(-acc));
            }
        }
        // Check conv_st matches last K-1 rows of fused[:, 0:C]
        std::vector<float> st_ref(size_t(K - 1) * C), st_got(size_t(K - 1) * C);
        for (int s = 0; s < K - 1; ++s) {
            for (int c = 0; c < C; ++c) {
                st_ref[size_t(s) * C + c] = get_in(T - (K - 1) + s, c);
                st_got[size_t(s) * C + c] = bf16_to_f32(conv_st[size_t(s) * C + c]);
            }
        }
        check_close("p5_strided_gdn_conv_state", st_got, st_ref, 1e-5f);

        // Check V slice of conv_out (untouched by qk_norm_gates)
        std::vector<float> v_got(size_t(T) * Hv * Dv), v_ref(size_t(T) * Hv * Dv);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < Hv * Dv; ++i) {
                v_got[size_t(t) * Hv * Dv + i] = bf16_to_f32(conv_out[size_t(t) * C + 2 * Hk * Dk + i]);
                v_ref[size_t(t) * Hv * Dv + i] = conv_ref[size_t(t) * C + 2 * Hk * Dk + i];
            }
        }
        check_close("p5_strided_gdn_conv_silu_v", v_got, v_ref, 1e-2f);

        // Check g_out / b_out from strided a/b
        std::vector<float> g_ref(size_t(T) * Hv), b_ref(size_t(T) * Hv);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < Hv; ++h) {
                float a = bf16_to_f32(fused[size_t(t) * fused_stride + C + Hv * Dv + h]);
                float b = bf16_to_f32(fused[size_t(t) * fused_stride + C + Hv * Dv + Hv + h]);
                float sp = std::log1p(std::exp(a + dt_bias[h]));
                g_ref[size_t(t) * Hv + h] = std::exp(-std::exp(A_log[h]) * sp);
                b_ref[size_t(t) * Hv + h] = 1.0f / (1.0f + std::exp(-b));
            }
        }
        check_close("p5_strided_gdn_gates_g", std::vector<float>(g_out, g_out + size_t(T) * Hv), g_ref, 1e-4f);
        check_close("p5_strided_gdn_gates_b", std::vector<float>(b_out, b_out + size_t(T) * Hv), b_ref, 1e-4f);

        // Check gated_rmsnorm from strided z
        std::vector<float> gn_ref(size_t(T) * Hv * Dv), gn_got(size_t(T) * Hv * Dv);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < Hv; ++h) {
                float ss = 0.0f;
                for (int d = 0; d < Dv; ++d) { float v = y_init[(size_t(t) * Hv + h) * Dv + d]; ss += v * v; }
                float inv = 1.0f / std::sqrt(ss / float(Dv) + 1e-6f);
                for (int d = 0; d < Dv; ++d) {
                    float z = bf16_to_f32(fused[size_t(t) * fused_stride + C + h * Dv + d]);
                    float silu_z = z / (1.0f + std::exp(-z));
                    gn_ref[(size_t(t) * Hv + h) * Dv + d] = y_init[(size_t(t) * Hv + h) * Dv + d] * inv * norm_w[d] * silu_z;
                    gn_got[(size_t(t) * Hv + h) * Dv + d] = bf16_to_f32(y_io[(size_t(t) * Hv + h) * Dv + d]);
                }
            }
        }
        check_close("p5_strided_gdn_gated_rmsnorm", gn_got, gn_ref, 1e-2f);

        metal_free_shared(fused); metal_free_shared(conv_w); metal_free_shared(conv_st);
        metal_free_shared(conv_out); metal_free_shared(g_out); metal_free_shared(b_out);
        metal_free_shared(A_log); metal_free_shared(dt_bias); metal_free_shared(y_io); metal_free_shared(norm_w);
    }

    // 2. P3A: HC write_and_norm vec4 + mix_streams vec4
    {
        const int M = 64, HC = 4, H = 2048;
        std::mt19937 rng(5002);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        auto* hyper = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * HC * H * sizeof(bf16_t)));
        auto* normed = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * HC * H * sizeof(bf16_t)));
        auto* branch = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * H * sizeof(bf16_t)));
        auto* inj_w = static_cast<float*>(metal_alloc_shared(size_t(M) * HC * sizeof(float)));
        auto* nsc = static_cast<float*>(metal_alloc_shared(size_t(HC) * H * sizeof(float)));
        auto* mix_up = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * HC * H * sizeof(bf16_t)));
        auto* mixed = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * H * sizeof(bf16_t)));

        std::vector<float> h_init(size_t(M) * HC * H);
        for (size_t i = 0; i < h_init.size(); ++i) { hyper[i] = f32_to_bf16(dist(rng)); h_init[i] = bf16_to_f32(hyper[i]); }
        for (size_t i = 0; i < size_t(M) * H; ++i) branch[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(M) * HC; ++i) inj_w[i] = dist(rng);
        for (int i = 0; i < HC * H; ++i) nsc[i] = 0.8f + 0.4f * dist(rng);
        for (size_t i = 0; i < size_t(M) * HC * H; ++i) mix_up[i] = f32_to_bf16(dist(rng));

        metal_begin_step_batch();
        op_hc_write_and_norm(hyper, normed, branch, inj_w, nsc, M, HC, H, true, 1e-6f);
        op_hc_mix_streams(mixed, normed, mix_up, M, HC, H);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        std::vector<float> h_ref(size_t(M) * HC * H), n_ref(size_t(M) * HC * H), m_ref(size_t(M) * H, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < HC; ++c) {
                float ss = 0.0f;
                for (int h = 0; h < H; ++h) {
                    float v = bf16_to_f32(f32_to_bf16(h_init[(size_t(m) * HC + c) * H + h] + bf16_to_f32(branch[size_t(m) * H + h]) * inj_w[m * HC + c]));
                    h_ref[(size_t(m) * HC + c) * H + h] = v;
                    ss += v * v;
                }
                float inv = 1.0f / std::sqrt(ss / float(H) + 1e-6f);
                for (int h = 0; h < H; ++h) {
                    float nv = h_ref[(size_t(m) * HC + c) * H + h] * inv * nsc[size_t(c) * H + h];
                    n_ref[(size_t(m) * HC + c) * H + h] = nv;
                    float g = 1.0f / (1.0f + std::exp(-bf16_to_f32(mix_up[(size_t(m) * HC + c) * H + h])));
                    m_ref[size_t(m) * H + h] += (g * bf16_to_f32(f32_to_bf16(nv))) / float(HC);
                }
            }
        }
        std::vector<float> h_got(h_ref.size()), n_got(n_ref.size()), m_got(m_ref.size());
        for (size_t i = 0; i < h_got.size(); ++i) { h_got[i] = bf16_to_f32(hyper[i]); n_got[i] = bf16_to_f32(normed[i]); }
        for (size_t i = 0; i < m_got.size(); ++i) m_got[i] = bf16_to_f32(mixed[i]);
        check_close("p5_hc_write_vec4", h_got, h_ref, 1e-2f);
        check_close("p5_hc_norm_vec4", n_got, n_ref, 1.5e-2f);
        check_close("p5_hc_mix_vec4", m_got, m_ref, 2e-2f);

        metal_free_shared(hyper); metal_free_shared(normed); metal_free_shared(branch);
        metal_free_shared(inj_w); metal_free_shared(nsc); metal_free_shared(mix_up); metal_free_shared(mixed);
    }

    // 3. P3B: Chunkwise Parallel WY GDN (T=32, T=73 non-multiple tail, T=512 full chunk + timing!)
    for (int T : {32, 73, 512}) {
        const int Hk = 16, Dk = 128, Hv = 32, Dv = 128;
        const int C = 2 * Hk * Dk + Hv * Dv;
        std::mt19937 rng(5100 + T);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::uniform_real_distribution<float> gdist(0.65f, 0.99f);
        std::uniform_real_distribution<float> bdist(0.05f, 0.85f);

        auto* conv = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        auto* g_dev = static_cast<float*>(metal_alloc_shared(size_t(T) * Hv * sizeof(float)));
        auto* b_dev = static_cast<float*>(metal_alloc_shared(size_t(T) * Hv * sizeof(float)));
        auto* st_dev = static_cast<float*>(metal_alloc_shared(size_t(Hv) * Dv * Dk * sizeof(float)));
        auto* y_dev = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * Hv * Dv * sizeof(bf16_t)));

        // Realistic L2-normalized Q/K (as produced by op_gdn_qk_norm_gates) + random V
        const float q_scale = 1.0f / std::sqrt(float(Dk));
        for (int t = 0; t < T; ++t) {
            bf16_t* row = conv + size_t(t) * C;
            for (int hk = 0; hk < Hk; ++hk) {
                float sq = 0.0f, sk = 0.0f;
                float qtmp[128], ktmp[128];
                for (int d = 0; d < Dk; ++d) {
                    qtmp[d] = dist(rng); ktmp[d] = dist(rng);
                    sq += qtmp[d] * qtmp[d]; sk += ktmp[d] * ktmp[d];
                }
                float iq = q_scale / std::sqrt(sq + 1e-6f);
                float ik = 1.0f / std::sqrt(sk + 1e-6f);
                for (int d = 0; d < Dk; ++d) {
                    row[hk * Dk + d] = f32_to_bf16(qtmp[d] * iq);
                    row[Hk * Dk + hk * Dk + d] = f32_to_bf16(ktmp[d] * ik);
                }
            }
            for (int i = 0; i < Hv * Dv; ++i) row[2 * Hk * Dk + i] = f32_to_bf16(dist(rng));
        }
        for (int i = 0; i < T * Hv; ++i) { g_dev[i] = gdist(rng); b_dev[i] = bdist(rng); }
        std::vector<float> st_init(size_t(Hv) * Dv * Dk);
        for (size_t i = 0; i < st_init.size(); ++i) { st_init[i] = dist(rng) * 0.2f; st_dev[i] = st_init[i]; }

        auto t0 = std::chrono::steady_clock::now();
        metal_begin_step_batch();
        op_gdn_recurrence(y_dev, st_dev, conv, g_dev, b_dev, T, Hk, Dk, Hv, Dv);
        metal_end_step_batch();
        (void)metal_sync(nullptr);
        double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        // Check first 4 Hv heads (sufficient & fast on CPU for T=512!) against exact FP32 recurrent reference
        const int check_hv = (T == 512) ? 4 : Hv;
        std::vector<float> y_got, y_ref, st_got, st_ref;
        y_got.reserve(size_t(T) * check_hv * Dv);
        y_ref.reserve(size_t(T) * check_hv * Dv);
        st_got.reserve(size_t(check_hv) * Dv * Dk);
        st_ref.reserve(size_t(check_hv) * Dv * Dk);
        for (int hv = 0; hv < check_hv; ++hv) {
            int hk = hv / (Hv / Hk);
            std::vector<float> S(st_init.begin() + size_t(hv) * Dv * Dk,
                                 st_init.begin() + size_t(hv + 1) * Dv * Dk);
            for (int t = 0; t < T; ++t) {
                const bf16_t* row = conv + size_t(t) * C;
                const bf16_t* qp = row + hk * Dk;
                const bf16_t* kp = row + Hk * Dk + hk * Dk;
                const bf16_t* vp = row + 2 * Hk * Dk + hv * Dv;
                float gt = g_dev[t * Hv + hv];
                float bt = b_dev[t * Hv + hv];
                for (int dv = 0; dv < Dv; ++dv) {
                    float* sp = S.data() + size_t(dv) * Dk;
                    float kv_mem = 0.0f;
                    for (int dk = 0; dk < Dk; ++dk) {
                        sp[dk] *= gt;
                        kv_mem += sp[dk] * bf16_to_f32(kp[dk]);
                    }
                    float delta = (bf16_to_f32(vp[dv]) - kv_mem) * bt;
                    float out = 0.0f;
                    for (int dk = 0; dk < Dk; ++dk) {
                        sp[dk] += bf16_to_f32(kp[dk]) * delta;
                        out += sp[dk] * bf16_to_f32(qp[dk]);
                    }
                    y_ref.push_back(out);
                    y_got.push_back(bf16_to_f32(y_dev[size_t(t) * Hv * Dv + hv * Dv + dv]));
                }
            }
            for (size_t i = 0; i < size_t(Dv) * Dk; ++i) {
                st_ref.push_back(S[i]);
                st_got.push_back(st_dev[size_t(hv) * Dv * Dk + i]);
            }
        }
        char lbl_y[64], lbl_s[64];
        std::snprintf(lbl_y, sizeof(lbl_y), "p5_gdn_wy_T%d_y", T);
        std::snprintf(lbl_s, sizeof(lbl_s), "p5_gdn_wy_T%d_state", T);
        check_close(lbl_y, y_got, y_ref, 5e-3f);
        check_close(lbl_s, st_got, st_ref, 2e-3f);
        if (T == 512) {
            // Timed 30-layer steady-state burst for T=512
            auto tb0 = std::chrono::steady_clock::now();
            metal_begin_step_batch();
            for (int r = 0; r < 30; ++r) {
                op_gdn_recurrence(y_dev, st_dev, conv, g_dev, b_dev, T, Hk, Dk, Hv, Dv);
            }
            metal_end_step_batch();
            (void)metal_sync(nullptr);
            double burst30_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
            std::printf("[BENCH] p5_gdn_wy_T512: 1-layer=%.3f ms, 30-layer=%.3f ms\n", elapsed_ms, burst30_ms);
        }

        metal_free_shared(conv); metal_free_shared(g_dev); metal_free_shared(b_dev);
        metal_free_shared(st_dev); metal_free_shared(y_dev);
    }

    // 4. P2: Multi-Query Tiled BF16 QSA Prefill (dense, sparse odd-T, 0%-overlap sparse, mixed 2051->2052 boundary, attention-sink!)
    {
        Qwen4Config cfg{};
        const int n_q = cfg.num_attention_heads;      // 16
        const int n_kv = cfg.num_key_value_heads;     // 2
        const int D = cfg.head_dim;                   // 256
        const int comp = cfg.indexer_compress_ratio;  // 4
        const int btopk = cfg.indexer_block_topk();   // 512
        const int max_pos = 4200;
        const int n_pages = (max_pos + 15) / 16;

        Qwen4KvPool pool_q8;
        std::string err;
        if (!pool_q8.init(cfg, (n_pages + 16) * 16, KvQuantMode::kQ8, &err)) {
            std::fprintf(stderr, "[FAIL] p5_qsa_mq2 pool init: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        std::vector<int32_t> pages;
        if (!pool_q8.alloc_pages(n_pages, pages) || int(pages.size()) < n_pages) {
            std::fprintf(stderr, "[FAIL] p5_qsa_mq2 alloc_pages(%d) failed\n", n_pages);
            ++g_failures;
            return;
        }
        auto* bt = static_cast<int32_t*>(metal_alloc_shared(size_t(n_pages) * sizeof(int32_t)));
        for (int i = 0; i < n_pages; ++i) bt[i] = pages[i];

        std::mt19937 rng(5200);
        std::uniform_real_distribution<float> dist(-0.7f, 0.7f);

        // Populate Q8 K/V pages directly with realistic values + attention-sink spikes at pos 0..3!
        struct Q8Head256Host {
            int8_t q[256];
            uint16_t scale[8];  // fp16 (matches kernels/metal/qwen4_qsa.metal Q8Head256!)
        };
        static_assert(sizeof(Q8Head256Host) == 272, "Q8Head256 size");
        auto f32_to_fp16_bits = [](float f) -> uint16_t {
            __fp16 h = static_cast<__fp16>(f);
            uint16_t bits = 0;
            std::memcpy(&bits, &h, 2);
            return bits;
        };
        auto fp16_bits_to_f32 = [](uint16_t bits) -> float {
            __fp16 h;
            std::memcpy(&h, &bits, 2);
            return static_cast<float>(h);
        };
        auto* k_pool = reinterpret_cast<Q8Head256Host*>(pool_q8.k_layers[0]);
        auto* v_pool = reinterpret_cast<Q8Head256Host*>(pool_q8.v_layers[0]);
        for (int p = 0; p < max_pos; ++p) {
            const size_t phys_tok = size_t(bt[p >> 4]) * 16ULL + size_t(p & 15);
            const float amp = (p < 4) ? 12.0f : 1.0f;  // realistic attention-sink spike (BF16-safe!)
            for (int kh = 0; kh < n_kv; ++kh) {
                auto& khp = k_pool[phys_tok * n_kv + kh];
                auto& vhp = v_pool[phys_tok * n_kv + kh];
                for (int g = 0; g < 8; ++g) {
                    khp.scale[g] = f32_to_fp16_bits(amp * (0.005f + 0.004f * std::fabs(dist(rng))));
                    vhp.scale[g] = f32_to_fp16_bits((p < 4 ? 10.0f : 1.0f) * (0.005f + 0.004f * std::fabs(dist(rng))));
                }
                for (int d = 0; d < D; ++d) {
                    khp.q[d] = static_cast<int8_t>(int(rng() % 255) - 127);
                    vhp.q[d] = static_cast<int8_t>(int(rng() % 255) - 127);
                }
            }
        }

        auto run_case = [&](const char* label, int T, int pos_offset, bool has_sparse, int overlap_mode) {
            auto* q_in = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * n_q * D * sizeof(bf16_t)));
            auto* g_in = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * n_q * D * sizeof(bf16_t)));
            auto* out = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * n_q * D * sizeof(bf16_t)));
            auto* sel = static_cast<int32_t*>(metal_alloc_shared(size_t(T) * btopk * sizeof(int32_t)));

            for (size_t i = 0; i < size_t(T) * n_q * D; ++i) {
                q_in[i] = f32_to_bf16((i % 256 < 4) ? (2.0f * dist(rng)) : dist(rng));
                g_in[i] = f32_to_bf16(dist(rng));
            }
            for (int t = 0; t < T; ++t) {
                const int cb = (pos_offset + t + 1) / comp;
                std::vector<int> blks;
                if (cb > btopk) {
                    if (overlap_mode == 0) {
                        // ~85% realistic overlap: always include 0..449 + token-varying 62 blocks
                        for (int b = 0; b < 450; ++b) blks.push_back(b);
                        int start = 450 + (t * 7) % std::max(1, cb - 450 - 62);
                        for (int i = 0; i < 62; ++i) blks.push_back(start + i);
                    } else {
                        // Adversarial 0% overlap between even & odd tokens (cb >= 1024)
                        int base = (t & 1) ? 512 : 0;
                        for (int i = 0; i < btopk; ++i) blks.push_back(base + i);
                    }
                    std::sort(blks.begin(), blks.end());
                    for (int i = 0; i < btopk; ++i) sel[size_t(t) * btopk + i] = blks[i];
                } else {
                    for (int i = 0; i < btopk; ++i) sel[size_t(t) * btopk + i] = i;
                }
            }

            metal_begin_step_batch();
            op_qsa_prefill_attn_paged(out, q_in, g_in, pool_q8.k_layers[0], pool_q8.v_layers[0],
                                      pool_q8.kv_layer_bytes(), bt, n_pages, has_sparse ? sel : nullptr,
                                      T, pos_offset, n_q, n_kv, D, comp, btopk, has_sparse, true);
            metal_end_step_batch();
            (void)metal_sync(nullptr);

            // Exact CPU FP32 reference on sampled rows (first 4, middle 2, last 2)
            std::vector<int> check_rows;
            for (int t = 0; t < std::min(T, 4); ++t) check_rows.push_back(t);
            if (T > 6) { check_rows.push_back(T / 2); check_rows.push_back(T / 2 + 1); }
            if (T > 4) { check_rows.push_back(T - 2); check_rows.push_back(T - 1); }
            const float scale = 1.0f / std::sqrt(float(D));
            std::vector<float> ref, got;
            for (int t : check_rows) {
                const int kv_len = pos_offset + t + 1;
                const int cb = kv_len / comp;
                const bool use_sp = has_sparse && (cb > btopk);
                std::vector<int> pos_list;
                if (use_sp) {
                    for (int i = 0; i < btopk; ++i) {
                        int b = sel[size_t(t) * btopk + i];
                        for (int r = 0; r < comp; ++r) pos_list.push_back(b * comp + r);
                    }
                    for (int p = cb * comp; p < kv_len; ++p) pos_list.push_back(p);
                } else {
                    for (int p = 0; p < kv_len; ++p) pos_list.push_back(p);
                }
                for (int qh = 0; qh < n_q; ++qh) {
                    const int kh = qh / (n_q / n_kv);
                    const bf16_t* qp = q_in + (size_t(t) * n_q + qh) * D;
                    const bf16_t* gp = g_in + (size_t(t) * n_q + qh) * D;
                    const bf16_t* op = out + (size_t(t) * n_q + qh) * D;
                    std::vector<float> scores(pos_list.size());
                    float mx = -1e30f;
                    for (size_t i = 0; i < pos_list.size(); ++i) {
                        int p = pos_list[i];
                        const size_t phys_tok = size_t(bt[p >> 4]) * 16ULL + size_t(p & 15);
                        const auto& khp = k_pool[phys_tok * n_kv + kh];
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            float kv = float(khp.q[d]) * fp16_bits_to_f32(khp.scale[d >> 5]);
                            dot += bf16_to_f32(qp[d]) * kv;
                        }
                        scores[i] = dot * scale;
                        if (scores[i] > mx) mx = scores[i];
                    }
                    float lsum = 0.0f;
                    std::vector<float> probs(pos_list.size());
                    for (size_t i = 0; i < pos_list.size(); ++i) {
                        probs[i] = std::exp(scores[i] - mx);
                        lsum += probs[i];
                    }
                    float inv_l = 1.0f / lsum;
                    for (int d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        for (size_t i = 0; i < pos_list.size(); ++i) {
                            int p = pos_list[i];
                            const size_t phys_tok = size_t(bt[p >> 4]) * 16ULL + size_t(p & 15);
                            const auto& vhp = v_pool[phys_tok * n_kv + kh];
                            float vv = float(vhp.q[d]) * fp16_bits_to_f32(vhp.scale[d >> 5]);
                            acc += probs[i] * vv;
                        }
                        float gate = 1.0f / (1.0f + std::exp(-bf16_to_f32(gp[d])));
                        ref.push_back(acc * inv_l * gate);
                        got.push_back(bf16_to_f32(op[d]));
                    }
                }
            }
            check_close(label, got, ref, 0.06f);
            metal_free_shared(q_in); metal_free_shared(g_in); metal_free_shared(out); metal_free_shared(sel);
        };

        run_case("p5_qsa_mq4_dense_T64", 64, 0, false, 0);
        run_case("p5_qsa_mq4_sparse_odd_T65", 65, 4096, true, 0);
        run_case("p5_qsa_mq4_sparse_0pct_overlap_T16", 16, 4096, true, 1);
        run_case("p5_qsa_mq4_mixed_boundary_2044_T16", 16, 2044, true, 0);

        // Quick isolated timing for T=512 sparse QSA (x10 layers) with realistic 85% overlap!
        {
            const int Tb = 512, pos_b = 3584;
            auto* q_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(Tb) * n_q * D * sizeof(bf16_t)));
            auto* g_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(Tb) * n_q * D * sizeof(bf16_t)));
            auto* o_b = static_cast<bf16_t*>(metal_alloc_shared(size_t(Tb) * n_q * D * sizeof(bf16_t)));
            auto* s_b = static_cast<int32_t*>(metal_alloc_shared(size_t(Tb) * btopk * sizeof(int32_t)));
            for (size_t i = 0; i < size_t(Tb) * n_q * D; ++i) { q_b[i] = f32_to_bf16(0.1f); g_b[i] = f32_to_bf16(0.1f); }
            for (int t = 0; t < Tb; ++t) {
                const int cb = (pos_b + t + 1) / comp;
                for (int i = 0; i < 450; ++i) s_b[size_t(t) * btopk + i] = i;
                int st = 450 + (t * 3) % std::max(1, cb - 450 - 62);
                for (int i = 0; i < 62; ++i) s_b[size_t(t) * btopk + 450 + i] = st + i;
            }
            // Warmup 1 layer, then time 10 layers
            metal_begin_step_batch();
            op_qsa_prefill_attn_paged(o_b, q_b, g_b, pool_q8.k_layers[0], pool_q8.v_layers[0],
                                      pool_q8.kv_layer_bytes(), bt, n_pages, s_b, Tb, pos_b,
                                      n_q, n_kv, D, comp, btopk, true, true);
            metal_end_step_batch();
            (void)metal_sync(nullptr);
            auto tq0 = std::chrono::steady_clock::now();
            metal_begin_step_batch();
            for (int l = 0; l < 10; ++l) {
                op_qsa_prefill_attn_paged(o_b, q_b, g_b, pool_q8.k_layers[0], pool_q8.v_layers[0],
                                          pool_q8.kv_layer_bytes(), bt, n_pages, s_b, Tb, pos_b,
                                          n_q, n_kv, D, comp, btopk, true, true);
            }
            metal_end_step_batch();
            (void)metal_sync(nullptr);
            double qsa10_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq0).count();
            std::printf("[BENCH] p5_qsa_mq4_T512_sparse_85pct: 10-layer=%.3f ms\n", qsa10_ms);
            metal_free_shared(q_b); metal_free_shared(g_b); metal_free_shared(o_b); metal_free_shared(s_b);
        }

        pool_q8.release_pages(pages);
        metal_free_shared(bt);
    }

    // 5. P1B: Direct-Register Repacked Narrow-N Q8_g64 (N=260 non-multiple-of-8, K=2048, M=64)
    {
        const int M = 384, N = 260, K = 2048;
        const int pk = K / 4, gpr = K / 64, n_blks = (N + 7) / 8;
        std::mt19937 rng(5301);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

        auto* x = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * K * sizeof(bf16_t)));
        auto* w = static_cast<uint32_t*>(metal_alloc_shared(size_t(N) * pk * sizeof(uint32_t)));
        auto* s = static_cast<bf16_t*>(metal_alloc_shared(size_t(N) * gpr * sizeof(bf16_t)));
        auto* b = static_cast<bf16_t*>(metal_alloc_shared(size_t(N) * gpr * sizeof(bf16_t)));
        auto* y_raw = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * N * sizeof(bf16_t)));
        auto* y_rp = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * N * sizeof(bf16_t)));
        void* rw = metal_alloc_shared(size_t(n_blks) * gpr * 32ULL * 16ULL);
        void* rsb = metal_alloc_shared(size_t(n_blks) * gpr * 4ULL * 8ULL);

        for (size_t i = 0; i < size_t(M) * K; ++i) x[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(N) * pk; ++i) w[i] = rng();
        for (size_t i = 0; i < size_t(N) * gpr; ++i) {
            s[i] = f32_to_bf16(0.005f + 0.004f * std::fabs(dist(rng)));
            b[i] = f32_to_bf16(-0.5f * std::fabs(dist(rng)));
        }
        repack_q8_g64_cpu(rw, rsb, w, s, b, N, K);

        QuantLinear ql_raw{};
        ql_raw.weight = w; ql_raw.scales = s; ql_raw.biases = b;
        ql_raw.E = 1; ql_raw.N = N; ql_raw.K = K; ql_raw.bits = 8; ql_raw.group_size = 64;
        ql_raw.packed_k_u32 = pk; ql_raw.groups_per_row = gpr;

        QuantLinear ql_rp = ql_raw;
        ql_rp.repack_w = rw; ql_rp.repack_sb = rsb;

        metal_begin_step_batch();
        op_linear(y_raw, nullptr, x, ql_raw, M, false);
        op_linear(y_rp, nullptr, x, ql_rp, M, false);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        std::vector<float> ref(size_t(M) * N), got(size_t(M) * N);
        for (size_t i = 0; i < ref.size(); ++i) { ref[i] = bf16_to_f32(y_raw[i]); got[i] = bf16_to_f32(y_rp[i]); }
        check_close("p5_q8_repack_32x64_k64_N260_vs_raw", got, ref, 1e-4f);

        metal_free_shared(x); metal_free_shared(w); metal_free_shared(s); metal_free_shared(b);
        metal_free_shared(y_raw); metal_free_shared(y_rp); metal_free_shared(rw); metal_free_shared(rsb);
    }

    // 6. P1A: Zero-Extra-RAM Repacked Q4_g64 MoE (M=1 decode, M=4 grouped decode, M=32 prefill MMA!)
    {
        const int E = 8, N_inter = 512, N_hid = 256, top_k = 4;
        const int pk_gu = N_hid / 8, gpr_gu = N_hid / 64;
        const int pk_dn = N_inter / 8, gpr_dn = N_inter / 64;
        std::mt19937 rng(5302);
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

        auto* gw = static_cast<uint32_t*>(metal_alloc_shared(size_t(E) * N_inter * pk_gu * sizeof(uint32_t)));
        auto* gs = static_cast<bf16_t*>(metal_alloc_shared(size_t(E) * N_inter * gpr_gu * sizeof(bf16_t)));
        auto* gb = static_cast<bf16_t*>(metal_alloc_shared(size_t(E) * N_inter * gpr_gu * sizeof(bf16_t)));
        auto* uw = static_cast<uint32_t*>(metal_alloc_shared(size_t(E) * N_inter * pk_gu * sizeof(uint32_t)));
        auto* us = static_cast<bf16_t*>(metal_alloc_shared(size_t(E) * N_inter * gpr_gu * sizeof(bf16_t)));
        auto* ub = static_cast<bf16_t*>(metal_alloc_shared(size_t(E) * N_inter * gpr_gu * sizeof(bf16_t)));
        auto* dw = static_cast<uint32_t*>(metal_alloc_shared(size_t(E) * N_hid * pk_dn * sizeof(uint32_t)));
        auto* ds = static_cast<bf16_t*>(metal_alloc_shared(size_t(E) * N_hid * gpr_dn * sizeof(bf16_t)));
        auto* db = static_cast<bf16_t*>(metal_alloc_shared(size_t(E) * N_hid * gpr_dn * sizeof(bf16_t)));

        for (size_t i = 0; i < size_t(E) * N_inter * pk_gu; ++i) { gw[i] = rng(); uw[i] = rng(); }
        for (size_t i = 0; i < size_t(E) * N_inter * gpr_gu; ++i) {
            gs[i] = f32_to_bf16(0.02f + 0.01f * std::fabs(dist(rng))); gb[i] = f32_to_bf16(-0.15f);
            us[i] = f32_to_bf16(0.02f + 0.01f * std::fabs(dist(rng))); ub[i] = f32_to_bf16(-0.15f);
        }
        for (size_t i = 0; i < size_t(E) * N_hid * pk_dn; ++i) dw[i] = rng();
        for (size_t i = 0; i < size_t(E) * N_hid * gpr_dn; ++i) {
            ds[i] = f32_to_bf16(0.02f + 0.01f * std::fabs(dist(rng))); db[i] = f32_to_bf16(-0.15f);
        }

        void* gu_rw = metal_alloc_shared(size_t(E) * (N_inter / 8) * gpr_gu * 32ULL * 16ULL);
        void* gu_rsb = metal_alloc_shared(size_t(E) * (N_inter / 8) * gpr_gu * 4ULL * 2ULL * 8ULL);
        void* dn_rw = metal_alloc_shared(size_t(E) * (N_hid / 8) * gpr_dn * 32ULL * 8ULL);
        void* dn_rsb = metal_alloc_shared(size_t(E) * (N_hid / 8) * gpr_dn * 4ULL * 8ULL);
        repack_q4_g64_gu_cpu(gu_rw, gu_rsb, gw, gs, gb, uw, us, ub, E, N_inter, N_hid);
        repack_q4_g64_single_cpu(dn_rw, dn_rsb, dw, ds, db, E, N_hid, N_inter);

        QuantLinear sg_raw{}, su_raw{}, sd_raw{};
        sg_raw.weight = gw; sg_raw.scales = gs; sg_raw.biases = gb;
        sg_raw.E = E; sg_raw.N = N_inter; sg_raw.K = N_hid; sg_raw.bits = 4; sg_raw.group_size = 64;
        sg_raw.packed_k_u32 = pk_gu; sg_raw.groups_per_row = gpr_gu;
        su_raw = sg_raw; su_raw.weight = uw; su_raw.scales = us; su_raw.biases = ub;
        sd_raw.weight = dw; sd_raw.scales = ds; sd_raw.biases = db;
        sd_raw.E = E; sd_raw.N = N_hid; sd_raw.K = N_inter; sd_raw.bits = 4; sd_raw.group_size = 64;
        sd_raw.packed_k_u32 = pk_dn; sd_raw.groups_per_row = gpr_dn;

        QuantLinear sg_rp = sg_raw, su_rp = su_raw, sd_rp = sd_raw;
        sg_rp.weight = nullptr; sg_rp.scales = nullptr; sg_rp.biases = nullptr;
        sg_rp.repack_w = gu_rw; sg_rp.repack_sb = gu_rsb;
        su_rp.weight = nullptr; su_rp.scales = nullptr; su_rp.biases = nullptr;
        su_rp.repack_w = gu_rw; su_rp.repack_sb = gu_rsb;
        sd_rp.weight = nullptr; sd_rp.scales = nullptr; sd_rp.biases = nullptr;
        sd_rp.repack_w = dn_rw; sd_rp.repack_sb = dn_rsb;

        for (int M : {1, 4, 32}) {
            const int pairs = M * top_k;
            const int max_tiles = pairs + E;
            auto* x = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * N_hid * sizeof(bf16_t)));
            auto* ids = static_cast<int32_t*>(metal_alloc_shared(size_t(pairs) * sizeof(int32_t)));
            auto* tw = static_cast<float*>(metal_alloc_shared(size_t(pairs) * sizeof(float)));
            auto* sh_o = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * N_hid * sizeof(bf16_t)));
            auto* sh_g = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * sizeof(bf16_t)));
            auto* inter1 = static_cast<bf16_t*>(metal_alloc_shared(size_t(pairs) * N_inter * sizeof(bf16_t)));
            auto* inter2 = static_cast<bf16_t*>(metal_alloc_shared(size_t(pairs) * N_inter * sizeof(bf16_t)));
            auto* dn1 = static_cast<bf16_t*>(metal_alloc_shared(size_t(pairs) * N_hid * sizeof(bf16_t)));
            auto* dn2 = static_cast<bf16_t*>(metal_alloc_shared(size_t(pairs) * N_hid * sizeof(bf16_t)));
            auto* sp = static_cast<int32_t*>(metal_alloc_shared(size_t(pairs) * sizeof(int32_t)));
            auto* eo = static_cast<int32_t*>(metal_alloc_shared(size_t(E + 1) * sizeof(int32_t)));
            auto* tm = static_cast<int32_t*>(metal_alloc_shared(size_t(max_tiles) * 3 * sizeof(int32_t)));
            auto* tc = static_cast<int32_t*>(metal_alloc_shared(sizeof(int32_t)));
            auto* out_raw = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * N_hid * sizeof(bf16_t)));
            auto* out_rp = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * N_hid * sizeof(bf16_t)));

            for (size_t i = 0; i < size_t(M) * N_hid; ++i) { x[i] = f32_to_bf16(dist(rng)); sh_o[i] = f32_to_bf16(dist(rng)); }
            for (int m = 0; m < M; ++m) {
                sh_g[m] = f32_to_bf16(dist(rng));
                for (int k = 0; k < top_k; ++k) {
                    ids[m * top_k + k] = (m * 3 + k * 2) % E;
                    tw[m * top_k + k] = 1.0f / float(top_k);
                }
            }

            metal_begin_step_batch();
            if (M == 1) {
                op_moe_gate_up_swiglu(inter1, x, ids, sg_raw, su_raw, M, top_k);
                op_moe_down_combine(out_raw, inter1, ids, tw, sd_raw, sh_o, sh_g, M, top_k);
                op_moe_gate_up_swiglu(inter2, x, ids, sg_rp, su_rp, M, top_k);
                op_moe_down_combine(out_rp, inter2, ids, tw, sd_rp, sh_o, sh_g, M, top_k);
            } else {
                op_moe_prefill_grouped(out_raw, inter1, dn1, sp, eo, tm, tc, x, ids, tw, sg_raw, su_raw, sd_raw, sh_o, sh_g, M, E, top_k);
                op_moe_prefill_grouped(out_rp, inter2, dn2, sp, eo, tm, tc, x, ids, tw, sg_rp, su_rp, sd_rp, sh_o, sh_g, M, E, top_k);
            }
            metal_end_step_batch();
            (void)metal_sync(nullptr);

            std::vector<float> ref(size_t(M) * N_hid), got(size_t(M) * N_hid);
            for (size_t i = 0; i < ref.size(); ++i) { ref[i] = bf16_to_f32(out_raw[i]); got[i] = bf16_to_f32(out_rp[i]); }
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "p5_moe_q4_repack_M%d_vs_raw", M);
            check_close(lbl, got, ref, (M >= 13) ? 0.03f : 0.015f);

            metal_free_shared(x); metal_free_shared(ids); metal_free_shared(tw);
            metal_free_shared(sh_o); metal_free_shared(sh_g);
            metal_free_shared(inter1); metal_free_shared(inter2);
            metal_free_shared(dn1); metal_free_shared(dn2);
            metal_free_shared(sp); metal_free_shared(eo); metal_free_shared(tm); metal_free_shared(tc);
            metal_free_shared(out_raw); metal_free_shared(out_rp);
        }
        metal_free_shared(gw); metal_free_shared(gs); metal_free_shared(gb);
        metal_free_shared(uw); metal_free_shared(us); metal_free_shared(ub);
        metal_free_shared(dw); metal_free_shared(ds); metal_free_shared(db);
        metal_free_shared(gu_rw); metal_free_shared(gu_rsb); metal_free_shared(dn_rw); metal_free_shared(dn_rsb);
    }

    // 7. P1C: Metal 4.0 MPP 300K QSA Indexer Scores (T=33 non-mult-16, max_blocks=4100 non-mult-64!)
    {
        const int T = 33, max_blocks = 4100, idx_qh = 4, idx_D = 128, comp = 4, btopk = 512;
        const int num_pages = (max_blocks + 3) / 4;
        const int pos_offset = max_blocks * comp - T;
        std::mt19937 rng(5303);
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

        auto* pk_pool = static_cast<bf16_t*>(metal_alloc_shared(size_t(num_pages) * 4ULL * idx_D * sizeof(bf16_t)));
        auto* bt = static_cast<int32_t*>(metal_alloc_shared(size_t(num_pages) * sizeof(int32_t)));
        auto* iq = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * idx_qh * idx_D * sizeof(bf16_t)));
        auto* sc = static_cast<float*>(metal_alloc_shared(size_t(T) * max_blocks * sizeof(float)));
        auto* sel = static_cast<int32_t*>(metal_alloc_shared(size_t(T) * btopk * sizeof(int32_t)));
        for (int p = 0; p < num_pages; ++p) bt[p] = (p * 17) % num_pages;  // scrambled page table!
        for (size_t i = 0; i < size_t(num_pages) * 4ULL * idx_D; ++i) pk_pool[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(T) * idx_qh * idx_D; ++i) iq[i] = f32_to_bf16(dist(rng));

        metal_begin_step_batch();
        op_qsa_indexer_select_paged(sel, sc, iq, pk_pool, size_t(num_pages) * 4ULL * idx_D * sizeof(bf16_t),
                                    bt, num_pages, T, pos_offset, max_blocks, idx_qh, idx_D, comp, btopk);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        // Verify exact scores for rows 0, 16, and 32 (tail!) against CPU FP32 reference!
        const float inv_s = 1.0f / std::sqrt(float(idx_D));
        std::vector<float> ref, got;
        for (int t : {0, 16, 32}) {
            const int valid_b = (pos_offset + t + 1) / comp;
            for (int b = 0; b < valid_b; ++b) {
                const int pg = bt[b >> 2], sub = b & 3;
                const bf16_t* kp = pk_pool + (size_t(pg) * 4ULL + sub) * idx_D;
                float tot = 0.0f;
                for (int h = 0; h < idx_qh; ++h) {
                    const bf16_t* qp = iq + (size_t(t) * idx_qh + h) * idx_D;
                    float dot = 0.0f;
                    for (int d = 0; d < idx_D; ++d) dot += bf16_to_f32(qp[d]) * bf16_to_f32(kp[d]);
                    if (dot > 0.0f) tot += dot;
                }
                ref.push_back(tot * inv_s);
                got.push_back(sc[size_t(t) * max_blocks + b]);
            }
        }
        check_close("p5_m4_mpp_indexer_scores_T33_B4100", got, ref, 2e-2f);
        metal_free_shared(pk_pool); metal_free_shared(bt); metal_free_shared(iq);
        metal_free_shared(sc); metal_free_shared(sel);
    }

    // 8. P5-R2: Zero-SRAM-C Metal 4.0 MPP v2 Indexer Scores (T=100, max_blocks=4100, non-mult-64!)
    {
        const int T = 100, max_blocks = 4100, idx_qh = 4, idx_D = 128, topk = 512, cr = 4;
        const int pos_offset = 16000;  // all 100 tokens are sparse (>512 blocks)
        const int n_pages = (max_blocks + 3) / 4;
        std::mt19937 rng(5402);
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

        auto* pk_pool = static_cast<bf16_t*>(metal_alloc_shared(size_t(n_pages) * 4ULL * idx_D * sizeof(bf16_t)));
        auto* bt = static_cast<int32_t*>(metal_alloc_shared(size_t(n_pages) * sizeof(int32_t)));
        auto* iq = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * idx_qh * idx_D * sizeof(bf16_t)));
        auto* sc = static_cast<float*>(metal_alloc_shared(size_t(T) * max_blocks * sizeof(float)));
        auto* sel = static_cast<int32_t*>(metal_alloc_shared(size_t(T) * topk * sizeof(int32_t)));

        for (int p = 0; p < n_pages; ++p) bt[p] = (p * 37 + 11) % n_pages;
        for (size_t i = 0; i < size_t(n_pages) * 4ULL * idx_D; ++i) pk_pool[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(T) * idx_qh * idx_D; ++i) iq[i] = f32_to_bf16(dist(rng));

        metal_begin_step_batch();
        op_qsa_indexer_select_paged(sel, sc, iq, pk_pool, size_t(n_pages) * 4ULL * idx_D * sizeof(bf16_t),
                                    bt, n_pages, T, pos_offset, max_blocks, idx_qh, idx_D, cr, topk);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        const float inv_s = 1.0f / std::sqrt(float(idx_D));
        std::vector<float> ref, got;
        // Check rows spanning interior (t=0, 63), tile boundary (t=64), and tail (t=99)
        const int check_rows[4] = {0, 63, 64, 99};
        for (int ri = 0; ri < 4; ++ri) {
            const int t = check_rows[ri];
            const int valid_b = std::min(max_blocks, (pos_offset + t + 1) / cr);
            for (int b = 0; b < valid_b; ++b) {
                const int pg = bt[b >> 2], sub = b & 3;
                const bf16_t* kp = pk_pool + (size_t(pg) * 4ULL + sub) * idx_D;
                float tot = 0.0f;
                for (int h = 0; h < idx_qh; ++h) {
                    const bf16_t* qp = iq + (size_t(t) * idx_qh + h) * idx_D;
                    float dot = 0.0f;
                    for (int d = 0; d < idx_D; ++d) dot += bf16_to_f32(qp[d]) * bf16_to_f32(kp[d]);
                    if (dot > 0.0f) tot += dot;
                }
                ref.push_back(tot * inv_s);
                got.push_back(sc[size_t(t) * max_blocks + b]);
            }
        }
        check_close("p5_r2_idx_mpp_v2_T100_B4100", got, ref, 2e-2f);
        metal_free_shared(pk_pool); metal_free_shared(bt); metal_free_shared(iq);
        metal_free_shared(sc); metal_free_shared(sel);
    }

    // 9. P5-R2: Group-64 Hoisted + Prefetched Q8 MMA v3 (M=130 non-mult-64, N=2048, K=2048 vs CPU ref)
    {
        const int M = 130, N = 1280, K = 2048;
        const int pk = K / 4, gpr = K / 64;
        std::mt19937 rng(5403);
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

        auto* x = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * K * sizeof(bf16_t)));
        auto* w = static_cast<uint32_t*>(metal_alloc_shared(size_t(N) * pk * sizeof(uint32_t)));
        auto* s = static_cast<bf16_t*>(metal_alloc_shared(size_t(N) * gpr * sizeof(bf16_t)));
        auto* b = static_cast<bf16_t*>(metal_alloc_shared(size_t(N) * gpr * sizeof(bf16_t)));
        auto* y = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * N * sizeof(bf16_t)));

        for (size_t i = 0; i < size_t(M) * K; ++i) x[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(N) * pk; ++i) w[i] = rng();
        for (size_t i = 0; i < size_t(N) * gpr; ++i) {
            s[i] = f32_to_bf16(0.005f + 0.003f * std::fabs(dist(rng)));
            b[i] = f32_to_bf16(-0.4f * std::fabs(dist(rng)));
        }

        QuantLinear ql{};
        ql.weight = w; ql.scales = s; ql.biases = b;
        ql.E = 1; ql.N = N; ql.K = K; ql.bits = 8; ql.group_size = 64;
        ql.packed_k_u32 = pk; ql.groups_per_row = gpr;

        metal_begin_step_batch();
        op_linear(y, nullptr, x, ql, M, false);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        // Verify interior (0, 63), boundary (64), and tail (129) rows against exact CPU dequant
        const int rows[4] = {0, 63, 64, 129};
        std::vector<float> ref, got;
        for (int ri = 0; ri < 4; ++ri) {
            const int m = rows[ri];
            for (int n = 0; n < N; n += 17) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const uint32_t word = w[size_t(n) * pk + (k >> 2)];
                    const uint32_t q = (word >> ((k & 3) * 8)) & 0xFFu;
                    const int g = k >> 6;
                    const float dw = float(q) * bf16_to_f32(s[size_t(n) * gpr + g]) + bf16_to_f32(b[size_t(n) * gpr + g]);
                    acc += bf16_to_f32(x[size_t(m) * K + k]) * dw;
                }
                ref.push_back(acc);
                got.push_back(bf16_to_f32(y[size_t(m) * N + n]));
            }
        }
        check_close("p5_r2_q8_v3_M130_N1280_K2048", got, ref, 8e-2f);
        metal_free_shared(x); metal_free_shared(w); metal_free_shared(s); metal_free_shared(b); metal_free_shared(y);
    }
}

void test_suffix_draft_index() {
    SuffixDraftIndex idx;
    idx.reset();
    // Simulate a coding prompt: "for (int i = 0; i < n; ++i) { sum += arr[i]; }"
    const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
    idx.append_tokens(prompt.data(), static_cast<int>(prompt.size()));
    // Append partial repetition [10, 20], anchor=30 -> expects [40, 50, 60, 70, 80]
    const int32_t partial[2] = {10, 20};
    idx.append_tokens(partial, 2);
    std::vector<int32_t> drafts;
    const int got = idx.draft(30, 5, 3, drafts, false);
    bool ok = (got == 5 && drafts[0] == 40 && drafts[1] == 50 && drafts[2] == 60 &&
               drafts[3] == 70 && drafts[4] == 80);
    // Test recency preference: add a newer occurrence of [10, 20, 30] followed by [999, 998]
    const int32_t newer[5] = {30, 999, 998, 10, 20};
    idx.append_tokens(newer, 5);
    const int got2 = idx.draft(30, 2, 3, drafts, false);
    ok = ok && (got2 == 2 && drafts[0] == 999 && drafts[1] == 998);
    // Test active vocab chunks auto-enabling CJK chunk (100000 >> 12 == 24)
    idx.mark_vocab_token(100000);
    ok = ok && (((idx.active_vocab_chunks() >> 24) & 1ULL) == 1ULL);
    if (!ok) {
        std::fprintf(stderr, "[FAIL] suffix_draft_index (got=%d got2=%d)\n", got, got2);
        ++g_failures;
    } else {
        std::printf("[PASS] suffix_draft_index (longest+recency+active_chunks exact)\n");
    }
}

void test_exact_speculative_rejection_sampling() {
    // 1. Target distribution p over 8 tokens
    const std::vector<float> p = {0.35f, 0.25f, 0.15f, 0.10f, 0.06f, 0.04f, 0.03f, 0.02f};
    // 2. Mismatched draft distribution q (sharper on token 1, weaker on token 0)
    const std::vector<float> q = {0.15f, 0.45f, 0.12f, 0.13f, 0.05f, 0.05f, 0.03f, 0.02f};
    const int N = 200000;

    // Case A: Deterministic delta draft (Suffix Lookup: draft_tok = 0, q_ptr = nullptr)
    {
        std::vector<int> hist(p.size(), 0);
        for (int i = 0; i < N; ++i) {
            auto vr = speculative_verify_step_probs(p, nullptr, 0, 12345ULL, static_cast<uint64_t>(i + 1));
            hist[static_cast<size_t>(vr.emitted_token)]++;
        }
        double max_diff = 0.0;
        for (size_t i = 0; i < p.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(hist[i]) / N - p[i]));
        }
        if (max_diff > 0.005) {
            std::fprintf(stderr, "[FAIL] spec_rejection_deterministic: max_prob_diff=%.5f > 0.005\n", max_diff);
            ++g_failures;
        } else {
            std::printf("[PASS] spec_rejection_deterministic (200K trials): max_prob_diff=%.5f <= 0.005\n", max_diff);
        }
    }

    // Case B: Stochastic MTP draft (sample d ~ q, verify with p & q)
    {
        std::vector<int> hist(p.size(), 0);
        int acc = 0;
        for (int i = 0; i < N; ++i) {
            const int32_t d = sample_from_probs_host(q, 99999ULL, static_cast<uint64_t>(i + 1));
            auto vr = speculative_verify_step_probs(p, &q, d, 54321ULL, static_cast<uint64_t>(i + 1));
            hist[static_cast<size_t>(vr.emitted_token)]++;
            if (vr.accepted) ++acc;
        }
        double max_diff = 0.0;
        double expected_acc = 0.0;
        for (size_t i = 0; i < p.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(hist[i]) / N - p[i]));
            expected_acc += std::min(p[i], q[i]);
        }
        const double got_acc = static_cast<double>(acc) / N;
        if (max_diff > 0.005 || std::fabs(got_acc - expected_acc) > 0.006) {
            std::fprintf(stderr, "[FAIL] spec_rejection_stochastic: max_prob_diff=%.5f acc=%.4f exp=%.4f\n",
                         max_diff, got_acc, expected_acc);
            ++g_failures;
        } else {
            std::printf("[PASS] spec_rejection_stochastic (200K trials): max_prob_diff=%.5f acc=%.4f (exp=%.4f)\n",
                        max_diff, got_acc, expected_acc);
        }
    }
}

void test_spec_verify_k_and_shortlist_kernels() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    // 1. Zero-Backup Verify-K GDN Conv + Recurrence (T=6, replay accepted=3 -> exact T=4 state!)
    {
        const int T = 6, acc = 3, Hk = 16, Dk = 128, Hv = 32, Dv = 128;
        const int C = 2 * Hk * Dk + Hv * Dv;
        const size_t st_elems = size_t(Hv) * Dv * Dk;
        const size_t cs_elems = 3ULL * C;

        auto* qkv = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        auto* cw = static_cast<bf16_t*>(metal_alloc_shared(size_t(C) * 4 * sizeof(bf16_t)));
        auto* g_in = static_cast<float*>(metal_alloc_shared(size_t(T) * Hv * sizeof(float)));
        auto* b_in = static_cast<float*>(metal_alloc_shared(size_t(T) * Hv * sizeof(float)));

        auto* cs_ref = static_cast<bf16_t*>(metal_alloc_shared(cs_elems * sizeof(bf16_t)));
        auto* cs_zb = static_cast<bf16_t*>(metal_alloc_shared(cs_elems * sizeof(bf16_t)));
        auto* cs_anc = static_cast<bf16_t*>(metal_alloc_shared(cs_elems * sizeof(bf16_t)));
        auto* co_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        auto* co_zb = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));

        auto* st_ref = static_cast<float*>(metal_alloc_shared(st_elems * sizeof(float)));
        auto* st_zb = static_cast<float*>(metal_alloc_shared(st_elems * sizeof(float)));
        auto* st_anc = static_cast<float*>(metal_alloc_shared(st_elems * sizeof(float)));
        auto* y_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * Hv * Dv * sizeof(bf16_t)));
        auto* y_zb = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * Hv * Dv * sizeof(bf16_t)));

        for (size_t i = 0; i < size_t(T) * C; ++i) qkv[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(C) * 4; ++i) cw[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(T) * Hv; ++i) {
            g_in[i] = 0.85f + 0.1f * std::fabs(dist(rng));
            b_in[i] = 0.3f + 0.2f * std::fabs(dist(rng));
        }
        for (size_t i = 0; i < cs_elems; ++i) cs_ref[i] = cs_zb[i] = cs_anc[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < st_elems; ++i) st_ref[i] = st_zb[i] = st_anc[i] = dist(rng) * 0.1f;

        metal_begin_step_batch();
        // Full T=6 standard reference (outputs y_ref[0..5])
        op_gdn_conv_silu(co_ref, cs_ref, qkv, cw, T, C, 4);
        op_gdn_recurrence(y_ref, st_ref, co_ref, g_in, b_in, T, Hk, Dk, Hv, Dv);
        // Anchor-only T=1 reference (outputs exact post-anchor state cs_anc / st_anc)
        op_gdn_conv_silu(co_zb, cs_anc, qkv, cw, 1, C, 4);
        op_gdn_recurrence(y_zb, st_anc, co_ref, g_in, b_in, 1, Hk, Dk, Hv, Dv);
        // Zero-Backup Verify-K (T=6): should produce exact y_ref[0..5] AND post-anchor state cs_anc / st_anc!
        op_gdn_conv_silu_verify_k(co_zb, cs_zb, qkv, cw, T, C, 4);
        op_gdn_recurrence_verify_k(y_zb, st_zb, co_zb, g_in, b_in, T, Hk, Dk, Hv, Dv);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        std::vector<float> v_yref(size_t(T) * Hv * Dv), v_yzb(size_t(T) * Hv * Dv);
        for (size_t i = 0; i < v_yref.size(); ++i) { v_yref[i] = bf16_to_f32(y_ref[i]); v_yzb[i] = bf16_to_f32(y_zb[i]); }
        check_close("verify_k_gdn_y_T6", v_yzb, v_yref, 1e-6f);
        check_close("verify_k_gdn_ssm_anchor", std::vector<float>(st_zb, st_zb + st_elems),
                    std::vector<float>(st_anc, st_anc + st_elems), 1e-6f);
        std::vector<float> v_cszb(cs_elems), v_csanc(cs_elems);
        for (size_t i = 0; i < cs_elems; ++i) { v_cszb[i] = bf16_to_f32(cs_zb[i]); v_csanc[i] = bf16_to_f32(cs_anc[i]); }
        check_close("verify_k_gdn_conv_anchor", v_cszb, v_csanc, 1e-6f);

        // Now replay `acc = 3` draft steps (rows 1..3) on st_zb and verify bit-exact match vs T = 1 + acc = 4!
        metal_begin_step_batch();
        op_gdn_conv_silu(co_ref, cs_anc, qkv + C, cw, acc, C, 4);
        op_gdn_recurrence(y_ref, st_anc, co_zb + C, g_in + Hv, b_in + Hv, acc, Hk, Dk, Hv, Dv);
        op_gdn_conv_silu(co_zb, cs_zb, qkv + C, cw, acc, C, 4);
        op_gdn_recurrence(y_zb, st_zb, co_zb, g_in + Hv, b_in + Hv, acc, Hk, Dk, Hv, Dv);
        metal_end_step_batch();
        (void)metal_sync(nullptr);
        check_close("verify_k_gdn_ssm_replay3", std::vector<float>(st_zb, st_zb + st_elems),
                    std::vector<float>(st_anc, st_anc + st_elems), 1e-6f);

        metal_free_shared(qkv); metal_free_shared(cw); metal_free_shared(g_in); metal_free_shared(b_in);
        metal_free_shared(cs_ref); metal_free_shared(cs_zb); metal_free_shared(cs_anc);
        metal_free_shared(co_ref); metal_free_shared(co_zb);
        metal_free_shared(st_ref); metal_free_shared(st_zb); metal_free_shared(st_anc);
        metal_free_shared(y_ref); metal_free_shared(y_zb);
    }

    // 2. Zero-Backup Verify-K PLE Dilated Conv1D (T=6)
    {
        const int T = 6, C = 8192, K = 4, D = 3, S = 9;
        auto* h_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        auto* h_zb = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        auto* h_anc = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        auto* gv = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        auto* nc = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        auto* cw = static_cast<bf16_t*>(metal_alloc_shared(size_t(C) * K * sizeof(bf16_t)));
        auto* st_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(S) * C * sizeof(bf16_t)));
        auto* st_zb = static_cast<bf16_t*>(metal_alloc_shared(size_t(S) * C * sizeof(bf16_t)));
        auto* st_anc = static_cast<bf16_t*>(metal_alloc_shared(size_t(S) * C * sizeof(bf16_t)));

        for (size_t i = 0; i < size_t(T) * C; ++i) {
            h_ref[i] = h_zb[i] = h_anc[i] = f32_to_bf16(dist(rng));
            gv[i] = f32_to_bf16(dist(rng));
            nc[i] = f32_to_bf16(dist(rng));
        }
        for (size_t i = 0; i < size_t(C) * K; ++i) cw[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(S) * C; ++i) st_ref[i] = st_zb[i] = st_anc[i] = f32_to_bf16(dist(rng));

        metal_begin_step_batch();
        op_ple_dilated_conv_add(h_ref, st_ref, gv, nc, cw, T, C, K, D);
        op_ple_dilated_conv_add(h_anc, st_anc, gv, nc, cw, 1, C, K, D);
        op_ple_dilated_conv_add_verify_k(h_zb, st_zb, gv, nc, cw, T, C, K, D);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        std::vector<float> vh_ref(size_t(T) * C), vh_zb(size_t(T) * C);
        for (size_t i = 0; i < vh_ref.size(); ++i) { vh_ref[i] = bf16_to_f32(h_ref[i]); vh_zb[i] = bf16_to_f32(h_zb[i]); }
        check_close("verify_k_ple_h_T6", vh_zb, vh_ref, 1e-6f);
        std::vector<float> vs_anc(size_t(S) * C), vs_zb(size_t(S) * C);
        for (size_t i = 0; i < vs_anc.size(); ++i) { vs_anc[i] = bf16_to_f32(st_anc[i]); vs_zb[i] = bf16_to_f32(st_zb[i]); }
        check_close("verify_k_ple_state_anchor", vs_zb, vs_anc, 1e-6f);

        metal_free_shared(h_ref); metal_free_shared(h_zb); metal_free_shared(h_anc);
        metal_free_shared(gv); metal_free_shared(nc); metal_free_shared(cw);
        metal_free_shared(st_ref); metal_free_shared(st_zb); metal_free_shared(st_anc);
    }

    // 3. Active-Chunk Q6 lm_head (M=1 & M=4) + Indexed Chunk Argmax + Offset Embed Gather
    {
        const int N = 12288 + 300;  // 4 chunks, chunk 3 partially filled (300 rows)!
        const int K = 512, bits = 6, gs = 64;
        const int pk = (K * bits) / 32, grps = K / gs;
        const int M = 4;
        const int32_t chunks[3] = {0, 2, 3};  // non-contiguous + partial tail chunk!
        const int num_chunks = 3;
        const int local_n = num_chunks * 4096;

        auto* x = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * K * sizeof(bf16_t)));
        auto* w = static_cast<uint32_t*>(metal_alloc_shared(size_t(N) * pk * sizeof(uint32_t)));
        auto* sc = static_cast<bf16_t*>(metal_alloc_shared(size_t(N) * grps * sizeof(bf16_t)));
        auto* bi = static_cast<bf16_t*>(metal_alloc_shared(size_t(N) * grps * sizeof(bf16_t)));
        auto* y_full = static_cast<float*>(metal_alloc_shared(size_t(M) * N * sizeof(float)));
        auto* y_ch = static_cast<float*>(metal_alloc_shared(size_t(M) * local_n * sizeof(float)));
        auto* d_ids = static_cast<int32_t*>(metal_alloc_shared(16 * sizeof(int32_t)));
        auto* d_pv = static_cast<float*>(metal_alloc_shared(16 * 64 * sizeof(float)));
        auto* d_pi = static_cast<int32_t*>(metal_alloc_shared(16 * 64 * sizeof(int32_t)));

        for (size_t i = 0; i < size_t(M) * K; ++i) x[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(N) * pk; ++i) w[i] = rng();
        for (size_t i = 0; i < size_t(N) * grps; ++i) {
            sc[i] = f32_to_bf16(0.02f + 0.01f * std::fabs(dist(rng)));
            bi[i] = f32_to_bf16(dist(rng) * 0.1f);
        }
        QuantLinear ql{};
        ql.weight = w; ql.scales = sc; ql.biases = bi;
        ql.E = 1; ql.N = N; ql.K = K; ql.bits = bits; ql.group_size = gs;
        ql.packed_k_u32 = pk; ql.groups_per_row = grps;

        // M=1 test
        metal_begin_step_batch();
        op_linear(nullptr, y_full, x, ql, 1, true);
        op_linear_chunks_f32(y_ch, x, ql, 1, chunks, num_chunks);
        op_argmax_indexed(d_ids, 2, d_pv, d_pi, y_ch, 1, local_n, chunks, num_chunks);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        float max_e1 = 0.0f;
        int best_ref1 = -1;
        float best_v1 = -1e30f;
        for (int ci = 0; ci < num_chunks; ++ci) {
            for (int o = 0; o < 4096; ++o) {
                const int rn = chunks[ci] * 4096 + o;
                const int ln = ci * 4096 + o;
                if (rn < N) {
                    max_e1 = std::max(max_e1, std::fabs(y_ch[ln] - y_full[rn]));
                    if (y_full[rn] > best_v1) { best_v1 = y_full[rn]; best_ref1 = rn; }
                } else {
                    if (!std::isinf(y_ch[ln]) || y_ch[ln] > 0.0f) max_e1 = 999.0f;
                }
            }
        }
        if (max_e1 > 1e-4f || d_ids[2] != best_ref1) {
            std::fprintf(stderr, "[FAIL] lm_head_chunks_m1: err=%.6f got_id=%d ref_id=%d\n", max_e1, d_ids[2], best_ref1);
            ++g_failures;
        } else {
            std::printf("[PASS] lm_head_chunks_m1 + argmax_indexed: err=%.6f id=%d\n", max_e1, d_ids[2]);
        }

        // M=4 multi-way test
        metal_begin_step_batch();
        op_linear(nullptr, y_full, x, ql, M, true);
        op_linear_chunks_f32(y_ch, x, ql, M, chunks, num_chunks);
        op_argmax_indexed(d_ids, 0, d_pv, d_pi, y_ch, M, local_n, chunks, num_chunks);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        float max_em = 0.0f;
        int id_mm = 0;
        for (int m = 0; m < M; ++m) {
            int br = -1;
            float bv = -1e30f;
            for (int ci = 0; ci < num_chunks; ++ci) {
                for (int o = 0; o < 4096; ++o) {
                    const int rn = chunks[ci] * 4096 + o;
                    const int ln = ci * 4096 + o;
                    if (rn < N) {
                        const float gv = y_ch[size_t(m) * local_n + ln];
                        const float rv = y_full[size_t(m) * N + rn];
                        max_em = std::max(max_em, std::fabs(gv - rv));
                        if (rv > bv) { bv = rv; br = rn; }
                    }
                }
            }
            if (d_ids[m] != br) ++id_mm;
        }
        if (max_em > 1e-4f || id_mm > 0) {
            std::fprintf(stderr, "[FAIL] lm_head_chunks_m4: err=%.6f id_mm=%d\n", max_em, id_mm);
            ++g_failures;
        } else {
            std::printf("[PASS] lm_head_chunks_m4 + argmax_indexed: err=%.6f id_mm=0\n", max_em);
        }

        metal_free_shared(x); metal_free_shared(w); metal_free_shared(sc); metal_free_shared(bi);
        metal_free_shared(y_full); metal_free_shared(y_ch);
        metal_free_shared(d_ids); metal_free_shared(d_pv); metal_free_shared(d_pi);
    }
}

void test_s3_smallm_verify_and_2r_gemv() {
    // 1. Verify bit-exact parity of M=2..6 2-row/sg factored-affine Q8 & Q6 GEMV vs M=1!
    for (int bits : {8, 6}) {
        const int N = 2048, K = 1024, gs = 64;
        const int pk = (K * bits) / 32;
        const int gpr = K / gs;
        std::mt19937 rng(bits == 8 ? 31337 : 61337);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        std::uniform_int_distribution<uint32_t> udist(0, 0xFFFFFFFFu);

        auto* x = static_cast<bf16_t*>(metal_alloc_shared(size_t(6) * K * sizeof(bf16_t)));
        auto* w = static_cast<uint32_t*>(metal_alloc_shared(size_t(N) * pk * sizeof(uint32_t)));
        auto* sc = static_cast<bf16_t*>(metal_alloc_shared(size_t(N) * gpr * sizeof(bf16_t)));
        auto* bi = static_cast<bf16_t*>(metal_alloc_shared(size_t(N) * gpr * sizeof(bf16_t)));
        auto* y_m1 = static_cast<float*>(metal_alloc_shared(size_t(6) * N * sizeof(float)));
        auto* y_2r = static_cast<float*>(metal_alloc_shared(size_t(6) * N * sizeof(float)));

        for (size_t i = 0; i < size_t(6) * K; ++i) x[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(N) * pk; ++i) w[i] = udist(rng);
        for (size_t i = 0; i < size_t(N) * gpr; ++i) {
            sc[i] = f32_to_bf16(0.01f * (1.0f + std::fabs(dist(rng))));
            bi[i] = f32_to_bf16(0.1f * dist(rng));
        }
        QuantLinear ql{};
        ql.weight = w; ql.scales = sc; ql.biases = bi;
        ql.N = N; ql.K = K; ql.bits = bits; ql.group_size = gs;
        ql.packed_k_u32 = pk; ql.groups_per_row = gpr;

        for (int m = 0; m < 6; ++m) {
            op_linear(nullptr, y_m1 + size_t(m) * N, x + size_t(m) * K, ql, 1, true);
        }
        (void)metal_sync(nullptr);

        float worst_err = 0.0f;
        for (int M : {2, 3, 4, 5, 6}) {
            op_linear(nullptr, y_2r, x, ql, M, true);
            (void)metal_sync(nullptr);
            for (int i = 0; i < M * N; ++i) {
                worst_err = std::max(worst_err, std::fabs(y_2r[i] - y_m1[i]));
            }
        }
        const float tol = 1e-3f;
        if (worst_err > tol) {
            std::fprintf(stderr, "[FAIL] s3_gemv_2r_q%d M=2..6 vs M=1: worst_err=%.7f\n", bits, worst_err);
            ++g_failures;
        } else {
            std::printf("[PASS] s3_gemv_2r_q%d M=2..6 vs M=1: worst_err=%.7f\n", bits, worst_err);
        }
        metal_free_shared(x); metal_free_shared(w); metal_free_shared(sc);
        metal_free_shared(bi); metal_free_shared(y_m1); metal_free_shared(y_2r);
    }

    // 2. Verify M=7, 8, 12 BF16-MMA 16x32 (N=2048) and 16x64 (N=4096) for Q8 & Q6!
    test_affine_linear(8, 64, 7, 2048, 1024);
    test_affine_linear(8, 64, 8, 2048, 1024);
    test_affine_linear(8, 64, 12, 2048, 1024);
    test_affine_linear(8, 64, 7, 4096, 512);
    test_affine_linear(8, 64, 8, 4096, 512);
    test_affine_linear(6, 64, 8, 4096, 512);
}

void test_r2_tree_and_multi_verify_k_exact() {
    std::mt19937 rng(20261208);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

    // 1. Exact Top-2 with active-chunk remapping and tie-breaking
    {
        const int num_chunks = 4;
        const int32_t chunks[4] = {0, 2, 5, 11};
        const int V = num_chunks * 4096;
        auto* logits = static_cast<float*>(metal_alloc_shared(size_t(2) * V * sizeof(float)));
        auto* pv = static_cast<float*>(metal_alloc_shared(size_t(2) * 64 * 2 * sizeof(float)));
        auto* pi = static_cast<int32_t*>(metal_alloc_shared(size_t(2) * 64 * 2 * sizeof(int32_t)));
        auto* out = static_cast<int32_t*>(metal_alloc_shared(size_t(8) * sizeof(int32_t)));
        for (int i = 0; i < 2 * V; ++i) logits[i] = dist(rng);
        // Row 0: clear top1 & top2 in distinct chunks
        logits[0 * V + 2 * 4096 + 77] = 12.5f;   // chunk 5 -> 5*4096 + 77
        logits[0 * V + 3 * 4096 + 19] = 11.25f;  // chunk 11 -> 11*4096 + 19
        // Row 1: exact tie -> smaller index wins top1, larger index wins top2
        logits[1 * V + 1 * 4096 + 500] = 9.0f;   // chunk 2 -> 2*4096 + 500
        logits[1 * V + 1 * 4096 + 505] = 9.0f;   // chunk 2 -> 2*4096 + 505

        op_top2_indexed(out, 2, pv, pi, logits, 2, V, chunks, num_chunks);
        (void)metal_sync(nullptr);

        const bool ok = (out[2] == 5 * 4096 + 77) && (out[3] == 11 * 4096 + 19) &&
                        (out[4] == 2 * 4096 + 500) && (out[5] == 2 * 4096 + 505);
        if (!ok) {
            std::fprintf(stderr, "[FAIL] r2_top2_indexed: got (%d,%d) (%d,%d)\n",
                         out[2], out[3], out[4], out[5]);
            ++g_failures;
        } else {
            std::printf("[PASS] r2_top2_indexed (active-chunk remap + tie-break): exact\n");
        }
        metal_free_shared(logits); metal_free_shared(pv); metal_free_shared(pi); metal_free_shared(out);
    }

    // 2. Exact 6-node DFS Tree PLE + GDN (conv + recurrence) vs step-by-step M=1 on BOTH branches!
    {
        const int T = 6;
        const int parent[6] = {-1, 0, 1, 2, 0, 4};
        const int branch_a[4] = {0, 1, 2, 3};
        const int branch_b[3] = {0, 4, 5};

        // 2a. PLE dilated conv tree
        const int C = 512, K = 4, D = 3, S = (K - 1) * D;
        auto* h_tree = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        auto* h_orig = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        auto* gv = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        auto* nc = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        auto* cw = static_cast<bf16_t*>(metal_alloc_shared(size_t(C) * K * sizeof(bf16_t)));
        auto* st_init = static_cast<bf16_t*>(metal_alloc_shared(size_t(S) * C * sizeof(bf16_t)));
        auto* st_tree = static_cast<bf16_t*>(metal_alloc_shared(size_t(S) * C * sizeof(bf16_t)));
        auto* st_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(S) * C * sizeof(bf16_t)));
        auto* h_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(C) * sizeof(bf16_t)));
        for (int i = 0; i < T * C; ++i) {
            h_orig[i] = f32_to_bf16(dist(rng));
            gv[i] = f32_to_bf16(dist(rng));
            nc[i] = f32_to_bf16(dist(rng));
        }
        for (int i = 0; i < C * K; ++i) cw[i] = f32_to_bf16(dist(rng));
        for (int i = 0; i < S * C; ++i) st_init[i] = f32_to_bf16(dist(rng));
        std::memcpy(h_tree, h_orig, size_t(T) * C * sizeof(bf16_t));
        std::memcpy(st_tree, st_init, size_t(S) * C * sizeof(bf16_t));

        op_ple_dilated_conv_add_tree(h_tree, st_tree, gv, nc, cw, T, parent, C, K, D);
        (void)metal_sync(nullptr);

        float ple_err = 0.0f, ple_st_err = 0.0f;
        // Check Branch A (0->1->2->3)
        std::memcpy(st_ref, st_init, size_t(S) * C * sizeof(bf16_t));
        for (int step = 0; step < 4; ++step) {
            const int node = branch_a[step];
            std::memcpy(h_ref, h_orig + size_t(node) * C, size_t(C) * sizeof(bf16_t));
            op_ple_dilated_conv_add(h_ref, st_ref, gv + size_t(node) * C, nc + size_t(node) * C, cw, 1, C, K, D);
            (void)metal_sync(nullptr);
            for (int c = 0; c < C; ++c) {
                ple_err = std::max(ple_err, std::fabs(bf16_to_f32(h_tree[size_t(node) * C + c]) - bf16_to_f32(h_ref[c])));
            }
            if (step == 0) {
                for (int i = 0; i < S * C; ++i) {
                    ple_st_err = std::max(ple_st_err, std::fabs(bf16_to_f32(st_tree[i]) - bf16_to_f32(st_ref[i])));
                }
            }
        }
        // Check Branch B (0->4->5)
        std::memcpy(st_ref, st_init, size_t(S) * C * sizeof(bf16_t));
        for (int step = 0; step < 3; ++step) {
            const int node = branch_b[step];
            std::memcpy(h_ref, h_orig + size_t(node) * C, size_t(C) * sizeof(bf16_t));
            op_ple_dilated_conv_add(h_ref, st_ref, gv + size_t(node) * C, nc + size_t(node) * C, cw, 1, C, K, D);
            (void)metal_sync(nullptr);
            for (int c = 0; c < C; ++c) {
                ple_err = std::max(ple_err, std::fabs(bf16_to_f32(h_tree[size_t(node) * C + c]) - bf16_to_f32(h_ref[c])));
            }
        }
        if (ple_err > 1e-6f || ple_st_err > 1e-6f) {
            std::fprintf(stderr, "[FAIL] r2_ple_tree: out_err=%.6f st_err=%.6f\n", ple_err, ple_st_err);
            ++g_failures;
        } else {
            std::printf("[PASS] r2_ple_tree (6-node d3 both branches): out_err=%.6f st_err=%.6f\n", ple_err, ple_st_err);
        }
        metal_free_shared(h_tree); metal_free_shared(h_orig); metal_free_shared(gv); metal_free_shared(nc);
        metal_free_shared(cw); metal_free_shared(st_init); metal_free_shared(st_tree);
        metal_free_shared(st_ref); metal_free_shared(h_ref);

        // 2b. GDN conv + recurrence tree
        const int Hk = 4, Dk = 128, Hv = 8, Dv = 128;
        const int GC = 2 * Hk * Dk + Hv * Dv;
        const size_t ssm_n = size_t(Hv) * Dv * Dk;
        auto* qkv = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * GC * sizeof(bf16_t)));
        auto* gcw = static_cast<bf16_t*>(metal_alloc_shared(size_t(GC) * 4 * sizeof(bf16_t)));
        auto* co_tree = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * GC * sizeof(bf16_t)));
        auto* co_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(GC) * sizeof(bf16_t)));
        auto* gc_init = static_cast<bf16_t*>(metal_alloc_shared(3ULL * GC * sizeof(bf16_t)));
        auto* gc_tree = static_cast<bf16_t*>(metal_alloc_shared(3ULL * GC * sizeof(bf16_t)));
        auto* gc_ref = static_cast<bf16_t*>(metal_alloc_shared(3ULL * GC * sizeof(bf16_t)));
        auto* g_in = static_cast<float*>(metal_alloc_shared(size_t(T) * Hv * sizeof(float)));
        auto* b_in = static_cast<float*>(metal_alloc_shared(size_t(T) * Hv * sizeof(float)));
        auto* ssm_init = static_cast<float*>(metal_alloc_shared(ssm_n * sizeof(float)));
        auto* ssm_tree = static_cast<float*>(metal_alloc_shared(ssm_n * sizeof(float)));
        auto* ssm_ref = static_cast<float*>(metal_alloc_shared(ssm_n * sizeof(float)));
        auto* y_tree = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * Hv * Dv * sizeof(bf16_t)));
        auto* y_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(Hv) * Dv * sizeof(bf16_t)));

        for (int i = 0; i < T * GC; ++i) qkv[i] = f32_to_bf16(dist(rng));
        for (int i = 0; i < GC * 4; ++i) gcw[i] = f32_to_bf16(dist(rng));
        for (int i = 0; i < 3 * GC; ++i) gc_init[i] = f32_to_bf16(dist(rng));
        for (int i = 0; i < T * Hv; ++i) {
            g_in[i] = 0.85f + 0.1f * std::fabs(dist(rng));
            b_in[i] = 0.1f + 0.2f * std::fabs(dist(rng));
        }
        for (size_t i = 0; i < ssm_n; ++i) ssm_init[i] = 0.1f * dist(rng);

        std::memcpy(gc_tree, gc_init, 3ULL * GC * sizeof(bf16_t));
        std::memcpy(ssm_tree, ssm_init, ssm_n * sizeof(float));
        op_gdn_conv_silu_tree(co_tree, gc_tree, qkv, gcw, T, parent, GC, 4);
        op_gdn_recurrence_tree(y_tree, ssm_tree, co_tree, g_in, b_in, T, parent, Hk, Dk, Hv, Dv);
        (void)metal_sync(nullptr);

        float gdn_err = 0.0f, gdn_st_err = 0.0f;
        auto check_branch = [&](const int* br, int len, bool check_anchor_st) {
            std::memcpy(gc_ref, gc_init, 3ULL * GC * sizeof(bf16_t));
            std::memcpy(ssm_ref, ssm_init, ssm_n * sizeof(float));
            for (int step = 0; step < len; ++step) {
                const int node = br[step];
                op_gdn_conv_silu(co_ref, gc_ref, qkv + size_t(node) * GC, gcw, 1, GC, 4);
                op_gdn_recurrence(y_ref, ssm_ref, co_ref, g_in + size_t(node) * Hv, b_in + size_t(node) * Hv,
                                  1, Hk, Dk, Hv, Dv);
                (void)metal_sync(nullptr);
                for (int i = 0; i < Hv * Dv; ++i) {
                    gdn_err = std::max(gdn_err, std::fabs(bf16_to_f32(y_tree[size_t(node) * Hv * Dv + i]) - bf16_to_f32(y_ref[i])));
                }
                if (check_anchor_st && step == 0) {
                    for (int i = 0; i < 3 * GC; ++i) {
                        gdn_st_err = std::max(gdn_st_err, std::fabs(bf16_to_f32(gc_tree[i]) - bf16_to_f32(gc_ref[i])));
                    }
                    for (size_t i = 0; i < ssm_n; ++i) {
                        gdn_st_err = std::max(gdn_st_err, std::fabs(ssm_tree[i] - ssm_ref[i]));
                    }
                }
            }
        };
        check_branch(branch_a, 4, true);
        check_branch(branch_b, 3, false);
        if (gdn_err > 1e-6f || gdn_st_err > 1e-6f) {
            std::fprintf(stderr, "[FAIL] r2_gdn_tree: out_err=%.6f st_err=%.6f\n", gdn_err, gdn_st_err);
            ++g_failures;
        } else {
            std::printf("[PASS] r2_gdn_tree (6-node d3 both branches): out_err=%.6f st_err=%.6f\n", gdn_err, gdn_st_err);
        }
        metal_free_shared(qkv); metal_free_shared(gcw); metal_free_shared(co_tree); metal_free_shared(co_ref);
        metal_free_shared(gc_init); metal_free_shared(gc_tree); metal_free_shared(gc_ref);
        metal_free_shared(g_in); metal_free_shared(b_in);
        metal_free_shared(ssm_init); metal_free_shared(ssm_tree); metal_free_shared(ssm_ref);
        metal_free_shared(y_tree); metal_free_shared(y_ref);
    }

    // 3. Exact Tree Paged QSA (prep + indexer across sparse boundary + Split-K attn + KV compact!)
    for (int q8_mode = 0; q8_mode <= 1; ++q8_mode) {
        const bool kv_q8 = (q8_mode == 1);
        Qwen4Config cfg;
        cfg.num_hidden_layers = 4;
        cfg.is_linear_layer = {true, true, true, false};  // 1 QSA layer
        Qwen4KvPool pool;
        std::string err;
        // 4608 tokens (288 pages) -> enough for BOTH tree & ref streams (2 x 129 pages) at pos0 = 2050!
        if (!pool.init(cfg, 4608, kv_q8 ? KvQuantMode::kQ8 : KvQuantMode::kBf16, &err)) {
            std::fprintf(stderr, "[FAIL] r2_qsa_tree pool init: %s\n", err.c_str());
            ++g_failures;
            continue;
        }
        const int pos0 = 2050;  // pos0 & 3 == 2: node 0 -> 2051 (dense), depth 1 -> 2052 (513 blocks -> sparse!)
        const int T = 6;
        const int depth[6] = {0, 1, 2, 3, 1, 2};
        const int anc_slots[6][4] = {
            {0, 0, 0, 0},
            {0, 1, 0, 0},
            {0, 1, 2, 0},
            {0, 1, 2, 3},
            {0, 4, 0, 0},
            {0, 4, 5, 0},
        };
        const int D = cfg.head_dim;       // 256
        const int Hq = cfg.num_attention_heads;  // 16
        const int Hkv = cfg.num_key_value_heads; // 2
        const int IH = cfg.indexer_n_heads;      // 4
        const int ID = cfg.indexer_head_dim;     // 128

        const int n_pages = (pos0 + T + 15) / 16;
        std::vector<int32_t> pages_tree, pages_ref;
        if (!pool.alloc_pages(n_pages, pages_tree) || !pool.alloc_pages(n_pages, pages_ref)) {
            std::fprintf(stderr, "[FAIL] r2_qsa_tree alloc_pages failed\n");
            ++g_failures;
            pool.shutdown();
            continue;
        }
        auto* bt_tree = static_cast<int32_t*>(metal_alloc_shared(size_t(n_pages) * sizeof(int32_t)));
        auto* bt_ref = static_cast<int32_t*>(metal_alloc_shared(size_t(n_pages) * sizeof(int32_t)));
        std::memcpy(bt_tree, pages_tree.data(), size_t(n_pages) * sizeof(int32_t));
        std::memcpy(bt_ref, pages_ref.data(), size_t(n_pages) * sizeof(int32_t));

        // Seed identical random KV + PK prefix in pages [0..pos0-1] for both tree & ref!
        const size_t kv_pg_bytes = pool.kv_page_bytes();
        const size_t pk_pg_bytes = pool.pk_page_elems() * sizeof(bf16_t);
        for (int pi = 0; pi < n_pages; ++pi) {
            auto* k_src = reinterpret_cast<uint8_t*>(pool.k_layers[0]) + size_t(pages_tree[pi]) * kv_pg_bytes;
            auto* v_src = reinterpret_cast<uint8_t*>(pool.v_layers[0]) + size_t(pages_tree[pi]) * kv_pg_bytes;
            auto* pk_src = reinterpret_cast<bf16_t*>(pool.pk_layers[0]) + size_t(pages_tree[pi]) * pool.pk_page_elems();
            if (kv_q8) {
                // Fill valid Q8 blocks with small scale so dequant is finite
                std::memset(k_src, 0, kv_pg_bytes);
                std::memset(v_src, 0, kv_pg_bytes);
                for (int tok = 0; tok < 16 * Hkv; ++tok) {
                    auto* kb = k_src + size_t(tok) * 272;
                    auto* vb = v_src + size_t(tok) * 272;
                    for (int i = 0; i < 256; ++i) {
                        kb[i] = static_cast<uint8_t>(static_cast<int8_t>((i * 7 + pi * 13 + tok * 5) % 41 - 20));
                        vb[i] = static_cast<uint8_t>(static_cast<int8_t>((i * 11 + pi * 3 + tok * 7) % 41 - 20));
                    }
                    uint16_t sc16 = 0x2400; // fp16 ~ 0.015625
                    for (int g = 0; g < 8; ++g) {
                        std::memcpy(kb + 256 + g * 2, &sc16, 2);
                        std::memcpy(vb + 256 + g * 2, &sc16, 2);
                    }
                }
            } else {
                auto* kf = reinterpret_cast<bf16_t*>(k_src);
                auto* vf = reinterpret_cast<bf16_t*>(v_src);
                for (size_t i = 0; i < kv_pg_bytes / 2; ++i) {
                    kf[i] = f32_to_bf16(0.2f * dist(rng));
                    vf[i] = f32_to_bf16(0.2f * dist(rng));
                }
            }
            for (size_t i = 0; i < pool.pk_page_elems(); ++i) pk_src[i] = f32_to_bf16(0.2f * dist(rng));
            std::memcpy(reinterpret_cast<uint8_t*>(pool.k_layers[0]) + size_t(pages_ref[pi]) * kv_pg_bytes, k_src, kv_pg_bytes);
            std::memcpy(reinterpret_cast<uint8_t*>(pool.v_layers[0]) + size_t(pages_ref[pi]) * kv_pg_bytes, v_src, kv_pg_bytes);
            std::memcpy(reinterpret_cast<bf16_t*>(pool.pk_layers[0]) + size_t(pages_ref[pi]) * pool.pk_page_elems(), pk_src, pk_pg_bytes);
        }

        auto* qp = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * Hq * 2 * D * sizeof(bf16_t)));
        auto* kp = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * Hkv * D * sizeof(bf16_t)));
        auto* vp = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * Hkv * D * sizeof(bf16_t)));
        auto* iqp = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * (IH + 1) * ID * sizeof(bf16_t)));
        auto* qn = static_cast<float*>(metal_alloc_shared(size_t(D) * sizeof(float)));
        auto* kn = static_cast<float*>(metal_alloc_shared(size_t(D) * sizeof(float)));
        auto* iqn = static_cast<float*>(metal_alloc_shared(size_t(ID) * sizeof(float)));
        auto* ikn = static_cast<float*>(metal_alloc_shared(size_t(ID) * sizeof(float)));
        auto* tail_init = static_cast<bf16_t*>(metal_alloc_shared(4ULL * ID * sizeof(bf16_t)));
        auto* tail_ref = static_cast<bf16_t*>(metal_alloc_shared(4ULL * ID * sizeof(bf16_t)));
        for (int i = 0; i < T * Hq * 2 * D; ++i) qp[i] = f32_to_bf16(dist(rng));
        for (int i = 0; i < T * Hkv * D; ++i) { kp[i] = f32_to_bf16(dist(rng)); vp[i] = f32_to_bf16(dist(rng)); }
        for (int i = 0; i < T * (IH + 1) * ID; ++i) iqp[i] = f32_to_bf16(dist(rng));
        for (int i = 0; i < D; ++i) { qn[i] = 1.0f + 0.1f * dist(rng); kn[i] = 1.0f + 0.1f * dist(rng); }
        for (int i = 0; i < ID; ++i) { iqn[i] = 1.0f + 0.1f * dist(rng); ikn[i] = 1.0f + 0.1f * dist(rng); }
        for (int i = 0; i < 4 * ID; ++i) tail_init[i] = f32_to_bf16(dist(rng));

        auto* q_out = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * Hq * D * sizeof(bf16_t)));
        auto* g_out = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * Hq * D * sizeof(bf16_t)));
        auto* iq_out = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * IH * ID * sizeof(bf16_t)));
        auto* ik_tree = static_cast<bf16_t*>(metal_alloc_shared(size_t(T + 4) * ID * sizeof(bf16_t)));
        auto* pk_new = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * ID * sizeof(bf16_t)));
        auto* scores = static_cast<float*>(metal_alloc_shared(size_t(T) * 600 * sizeof(float)));
        auto* sel = static_cast<int32_t*>(metal_alloc_shared(size_t(T) * 512 * sizeof(int32_t)));
        auto* po = static_cast<float*>(metal_alloc_shared(size_t(T) * Hq * 16 * D * sizeof(float)));
        auto* pml = static_cast<float*>(metal_alloc_shared(size_t(T) * Hq * 16 * 2 * sizeof(float)));
        auto* out_tree = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * Hq * D * sizeof(bf16_t)));
        auto* out_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(Hq) * D * sizeof(bf16_t)));

        op_qsa_qkv_prep_paged_tree(q_out, g_out, pool.k_layers[0], pool.v_layers[0], pool.kv_layer_bytes(),
                                   iq_out, ik_tree, bt_tree, n_pages, qp, kp, vp, iqp, qn, kn, iqn,
                                   T, pos0, depth, Hq, Hkv, D, 64, IH, ID, cfg.rope_theta, cfg.rms_norm_eps, kv_q8);
        op_qsa_indexer_select_paged_tree(sel, scores, 600, pk_new, iq_out, pool.pk_layers[0], pool.pk_layer_bytes(),
                                         tail_init, ik_tree, ikn, bt_tree, n_pages, T, pos0, depth, anc_slots,
                                         IH, ID, 4, 512, cfg.rope_theta, cfg.rms_norm_eps);
        op_qsa_decode_attn_paged_tree(out_tree, po, pml, q_out, g_out, pool.k_layers[0], pool.v_layers[0],
                                      pool.kv_layer_bytes(), bt_tree, n_pages, sel, T, pos0, depth, anc_slots,
                                      Hq, Hkv, D, 4, 512, kv_q8);
        (void)metal_sync(nullptr);

        // Reference step-by-step M=1 down Branch B (0 -> 4 -> 5), then compact tree KV along Branch B and verify KV bit-exact!
        const int br_b[3] = {0, 4, 5};
        std::memcpy(tail_ref, tail_init, 4ULL * ID * sizeof(bf16_t));
        float qsa_err = 0.0f;
        for (int step = 0; step < 3; ++step) {
            const int node = br_b[step];
            const int p = pos0 + step;
            op_qsa_qkv_prep_paged(q_out, g_out, pool.k_layers[0], pool.v_layers[0], pool.kv_layer_bytes(),
                                  iq_out, ik_tree, tail_ref, bt_ref, n_pages,
                                  qp + size_t(node) * Hq * 2 * D, kp + size_t(node) * Hkv * D,
                                  vp + size_t(node) * Hkv * D, iqp + size_t(node) * (IH + 1) * ID,
                                  qn, kn, iqn, 1, p, Hq, Hkv, D, 64, IH, ID, cfg.rope_theta, cfg.rms_norm_eps, kv_q8);
            op_qsa_pool_index_keys_paged(pool.pk_layers[0], pool.pk_layer_bytes(), tail_ref, ik_tree,
                                         bt_ref, n_pages, ikn, p, 1, 4, ID, cfg.rope_theta, cfg.rms_norm_eps);
            const int cb = (p + 1) / 4;
            if (cb > 512) {
                op_qsa_indexer_select_paged(sel, scores, iq_out, pool.pk_layers[0], pool.pk_layer_bytes(),
                                            bt_ref, n_pages, 1, p, cb, IH, ID, 4, 512);
            }
            op_qsa_decode_attn_paged(out_ref, q_out, g_out, pool.k_layers[0], pool.v_layers[0],
                                     pool.kv_layer_bytes(), bt_ref, n_pages, sel, p + 1,
                                     Hq, Hkv, D, 4, 512, kv_q8);
            (void)metal_sync(nullptr);
            for (int i = 0; i < Hq * D; ++i) {
                qsa_err = std::max(qsa_err, std::fabs(bf16_to_f32(out_tree[size_t(node) * Hq * D + i]) - bf16_to_f32(out_ref[i])));
            }
        }
        // Compact tree KV along Branch B [0, 4, 5] -> slots [pos0+0, pos0+1, pos0+2] and compare bytes with ref!
        op_qsa_compact_paged_kv(pool.k_layers[0], pool.v_layers[0], pool.kv_layer_bytes(),
                                bt_tree, n_pages, pos0, Hkv, D, 2, br_b, kv_q8);
        (void)metal_sync(nullptr);
        int kv_byte_diffs = 0;
        const size_t tok_bytes = kv_q8 ? (size_t(Hkv) * 272) : (size_t(Hkv) * D * sizeof(bf16_t));
        for (int step = 0; step < 3; ++step) {
            const int p = pos0 + step;
            const size_t t_off = (size_t(pages_tree[p >> 4]) * 16ULL + size_t(p & 15)) * tok_bytes;
            const size_t r_off = (size_t(pages_ref[p >> 4]) * 16ULL + size_t(p & 15)) * tok_bytes;
            if (std::memcmp(reinterpret_cast<uint8_t*>(pool.k_layers[0]) + t_off,
                            reinterpret_cast<uint8_t*>(pool.k_layers[0]) + r_off, tok_bytes) != 0) ++kv_byte_diffs;
            if (std::memcmp(reinterpret_cast<uint8_t*>(pool.v_layers[0]) + t_off,
                            reinterpret_cast<uint8_t*>(pool.v_layers[0]) + r_off, tok_bytes) != 0) ++kv_byte_diffs;
        }
        if (qsa_err > 1e-4f || kv_byte_diffs > 0) {
            std::fprintf(stderr, "[FAIL] r2_qsa_tree_%s (pos0=%d sparse boundary): err=%.6f kv_diffs=%d\n",
                         kv_q8 ? "q8" : "bf16", pos0, qsa_err, kv_byte_diffs);
            ++g_failures;
        } else {
            std::printf("[PASS] r2_qsa_tree_%s (pos0=%d sparse boundary + compact): err=%.6f kv_diffs=0\n",
                        kv_q8 ? "q8" : "bf16", pos0, qsa_err);
        }
        metal_free_shared(bt_tree); metal_free_shared(bt_ref);
        metal_free_shared(qp); metal_free_shared(kp); metal_free_shared(vp); metal_free_shared(iqp);
        metal_free_shared(qn); metal_free_shared(kn); metal_free_shared(iqn); metal_free_shared(ikn);
        metal_free_shared(tail_init); metal_free_shared(tail_ref);
        metal_free_shared(q_out); metal_free_shared(g_out); metal_free_shared(iq_out);
        metal_free_shared(ik_tree); metal_free_shared(pk_new); metal_free_shared(scores);
        metal_free_shared(sel); metal_free_shared(po); metal_free_shared(pml);
        metal_free_shared(out_tree); metal_free_shared(out_ref);
        pool.shutdown();
    }

    // 4. Exact Multi-Stream Verify-K (W=4, T_per=4, M=16) PLE + GDN vs M=1 step-by-step reference!
    {
        const int W = 4, T_per = 4, M = W * T_per;
        const int C = 512, K = 4, D = 3, S = (K - 1) * D;
        auto* h_mk = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * C * sizeof(bf16_t)));
        auto* h_orig = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * C * sizeof(bf16_t)));
        auto* gv = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * C * sizeof(bf16_t)));
        auto* nc = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * C * sizeof(bf16_t)));
        auto* cw = static_cast<bf16_t*>(metal_alloc_shared(size_t(C) * K * sizeof(bf16_t)));
        bf16_t* st_init[4]; bf16_t* st_mk[4];
        for (int s = 0; s < W; ++s) {
            st_init[s] = static_cast<bf16_t*>(metal_alloc_shared(size_t(S) * C * sizeof(bf16_t)));
            st_mk[s] = static_cast<bf16_t*>(metal_alloc_shared(size_t(S) * C * sizeof(bf16_t)));
            for (int i = 0; i < S * C; ++i) st_init[s][i] = f32_to_bf16(dist(rng));
            std::memcpy(st_mk[s], st_init[s], size_t(S) * C * sizeof(bf16_t));
        }
        for (int i = 0; i < M * C; ++i) {
            h_orig[i] = f32_to_bf16(dist(rng));
            gv[i] = f32_to_bf16(dist(rng));
            nc[i] = f32_to_bf16(dist(rng));
        }
        for (int i = 0; i < C * K; ++i) cw[i] = f32_to_bf16(dist(rng));
        std::memcpy(h_mk, h_orig, size_t(M) * C * sizeof(bf16_t));

        op_ple_dilated_conv_add_multi_verify_k(h_mk, st_mk, W, T_per, gv, nc, cw, C, K, D);
        (void)metal_sync(nullptr);

        auto* h_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(T_per) * C * sizeof(bf16_t)));
        auto* st_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(S) * C * sizeof(bf16_t)));
        float ple_mk_err = 0.0f;
        for (int s = 0; s < W; ++s) {
            std::memcpy(st_ref, st_init[s], size_t(S) * C * sizeof(bf16_t));
            for (int t = 0; t < T_per; ++t) {
                const size_t r = size_t(s * T_per + t);
                std::memcpy(h_ref, h_orig + r * C, size_t(C) * sizeof(bf16_t));
                op_ple_dilated_conv_add(h_ref, st_ref, gv + r * C, nc + r * C, cw, 1, C, K, D);
                (void)metal_sync(nullptr);
                for (int c = 0; c < C; ++c) {
                    ple_mk_err = std::max(ple_mk_err, std::fabs(bf16_to_f32(h_mk[r * C + c]) - bf16_to_f32(h_ref[c])));
                }
                if (t == 0) {
                    for (int i = 0; i < S * C; ++i) {
                        ple_mk_err = std::max(ple_mk_err, std::fabs(bf16_to_f32(st_mk[s][i]) - bf16_to_f32(st_ref[i])));
                    }
                }
            }
        }
        metal_free_shared(h_mk); metal_free_shared(h_orig); metal_free_shared(gv); metal_free_shared(nc);
        metal_free_shared(cw); metal_free_shared(h_ref); metal_free_shared(st_ref);
        for (int s = 0; s < W; ++s) { metal_free_shared(st_init[s]); metal_free_shared(st_mk[s]); }

        // GDN multi_verify_k (W=4, T_per=4, M=16)
        const int Hk = 4, Dk = 128, Hv = 8, Dv = 128;
        const int GC = 2 * Hk * Dk + Hv * Dv;
        const size_t ssm_n = size_t(Hv) * Dv * Dk;
        auto* qkv = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * GC * sizeof(bf16_t)));
        auto* gcw = static_cast<bf16_t*>(metal_alloc_shared(size_t(GC) * 4 * sizeof(bf16_t)));
        auto* co_mk = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * GC * sizeof(bf16_t)));
        auto* g_in = static_cast<float*>(metal_alloc_shared(size_t(M) * Hv * sizeof(float)));
        auto* b_in = static_cast<float*>(metal_alloc_shared(size_t(M) * Hv * sizeof(float)));
        auto* y_mk = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * Hv * Dv * sizeof(bf16_t)));
        bf16_t* gc_init[4]; bf16_t* gc_mk[4];
        float* ssm_init[4]; float* ssm_mk[4];
        for (int s = 0; s < W; ++s) {
            gc_init[s] = static_cast<bf16_t*>(metal_alloc_shared(3ULL * GC * sizeof(bf16_t)));
            gc_mk[s] = static_cast<bf16_t*>(metal_alloc_shared(3ULL * GC * sizeof(bf16_t)));
            ssm_init[s] = static_cast<float*>(metal_alloc_shared(ssm_n * sizeof(float)));
            ssm_mk[s] = static_cast<float*>(metal_alloc_shared(ssm_n * sizeof(float)));
            for (int i = 0; i < 3 * GC; ++i) gc_init[s][i] = f32_to_bf16(dist(rng));
            for (size_t i = 0; i < ssm_n; ++i) ssm_init[s][i] = 0.1f * dist(rng);
            std::memcpy(gc_mk[s], gc_init[s], 3ULL * GC * sizeof(bf16_t));
            std::memcpy(ssm_mk[s], ssm_init[s], ssm_n * sizeof(float));
        }
        for (int i = 0; i < M * GC; ++i) qkv[i] = f32_to_bf16(dist(rng));
        for (int i = 0; i < GC * 4; ++i) gcw[i] = f32_to_bf16(dist(rng));
        for (int i = 0; i < M * Hv; ++i) {
            g_in[i] = 0.85f + 0.1f * std::fabs(dist(rng));
            b_in[i] = 0.1f + 0.2f * std::fabs(dist(rng));
        }

        op_gdn_conv_silu_multi_verify_k(co_mk, gc_mk, W, T_per, qkv, gcw, GC, 4);
        op_gdn_recurrence_multi_verify_k(y_mk, ssm_mk, W, T_per, co_mk, g_in, b_in, Hk, Dk, Hv, Dv);
        (void)metal_sync(nullptr);

        auto* co_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(GC) * sizeof(bf16_t)));
        auto* gc_ref = static_cast<bf16_t*>(metal_alloc_shared(3ULL * GC * sizeof(bf16_t)));
        auto* ssm_ref = static_cast<float*>(metal_alloc_shared(ssm_n * sizeof(float)));
        auto* y_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(Hv) * Dv * sizeof(bf16_t)));
        float gdn_mk_err = 0.0f;
        for (int s = 0; s < W; ++s) {
            std::memcpy(gc_ref, gc_init[s], 3ULL * GC * sizeof(bf16_t));
            std::memcpy(ssm_ref, ssm_init[s], ssm_n * sizeof(float));
            for (int t = 0; t < T_per; ++t) {
                const size_t r = size_t(s * T_per + t);
                op_gdn_conv_silu(co_ref, gc_ref, qkv + r * GC, gcw, 1, GC, 4);
                op_gdn_recurrence(y_ref, ssm_ref, co_ref, g_in + r * Hv, b_in + r * Hv, 1, Hk, Dk, Hv, Dv);
                (void)metal_sync(nullptr);
                for (int i = 0; i < Hv * Dv; ++i) {
                    gdn_mk_err = std::max(gdn_mk_err, std::fabs(bf16_to_f32(y_mk[r * Hv * Dv + i]) - bf16_to_f32(y_ref[i])));
                }
                if (t == 0) {
                    for (int i = 0; i < 3 * GC; ++i) {
                        gdn_mk_err = std::max(gdn_mk_err, std::fabs(bf16_to_f32(gc_mk[s][i]) - bf16_to_f32(gc_ref[i])));
                    }
                    for (size_t i = 0; i < ssm_n; ++i) {
                        gdn_mk_err = std::max(gdn_mk_err, std::fabs(ssm_mk[s][i] - ssm_ref[i]));
                    }
                }
            }
        }
        metal_free_shared(qkv); metal_free_shared(gcw); metal_free_shared(co_mk);
        metal_free_shared(g_in); metal_free_shared(b_in); metal_free_shared(y_mk);
        metal_free_shared(co_ref); metal_free_shared(gc_ref); metal_free_shared(ssm_ref); metal_free_shared(y_ref);
        for (int s = 0; s < W; ++s) {
            metal_free_shared(gc_init[s]); metal_free_shared(gc_mk[s]);
            metal_free_shared(ssm_init[s]); metal_free_shared(ssm_mk[s]);
        }

        if (ple_mk_err > 1e-6f || gdn_mk_err > 1e-6f) {
            std::fprintf(stderr, "[FAIL] r2_multi_verify_k (W=4 T=4 M=16): ple_err=%.6f gdn_err=%.6f\n",
                         ple_mk_err, gdn_mk_err);
            ++g_failures;
        } else {
            std::printf("[PASS] r2_multi_verify_k (W=4 T=4 M=16): ple_err=%.6f gdn_err=%.6f\n",
                        ple_mk_err, gdn_mk_err);
        }
    }
}

void test_review_regressions() {
    // 1. Blocker #4 regression: qwen4_qsa_indexer_scores_paged_regred_kernel with ODD max_blocks!
    //    T=32 (16 <= T < 64) and max_blocks=641 (< 4096, odd) forces regred path with fast_tile candidate tiles.
    {
        const int T = 32, max_blocks = 641, idx_qh = 4, idx_D = 128, comp = 4, btopk = 512;
        const int num_pages = (max_blocks + 3) / 4;
        const int pos_offset = max_blocks * comp - T;
        std::mt19937 rng(9604);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

        auto* pk_pool = static_cast<bf16_t*>(metal_alloc_shared(size_t(num_pages) * 4ULL * idx_D * sizeof(bf16_t)));
        auto* bt = static_cast<int32_t*>(metal_alloc_shared(size_t(num_pages) * sizeof(int32_t)));
        auto* iq = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * idx_qh * idx_D * sizeof(bf16_t)));
        auto* sc = static_cast<float*>(metal_alloc_shared(size_t(T) * max_blocks * sizeof(float)));
        auto* sel = static_cast<int32_t*>(metal_alloc_shared(size_t(T) * btopk * sizeof(int32_t)));
        for (int p = 0; p < num_pages; ++p) bt[p] = (p * 23 + 5) % num_pages;
        for (size_t i = 0; i < size_t(num_pages) * 4ULL * idx_D; ++i) pk_pool[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(T) * idx_qh * idx_D; ++i) iq[i] = f32_to_bf16(dist(rng));

        metal_begin_step_batch();
        op_qsa_indexer_select_paged(sel, sc, iq, pk_pool, size_t(num_pages) * 4ULL * idx_D * sizeof(bf16_t),
                                    bt, num_pages, T, pos_offset, max_blocks, idx_qh, idx_D, comp, btopk);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        const float inv_s = 1.0f / std::sqrt(float(idx_D));
        std::vector<float> ref, got;
        for (int t : {0, 1, 15, 16, 17, 31}) {
            const int valid_b = std::min(max_blocks, (pos_offset + t + 1) / comp);
            for (int b = 0; b < valid_b; ++b) {
                const int pg = bt[b >> 2], sub = b & 3;
                const bf16_t* kp = pk_pool + (size_t(pg) * 4ULL + sub) * idx_D;
                float tot = 0.0f;
                for (int h = 0; h < idx_qh; ++h) {
                    const bf16_t* qp = iq + (size_t(t) * idx_qh + h) * idx_D;
                    float dot = 0.0f;
                    for (int d = 0; d < idx_D; ++d) dot += bf16_to_f32(qp[d]) * bf16_to_f32(kp[d]);
                    if (dot > 0.0f) tot += dot;
                }
                ref.push_back(tot * inv_s);
                got.push_back(sc[size_t(t) * max_blocks + b]);
            }
        }
        check_close("reg_qsa_idx_regred_odd_max_blocks_641", got, ref, 2e-2f);
        metal_free_shared(pk_pool); metal_free_shared(bt); metal_free_shared(iq);
        metal_free_shared(sc); metal_free_shared(sel);
    }

    // 2. Blocker #5 regression: 4-bit op_linear_chunks_f32 (M=1 and M=4 with w_bf16=nullptr)
    {
        const int N = 12288 + 300;
        const int K = 512, bits = 4, gs = 64;
        const int pk = (K * bits) / 32, grps = K / gs;
        const int M = 4;
        const int32_t chunks[3] = {0, 2, 3};
        const int num_chunks = 3;
        const int local_n = num_chunks * 4096;
        std::mt19937 rng(9605);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        auto* x = static_cast<bf16_t*>(metal_alloc_shared(size_t(M) * K * sizeof(bf16_t)));
        auto* w = static_cast<uint32_t*>(metal_alloc_shared(size_t(N) * pk * sizeof(uint32_t)));
        auto* sc = static_cast<bf16_t*>(metal_alloc_shared(size_t(N) * grps * sizeof(bf16_t)));
        auto* bi = static_cast<bf16_t*>(metal_alloc_shared(size_t(N) * grps * sizeof(bf16_t)));
        auto* y_full = static_cast<float*>(metal_alloc_shared(size_t(M) * N * sizeof(float)));
        auto* y_ch = static_cast<float*>(metal_alloc_shared(size_t(M) * local_n * sizeof(float)));
        auto* d_ids = static_cast<int32_t*>(metal_alloc_shared(16 * sizeof(int32_t)));
        auto* d_pv = static_cast<float*>(metal_alloc_shared(16 * 64 * sizeof(float)));
        auto* d_pi = static_cast<int32_t*>(metal_alloc_shared(16 * 64 * sizeof(int32_t)));

        for (size_t i = 0; i < size_t(M) * K; ++i) x[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(N) * pk; ++i) w[i] = rng();
        for (size_t i = 0; i < size_t(N) * grps; ++i) {
            sc[i] = f32_to_bf16(0.02f + 0.01f * std::fabs(dist(rng)));
            bi[i] = f32_to_bf16(dist(rng) * 0.1f);
        }
        QuantLinear ql{};
        ql.weight = w; ql.scales = sc; ql.biases = bi;
        ql.E = 1; ql.N = N; ql.K = K; ql.bits = bits; ql.group_size = gs;
        ql.packed_k_u32 = pk; ql.groups_per_row = grps;

        metal_begin_step_batch();
        op_linear(nullptr, y_full, x, ql, M, true);
        op_linear_chunks_f32(y_ch, x, ql, M, chunks, num_chunks);
        op_argmax_indexed(d_ids, 0, d_pv, d_pi, y_ch, M, local_n, chunks, num_chunks);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        float max_e = 0.0f;
        int id_mm = 0;
        for (int m = 0; m < M; ++m) {
            int br = -1;
            float bv = -1e30f;
            for (int ci = 0; ci < num_chunks; ++ci) {
                for (int o = 0; o < 4096; ++o) {
                    const int rn = chunks[ci] * 4096 + o;
                    const int ln = ci * 4096 + o;
                    if (rn < N) {
                        const float gv = y_ch[size_t(m) * local_n + ln];
                        const float rv = y_full[size_t(m) * N + rn];
                        max_e = std::max(max_e, std::fabs(gv - rv));
                        if (rv > bv) { bv = rv; br = rn; }
                    } else {
                        const float gv = y_ch[size_t(m) * local_n + ln];
                        if (!std::isinf(gv) || gv > 0.0f) max_e = 999.0f;
                    }
                }
            }
            if (d_ids[m] != br) ++id_mm;
        }
        if (max_e > 1e-4f || id_mm > 0) {
            std::fprintf(stderr, "[FAIL] reg_q4_chunks_m4: err=%.6f id_mm=%d\n", max_e, id_mm);
            ++g_failures;
        } else {
            std::printf("[PASS] reg_q4_chunks_m4 + argmax_indexed: err=%.6f id_mm=0\n", max_e);
        }
        metal_free_shared(x); metal_free_shared(w); metal_free_shared(sc); metal_free_shared(bi);
        metal_free_shared(y_full); metal_free_shared(y_ch);
        metal_free_shared(d_ids); metal_free_shared(d_pv); metal_free_shared(d_pi);
    }

    // 3. Blocker #3 regression: contiguous op_qsa_decode_attn skip_pos at sparse boundary
    //    (a) mpos1=2050 -> kv_len=2052, skip_pos=2050, block_topk=513 (dense, sel_blocks=nullptr)
    //    (b) mpos1=2054 -> kv_len=2056, skip_pos=2054, block_topk=512 (sparse, tail=[2052,2053,2055])
    {
        const int n_q = 8, n_kv = 1, D = 256, comp = 4;
        const int max_kv = 2056;
        std::mt19937 rng(9603);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

        auto* q_buf = static_cast<bf16_t*>(metal_alloc_shared(size_t(n_q) * D * sizeof(bf16_t)));
        auto* g_buf = static_cast<bf16_t*>(metal_alloc_shared(size_t(n_q) * D * sizeof(bf16_t)));
        auto* k_cache = static_cast<bf16_t*>(metal_alloc_shared(size_t(max_kv) * n_kv * D * sizeof(bf16_t)));
        auto* v_cache = static_cast<bf16_t*>(metal_alloc_shared(size_t(max_kv) * n_kv * D * sizeof(bf16_t)));
        auto* out_buf = static_cast<bf16_t*>(metal_alloc_shared(size_t(n_q) * D * sizeof(bf16_t)));
        auto* sel = static_cast<int32_t*>(metal_alloc_shared(512 * sizeof(int32_t)));

        for (int i = 0; i < n_q * D; ++i) {
            q_buf[i] = f32_to_bf16(dist(rng));
            g_buf[i] = f32_to_bf16(dist(rng));
        }
        for (int i = 0; i < max_kv * n_kv * D; ++i) {
            k_cache[i] = f32_to_bf16(dist(rng));
            v_cache[i] = f32_to_bf16(dist(rng));
        }
        // Strongly amplify skip_pos (2050, 2054) AND self-token (2051, 2055) so skipping or dropping either fails loudly!
        for (int d = 0; d < D; ++d) {
            k_cache[size_t(2050) * D + d] = f32_to_bf16(2.0f);
            v_cache[size_t(2050) * D + d] = f32_to_bf16(-5.0f);
            k_cache[size_t(2051) * D + d] = f32_to_bf16(1.5f);
            v_cache[size_t(2051) * D + d] = f32_to_bf16(3.0f);
            k_cache[size_t(2054) * D + d] = f32_to_bf16(2.0f);
            v_cache[size_t(2054) * D + d] = f32_to_bf16(-5.0f);
            k_cache[size_t(2055) * D + d] = f32_to_bf16(1.5f);
            v_cache[size_t(2055) * D + d] = f32_to_bf16(3.0f);
        }
        for (int b = 0; b < 512; ++b) sel[b] = b + 1;  // blocks 1..512 (out of m_comp0=513 blocks 0..512)

        auto cpu_qsa_ref = [&](const std::vector<int>& positions) {
            std::vector<float> ref(size_t(n_q) * D, 0.0f);
            const float scale = 1.0f / std::sqrt(float(D));
            for (int qh = 0; qh < n_q; ++qh) {
                float m = -1e30f;
                std::vector<float> scs(positions.size());
                for (size_t i = 0; i < positions.size(); ++i) {
                    const int pos = positions[i];
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot += bf16_to_f32(q_buf[size_t(qh) * D + d]) * bf16_to_f32(k_cache[size_t(pos) * D + d]);
                    }
                    scs[i] = dot * scale;
                    if (scs[i] > m) m = scs[i];
                }
                float sum_e = 0.0f;
                std::vector<float> acc(D, 0.0f);
                for (size_t i = 0; i < positions.size(); ++i) {
                    const float p = std::exp(scs[i] - m);
                    sum_e += p;
                    const int pos = positions[i];
                    for (int d = 0; d < D; ++d) acc[d] += p * bf16_to_f32(v_cache[size_t(pos) * D + d]);
                }
                const float inv = 1.0f / sum_e;
                for (int d = 0; d < D; ++d) {
                    const float gv = bf16_to_f32(g_buf[size_t(qh) * D + d]);
                    const float sig = 1.0f / (1.0f + std::exp(-gv));
                    ref[size_t(qh) * D + d] = bf16_to_f32(f32_to_bf16(acc[d] * inv * sig));
                }
            }
            return ref;
        };

        // Case (a): mpos1=2050 -> kv_len=2052, skip_pos=2050, topk_b=513 (dense, sel=nullptr!)
        metal_begin_step_batch();
        op_qsa_decode_attn(out_buf, q_buf, g_buf, k_cache, v_cache, nullptr, 2052, n_q, n_kv, D, comp, 513, 2050);
        metal_end_step_batch();
        (void)metal_sync(nullptr);
        {
            std::vector<int> pos_a;
            pos_a.reserve(2051);
            for (int p = 0; p < 2052; ++p) if (p != 2050) pos_a.push_back(p);
            std::vector<float> got(size_t(n_q) * D);
            for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(out_buf[i]);
            check_close("reg_qsa_skip_pos_2050_dense", got, cpu_qsa_ref(pos_a), 2e-2f);
        }

        // Case (b): mpos1=2054 -> kv_len=2056, skip_pos=2054, topk_b=512 (sparse + 4-token shifted tail!)
        metal_begin_step_batch();
        op_qsa_decode_attn(out_buf, q_buf, g_buf, k_cache, v_cache, sel, 2056, n_q, n_kv, D, comp, 512, 2054);
        metal_end_step_batch();
        (void)metal_sync(nullptr);
        {
            std::vector<int> pos_b;
            pos_b.reserve(512 * 4 + 3);
            for (int b = 0; b < 512; ++b) {
                for (int o = 0; o < 4; ++o) pos_b.push_back(sel[b] * 4 + o);
            }
            pos_b.push_back(2052);
            pos_b.push_back(2053);
            pos_b.push_back(2055);  // 2054 skipped, 2055 self-token included!
            std::vector<float> got(size_t(n_q) * D);
            for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(out_buf[i]);
            check_close("reg_qsa_skip_pos_2054_sparse_tail", got, cpu_qsa_ref(pos_b), 2e-2f);
        }

        metal_free_shared(q_buf); metal_free_shared(g_buf);
        metal_free_shared(k_cache); metal_free_shared(v_cache);
        metal_free_shared(out_buf); metal_free_shared(sel);
    }
}

void test_wave_m1_regressions() {
    // 1. op_top2_margin_indexed: exact top1, top2, and margin (full vocab + active chunks)
    {
        const int M = 3;
        const int num_chunks = 4;
        const int V = num_chunks * 4096;
        const int32_t chunks[4] = {0, 3, 7, 15};
        float* logits = static_cast<float*>(metal_alloc_shared(size_t(M) * V * sizeof(float)));
        float* pv = static_cast<float*>(metal_alloc_shared(size_t(M) * 64 * 2 * sizeof(float)));
        int32_t* pi = static_cast<int32_t*>(metal_alloc_shared(size_t(M) * 64 * 2 * sizeof(int32_t)));
        int32_t* out1 = static_cast<int32_t*>(metal_alloc_shared(16 * sizeof(int32_t)));
        int32_t* out2 = static_cast<int32_t*>(metal_alloc_shared(16 * sizeof(int32_t)));
        float* outm = static_cast<float*>(metal_alloc_shared(16 * sizeof(float)));
        std::mt19937 rng(20261211);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        for (int i = 0; i < M * V; ++i) logits[i] = dist(rng);
        // Inject exact deterministic peaks with known margins
        logits[0 * V + 100] = 12.5f;   logits[0 * V + 5000] = 10.0f;  // margin = 2.5
        logits[1 * V + 8192] = 9.25f;  logits[1 * V + 8193] = 8.75f;  // margin = 0.5
        logits[2 * V + 16380] = 15.0f; logits[2 * V + 12] = 11.25f;   // margin = 3.75

        metal_begin_step_batch();
        op_top2_margin_indexed(out1, out2, outm, 2, pv, pi, logits, M, V, chunks, num_chunks);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        const int32_t exp1[3] = {0 * 4096 + 100, 7 * 4096 + 0, 15 * 4096 + 4092};
        const int32_t exp2[3] = {3 * 4096 + 904, 7 * 4096 + 1, 0 * 4096 + 12};
        const float expm[3] = {2.5f, 0.5f, 3.75f};
        bool ok = true;
        for (int m = 0; m < M; ++m) {
            if (out1[2 + m] != exp1[m] || out2[2 + m] != exp2[m] || std::fabs(outm[2 + m] - expm[m]) > 1e-5f) {
                ok = false;
                std::printf("  [FAIL] wave_m1_top2_margin row=%d got=(%d,%d,%.4f) exp=(%d,%d,%.4f)\n",
                            m, out1[2 + m], out2[2 + m], outm[2 + m], exp1[m], exp2[m], expm[m]);
            }
        }
        if (ok) {
            std::printf("  [PASS] wave_m1_top2_margin_chunks (M=%d exact top1/top2/margin)\n", M);
        } else {
            ++g_failures;
        }

        // Also test full-vocab mode (chunk_ids=nullptr, num_chunks=0)
        metal_begin_step_batch();
        op_top2_margin_indexed(out1, out2, outm, 0, pv, pi, logits, M, V, nullptr, 0);
        metal_end_step_batch();
        (void)metal_sync(nullptr);
        bool ok_full = (out1[0] == 100 && out2[0] == 5000 && std::fabs(outm[0] - 2.5f) < 1e-5f &&
                        out1[1] == 8192 && out2[1] == 8193 && std::fabs(outm[1] - 0.5f) < 1e-5f &&
                        out1[2] == 16380 && out2[2] == 12 && std::fabs(outm[2] - 3.75f) < 1e-5f);
        if (ok_full) {
            std::printf("  [PASS] wave_m1_top2_margin_full (M=%d exact top1/top2/margin)\n", M);
        } else {
            std::printf("  [FAIL] wave_m1_top2_margin_full\n");
            ++g_failures;
        }
        metal_free_shared(logits); metal_free_shared(pv); metal_free_shared(pi);
        metal_free_shared(out1); metal_free_shared(out2); metal_free_shared(outm);
    }

    // 2. Warm-MTP Prefix Checkpoint persistence through Qwen4HybridPrefixCache + snapshot/restore
    {
        Qwen4Config cfg;
        cfg.num_hidden_layers = 4;
        cfg.is_linear_layer = {true, true, true, false};
        cfg.hidden_size = 64;
        cfg.hc_count = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 256;
        cfg.indexer_head_dim = 128;
        cfg.linear_num_key_heads = 4;
        cfg.linear_key_head_dim = 16;
        cfg.linear_num_value_heads = 4;
        cfg.linear_value_head_dim = 16;
        cfg.linear_conv_kernel_dim = 4;
        cfg.ngram_size = 3;
        cfg.ple_conv_kernel_size = 4;

        Qwen4KvPool pool;
        std::string err;
        if (!pool.init(cfg, 256, KvQuantMode::kQ8, &err)) {
            std::printf("  [FAIL] wave_m1_warm_mtp_ckpt pool.init: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        Qwen4HybridPrefixCache pcache;
        pcache.init(&pool, 8);

        Qwen4StreamState s1, s2;
        if (!s1.init_paged(cfg, &pool, 128, true, &err) || !s2.init_paged(cfg, &pool, 128, true, &err)) {
            std::printf("  [FAIL] wave_m1_warm_mtp_ckpt init_paged: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        if (!s1.ensure_pages_for(32, &err)) {
            std::printf("  [FAIL] wave_m1_warm_mtp_ckpt ensure_pages_for: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        s1.seq_len = 32;
        s1.mtp_seq_len = 16;
        s1.mtp_warm_seq_pos = 32;
        s1.mtp_pending_fill = false;

        const size_t kv_n = 16ULL * cfg.num_key_value_heads * cfg.head_dim;
        const size_t ik_n = 16ULL * cfg.indexer_head_dim;
        const size_t hc_n = static_cast<size_t>(cfg.hc_hidden_size());
        for (size_t i = 0; i < kv_n; ++i) {
            s1.mtp_k_cache[i] = f32_to_bf16(0.01f * static_cast<float>((i % 37) - 18));
            s1.mtp_v_cache[i] = f32_to_bf16(0.02f * static_cast<float>((i % 29) - 14));
        }
        for (size_t i = 0; i < ik_n; ++i) {
            s1.mtp_idx_k_cache[i] = f32_to_bf16(0.03f * static_cast<float>((i % 23) - 11));
        }
        for (size_t i = 0; i < hc_n; ++i) {
            s1.last_backbone_hidden[i] = f32_to_bf16(0.05f * static_cast<float>((i % 19) - 9));
        }

        std::vector<int32_t> toks(40);
        for (int i = 0; i < 40; ++i) toks[i] = 100 + i;

        HybridPrefixEntry snap;
        bool ok = s1.snapshot_prefix(cfg, toks.data(), 32, snap, &err);
        if (ok && !HloConfig::get().ref_mode) {
            pcache.insert(snap);
            HybridPrefixEntry hit;
            const int matched = pcache.lookup_longest(toks.data(), 40, hit);
            ok = (matched == 32) && s2.restore_prefix(cfg, hit, &err);
            if (ok) {
                if (s2.mtp_seq_len != 16 || s2.mtp_warm_seq_pos != 32 ||
                    std::memcmp(s2.mtp_k_cache, s1.mtp_k_cache, kv_n * sizeof(bf16_t)) != 0 ||
                    std::memcmp(s2.mtp_v_cache, s1.mtp_v_cache, kv_n * sizeof(bf16_t)) != 0 ||
                    std::memcmp(s2.mtp_idx_k_cache, s1.mtp_idx_k_cache, ik_n * sizeof(bf16_t)) != 0 ||
                    std::memcmp(s2.last_backbone_hidden, s1.last_backbone_hidden, hc_n * sizeof(bf16_t)) != 0) {
                    ok = false;
                }
            }
        }
        s1.reset(cfg);
        s2.reset(cfg);
        pcache.clear();
        const bool zero_leaks = (pool.used_page_count() == 0);
        if (ok && zero_leaks) {
            std::printf("  [PASS] wave_m1_warm_mtp_prefix_ckpt (bit-exact MTP KV + hidden restore, 0 page leaks)\n");
        } else {
            std::printf("  [FAIL] wave_m1_warm_mtp_prefix_ckpt ok=%d zero_leaks=%d used=%d\n",
                        ok ? 1 : 0, zero_leaks ? 1 : 0, pool.used_page_count());
            ++g_failures;
        }
    }

    // 3. ADAPT-TREE 5-node topology (parent={-1,0,1,2,0}) GDN recurrence exactness + W=2/K=5 multi_verify_k
    {
        const int T = 5;
        const int parent[5] = {-1, 0, 1, 2, 0};
        const int Hk = 4, Dk = 128, Hv = 8, Dv = 128;
        const int C = 2 * Hk * Dk + Hv * Dv;
        const size_t st_elems = size_t(Hv) * Dv * Dk;

        bf16_t* conv = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * C * sizeof(bf16_t)));
        float* g_in = static_cast<float*>(metal_alloc_shared(size_t(T) * Hv * sizeof(float)));
        float* b_in = static_cast<float*>(metal_alloc_shared(size_t(T) * Hv * sizeof(float)));
        bf16_t* y_tree = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * Hv * Dv * sizeof(bf16_t)));
        bf16_t* y_ref = static_cast<bf16_t*>(metal_alloc_shared(size_t(T) * Hv * Dv * sizeof(bf16_t)));
        float* st_init = static_cast<float*>(metal_alloc_shared(st_elems * sizeof(float)));
        float* st_tree = static_cast<float*>(metal_alloc_shared(st_elems * sizeof(float)));
        float* st_ref = static_cast<float*>(metal_alloc_shared(st_elems * sizeof(float)));

        std::mt19937 rng(7771211);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        for (size_t i = 0; i < size_t(T) * C; ++i) conv[i] = f32_to_bf16(dist(rng));
        for (int i = 0; i < T * Hv; ++i) {
            g_in[i] = 0.85f + 0.1f * std::fabs(dist(rng));
            b_in[i] = 0.1f + 0.2f * std::fabs(dist(rng));
        }
        for (size_t i = 0; i < st_elems; ++i) st_init[i] = dist(rng);
        std::memcpy(st_tree, st_init, st_elems * sizeof(float));

        metal_begin_step_batch();
        op_gdn_recurrence_tree(y_tree, st_tree, conv, g_in, b_in, T, parent, Hk, Dk, Hv, Dv);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        // Reference branch 1: linear nodes 0 -> 1 -> 2 -> 3
        std::memcpy(st_ref, st_init, st_elems * sizeof(float));
        metal_begin_step_batch();
        op_gdn_recurrence(y_ref, st_ref, conv, g_in, b_in, 4, Hk, Dk, Hv, Dv);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        // Reference branch 2: node 0 (using st_tree which holds post-node-0!) -> node 4
        bf16_t* y_alt = static_cast<bf16_t*>(metal_alloc_shared(size_t(Hv * Dv) * sizeof(bf16_t)));
        std::memcpy(st_ref, st_tree, st_elems * sizeof(float));
        metal_begin_step_batch();
        op_gdn_recurrence(y_alt, st_ref, conv + 4ULL * C, g_in + 4ULL * Hv, b_in + 4ULL * Hv, 1, Hk, Dk, Hv, Dv);
        metal_end_step_batch();
        (void)metal_sync(nullptr);

        float max_err = 0.0f;
        for (size_t i = 0; i < 4ULL * Hv * Dv; ++i) {
            max_err = std::max(max_err, std::fabs(bf16_to_f32(y_tree[i]) - bf16_to_f32(y_ref[i])));
        }
        for (size_t i = 0; i < size_t(Hv * Dv); ++i) {
            max_err = std::max(max_err, std::fabs(bf16_to_f32(y_tree[4ULL * Hv * Dv + i]) - bf16_to_f32(y_alt[i])));
        }
        if (max_err == 0.0f) {
            std::printf("  [PASS] wave_m1_adapt_tree5_gdn_exact (max_err=%.6f)\n", max_err);
        } else {
            std::printf("  [FAIL] wave_m1_adapt_tree5_gdn_exact (max_err=%.6f)\n", max_err);
            ++g_failures;
        }

        metal_free_shared(conv); metal_free_shared(g_in); metal_free_shared(b_in);
        metal_free_shared(y_tree); metal_free_shared(y_ref); metal_free_shared(y_alt);
        metal_free_shared(st_init); metal_free_shared(st_tree); metal_free_shared(st_ref);
    }
}

void test_wave_m2_regressions() {
    namespace fs = std::filesystem;
    const Qwen4Config cfg;
    const uint64_t fp = 0xCAFEBABE12345678ULL;
    const fs::path tmp_root = fs::temp_directory_path() / ("qwen4_m2_ssd_test_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    fs::create_directories(tmp_root, ec);

    auto make_synthetic_entry = [&](Qwen4KvPool& pool, int n_tokens, uint32_t seed, bool with_warm_mtp,
                                    HybridPrefixEntry& entry) -> bool {
        const int n_pages = n_tokens / Qwen4KvPool::kPageTokens;
        entry = HybridPrefixEntry{};
        entry.tokens.resize(static_cast<size_t>(n_tokens));
        for (int i = 0; i < n_tokens; ++i) entry.tokens[i] = static_cast<int32_t>(100 + ((i * 7 + seed) % 9000));
        if (!pool.alloc_pages(n_pages, entry.pages)) return false;

        std::mt19937 rng(seed);
        const size_t kv_pb = pool.kv_page_bytes();
        const size_t pk_pb = pool.pk_page_elems() * sizeof(bf16_t);
        for (int q = 0; q < pool.num_qsa_layers; ++q) {
            auto* k_slab = reinterpret_cast<uint8_t*>(pool.k_layers[q]);
            auto* v_slab = reinterpret_cast<uint8_t*>(pool.v_layers[q]);
            auto* pk_slab = reinterpret_cast<uint8_t*>(pool.pk_layers[q]);
            for (int pi = 0; pi < n_pages; ++pi) {
                const size_t pid = static_cast<size_t>(entry.pages[pi]);
                for (size_t b = 0; b < kv_pb; ++b) {
                    k_slab[pid * kv_pb + b] = static_cast<uint8_t>((rng() ^ b) & 0xFFu);
                    v_slab[pid * kv_pb + b] = static_cast<uint8_t>((rng() ^ (b + 17)) & 0xFFu);
                }
                for (size_t b = 0; b < pk_pb; ++b) {
                    pk_slab[pid * pk_pb + b] = static_cast<uint8_t>((rng() ^ (b + 31)) & 0xFFu);
                }
            }
        }
        const int n_lin = cfg.num_linear_layers();
        const size_t gc_e = static_cast<size_t>(cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim();
        const size_t gs_e = static_cast<size_t>(cfg.linear_num_value_heads) *
                            cfg.linear_value_head_dim * cfg.linear_key_head_dim;
        entry.gdn_conv.resize(n_lin);
        entry.gdn_ssm.resize(n_lin);
        for (int i = 0; i < n_lin; ++i) {
            entry.gdn_conv[i].resize(gc_e);
            entry.gdn_ssm[i].resize(gs_e);
            for (size_t j = 0; j < gc_e; ++j) entry.gdn_conv[i][j] = static_cast<bf16_t>((i * 131 + j + seed) & 0xFFFFu);
            for (size_t j = 0; j < gs_e; ++j) entry.gdn_ssm[i][j] = static_cast<float>((static_cast<int>((i + j) % 97) - 48)) * 0.03125f;
        }
        entry.ple_token_history[0] = 42 + static_cast<int32_t>(seed);
        entry.ple_token_history[1] = 84 + static_cast<int32_t>(seed);
        const size_t ple_e = static_cast<size_t>(cfg.ple_conv_state_len()) * cfg.hc_hidden_size();
        entry.ple_conv.resize(ple_e);
        for (size_t j = 0; j < ple_e; ++j) entry.ple_conv[j] = static_cast<bf16_t>((j * 3 + seed) & 0xFFFFu);

        if (with_warm_mtp) {
            entry.mtp_seq_len = 32;
            const size_t mkv_e = static_cast<size_t>(entry.mtp_seq_len) * cfg.num_key_value_heads * cfg.head_dim;
            const size_t mik_e = static_cast<size_t>(entry.mtp_seq_len) * cfg.indexer_head_dim;
            const size_t hc_e = static_cast<size_t>(cfg.hc_hidden_size());
            entry.mtp_k.resize(mkv_e);
            entry.mtp_v.resize(mkv_e);
            entry.mtp_idx_k.resize(mik_e);
            entry.last_backbone_hidden.resize(hc_e);
            for (size_t j = 0; j < mkv_e; ++j) {
                entry.mtp_k[j] = static_cast<bf16_t>((j * 5 + 11) & 0xFFFFu);
                entry.mtp_v[j] = static_cast<bf16_t>((j * 7 + 19) & 0xFFFFu);
            }
            for (size_t j = 0; j < mik_e; ++j) entry.mtp_idx_k[j] = static_cast<bf16_t>((j * 11 + 23) & 0xFFFFu);
            for (size_t j = 0; j < hc_e; ++j) entry.last_backbone_hidden[j] = static_cast<bf16_t>((j * 13 + 29) & 0xFFFFu);
        }
        return true;
    };

    // 1. Bit-exact SSD checkpoint round-trip (Q8 + BF16, including warm MTP KV + lossless BF16 PK)
    for (KvQuantMode qm : {KvQuantMode::kQ8, KvQuantMode::kBf16}) {
        Qwen4KvPool pool;
        std::string err;
        if (!pool.init(cfg, 256, qm, &err)) {
            std::fprintf(stderr, "  [FAIL] wave_m2_ssd_roundtrip pool init: %s\n", err.c_str());
            ++g_failures;
            continue;
        }
        HybridPrefixEntry src;
        if (!make_synthetic_entry(pool, 64, qm == KvQuantMode::kQ8 ? 101u : 202u, true, src)) {
            std::fprintf(stderr, "  [FAIL] wave_m2_ssd_roundtrip synthetic entry failed\n");
            ++g_failures;
            continue;
        }
        SsdCheckpointPayload payload;
        if (!export_ssd_checkpoint_payload(cfg, pool, src, fp, payload, &err)) {
            std::fprintf(stderr, "  [FAIL] wave_m2_ssd_roundtrip export: %s\n", err.c_str());
            ++g_failures;
            pool.release_pages(src.pages);
            continue;
        }
        const std::string fpath = (tmp_root / (qm == KvQuantMode::kQ8 ? "rt_q8.bin" : "rt_bf16.bin")).string();
        uint64_t fbytes = 0;
        if (!write_ssd_checkpoint_file(payload, fpath, &fbytes, &err)) {
            std::fprintf(stderr, "  [FAIL] wave_m2_ssd_roundtrip write: %s\n", err.c_str());
            ++g_failures;
            pool.release_pages(src.pages);
            continue;
        }
        std::vector<int32_t> peek_toks;
        uint64_t peek_sz = 0;
        if (!peek_ssd_checkpoint_file(fpath, fp, cfg, qm, peek_toks, peek_sz, &err) ||
            peek_toks != src.tokens || peek_sz != fbytes) {
            std::fprintf(stderr, "  [FAIL] wave_m2_ssd_roundtrip peek mismatch: %s\n", err.c_str());
            ++g_failures;
            pool.release_pages(src.pages);
            continue;
        }
        HybridPrefixEntry dst;
        bool file_invalid = true;
        if (!load_ssd_checkpoint_entry(fpath, fp, cfg, pool, dst, &err, &file_invalid) || file_invalid) {
            std::fprintf(stderr, "  [FAIL] wave_m2_ssd_roundtrip load: %s (invalid=%d)\n", err.c_str(), file_invalid ? 1 : 0);
            ++g_failures;
            pool.release_pages(src.pages);
            continue;
        }
        bool exact = (dst.tokens == src.tokens) &&
                     (dst.pages.size() == src.pages.size()) &&
                     (dst.gdn_conv == src.gdn_conv) &&
                     (dst.gdn_ssm == src.gdn_ssm) &&
                     (dst.ple_token_history[0] == src.ple_token_history[0]) &&
                     (dst.ple_token_history[1] == src.ple_token_history[1]) &&
                     (dst.ple_conv == src.ple_conv) &&
                     (dst.mtp_seq_len == src.mtp_seq_len) &&
                     (dst.mtp_k == src.mtp_k) &&
                     (dst.mtp_v == src.mtp_v) &&
                     (dst.mtp_idx_k == src.mtp_idx_k) &&
                     (dst.last_backbone_hidden == src.last_backbone_hidden);
        const size_t kv_pb = pool.kv_page_bytes();
        const size_t pk_pb = pool.pk_page_elems() * sizeof(bf16_t);
        for (int q = 0; exact && q < pool.num_qsa_layers; ++q) {
            const auto* ks = reinterpret_cast<const uint8_t*>(pool.k_layers[q]);
            const auto* vs = reinterpret_cast<const uint8_t*>(pool.v_layers[q]);
            const auto* pks = reinterpret_cast<const uint8_t*>(pool.pk_layers[q]);
            for (size_t pi = 0; exact && pi < src.pages.size(); ++pi) {
                if (std::memcmp(ks + static_cast<size_t>(src.pages[pi]) * kv_pb,
                                ks + static_cast<size_t>(dst.pages[pi]) * kv_pb, kv_pb) != 0 ||
                    std::memcmp(vs + static_cast<size_t>(src.pages[pi]) * kv_pb,
                                vs + static_cast<size_t>(dst.pages[pi]) * kv_pb, kv_pb) != 0 ||
                    std::memcmp(pks + static_cast<size_t>(src.pages[pi]) * pk_pb,
                                pks + static_cast<size_t>(dst.pages[pi]) * pk_pb, pk_pb) != 0) {
                    exact = false;
                }
            }
        }
        pool.release_pages(src.pages);
        pool.release_pages(dst.pages);
        if (!exact || pool.used_page_count() != 0) {
            std::fprintf(stderr, "  [FAIL] wave_m2_ssd_roundtrip_%s: exact=%d used_pages=%d\n",
                         pool.quant_name(), exact ? 1 : 0, pool.used_page_count());
            ++g_failures;
        } else {
            std::printf("  [PASS] wave_m2_ssd_roundtrip_%s (bit-exact K/V/PK/GDN/PLE/warm-MTP, %llu B, 0 leaks)\n",
                        pool.quant_name(), static_cast<unsigned long long>(fbytes));
        }

        // 2. 1-byte CRC32 tamper rejection + transient OOM safety (on Q8)
        if (qm == KvQuantMode::kQ8) {
            // 2a. Transient KV pool OOM must NOT set file_invalid!
            std::vector<int32_t> hold_all;
            const int avail = pool.free_page_count();
            (void)pool.alloc_pages(avail, hold_all);
            HybridPrefixEntry oom_dst;
            bool oom_invalid = true;
            const bool oom_ok = load_ssd_checkpoint_entry(fpath, fp, cfg, pool, oom_dst, &err, &oom_invalid);
            pool.release_pages(hold_all);
            if (oom_ok || oom_invalid || pool.used_page_count() != 0) {
                std::fprintf(stderr, "  [FAIL] wave_m2_ssd_oom_safe: ok=%d file_invalid=%d used=%d\n",
                             oom_ok ? 1 : 0, oom_invalid ? 1 : 0, pool.used_page_count());
                ++g_failures;
            } else {
                std::printf("  [PASS] wave_m2_ssd_oom_safe (transient OOM sets file_invalid=false, 0 leaks)\n");
            }

            // 2b. Flip 1 single byte in payload -> MUST fail with file_invalid=true!
            const std::string bad_path = (tmp_root / "rt_q8_tampered.bin").string();
            fs::copy_file(fpath, bad_path, fs::copy_options::overwrite_existing, ec);
            {
                std::fstream fs_io(bad_path, std::ios::binary | std::ios::in | std::ios::out);
                fs_io.seekg(static_cast<std::streamoff>(sizeof(SsdCheckpointHeader) + 1024));
                char ch = 0;
                fs_io.read(&ch, 1);
                ch ^= 0x01;
                fs_io.seekp(static_cast<std::streamoff>(sizeof(SsdCheckpointHeader) + 1024));
                fs_io.write(&ch, 1);
                fs_io.flush();
            }
            HybridPrefixEntry bad_dst;
            bool bad_invalid = false;
            const bool bad_ok = load_ssd_checkpoint_entry(bad_path, fp, cfg, pool, bad_dst, &err, &bad_invalid);
            if (bad_ok || !bad_invalid || pool.used_page_count() != 0) {
                std::fprintf(stderr, "  [FAIL] wave_m2_ssd_crc32_tamper: ok=%d file_invalid=%d used=%d\n",
                             bad_ok ? 1 : 0, bad_invalid ? 1 : 0, pool.used_page_count());
                ++g_failures;
            } else {
                std::printf("  [PASS] wave_m2_ssd_crc32_tamper (1-byte flip rejected with file_invalid=true, 0 leaks)\n");
            }
        }
    }

    // 3. Qwen4SsdPrefixStore async write + restart header scan + hit telemetry
    {
        Qwen4KvPool pool;
        std::string err;
        const fs::path store_dir = tmp_root / "store";
        if (!pool.init(cfg, 256, KvQuantMode::kQ8, &err)) {
            std::fprintf(stderr, "  [FAIL] wave_m2_ssd_store pool init: %s\n", err.c_str());
            ++g_failures;
        } else {
            HybridPrefixEntry e1;
            (void)make_synthetic_entry(pool, 64, 303u, true, e1);
            SsdCheckpointPayload p1;
            (void)export_ssd_checkpoint_payload(cfg, pool, e1, fp, p1, &err);
            std::vector<int32_t> query = e1.tokens;
            query.push_back(777);  // prompt strictly longer than cached prefix
            pool.release_pages(e1.pages);

            {
                Qwen4SsdPrefixStore st1;
                if (!st1.init(store_dir.string(), 2ULL << 30, fp, cfg, KvQuantMode::kQ8)) {
                    std::fprintf(stderr, "  [FAIL] wave_m2_ssd_store init 1 failed\n");
                    ++g_failures;
                } else {
                    st1.enqueue_write(std::move(p1));
                    st1.shutdown();  // drains pending async write cleanly
                }
            }
            // Simulate cold server restart on the same SSD directory
            Qwen4SsdPrefixStore st2;
            if (!st2.init(store_dir.string(), 2ULL << 30, fp, cfg, KvQuantMode::kQ8)) {
                std::fprintf(stderr, "  [FAIL] wave_m2_ssd_store restart init failed\n");
                ++g_failures;
            } else {
                std::string hit_path;
                std::vector<int32_t> hit_toks;
                const int mlen = st2.begin_longest_read(query.data(), static_cast<int>(query.size()), 0,
                                                        hit_path, hit_toks);
                HybridPrefixEntry loaded;
                bool f_inv = false;
                const bool ok = (mlen == 64) &&
                                load_ssd_checkpoint_entry(hit_path, fp, cfg, pool, loaded, &err, &f_inv);
                st2.finish_read(hit_path, ok, f_inv, ok ? loaded.tokens.size() : 0);
                const SsdCacheTelemetry tel = st2.telemetry();
                if (ok) pool.release_pages(loaded.pages);
                st2.shutdown();
                if (!ok || tel.entries != 1 || tel.hits != 1 || tel.reused_tokens != 64 || pool.used_page_count() != 0) {
                    std::fprintf(stderr, "  [FAIL] wave_m2_ssd_store_restart: ok=%d entries=%zu hits=%llu reused=%llu used=%d\n",
                                 ok ? 1 : 0, tel.entries,
                                 static_cast<unsigned long long>(tel.hits),
                                 static_cast<unsigned long long>(tel.reused_tokens),
                                 pool.used_page_count());
                    ++g_failures;
                } else {
                    std::printf("  [PASS] wave_m2_ssd_store_restart (startup header scan + reload + telemetry, 0 leaks)\n");
                }
            }
        }
    }

    fs::remove_all(tmp_root, ec);
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("=== Qwen4-Metal Kernel Verification Suite ===\n");
    std::printf("Device: %s\n", metal_device_name().c_str());
    if (!metal_init_error().empty()) {
        std::fprintf(stderr, "Metal init error: %s\n", metal_init_error().c_str());
        return 1;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench_mma_and_moe();
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--test-500k") {
        test_kv_pool_and_prefix_cache(true);
        return g_failures > 0 ? 1 : 0;
    }

    test_affine_linear(4, 64, 1, 256, 2048);
    test_affine_linear(4, 64, 4, 256, 2048);
    test_affine_linear(4, 64, 48, 128, 2048);
    test_affine_linear(6, 64, 1, 128, 2048);
    test_affine_linear(6, 64, 33, 64, 2048);
    test_affine_linear(8, 64, 1, 256, 2048);
    test_affine_linear(8, 64, 4, 256, 2048);
    test_affine_linear(8, 64, 8, 256, 2048);
    test_affine_linear(8, 128, 1, 256, 512);
    test_affine_linear(8, 64, 40, 128, 2048);
    test_affine_linear(8, 64, 16, 1, 2048);
    test_gdn_recurrence();
    test_qsa_indexer_radix_topk();
    test_moe_router_and_grouped();
    test_argmax_2stage();
    test_kv_pool_and_prefix_cache(false);
    test_paged_qsa_vs_contiguous();
    test_multistream_single_dispatch();
    test_paged_qsa_q8_vs_bf16();
    test_multi_mtp_verify2_exact();
    test_qsa_indexer_300k_streaming_topk();
    test_pass3_hlo_kernels();
    test_pass5_prefill_kernels();

    test_suffix_draft_index();
    test_exact_speculative_rejection_sampling();
    test_spec_verify_k_and_shortlist_kernels();
    test_s3_smallm_verify_and_2r_gemv();
    test_r2_tree_and_multi_verify_k_exact();
    test_review_regressions();
    test_wave_m1_regressions();
    test_wave_m2_regressions();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d test(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL KERNEL TESTS PASSED!\n");
    return 0;
}
