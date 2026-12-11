#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace qwen4 {

struct HloConfig {
    bool ref_mode = false;               // QWEN4_REF=1 forces reference paths everywhere
    bool log_counters = false;           // QWEN4_COUNTERS=1 prints fast-path/fallback counters on exit
    bool use_moe_sort_par = true;        // QWEN4_HLO_MOE_SORT_PAR
    bool use_moe_dec_down_fast = true;   // QWEN4_HLO_MOE_DEC_DOWN
    bool use_moe_pf_16x64 = true;        // QWEN4_HLO_MOE_PF_16X64
    bool use_gemm_q8_32x32 = true;       // QWEN4_HLO_GEMM_Q8_32X32
    bool use_smallm_mma = true;          // QWEN4_HLO_SMALLM_MMA (M=4..8 MMA for K=256 / wide Q6/Q8)
    bool use_qsa_indexer_mma = true;     // QWEN4_HLO_QSA_INDEXER_MMA
    bool use_qsa_prefill_mma = true;     // QWEN4_HLO_QSA_PREFILL_MMA
    bool use_qsa_decode_mma = true;      // QWEN4_HLO_QSA_DECODE_MMA
    bool use_async_ple_prefetch = true;  // QWEN4_HLO_ASYNC_PLE
    bool use_multi_mtp = true;           // QWEN4_HLO_MULTI_MTP (0=off, 1=default max 6 ways w/ adaptive gate, 2..8=custom)
    int multi_mtp_max_ways = 6;          // Adaptive multi-way MTP up to W=6 (server gates W>=4 on accept EMA >= 0.55)
    // Round 3 HLO switches (all gated by QWEN4_REF=1 and individually toggleable for clean ablation)
    bool use_p3_gemm_q8_v2 = true;       // QWEN4_HLO_P3_GEMM_Q8_V2 (half4 Q8 dequant + branchless full-tile + vec epilogue)
    bool use_p3_moe_pf_v2 = true;        // QWEN4_HLO_P3_MOE_PF_V2 (32x64 BK=32 <=16KiB vec epilogue + down 32x64_k64 vec epilogue)
    bool use_p3_bf16_32x32 = true;       // QWEN4_HLO_P3_BF16_32X32 (BF16 32x32_k64 MMA for moe_gate)
    // Round 4 verified winners (gated by QWEN4_REF=1)
    bool use_p4_gemm_64x32 = true;       // QWEN4_HLO_P4_GEMM_64X32 (BM=64 x BN=32 x BK=64 gated to M>=384)
    bool use_p4_moe_down_q4vec = true;   // QWEN4_HLO_P4_MOE_DOWN_Q4VEC (uchar4 vector Q4 unpack in MoE prefill down)
    bool use_p4_idx_fast = true;         // QWEN4_HLO_P4_IDX_FAST (2-scan 11-bit SRAM-cand TopK + float4 2-tile scores MMA)
    // Round 5 Prefill Architecture breakthroughs (all gated by QWEN4_REF=1)
    bool use_p5_elem_fusions = true;     // QWEN4_HLO_P5_ELEM_FUSIONS (strided split4 elimination + bfloat4 elemwise kernels)
    bool use_p5_gdn_wy = false;          // QWEN4_HLO_P5_GDN_WY (chunkwise parallel WY GDN with MMA; opt-in)
    bool use_p5_qsa_mq = true;           // QWEN4_HLO_P5_QSA_MQ (multi-query tiled BF16 QSA prefill on dense chunks)
    bool use_p5_repack_gemm = true;      // QWEN4_HLO_P5_REPACK_GEMM (load-time repacked narrow-N Q8 + Metal 4 MPP router + regred indexer)
    // Round 5-R2 Prefill Moonshots (all gated by QWEN4_REF=1)
    bool use_p5_chunk_1024 = true;       // QWEN4_HLO_P5_CHUNK_1024 (adaptive T=1024 prefill chunking on >=32 GiB RAM)
    bool use_p5_idx_mpp = true;          // QWEN4_HLO_P5_IDX_MPP (zero-SRAM-C Metal 4 MPP matmul2d 300K indexer scores)
    int p5_idx_mpp_tile = 64;            // QWEN4_HLO_P5_IDX_MPP_TILE (64 or 32)
    bool use_p5_q8_v3 = false;           // QWEN4_HLO_P5_Q8_V3 (opt-in; v2 beats v3 by 3.5-4.8ms at T=1024)
    // Speculative & Decode Acceleration switches (all disabled when QWEN4_REF=1)
    bool use_spec_suffix = true;             // QWEN4_SPEC_SUFFIX (zero-GPU-cost suffix/n-gram lookup + MTP hybrid)
    int spec_suffix_max_k = 7;               // QWEN4_SPEC_SUFFIX_K (1..8, default 7 -> M=8 verify batch)
    int spec_suffix_min_ngram = 3;           // QWEN4_SPEC_SUFFIX_NGRAM (2..6, default 3)
    bool use_spec_zero_backup = true;        // QWEN4_SPEC_ZERO_BACKUP (1-way zero-backup Verify-K for GDN + PLE)
    bool use_spec_verify_splitk_qsa = true;  // QWEN4_SPEC_VERIFY_SPLITK_QSA (Split-K QSA decode for 2<=T<=16 verify)
    bool use_mtp_shortlist = true;           // QWEN4_MTP_SHORTLIST (self-adapting 4K-chunk lm_head for MTP draft only)
    bool use_spec_single_cb_draft = true;    // QWEN4_SPEC_SINGLE_CB_DRAFT (single-CB GPU token-chained greedy MTP draft)
    bool use_spec_smallm_mma = false;        // QWEN4_SPEC_SMALLM_MMA (opt-in 16x32 SRAM MMA; 16x64 stays on use_smallm_mma)
    bool use_spec_gemv_2r = true;            // QWEN4_SPEC_GEMV_2R (2 rows/sg uint4 bit-exact Q8/Q6 GEMV for M=2..6)
    bool use_spec_mtp_prefill = true;        // QWEN4_SPEC_MTP_PREFILL (warm MTP QSA KV cache from prompt + preserve on suffix)
    bool use_spec_tree_mtp = false;          // QWEN4_SPEC_TREE_MTP (opt-in Top-2 Tree MTP; linear K=3 beats tree on 1207 MTP)
    int spec_tree_mode = 1;                  // QWEN4_SPEC_TREE_MODE (1=4-node d2, 2=6-node d3, 3=5-node d2)
    bool use_spec_multi_suffix_k = true;     // QWEN4_SPEC_MULTI_SUFFIX_K (W=2..4 multi-token suffix lookup verify)
    int spec_multi_suffix_max_k = 3;         // QWEN4_SPEC_MULTI_SUFFIX_MAX_K (1..7, capped by 16/W - 1)
    // Wave M1: Dynamic multi-step 1207 MTP (W=2..4, M<=16), C=1 confidence-gated ADAPT-TREE, warm MTP ckpts
    bool use_spec_multi_mtp_k = true;        // QWEN4_SPEC_MULTI_MTP_K (W=2..4 dynamic K-step 1207 MTP + Suffix blend)
    int spec_multi_mtp_w2_k = 5;             // QWEN4_SPEC_MULTI_MTP_W2_K (W=2 target K, default 5 -> M=12)
    int spec_multi_mtp_w3_k = 4;             // QWEN4_SPEC_MULTI_MTP_W3_K (W=3 target K, default 4 -> M=15)
    int spec_multi_mtp_w4_k = 3;             // QWEN4_SPEC_MULTI_MTP_W4_K (W=4 target K, default 3 -> M=16)
    bool use_spec_adapt_depth = true;        // QWEN4_SPEC_ADAPT_DEPTH (C=1 confidence-gated adaptive depth/tree)
    bool use_spec_adapt_free_tree = true;    // QWEN4_SPEC_ADAPT_FREE_TREE (free 5-node Top-2 leaf on low step-0 margin)
    float spec_adapt_t_tree = 0.45f;         // QWEN4_SPEC_ADAPT_T_TREE (step-0 margin threshold for free 5-node tree)
    float spec_adapt_t_med = 2.4f;           // QWEN4_SPEC_ADAPT_T_MED (min_m >= t_med -> extend to K=5, M=6)
    float spec_adapt_t_high = 3.6f;          // QWEN4_SPEC_ADAPT_T_HIGH (min_m >= t_high -> extend to high_k, M<=8)
    int spec_adapt_high_k = 7;               // QWEN4_SPEC_ADAPT_HIGH_K (4..8, default 7 -> M=8)
    bool use_spec_warm_mtp_ckpt = true;      // QWEN4_SPEC_WARM_MTP_CKPT (persist warm MTP KV in CoW prefix checkpoints)

    static bool env_flag_raw(bool ref_on, const char* name, bool default_val) {
        if (ref_on) return false;
        const char* v = std::getenv(name);
        if (!v || v[0] == '\0') return default_val;
        return std::atoi(v) != 0;
    }

    static const HloConfig& get() {
        static const HloConfig cfg = []() {
            HloConfig c;
            if (const char* v = std::getenv("QWEN4_REF"); v && std::atoi(v) != 0) {
                c.ref_mode = true;
            }
            if (const char* v = std::getenv("QWEN4_COUNTERS"); v && std::atoi(v) != 0) {
                c.log_counters = true;
            }
            c.use_moe_sort_par = env_flag_raw(c.ref_mode, "QWEN4_HLO_MOE_SORT_PAR", true);
            c.use_moe_dec_down_fast = env_flag_raw(c.ref_mode, "QWEN4_HLO_MOE_DEC_DOWN", true);
            c.use_moe_pf_16x64 = env_flag_raw(c.ref_mode, "QWEN4_HLO_MOE_PF_16X64", true);
            c.use_gemm_q8_32x32 = env_flag_raw(c.ref_mode, "QWEN4_HLO_GEMM_Q8_32X32", true);
            c.use_smallm_mma = env_flag_raw(c.ref_mode, "QWEN4_HLO_SMALLM_MMA", true);
            c.use_qsa_indexer_mma = env_flag_raw(c.ref_mode, "QWEN4_HLO_QSA_INDEXER_MMA", true);
            c.use_qsa_prefill_mma = env_flag_raw(c.ref_mode, "QWEN4_HLO_QSA_PREFILL_MMA", true);
            c.use_qsa_decode_mma = env_flag_raw(c.ref_mode, "QWEN4_HLO_QSA_DECODE_MMA", true);
            c.use_async_ple_prefetch = env_flag_raw(c.ref_mode, "QWEN4_HLO_ASYNC_PLE", true);
            c.use_p3_gemm_q8_v2 = env_flag_raw(c.ref_mode, "QWEN4_HLO_P3_GEMM_Q8_V2", true);
            c.use_p3_moe_pf_v2 = env_flag_raw(c.ref_mode, "QWEN4_HLO_P3_MOE_PF_V2", true);
            c.use_p3_bf16_32x32 = env_flag_raw(c.ref_mode, "QWEN4_HLO_P3_BF16_32X32", true);
            c.use_p4_gemm_64x32 = env_flag_raw(c.ref_mode, "QWEN4_HLO_P4_GEMM_64X32", true);
            c.use_p4_moe_down_q4vec = env_flag_raw(c.ref_mode, "QWEN4_HLO_P4_MOE_DOWN_Q4VEC", true);
            c.use_p4_idx_fast = env_flag_raw(c.ref_mode, "QWEN4_HLO_P4_IDX_FAST", true);
            c.use_p5_elem_fusions = env_flag_raw(c.ref_mode, "QWEN4_HLO_P5_ELEM_FUSIONS", true);
            c.use_p5_gdn_wy = env_flag_raw(c.ref_mode, "QWEN4_HLO_P5_GDN_WY", false);
            c.use_p5_qsa_mq = env_flag_raw(c.ref_mode, "QWEN4_HLO_P5_QSA_MQ", true);
            c.use_p5_repack_gemm = env_flag_raw(c.ref_mode, "QWEN4_HLO_P5_REPACK_GEMM", true);
            c.use_p5_chunk_1024 = env_flag_raw(c.ref_mode, "QWEN4_HLO_P5_CHUNK_1024", true);
            c.use_p5_idx_mpp = env_flag_raw(c.ref_mode, "QWEN4_HLO_P5_IDX_MPP", true);
            c.use_p5_q8_v3 = env_flag_raw(c.ref_mode, "QWEN4_HLO_P5_Q8_V3", false);
            c.use_spec_suffix = env_flag_raw(c.ref_mode, "QWEN4_SPEC_SUFFIX", true);
            c.use_spec_zero_backup = env_flag_raw(c.ref_mode, "QWEN4_SPEC_ZERO_BACKUP", true);
            c.use_spec_verify_splitk_qsa = env_flag_raw(c.ref_mode, "QWEN4_SPEC_VERIFY_SPLITK_QSA", true);
            c.use_mtp_shortlist = env_flag_raw(c.ref_mode, "QWEN4_MTP_SHORTLIST", true);
            c.use_spec_single_cb_draft = env_flag_raw(c.ref_mode, "QWEN4_SPEC_SINGLE_CB_DRAFT", true);
            c.use_spec_smallm_mma = env_flag_raw(c.ref_mode, "QWEN4_SPEC_SMALLM_MMA", false);
            c.use_spec_gemv_2r = env_flag_raw(c.ref_mode, "QWEN4_SPEC_GEMV_2R", true);
            c.use_spec_mtp_prefill = env_flag_raw(c.ref_mode, "QWEN4_SPEC_MTP_PREFILL", true);
            c.use_spec_tree_mtp = env_flag_raw(c.ref_mode, "QWEN4_SPEC_TREE_MTP", false);
            c.use_spec_multi_suffix_k = env_flag_raw(c.ref_mode, "QWEN4_SPEC_MULTI_SUFFIX_K", true);
            c.use_spec_multi_mtp_k = env_flag_raw(c.ref_mode, "QWEN4_SPEC_MULTI_MTP_K", true);
            c.use_spec_adapt_depth = env_flag_raw(c.ref_mode, "QWEN4_SPEC_ADAPT_DEPTH", true);
            c.use_spec_adapt_free_tree = env_flag_raw(c.ref_mode, "QWEN4_SPEC_ADAPT_FREE_TREE", true);
            c.use_spec_warm_mtp_ckpt = env_flag_raw(c.ref_mode, "QWEN4_SPEC_WARM_MTP_CKPT", true);
            if (!c.ref_mode) {
                if (const char* v = std::getenv("QWEN4_SPEC_MULTI_MTP_W2_K"); v && v[0] != '\0') {
                    const int iv = std::atoi(v);
                    c.spec_multi_mtp_w2_k = (iv < 1) ? 1 : (iv > 7 ? 7 : iv);
                }
                if (const char* v = std::getenv("QWEN4_SPEC_MULTI_MTP_W3_K"); v && v[0] != '\0') {
                    const int iv = std::atoi(v);
                    c.spec_multi_mtp_w3_k = (iv < 1) ? 1 : (iv > 4 ? 4 : iv);
                }
                if (const char* v = std::getenv("QWEN4_SPEC_MULTI_MTP_W4_K"); v && v[0] != '\0') {
                    const int iv = std::atoi(v);
                    c.spec_multi_mtp_w4_k = (iv < 1) ? 1 : (iv > 3 ? 3 : iv);
                }
                if (const char* v = std::getenv("QWEN4_SPEC_ADAPT_T_TREE"); v && v[0] != '\0') {
                    const float fv = static_cast<float>(std::atof(v));
                    if (fv >= 0.0f) c.spec_adapt_t_tree = fv;
                }
                if (const char* v = std::getenv("QWEN4_SPEC_ADAPT_T_MED"); v && v[0] != '\0') {
                    const float fv = static_cast<float>(std::atof(v));
                    if (fv >= 0.0f) c.spec_adapt_t_med = fv;
                }
                if (const char* v = std::getenv("QWEN4_SPEC_ADAPT_T_HIGH"); v && v[0] != '\0') {
                    const float fv = static_cast<float>(std::atof(v));
                    if (fv >= 0.0f) c.spec_adapt_t_high = fv;
                }
                if (const char* v = std::getenv("QWEN4_SPEC_ADAPT_HIGH_K"); v && v[0] != '\0') {
                    const int iv = std::atoi(v);
                    c.spec_adapt_high_k = (iv < 4) ? 4 : (iv > 8 ? 8 : iv);
                }
                if (const char* v = std::getenv("QWEN4_HLO_P5_IDX_MPP_TILE"); v && v[0] != '\0') {
                    c.p5_idx_mpp_tile = (std::atoi(v) == 32) ? 32 : 64;
                }
                if (const char* v = std::getenv("QWEN4_SPEC_SUFFIX_K"); v && v[0] != '\0') {
                    const int iv = std::atoi(v);
                    c.spec_suffix_max_k = (iv < 1) ? 1 : (iv > 8 ? 8 : iv);
                }
                if (const char* v = std::getenv("QWEN4_SPEC_SUFFIX_NGRAM"); v && v[0] != '\0') {
                    const int iv = std::atoi(v);
                    c.spec_suffix_min_ngram = (iv < 2) ? 2 : (iv > 6 ? 6 : iv);
                }
                if (const char* v = std::getenv("QWEN4_SPEC_TREE_MODE"); v && v[0] != '\0') {
                    const int iv = std::atoi(v);
                    c.spec_tree_mode = (iv < 1) ? 1 : (iv > 3 ? 3 : iv);
                }
                if (const char* v = std::getenv("QWEN4_SPEC_MULTI_SUFFIX_MAX_K"); v && v[0] != '\0') {
                    const int iv = std::atoi(v);
                    c.spec_multi_suffix_max_k = (iv < 1) ? 1 : (iv > 7 ? 7 : iv);
                }
            }
            if (c.ref_mode) {
                c.use_multi_mtp = false;
                c.multi_mtp_max_ways = 0;
            } else if (const char* v = std::getenv("QWEN4_HLO_MULTI_MTP"); v && v[0] != '\0') {
                const int iv = std::atoi(v);
                c.use_multi_mtp = (iv > 0);
                c.multi_mtp_max_ways = (iv <= 0) ? 0 : (iv == 1 ? 6 : (iv > 8 ? 8 : iv));
            } else {
                c.use_multi_mtp = true;
                c.multi_mtp_max_ways = 6;
            }
            return c;
        }();
        return cfg;
    }
};

struct HloCounters {
    std::atomic<uint64_t> moe_sort_par_hits{0};
    std::atomic<uint64_t> moe_dec_down_fast_hits{0};
    std::atomic<uint64_t> moe_pf_16x64_hits{0};
    std::atomic<uint64_t> gemm_q8_32x32_hits{0};
    std::atomic<uint64_t> smallm_mma_hits{0};
    std::atomic<uint64_t> qsa_indexer_mma_hits{0};
    std::atomic<uint64_t> qsa_prefill_mma_hits{0};
    std::atomic<uint64_t> qsa_decode_mma_hits{0};
    std::atomic<uint64_t> async_ple_prefetch_hits{0};
    std::atomic<uint64_t> multi_mtp_steps{0};
    std::atomic<uint64_t> multi_mtp_drafts{0};
    std::atomic<uint64_t> multi_mtp_accepted{0};
    std::atomic<uint64_t> p3_gemm_q8_v2_hits{0};
    std::atomic<uint64_t> p3_moe_pf_v2_hits{0};
    std::atomic<uint64_t> p3_bf16_32x32_hits{0};
    std::atomic<uint64_t> p4_gemm_64x32_hits{0};
    std::atomic<uint64_t> p4_moe_down_q4vec_hits{0};
    std::atomic<uint64_t> p4_idx_fast_hits{0};
    std::atomic<uint64_t> p5_elem_fusions_hits{0};
    std::atomic<uint64_t> p5_gdn_wy_hits{0};
    std::atomic<uint64_t> p5_qsa_mq_hits{0};
    std::atomic<uint64_t> p5_repack_gemm_hits{0};
    std::atomic<uint64_t> p5_idx_mpp_hits{0};
    std::atomic<uint64_t> p5_q8_v3_hits{0};
    std::atomic<uint64_t> spec_suffix_rounds{0};
    std::atomic<uint64_t> spec_suffix_drafts{0};
    std::atomic<uint64_t> spec_suffix_accepted{0};
    std::atomic<uint64_t> spec_mtp_rounds{0};
    std::atomic<uint64_t> spec_mtp_drafts{0};
    std::atomic<uint64_t> spec_mtp_accepted{0};
    std::atomic<uint64_t> spec_shortlist_hits{0};
    std::atomic<uint64_t> spec_verify_splitk_hits{0};
    std::atomic<uint64_t> spec_smallm_mma_hits{0};
    std::atomic<uint64_t> spec_gemv_2r_hits{0};
    std::atomic<uint64_t> spec_tree_rounds{0};
    std::atomic<uint64_t> spec_tree_accepted{0};
    std::atomic<uint64_t> spec_tree_alt_hits{0};
    std::atomic<uint64_t> spec_multi_sufk_steps{0};
    std::atomic<uint64_t> spec_multi_sufk_accepted{0};
    std::atomic<uint64_t> spec_multi_mtpk_steps{0};
    std::atomic<uint64_t> spec_multi_mtpk_accepted{0};
    std::atomic<uint64_t> spec_adapt_tier0_tree{0};
    std::atomic<uint64_t> spec_adapt_tier0_lin{0};
    std::atomic<uint64_t> spec_adapt_tier1_med{0};
    std::atomic<uint64_t> spec_adapt_tier2_high{0};
    std::atomic<uint64_t> fallback_hits{0};

    static HloCounters& get() {
        static HloCounters c;
        return c;
    }

    void reset() {
        moe_sort_par_hits.store(0, std::memory_order_relaxed);
        moe_dec_down_fast_hits.store(0, std::memory_order_relaxed);
        moe_pf_16x64_hits.store(0, std::memory_order_relaxed);
        gemm_q8_32x32_hits.store(0, std::memory_order_relaxed);
        smallm_mma_hits.store(0, std::memory_order_relaxed);
        qsa_indexer_mma_hits.store(0, std::memory_order_relaxed);
        qsa_prefill_mma_hits.store(0, std::memory_order_relaxed);
        qsa_decode_mma_hits.store(0, std::memory_order_relaxed);
        async_ple_prefetch_hits.store(0, std::memory_order_relaxed);
        multi_mtp_steps.store(0, std::memory_order_relaxed);
        multi_mtp_drafts.store(0, std::memory_order_relaxed);
        multi_mtp_accepted.store(0, std::memory_order_relaxed);
        p3_gemm_q8_v2_hits.store(0, std::memory_order_relaxed);
        p3_moe_pf_v2_hits.store(0, std::memory_order_relaxed);
        p3_bf16_32x32_hits.store(0, std::memory_order_relaxed);
        p4_gemm_64x32_hits.store(0, std::memory_order_relaxed);
        p4_moe_down_q4vec_hits.store(0, std::memory_order_relaxed);
        p4_idx_fast_hits.store(0, std::memory_order_relaxed);
        p5_elem_fusions_hits.store(0, std::memory_order_relaxed);
        p5_gdn_wy_hits.store(0, std::memory_order_relaxed);
        p5_qsa_mq_hits.store(0, std::memory_order_relaxed);
        p5_repack_gemm_hits.store(0, std::memory_order_relaxed);
        p5_idx_mpp_hits.store(0, std::memory_order_relaxed);
        p5_q8_v3_hits.store(0, std::memory_order_relaxed);
        spec_suffix_rounds.store(0, std::memory_order_relaxed);
        spec_suffix_drafts.store(0, std::memory_order_relaxed);
        spec_suffix_accepted.store(0, std::memory_order_relaxed);
        spec_mtp_rounds.store(0, std::memory_order_relaxed);
        spec_mtp_drafts.store(0, std::memory_order_relaxed);
        spec_mtp_accepted.store(0, std::memory_order_relaxed);
        spec_shortlist_hits.store(0, std::memory_order_relaxed);
        spec_verify_splitk_hits.store(0, std::memory_order_relaxed);
        spec_smallm_mma_hits.store(0, std::memory_order_relaxed);
        spec_gemv_2r_hits.store(0, std::memory_order_relaxed);
        spec_tree_rounds.store(0, std::memory_order_relaxed);
        spec_tree_accepted.store(0, std::memory_order_relaxed);
        spec_tree_alt_hits.store(0, std::memory_order_relaxed);
        spec_multi_sufk_steps.store(0, std::memory_order_relaxed);
        spec_multi_sufk_accepted.store(0, std::memory_order_relaxed);
        spec_multi_mtpk_steps.store(0, std::memory_order_relaxed);
        spec_multi_mtpk_accepted.store(0, std::memory_order_relaxed);
        spec_adapt_tier0_tree.store(0, std::memory_order_relaxed);
        spec_adapt_tier0_lin.store(0, std::memory_order_relaxed);
        spec_adapt_tier1_med.store(0, std::memory_order_relaxed);
        spec_adapt_tier2_high.store(0, std::memory_order_relaxed);
        fallback_hits.store(0, std::memory_order_relaxed);
    }

    void dump(FILE* out = stderr) const {
        std::fprintf(
            out,
            "[HLO-COUNTERS] ref=%d | moe_sort_par=%llu moe_dec_down=%llu moe_pf32x64=%llu "
            "gemm32x32=%llu smallm_mma=%llu qsa_idx_mma=%llu qsa_pf_mma=%llu qsa_dec_mma=%llu "
            "async_ple=%llu multi_mtp=%llu(%llu/%llu) p3[q8v2=%llu mpfv2=%llu bf32=%llu] "
            "p4[g64x32=%llu mdq4v=%llu idx=%llu] p5[elem=%llu gdnwy=%llu qsamq=%llu rep=%llu idxmpp=%llu q8v3=%llu] "
            "spec[suf=%llu(%llu/%llu) mtp=%llu(%llu/%llu) tree=%llu(%llu,alt=%llu) msufk=%llu(%llu) mmtpk=%llu(%llu) "
            "adapt[t0t=%llu t0l=%llu t1=%llu t2=%llu] sl=%llu spk=%llu sm=%llu g2r=%llu] fallbacks=%llu\n",
            HloConfig::get().ref_mode ? 1 : 0,
            static_cast<unsigned long long>(moe_sort_par_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(moe_dec_down_fast_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(moe_pf_16x64_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(gemm_q8_32x32_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(smallm_mma_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(qsa_indexer_mma_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(qsa_prefill_mma_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(qsa_decode_mma_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(async_ple_prefetch_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(multi_mtp_steps.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(multi_mtp_accepted.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(multi_mtp_drafts.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(p3_gemm_q8_v2_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(p3_moe_pf_v2_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(p3_bf16_32x32_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(p4_gemm_64x32_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(p4_moe_down_q4vec_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(p4_idx_fast_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(p5_elem_fusions_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(p5_gdn_wy_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(p5_qsa_mq_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(p5_repack_gemm_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(p5_idx_mpp_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(p5_q8_v3_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_suffix_rounds.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_suffix_accepted.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_suffix_drafts.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_mtp_rounds.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_mtp_accepted.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_mtp_drafts.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_tree_rounds.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_tree_accepted.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_tree_alt_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_multi_sufk_steps.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_multi_sufk_accepted.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_multi_mtpk_steps.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_multi_mtpk_accepted.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_adapt_tier0_tree.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_adapt_tier0_lin.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_adapt_tier1_med.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_adapt_tier2_high.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_shortlist_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_verify_splitk_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_smallm_mma_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(spec_gemv_2r_hits.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(fallback_hits.load(std::memory_order_relaxed)));
    }
};

}  // namespace qwen4
