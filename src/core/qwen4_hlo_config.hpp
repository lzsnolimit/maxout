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
    bool use_multi_mtp = true;           // QWEN4_HLO_MULTI_MTP (0=off, 1=default max 3 ways, 2..8=custom max ways)
    int multi_mtp_max_ways = 3;          // Auto-gate multi-way MTP to W<=3 (plain HLO beats multi-MTP at W>=4)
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
            if (!c.ref_mode) {
                if (const char* v = std::getenv("QWEN4_HLO_P5_IDX_MPP_TILE"); v && v[0] != '\0') {
                    c.p5_idx_mpp_tile = (std::atoi(v) == 32) ? 32 : 64;
                }
            }
            if (c.ref_mode) {
                c.use_multi_mtp = false;
                c.multi_mtp_max_ways = 0;
            } else if (const char* v = std::getenv("QWEN4_HLO_MULTI_MTP"); v && v[0] != '\0') {
                const int iv = std::atoi(v);
                c.use_multi_mtp = (iv > 0);
                c.multi_mtp_max_ways = (iv <= 0) ? 0 : (iv == 1 ? 3 : (iv > 8 ? 8 : iv));
            } else {
                c.use_multi_mtp = true;
                c.multi_mtp_max_ways = 3;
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
        fallback_hits.store(0, std::memory_order_relaxed);
    }

    void dump(FILE* out = stderr) const {
        std::fprintf(
            out,
            "[HLO-COUNTERS] ref=%d | moe_sort_par=%llu moe_dec_down=%llu moe_pf32x64=%llu "
            "gemm32x32=%llu smallm_mma=%llu qsa_idx_mma=%llu qsa_pf_mma=%llu qsa_dec_mma=%llu "
            "async_ple=%llu multi_mtp=%llu(%llu/%llu) p3[q8v2=%llu mpfv2=%llu bf32=%llu] "
            "p4[g64x32=%llu mdq4v=%llu idx=%llu] p5[elem=%llu gdnwy=%llu qsamq=%llu rep=%llu idxmpp=%llu q8v3=%llu] fallbacks=%llu\n",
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
            static_cast<unsigned long long>(fallback_hits.load(std::memory_order_relaxed)));
    }
};

}  // namespace qwen4
