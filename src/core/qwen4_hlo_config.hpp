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
        fallback_hits.store(0, std::memory_order_relaxed);
    }

    void dump(FILE* out = stderr) const {
        std::fprintf(
            out,
            "[HLO-COUNTERS] ref=%d | moe_sort_par=%llu moe_dec_down=%llu moe_pf32x64=%llu "
            "gemm32x32=%llu smallm_mma=%llu qsa_idx_mma=%llu qsa_pf_mma=%llu qsa_dec_mma=%llu "
            "async_ple=%llu multi_mtp=%llu(%llu/%llu) p3[q8v2=%llu mpfv2=%llu bf32=%llu] fallbacks=%llu\n",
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
            static_cast<unsigned long long>(fallback_hits.load(std::memory_order_relaxed)));
    }
};

}  // namespace qwen4
