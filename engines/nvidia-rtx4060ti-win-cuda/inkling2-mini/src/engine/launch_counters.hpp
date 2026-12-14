#pragma once
// One list of the fast-path launch counters, for the CLI "[LAUNCH-COUNT]" line and for /metrics.
// A CUDA graph capture counts once; a graph replay does not count. A counter that stays 0 while its path should
// run shows a fallback to the reference path (or a switch that is off).
#include "engine/dspark.hpp"
#include "engine/model_runner.hpp"
#include "ink4060_kernels.cuh"

#include <cstdint>
#include <vector>

namespace ink4060 {

struct LaunchCounter {
    const char* name;   // CLI: "<name>=<value>"; /metrics: "ink4060_<name>_<unit>_total <value>"
    const char* unit;   // "launches", "rounds", "pairs" or "chunks"
    uint64_t value;
};

inline std::vector<LaunchCounter> launch_counters() {
    return {
        {"attn_global_fast", "launches", attn_global_fast_launches()},
        {"prefill_staged_attn", "launches", prefill_staged_attn_launches()},
        {"prefill_lut_moe", "launches", prefill_lut_moe_launches()},
        {"prefill_tr_moe", "launches", prefill_tr_moe_launches()},
        {"decfix_local_attn", "launches", decfix_launches(0)},
        {"decfix_kv_multi", "launches", decfix_launches(1)},
        {"decfix_moe_tab", "launches", decfix_launches(2)},
        {"prefill_wide_moe", "launches", prefill_wide_moe_launches()},
        {"prefill_il_attn", "launches", prefill_il_attn_launches()},
        {"prefill_staged_local", "launches", prefill_staged_local_launches()},
        {"dense_pf_wide", "launches", dense_pf_wide_launches()},
        {"decfix_local_wide2", "launches", decfix_local_wide2_launches()},
        {"decfix_local_narrow", "launches", decfix_local_narrow_launches()},
        {"decfix_local_rowfit", "launches", decfix_local_rowfit_launches()},
        {"d10_rel", "launches", d10_launches(0)},
        {"d10_moe", "launches", d10_launches(1)},
        {"d10_ar", "launches", d10_launches(2)},
        {"d10_fuse", "launches", d10_launches(3)},
        {"d10_pf_gate", "launches", d10_launches(4)},
        {"dspark_attn_fast", "launches", dspark_attn_fast_launches()},
        {"dspark_markov_fast", "launches", dspark_markov_fast_launches()},
        {"dspark_linear_m32", "launches", dspark_linear_m32_launches()},
        {"dspark_ingest_batch", "rounds", dspark_ingest_batch_rounds()},
        {"moe_pf_batch", "pairs", ModelRunner::moe_prefill_batch_pairs()},
        {"attn_tc_decode", "launches", attn_tc_decode_launches()},
        {"prefill_dec4_moe", "launches", prefill_dec4_moe_launches()},
        {"moe2", "launches", moe2_launches()},
        {"kmoe", "launches", kmoe_launches()},
        {"prefill_rel_inline", "launches", prefill_rel_inline_launches()},
        {"speck_class", "launches", speck_launches(0)},
        {"speck_fuse", "launches", speck_launches(1)},
        {"speck_dense", "launches", speck_launches(2)},
        {"rowclass16", "launches", rowclass16_launches()},
        {"solo_local_fast", "launches", solo_local_fast_launches()},
        {"solo_fused", "launches", ModelRunner::solo_fused_launches()},
        {"pf_pair2", "pairs", ModelRunner::prefill_pair2_pairs()},
        {"pf_self", "pairs", ModelRunner::prefill_self_pairs()},
        {"pf_embed_pre", "chunks", ModelRunner::embed_prestage_hits()},
        {"prefill_ctrl_fused", "launches", ctrl_pf_launches()},
        {"rel_nostack", "launches", rel_nostack_launches()},
        {"attn_tc_ntile", "launches", attn_tc_ntile_launches()},
        {"attn_tc_ntile_fallback", "launches", attn_tc_ntile_selfcheck_fallbacks()},
        {"prefill_tail_attn", "launches", prefill_tail_attn_launches()},
        {"kdense", "launches", kdense_launches()},
        {"row1", "launches", row1_launches()},
    };
}

}  // namespace ink4060
