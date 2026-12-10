#pragma once

#include <cstdlib>
#include <cstring>

namespace ink4060 {

// =============================================================================
// "One row class for decode launches of 1..16 rows is in force."
//
// The draft rules that change the row count of a decode launch (the budget of 16 rows of INK4060_SPEC_SMALL as a
// default and as the promotion of "1", INK4060_DRAFT_CONF_RULE) keep the output tokens of plain greedy decode only when a row has the
// same bits for each row count (1..16), each row index and each stream count of its launch. This header has the one
// test of that property. Pure functions, no CUDA: ModelRunner fills the inputs (model_runner.cpp), and
// tests/test_draft_policy.cpp covers each input.
//
// Inputs that split the class (each one is a field below):
//   process switches   INK4060_REFERENCE_KERNELS (all fast paths off, the row class with them),
//                      INK4060_ROWCLASS16=0 (FP32 kernels by row count), INK4060_MOE16=verify|prefill (FP32 experts
//                      below 16 rows), INK4060_ATTN_TC_DECODE even or 0 and INK4060_ATTN_FAST=0 (FP32 global attention
//                      kernels by row count), INK4060_SINGLE_GRAPH=0 and INK4060_MULTI_VERIFY_GRAPH other than 0 and 1 (verify
//                      launches with host positions use the FP32 attention kernel when they end before position 256, so the
//                      kernel of a position follows the row count of its launch);
//   start configuration CUDA graphs off or the MoE trace on (the same host-position rule), a global KV layout other
//                      than k3v3, a host KV slab, heads other than 3 for each KV head, a device other than compute
//                      capability 8.9 (each one keeps the FP32 global attention kernels), dense tensors that are not
//                      Q6_G32 (Q8_G32: FP32 GEMV for 1..8 rows), MXFP8 experts (1-row kernels of their own), a loop
//                      gate shape that the batch kernels do not take.
// Switches that do not split the class are in docs/PERF_SWITCHES.md ("Row class guard of the draft rules"), with
// the reason for each one (for example INK4060_DENSE_M16=0: each launch of 1..16 rows then uses the 64x64-tile
// kernel, one kernel with the bits of the m16 tiles; INK4060_MOE_M16_MIN_ROWS: not read with the row class on).
// =============================================================================
struct RowClassInputs {
    // Process switches (the environment; a run-time override of a test hook counts with its value at the read).
    bool reference_kernels = false;   // INK4060_REFERENCE_KERNELS in force
    bool rowclass16 = true;           // INK4060_ROWCLASS16 in force (inside a decode scope)
    bool moe16_m16 = true;            // INK4060_MOE16 is the default family "m16"
    int attn_tc_mode = 7;             // INK4060_ATTN_TC_DECODE in force (attn_tc_decode_mode(): 0 = off, else odd)
    bool attn_fast = true;            // INK4060_ATTN_FAST is not "0"
    bool single_graph = true;         // INK4060_SINGLE_GRAPH is not "0"
    int multi_verify_graph = 1;       // INK4060_MULTI_VERIFY_GRAPH (1 = graph, 0 = eager with device meta, else host positions)
    // Start configuration (known when a runner exists; the defaults are those of production).
    bool cuda_graph = true;           // RunnerConfig::use_cuda_graph and no MoE trace
    bool kv_global_k3v3 = true;       // --kv-quant k4v4-g3 or k8v4-g3
    bool kv_vram_only = true;         // no host KV slab, 16 B aligned VRAM slab
    bool heads_3_per_kv = true;       // num_attention_heads == 3 x num_key_value_heads, even KV head count
    bool sm89 = true;                 // compute capability 8.9
    bool dense_q6 = true;             // attention projections, output projection and unembed are Q6_G32
    bool experts_tc = true;           // experts are NVFP4 or NF3 (no MXFP8)
    bool loop_gate_batch = true;      // hidden size and gate rank are multiples of 8, gate rank <= 128
};

// Name of the first input that splits the row class of decode launches of 1..16 rows; nullptr = one class.
inline const char* row_class_split(const RowClassInputs& in) {
    if (in.reference_kernels) return "INK4060_REFERENCE_KERNELS";
    if (!in.rowclass16) return "INK4060_ROWCLASS16";
    if (!in.moe16_m16) return "INK4060_MOE16";
    if (in.attn_tc_mode <= 0 || (in.attn_tc_mode & 1) == 0) return "INK4060_ATTN_TC_DECODE";
    if (!in.attn_fast) return "INK4060_ATTN_FAST";
    if (!in.single_graph) return "INK4060_SINGLE_GRAPH";
    if (in.multi_verify_graph != 0 && in.multi_verify_graph != 1) return "INK4060_MULTI_VERIFY_GRAPH";
    if (!in.cuda_graph) return "CUDA graphs off";
    if (!in.kv_global_k3v3) return "global KV layout (not k3v3)";
    if (!in.kv_vram_only) return "host KV slab";
    if (!in.heads_3_per_kv) return "attention heads (not 3 for each KV head)";
    if (!in.sm89) return "device (not compute capability 8.9)";
    if (!in.dense_q6) return "dense tensors (not Q6_G32)";
    if (!in.experts_tc) return "experts (MXFP8)";
    if (!in.loop_gate_batch) return "loop gate shape";
    return nullptr;
}

inline bool one_row_class(const RowClassInputs& in) { return row_class_split(in) == nullptr; }

// Text rules of the switches that ModelRunner reads for RowClassInputs. Each one is the rule of the kernel code:
// INK4060_ATTN_FAST, INK4060_SINGLE_GRAPH: on but for a text that starts with '0';
// INK4060_MOE16: "verify" and "prefill" select another family; INK4060_MULTI_VERIFY_GRAPH: a number, 1 when not set.
inline bool row_class_switch_on(const char* text) { return !(text && text[0] == '0'); }
inline bool row_class_moe16_m16(const char* text) {
    return !(text && (std::strcmp(text, "verify") == 0 || std::strcmp(text, "prefill") == 0));
}
inline int row_class_multi_verify_graph(const char* text) { return text ? std::atoi(text) : 1; }

// Value in force of a draft rule for one round: a rule that needs the row class has the value `without_class`
// without it (0 = off; INK4060_SPEC_SMALL=1 that was promoted to the budget of 16 rows: 1, its class rule).
inline int row_class_rule(int value, bool needs_class, bool class_ok, int without_class = 0) {
    return (needs_class && !class_ok) ? without_class : value;
}

}  // namespace ink4060
