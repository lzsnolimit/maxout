#pragma once

#include "core/config.hpp"
#include "engine/draft_policy.hpp"

#include <algorithm>
#include <cstddef>

namespace ink4060 {

// Scratch VRAM of the deeper speculation (INK4060_SPEC_DEPTH) of the runner and of the drafter, as a function of
// the draft count for each stream. Pure host arithmetic: the KV pool is sized with these numbers before the
// scratch exists, and ModelRunner::alloc_scratch / DSparkDrafter::alloc_kv_and_scratch refuse to start when
// their plans give another number.

inline size_t spec_align_256(size_t n) { return (n + 255ULL) & ~255ULL; }

// Largest sub-phase of the runner phase union without the logits phase (AttnRes + controllers, attention, MoE),
// in bytes after the (uq, uk, uv) buffers. Mirrors ModelRunner::alloc_scratch for a prefill chunk of B rows.
inline size_t runner_phase_union_abc(const InklingConfig& cfg, size_t B) {
    const size_t C = static_cast<size_t>(cfg.hidden_size);
    const size_t Q = static_cast<size_t>(cfg.q_width());
    const size_t KV = static_cast<size_t>(cfg.kv_width());
    const size_t H = static_cast<size_t>(cfg.num_attention_heads);
    const size_t KVH = static_cast<size_t>(cfg.num_key_value_heads);
    const size_t E = static_cast<size_t>(cfg.n_routed_experts);
    const size_t KTOP = static_cast<size_t>(cfg.num_experts_per_tok);
    const size_t M = static_cast<size_t>(cfg.intermediate_size);
    const size_t MAX_ITEMS = std::min(B * KTOP, (B * KTOP + 31) / 32 + E);
    auto a = [](size_t b) { return spec_align_256(b); };
    const size_t a1 = a(3 * B * C * sizeof(float)) + 2 * a(B * C * sizeof(float)) +
                      a(B * static_cast<size_t>(cfg.loop.gate_rank) * 2) + a(B * 2 * C * 2);
    const size_t a2 = 3 * a(B * Q * 2) + 4 * a(B * KV * 2) + 2 * a(B * KVH * 4 * sizeof(float)) +
                      a(B * H * static_cast<size_t>(cfg.d_rel) * 2) + a(B * H * static_cast<size_t>(cfg.rel_extent) * 2) +
                      a(B * H * 2) + a(B * C * 2) + a(B * KVH * 208ULL);
    const size_t b = a(B * E * sizeof(float)) + a(B * KTOP * sizeof(int32_t)) + a(B * KTOP * sizeof(float)) +
                     a(3 * MAX_ITEMS * sizeof(int32_t)) + a(B * KTOP * sizeof(int32_t)) + a(sizeof(int32_t)) +
                     a(B * KTOP * M * 2) + a(B * KTOP * C * 2) + a(B * C * 2);
    return std::max(std::max(a1, a2), b);
}

// Verify rows of one fused round that the runner buffers hold for `drafts` drafts for each stream.
inline size_t runner_verify_total_rows(int drafts) {
    return static_cast<size_t>(std::max(16, kSpecMaxStreams * (drafts + 1)));
}

// Runner scratch bytes that depend on the draft count (DSpark runner only): SWA backups of streams 1..3, the
// top-1 buffers and the logits phase of the union.
inline size_t runner_spec_bytes(const InklingConfig& cfg, int max_prefill_chunk, int drafts) {
    const size_t B = static_cast<size_t>(std::max(1, max_prefill_chunk));
    const size_t KVH = static_cast<size_t>(cfg.num_key_value_heads);
    const size_t VOCAB = static_cast<size_t>(cfg.unpadded_vocab_size);
    const size_t T = runner_verify_total_rows(drafts);
    const size_t swa = spec_align_256(static_cast<size_t>(cfg.num_local_visits) * static_cast<size_t>(drafts + 1) * KVH * 208ULL);
    const size_t logits = spec_align_256(VOCAB * sizeof(float)) + spec_align_256(T * VOCAB * sizeof(float));
    return 3 * swa + 2 * spec_align_256(T * 4) + std::max(runner_phase_union_abc(cfg, B), logits);
}

// Extra runner scratch of `drafts` drafts for each stream against the default of 3.
inline size_t runner_spec_extra_bytes(const InklingConfig& cfg, int max_prefill_chunk, bool enable_dspark, int drafts) {
    if (!enable_dspark || drafts <= kSpecDefaultDrafts) return 0;
    return runner_spec_bytes(cfg, max_prefill_chunk, drafts) - runner_spec_bytes(cfg, max_prefill_chunk, kSpecDefaultDrafts);
}

// Rows of the Markov head buffers of the drafter (base logits, context): 7 for a single stream, 4 x drafts fused.
inline size_t dspark_markov_rows(int drafts) {
    return static_cast<size_t>(std::max(kSpecMaxDrafts, kSpecMaxStreams * drafts));
}

// Draft phase of the drafter scratch union (block buffers of 4 streams + Markov head), mirrors
// DSparkDrafter::alloc_kv_and_scratch. attn_splits = kAttnMaxSplits of the kernels.
inline size_t dspark_draft_phase_bytes(const InklingConfig& cfg, int drafts, int attn_splits = 16) {
    const MtpConfig& m = cfg.mtp;
    const size_t C = static_cast<size_t>(m.hidden_size);
    const size_t H = static_cast<size_t>(m.num_attention_heads);
    const size_t Q = H * static_cast<size_t>(m.head_dim);
    const size_t KV = static_cast<size_t>(m.num_key_value_heads) * static_cast<size_t>(m.head_dim);
    const size_t IM = static_cast<size_t>(m.intermediate_size);
    const size_t B = static_cast<size_t>(m.block_size);
    const size_t R = static_cast<size_t>(m.markov_rank);
    const size_t V = static_cast<size_t>(cfg.unpadded_vocab_size);
    const size_t BR = static_cast<size_t>(kSpecMaxStreams) * B;
    const size_t NS = dspark_markov_rows(drafts);
    auto a = [](size_t b) { return spec_align_256(b); };
    return 4 * a(BR * C * 2) + 2 * a(BR * Q * 2) + 2 * a(BR * KV * 2) + 3 * a(BR * IM * 2) +
           a(B * H * static_cast<size_t>(attn_splits) * 128 * sizeof(float)) + a(B * H * static_cast<size_t>(attn_splits) * 8) +
           a(NS * V * sizeof(float)) + a(NS * 2 * C * 2) + a(NS * 3 * R * sizeof(float)) + 2 * a(V * sizeof(float));
}

// Ingest phase of the drafter scratch union (context K and V of one prefill chunk).
inline size_t dspark_ingest_phase_bytes(const InklingConfig& cfg, int max_prefill_chunk) {
    const size_t KV = static_cast<size_t>(cfg.mtp.num_key_value_heads) * static_cast<size_t>(cfg.mtp.head_dim);
    return 2 * spec_align_256(static_cast<size_t>(std::max(8, max_prefill_chunk)) * KV * 2);
}

// Extra drafter scratch of `drafts` drafts for each stream against the default of 3.
inline size_t dspark_spec_extra_bytes(const InklingConfig& cfg, int max_prefill_chunk, int drafts, int attn_splits = 16) {
    if (drafts <= kSpecDefaultDrafts) return 0;
    const size_t ingest = dspark_ingest_phase_bytes(cfg, max_prefill_chunk);
    return std::max(ingest, dspark_draft_phase_bytes(cfg, drafts, attn_splits)) -
           std::max(ingest, dspark_draft_phase_bytes(cfg, kSpecDefaultDrafts, attn_splits));
}

// VRAM that INK4060_SPEC_DEPTH takes from the KV pool: runner + drafter (0 at the default depth, and with a
// prefill chunk below kSpecMinChunk, which keeps the default depth).
inline size_t spec_depth_extra_bytes(const InklingConfig& cfg, int max_prefill_chunk, bool enable_dspark, int drafts) {
    if (!enable_dspark) return 0;
    const int d = spec_depth_for_chunk(drafts, max_prefill_chunk);
    return runner_spec_extra_bytes(cfg, max_prefill_chunk, true, d) + dspark_spec_extra_bytes(cfg, max_prefill_chunk, d);
}

// The same with separate draft counts for the runner buffers and for the Markov head of the drafter
// (INK4060_SPEC_SMALL: the runner holds more rows for each stream, the Markov head only the rows of one round).
inline size_t spec_depth_extra_bytes2(const InklingConfig& cfg, int max_prefill_chunk, bool enable_dspark, int runner_drafts,
                                      int markov_drafts) {
    if (!enable_dspark) return 0;
    return runner_spec_extra_bytes(cfg, max_prefill_chunk, true, spec_depth_for_chunk(runner_drafts, max_prefill_chunk)) +
           dspark_spec_extra_bytes(cfg, max_prefill_chunk, spec_depth_for_chunk(markov_drafts, max_prefill_chunk));
}

}  // namespace ink4060
