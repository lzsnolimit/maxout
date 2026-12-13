// Multi-stream engine core (node N1): N stream slots on one RTX PRO 6000 Blackwell, prefill of one stream in
// chunks, and decode rounds: one batched forward of R rows, each row from a different stream at its own
// position. Design, memory plan and numbers: docs/DECODE_PATH.md.
//
// The forward code is that of the reference engine (src/engine/ref_engine.cu). A prefill chunk runs it with
// the state of one slot. A decode round runs it with the round kernels of kernels/decode_round.cuh for the
// three places where a row needs the state of its own stream (short convolutions, attention, cache write).
// With MX_REF=1 all GEMM and node kernels are the reference kernels; without it the fast kernels of the
// product path run where they exist. Both give the bits of the single-stream reference path.
//
// This header has no device types and does not include src/cache/kv_pool.hpp (src/sched/engine.hpp has a
// class of the same name).
#pragma once
#include <cstdint>
#include <memory>
#include <string>

#include "core/sampling.hpp"   // node S1: SamplingParams
#include "engine/draft_ref.hpp"
#include "engine/ref_engine.hpp"

// C1 hook: BatchEngine has checkpoint, checkpoint_position and rewind (src/sched/real_engine.cpp reads this).
#define MX_BATCH_HAS_CHECKPOINT 1

namespace mx {

struct BatchOptions {
    std::string model_dir;
    int streams = 16;                 // stream slots (N)
    int64_t stream_ctx = 8192;        // most positions of one stream (rounded up to a multiple of page_tokens)
    int max_chunk = 256;              // largest prefill chunk (rows)
    int max_round_rows = 0;           // largest decode round (rows); 0: streams
    int64_t pool_tokens = 0;          // global KV pool in positions; 0: the largest pool below mem_limit_gib
    int64_t page_tokens = 1024;       // positions per pool page (a multiple of 1024)
    ExpertWeightDef expert_weights = ExpertWeightDef::kHfLoader;
    double mem_limit_gib = 30.0;      // most device memory of this engine
    double reserve_gib = 0.25;        // kept free below the limit
    bool scalar_gemm = false;
    int kv_backend = 0;               // 0: mapped pages when the driver permits, else fixed; 1: mapped pages; 2: fixed
    // Node D2: speculative verify rounds (verify_round, commit_round, taps). true: the engine allocates the round
    // save buffers; max_round_rows = 0 then means streams x 8.
    bool spec = false;
    // C1 hook: checkpoint and rewind of a slot. true: the engine allocates one shadow slab per slot
    // (169,869,312 B each) before it plans the KV pool.
    bool checkpoints = false;
    // D5 hook: definition of the attention numerics (EngineOptions::attn_def; docs/ARCHITECTURE.md section 4.1).
    // 1 (default): no change. 2: the prefill chunks run the version 2 kernels of the single-stream engine and the
    // decode rounds and verify rounds run kernels/decode_attn_v2.cuh (the bits of k_attn_v2). The draft model keeps
    // its own attention.
    // A3v3 hook: 3: the prefill chunks, the decode rounds and the verify rounds run definition 3 (docs/ARCHITECTURE.md
    // section 4.2); the rounds run its reference kernel mxk::k_attn_v3_round.
    int attn_def = 1;
    // S1 hook (prefill node S1, src/engine/s1_prefill.hpp). true: the caller can send prefill chunks of
    // BatchEngine::idle_chunk() rows (MX_S1_CHUNK, default 4096) when that value is above max_chunk. The engine
    // sizes its work buffers for them. false (default): chunks of max_chunk rows at most, as before.
    bool idle_chunk = false;
};

struct RoundRow {
    int slot = -1;
    int32_t token = 0;                // input token of the row; its position is the position of the slot
};

struct BatchMemReport {
    double weights_gib = 0, work_gib = 0, slabs_gib = 0, pool_gib = 0, total_gib = 0, card_used_gib = 0;
    int64_t pool_tokens = 0, pool_pages = 0, page_tokens = 0, stream_ctx = 0;
    int64_t pages_free = 0, pages_promised = 0, pages_peak = 0;
    bool mapped_pages = false;        // false: one fixed region per slot (pool = streams x stream_ctx)
    std::string backend_note;
    uint64_t map_calls = 0;           // blocks mapped since the start
    double map_ms = 0;                // time in the map calls
};

class BatchEngine {
public:
    explicit BatchEngine(const BatchOptions& opt);
    ~BatchEngine();
    BatchEngine(const BatchEngine&) = delete;
    BatchEngine& operator=(const BatchEngine&) = delete;

    int streams() const;
    // Opens a slot with a reservation of `reserve_tokens` positions in the pool. False: the pool refuses (no
    // change). The slot starts at position 0 with a zero convolution state.
    bool open(int slot, int64_t reserve_tokens);
    bool is_open(int slot) const;
    // Gives the pages of the slot back to the pool. The slot can be opened again.
    void release(int slot);
    int64_t position(int slot) const;
    int64_t pool_tokens_total() const;
    int64_t pool_tokens_free() const;     // tokens that a new reservation can get

    // S1 hook: rows of the larger prefill chunk that the engine takes (above max_chunk), or 0 when it takes chunks of
    // max_chunk rows only (BatchOptions::idle_chunk false, MX_S1_CHUNK=0, or the key scratch has the chunk rows).
    int idle_chunk() const;
    // S1 hook: MX_S1_BUSY=1 (default 0): the caller can send the larger chunk while streams decode too.
    bool idle_chunk_busy() const;
    // S1 hook: one JSON line with the switches, the plan (rows and GiB of the key scratch, the reasons) and the
    // counters of prefill node S1.
    std::string s1_stats() const;

    // One prefill chunk of one stream at its position (1 <= n <= max(max_chunk, idle_chunk())). Returns the soft-capped FP32
    // logits of the last row on the host ([kVocab], valid until the next call) when want_logits, else nullptr.
    const float* prefill_chunk(int slot, const int32_t* ids, int n, bool want_logits);

    // One decode round: R rows of distinct open slots (1 <= R <= max_round_rows). Each row runs its token at
    // the position of its slot; the position of each slot moves by one and the caches get the row (plain
    // decode: commit in the round).
    //   greedy_out  nullptr or [R]: the greedy token of each row (index of the largest logit, lowest index on
    //               a tie), computed on the device
    //   host_logits true: returns the soft-capped FP32 logits [R, kVocab] on the host (valid until the next
    //               call); false: returns nullptr and copies no logits
    const float* decode_round(const RoundRow* rows, int R, int32_t* greedy_out, bool host_logits);

    // Speculative verify round (node D2; needs BatchOptions::spec). The rows of one slot are adjacent and are a
    // run of 1 to 8 successive positions from the position of the slot: the first row runs the anchor token, the
    // next rows the draft tokens. A row sees the earlier rows of its run. Nothing is written to the state of a
    // stream and no position moves. Outputs as decode_round. Each row is equal, bit for bit, to the row of a
    // plain round at the same position after the same tokens (see docs/DECODE_PATH.md section 6 for the proof by test).
    const float* verify_round(const RoundRow* rows, int R, int32_t* greedy_out, bool host_logits);
    // Commits the first keep[i] rows of run i of the last verify round (runs in the order of the round;
    // 0 <= keep[i] <= rows of the run): KV caches, convolution state and position of the slot. One call per verify round.
    void commit_round(const int* keep, int runs);
    // Device pointer, BF16 [rows, 4, 2304]: the 4 hidden states that the draft model reads (entry of layer
    // applications 5, 23, 41 and the final normalised hidden state) for each row of the last prefill chunk or
    // round. Valid until the next forward call. nullptr without BatchOptions::spec.
    const uint16_t* taps_device() const;
    // Node G2 (src/spec/g2_graphs.hpp). The engine can give a verify round with short runs padding rows; then the
    // device rows of run i (taps_device, debug_sample_row, sample_rows) start at run_row0(i), not at the row of
    // the caller. run_row0: first device row of run i of the last verify round. set_g2: the two switches of the
    // node at run time (a measurement aid: off / on / off in one process); the output does not change.
    int run_row0(int run) const;
    void set_g2(bool short_on, bool draft_on);
    // Device pointers of weights that the draft model shares: 0 embedding, 1 embedding norm, 2 unembedding.
    const uint16_t* shared_weight(int which) const;
    // Milliseconds in commit_round since the last call of this function.
    double take_commit_ms();
    // Batched draft model (node D2; needs BatchOptions::spec). attach_draft: the weights of a DraftRef object (the
    // loader; it must live as long as the engine). After it, prefill_chunk and commit_round also write the context
    // of the draft model for the rows that they commit (state per slot; the context length is the position).
    void attach_draft(const DraftView& view);
    // One draft step for S distinct open slots in one batched forward: anchors[i] is the last token of slots[i]
    // (at the position of the slot). out: [S, 7] draft tokens for the next 7 positions. No state changes.
    void draft_step(const int32_t* slots, const int32_t* anchors, int S, int32_t* out);
    // Milliseconds in draft_step (which = 0) or in the context commits of the draft model (1) since the last call.
    double take_draft_ms(int which);

    // Node S1: sampled speculative rounds with exact rejection sampling on the device (kernels/spec_sample.cuh,
    // docs/DECODE_PATH.md section 7). Only tokens come to the host. Supported: temperature, top_k, min_p, top_p
    // (the rule of mx::compute_sampling_probs). Not supported: penalties (spec_sampling_supported is false; such a
    // request must use plain rounds with host sampling). The output distribution of each token is that of plain
    // sampling; the tokens for a seed are not those of mx::sample_logits_host. A random value depends only on
    // (seed, generated-token index, use), so the tokens of a stream do not depend on the other streams.
    // One round: draft_step_sampled, verify_round (give greedy_out: launch graphs need it), accept_sampled,
    // commit_round. The greedy functions do not change; a greedy request can be in the same round (see below).
    static bool spec_sampling_supported(const SamplingParams& sp);
    // One batched draft step as draft_step. Stream i samples its 7 drafts from the filtered draft distribution with
    // the parameters sp[i]; gen0[i] is the generated-token index of the first token after the anchor (draft k is a
    // candidate for index gen0[i] + k). A greedy sp[i] gives the drafts of draft_step for that stream.
    void draft_step_sampled(const int32_t* slots, const int32_t* anchors, const SamplingParams* sp, const int64_t* gen0, int S, int32_t* out);
    // The accept rule for the runs of the last verify_round, in the order of the round, before commit_round. Run i
    // has the parameters sp[i] and gen0[i] of its stream in the last draft_step_sampled, and its rows must be the
    // anchor and the first n drafts of that step (n = rows - 1, 0..7). Out: accepted[i] = kept drafts k (0..n) and
    // next_token[i] = the token after them; the new tokens of the run are drafts 0..k - 1 and next_token (k + 1
    // tokens; commit k + 1 rows, fewer after an end token or at a token limit). For a greedy sp[i] both outputs are
    // -1: use mx::spec::accept_greedy with the greedy tokens of verify_round.
    void accept_sampled(const SamplingParams* sp, const int64_t* gen0, int runs, int32_t* accepted, int32_t* next_token);
    // Plain sampling on the device: one token for each row of the last decode_round or verify_round from the
    // filtered distribution of the row (sp[r], generated-token index gen[r]); a greedy sp[r] gives the greedy token.
    void sample_rows(const SamplingParams* sp, const int64_t* gen, int R, int32_t* out);
    // Milliseconds in accept_sampled and sample_rows since the last call.
    double take_sample_ms();
    // For the card check of the sampling rules. which = 0: the target logits of a row of the last round; 1: the
    // target weights of a row after accept_sampled; 2: the draft weights of row step * streams() + stream index of
    // the last sampled draft step. out: [kVocab]. debug_sample_desc: the descriptor of a row of kind 1 or 2.
    void debug_sample_row(int which, int row, float* out);
    void debug_sample_desc(int which, int row, double* norm, float* wth, int32_t* ith);

    // C1 hook: checkpoint and rewind of one slot (needs BatchOptions::checkpoints; src/engine/batch_ckpt.cuh).
    // checkpoint: copies the slab state of the open slot (40 local rings, convolution state of the 48
    // applications; with an attached draft model also its 2 local rings and f_rnn) to the shadow of the slot
    // and keeps the position. One checkpoint per slot; a new call replaces it; release(slot) drops it.
    void checkpoint(int slot);
    // Position of the checkpoint of the slot, or -1.
    int64_t checkpoint_position(int slot) const;
    // Puts the slab state and the position of the open slot back to its checkpoint (the checkpoint stays). The
    // global arrays keep the pages of the positions below the checkpoint; the pages above go back to the pool
    // and the next rows write these positions again. The reservation of the slot becomes
    // max(reserve_tokens, checkpoint position). False and no change: reserve_tokens is above stream_ctx or the
    // pool can not promise it. Not between verify_round and commit_round of the slot.
    bool rewind(int slot, int64_t reserve_tokens);
    // 0: milliseconds of the last checkpoint; 1: of the last rewind; 2: device bytes of the shadow slabs;
    // 3: device bytes of the draft model shadows; 4: blocks that the rewinds unmapped.
    double checkpoint_stat(int which) const;

    // Tuning of a decode round (the output does not change): variant of the version 2 GEMM kernel for a class
    // of GEMMs; -1 = the rule of src/engine/fast_plan.hpp. cls: 0 unembedding, 1 dense N >= 2304, 2 dense
    // N >= 1024, 3 dense smaller N, 4 experts NVFP4, 5 experts MXFP8. Returns false for a bad class.
    bool set_round_variant(int cls, int variant);
    static int round_variant_count(int cls);   // number of variants of the class (0 for a bad class)
    // Mean number of distinct experts per layer application in the decode rounds since the last call.
    double take_mean_experts();
    // Decode rounds that ran from recorded launch graphs (0 in a build without them).
    uint64_t replayed_rounds() const;
    // G1 hook (node G1, docs/idea-log-G1.md): the row plan of the experts of a round on the device and one launch
    // graph for the round. set_g1: on or off for the next rounds (the output does not change; each state keeps its
    // own launch graphs); returns the state before. An engine that started with MX_G1=0 has no buffers for the
    // device plan and stays off. g1_stats_json: the counters as one JSON object (reads the device counters: not
    // inside a round).
    bool set_g1(bool on);
    std::string g1_stats_json();

    Profile& profile();
    BatchMemReport memory() const;
    uint64_t weight_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mx
