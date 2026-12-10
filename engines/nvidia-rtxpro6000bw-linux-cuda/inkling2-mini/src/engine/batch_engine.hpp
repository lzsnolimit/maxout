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

#include "engine/ref_engine.hpp"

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

    // One prefill chunk of one stream at its position (1 <= n <= max_chunk). Returns the soft-capped FP32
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

    // Tuning of a decode round (the output does not change): variant of the version 2 GEMM kernel for a class
    // of GEMMs; -1 = the rule of src/engine/fast_plan.hpp. cls: 0 unembedding, 1 dense N >= 2304, 2 dense
    // N >= 1024, 3 dense smaller N, 4 experts NVFP4, 5 experts MXFP8. Returns false for a bad class.
    bool set_round_variant(int cls, int variant);
    static int round_variant_count(int cls);   // number of variants of the class (0 for a bad class)
    // Mean number of distinct experts per layer application in the decode rounds since the last call.
    double take_mean_experts();
    // Decode rounds that ran from recorded launch graphs (0 in a build without them).
    uint64_t replayed_rounds() const;

    Profile& profile();
    BatchMemReport memory() const;
    uint64_t weight_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mx
