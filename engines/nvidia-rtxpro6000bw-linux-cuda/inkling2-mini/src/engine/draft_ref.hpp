// Reference path of the draft model (mtp.safetensors, "DSpark" block drafter) of Inkling 2 Mini on the device.
// Clear and correct first; speed is not a goal. The computation and its sources: docs/DRAFT_MODEL.md.
//
// State per stream: the context K/V of the 3 draft layers for the committed positions (layer 1: all positions;
// layers 0 and 2: a ring of 1,024 positions) and the recurrent context f_rnn of the last committed position.
// A draft step writes nothing to this state, so a rejected draft needs no rollback here.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "spec/draft_math.hpp"

namespace mx {

struct DraftOptions {
    std::string model_dir;        // directory with mtp.safetensors and model-00001-of-00001.safetensors
    int64_t max_ctx = 8192;       // capacity of the global context cache (draft layer 1) in positions, per stream
    int streams = 1;              // number of stream states
    int max_commit_rows = 256;    // largest number of rows of one internal commit step
    int fold_threads = 0;         // host threads of the head fold at load; 0 = all hardware threads
    double mem_limit_gib = 8.0;   // the constructor stops when the plan needs more device memory
    // Node D2: device pointers of the embedding [kVocabPadded, 2304], its norm weight and the unembedding of the
    // target engine (BatchEngine::shared_weight). When all 3 are set, the draft model makes no copies of them.
    const uint16_t *shared_embed = nullptr, *shared_embed_norm = nullptr, *shared_unembed = nullptr;
};

// Device pointers of the weights of the draft model, for the batched draft step of the multi-stream engine
// (src/spec/draft_batch.cuh). Valid while the DraftRef object lives.
struct DraftView {
    struct Layer {
        const uint16_t *dflare_norm, *input_norm, *post_norm, *q_proj, *k_proj, *v_proj, *o_proj, *k_proj_ctx, *v_proj_ctx;
        const uint16_t *q_norm, *k_norm, *k_norm_ctx, *gate_proj, *up_proj, *down_proj;
    };
    Layer layer[3];
    const uint16_t *final_norm, *mask_embed, *markov_norm, *markov_w1, *rnn_bias, *rnn_step_w, *rnn_ctx_w, *fold_w, *fold_b;
    const float* alpha;   // [4, 4]
};

struct DraftChecksum {
    int tensors = 0;
    int mismatches = 0;
    uint64_t bytes = 0;
    std::vector<std::string> lines;   // one line per tensor: name dtype bytes host device OK|DIFF
};

class DraftRef {
public:
    explicit DraftRef(const DraftOptions& opt);
    ~DraftRef();
    DraftRef(const DraftRef&) = delete;
    DraftRef& operator=(const DraftRef&) = delete;

    // Removes the context of the stream (length 0).
    void reset(int stream);
    // Number of committed context positions of the stream.
    int64_t context_len(int stream) const;

    // Commits `rows` positions after the current context of the stream. features: BF16 [rows, 4, 2304], the target
    // hidden states of each position at the 4 taps (running block at the entry of layer applications 5, 23 and 41,
    // and the final normalised hidden state). Writes the context K/V of the 3 layers and sets f_rnn from the last row.
    void commit_context(int stream, const uint16_t* features, int rows);
    // The same with the features in device memory (for example BatchEngine::taps_device()).
    void commit_context_device(int stream, const uint16_t* features, int rows);

    // Selects the token of one step from the draft logits (FP32 values of the BF16 logits, [Model::kVocab]).
    // Empty: the largest logit, the lowest index at a tie.
    using Chooser = std::function<int32_t(int step, const float* logits)>;

    // One draft step: one block forward with the anchor at position context_len(stream), then n_drafts steps of the
    // recurrent head (0 <= n_drafts <= 7). Returns the draft tokens for the positions context_len + 1 ...
    // The stream state does not change.
    std::vector<int32_t> draft(int stream, int32_t anchor, int n_drafts, const Chooser& choose = {});

    DraftView view() const;

    // Loader check of all tensors of mtp.safetensors: device bytes against file bytes.
    DraftChecksum checksum_all();
    double engine_alloc_gib() const;
    uint64_t launches() const;      // kernel launches since construction
    double fold_seconds() const;    // host time of the head fold at load

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mx
