// Reference forward path (the later REF=1 path) of Inkling 2 Mini on one RTX PRO 6000 Blackwell.
// One stream, text only. Prefill in chunks and greedy decode use the same code: a decode round is a chunk of 1 row.
// The structure and the numeric rules are in docs/ARCHITECTURE.md.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/config.hpp"

namespace mx {

// Node groups of the profiler (docs/ARCHITECTURE.md, "Profiler").
enum Node {
    kNodeEmbed = 0,
    kNodeNorms,       // RMS norms and block attention residual mixes
    kNodeCtrl,        // loop controllers and gates (message mix, pair norm, 3 small GEMMs, blend)
    kNodeAttnProj,    // q, r, gate, sink, k, v, tap and output projections, q/r clip, relative logits
    kNodeKvWrite,     // K/V short convolution, clip and norm, cache write, K/V conv state
    kNodeAttn,        // attention kernel
    kNodeSconv,       // short convolution after the attention and after the experts, with their conv state
    kNodeRouter,      // router GEMM, top-8, host sort of the rows by expert
    kNodeExpGateUp,   // dequantise w13, GEMM, SwiGLU
    kNodeExpDown,     // dequantise w2, GEMM, combine
    kNodeFinalNorm,
    kNodeUnembed,
    kNodeSampling,    // soft cap, copy of the logits to the host, argmax or top-k on the host
    kNodeCount
};
const char* node_name(int node);

struct Profile {
    bool enabled = false;
    // Row kVisits holds the nodes that are not part of a layer application.
    double ms[Model::kVisits + 1][kNodeCount] = {};
    uint64_t launches[Model::kVisits + 1][kNodeCount] = {};
    uint64_t host_syncs = 0;   // device-to-host copies that the reference path needs in one round (not profiler syncs)
    void clear();
    double total_ms() const;
    uint64_t total_launches() const;
};

// The NVFP4 expert weight that the expert GEMM uses. inner = E2M1 value x E4M3 block scale (exact in BF16).
//   kHfLoader  bf16(inner x (bf16(amax) / bf16(denominator))): the value that the loader of the transformers
//              library stores (it casts amax and the denominator to BF16 first). Default: the Hugging Face reference.
//   kBf16      bf16(inner x (amax / denominator)): the outer scale in FP32, the product rounded to BF16.
//   kExact     inner in BF16, the outer scale amax / denominator as one FP32 multiplication of the FP32 sum.
enum class ExpertWeightDef { kHfLoader, kBf16, kExact };

struct EngineOptions {
    std::string model_dir;        // directory with model-00001-of-00001.safetensors
    int64_t max_ctx = 8192;       // capacity of the global KV caches in positions
    int max_chunk = 256;          // largest number of rows of one forward call
    bool scalar_gemm = false;     // use the scalar check GEMM in place of the tensor-core GEMM (slow)
    // Definition of the NVFP4 expert weight (docs/ARCHITECTURE.md section 5). The MXFP8 weight is exact in BF16.
    ExpertWeightDef expert_weights = ExpertWeightDef::kHfLoader;
    double mem_limit_gib = 30.0;  // the constructor stops when the plan needs more device memory
    // N4 hook: definition of the attention numerics (docs/ARCHITECTURE.md section 4.1). 1: FP32 fused multiply-add
    // chains (k_attn). 2: tensor-core products with the rounding points of the Hugging Face implementation (k_attn_v2).
    // A3v3 hook: 3: the one-pass attention of the rival engine (section 4.2; k_attn_v3, kernels/attn_v3.cuh).
    int attn_def = 1;
};

struct ChecksumReport {
    int tensors = 0;
    int mismatches = 0;
    uint64_t bytes = 0;
    std::vector<std::string> lines;   // one line per tensor: name dtype bytes host device OK|DIFF
};

struct GemmSelfTest {
    double max_rel_diff_vs_scalar = 0;   // tensor-core GEMM against the scalar check GEMM
    int64_t row_position_diffs = 0;      // values that change bits when the row is at another place in the batch
    int64_t col_position_diffs = 0;      // values that change bits when the column is at another place in the tile
    int64_t values = 0;
};

class RefEngine {
public:
    explicit RefEngine(const EngineOptions& opt);
    ~RefEngine();
    RefEngine(const RefEngine&) = delete;
    RefEngine& operator=(const RefEngine&) = delete;

    // Sets the position to 0 and clears the convolution states. The KV caches are not cleared (they are read
    // only below the position).
    void reset();
    int64_t position() const;

    enum LogitsMode { kNoLogits = 0, kLastRow = 1, kAllRows = 2 };
    // Runs `rows` tokens as one chunk at the current position (1 <= rows <= max_chunk).
    // Returns the soft-capped FP32 logits on the host: [1, kVocab] or [rows, kVocab]; nullptr for kNoLogits.
    // The pointer is valid until the next call.
    const float* forward(const int32_t* tokens, int rows, LogitsMode mode);

    // When set, each forward call appends (kVisits + 2) * kHidden floats for the last row of the chunk:
    // the embedding, the running block after each layer application, the final normalised hidden state.
    void set_hidden_dump(std::vector<float>* sink);
    // Debug: when set, each forward call appends kVisits * 5 * kHidden floats for the last row of the chunk. Per layer
    // application: the q input of the attention, the attention output after the output projection, the same after
    // the short convolution, the input of the experts, the summed output of the experts.
    void set_sub_dump(std::vector<float>* sink);

    Profile& profile();
    ChecksumReport checksum_all(int threads);
    GemmSelfTest gemm_self_test();
    double card_mem_used_gib() const;      // memory in use on the card, all processes
    double engine_alloc_gib() const;       // memory that this engine allocated
    uint64_t weight_bytes() const;
    uint64_t mxfp8_inexact() const;   // MXFP8 weights that were not exact in BF16 (expected 0)
    // Number of rows of the unembedding matrix above kVocab that are not all zero (checked on the host at load).
    int padded_vocab_nonzero_rows() const;

private:
    friend struct BatchCore;   // N1 hook: the multi-stream engine core uses the same forward code (src/engine/batch_engine.cuh)
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Index of the largest value; the lowest index wins a tie.
int argmax_lowest(const float* v, int n);

}  // namespace mx
