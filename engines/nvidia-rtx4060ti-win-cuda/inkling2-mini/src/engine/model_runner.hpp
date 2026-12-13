#pragma once

#include "cache/cuda_backend.hpp"
#include "cache/kv_pool.hpp"
#include "cache/prefix_cache.hpp"
#include "core/config.hpp"
#include "core/host_times.hpp"
#include "core/sampling.hpp"
#include "engine/cuda_graph.hpp"
#include "engine/draft_policy.hpp"
#include "engine/round_profile.hpp"
#include "engine/row_class.hpp"
#include "engine/vision.hpp"
#include "format/ik4060_loader.hpp"
#include "kernels/ink4060_kernels.cuh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ink4060 {

// Fused 2-4 way speculative path limits. A stream has up to 3 drafts (4 verify rows, 16 rows at 4-way) by default:
// the measured best of the S4 round 3 CLI sweep with the kernels of that time. INK4060_SPEC_DEPTH=4..7
// (RunnerConfig::multi_drafts_per_stream, off by default) raises it to at most kMaxMultiDraftsPerStream drafts,
// i.e. kMaxMultiRowsPerStream verify rows per stream (<= 8: the ShortConv save stride, HANDOFF 6.2-2) and
// kMaxMultiVerifyRows rows per fused verify. The row-dependent buffers (verify logits/top-1, SWA backups, drafter
// Markov logits/context) are sized at init for the depth in force (engine/spec_scratch.hpp), so the default uses
// the same VRAM as before.
constexpr int kDefaultMultiDraftsPerStream = kSpecDefaultDrafts;
constexpr int kMaxMultiDraftsPerStream = kSpecMaxDrafts;
constexpr int kMaxMultiRowsPerStream = kMaxMultiDraftsPerStream + 1;
constexpr int kMaxMultiVerifyRows = 4 * kMaxMultiRowsPerStream;
static_assert(kMaxMultiRowsPerStream <= 8, "multi verify ShortConv save stride is 8 rows per stream");

struct RunnerConfig {
    int max_prefill_chunk = 1024;  // Compact aliased scratch keeps chunk=1024 at ~153-192 MiB!
    int max_seq_len = 131072;      // max block_table entries = max_seq_len / 16
    bool use_cuda_graph = true;
    bool use_l2_pinning = true;
    bool enable_dspark = false;    // allocates ~39 MiB extra scratch for DSpark taps + Block-8 verify rewind
    // INK4060_MOE_PF_BATCH: scratch for prefill_pair_with_taps (two streams' chunks share each MoE expert launch).
    // Costs ModelRunner::moe_prefill_batch_extra_bytes of VRAM (63.0 MiB at chunk 1024 with DSpark).
    bool moe_prefill_batch = false;
    // Largest draft count of a stream in a fused round: 3..7. 0 = INK4060_SPEC_DEPTH (default 3). Above 3 the
    // DSpark runner holds runner_spec_extra_bytes() more scratch.
    int multi_drafts_per_stream = 0;
    // INK4060_SPEC_SMALL mode (engine/draft_policy.hpp): 0 = off, 1 = class kept, 16 = budget of 16 rows.
    // -1 = ModelRunner::spec_small_env(). Above 0 the SWA backups hold 5 or 8 rows for each stream
    // (spec_small_runner_drafts); the rule depth multi_drafts_per_stream() does not change.
    int spec_small = -1;
    // Byte limit of the decode CUDA graphs (fused rounds and single-stream steps). -1 (default) = ModelRunner::graph_cache_limit_bytes()
    // (environment); 0 = no byte budget; tests set a small limit.
    long long graph_cache_bytes = -1;
    // INK4060_PF_PAIR2 (needs moe_prefill_batch): the pair prefill runs the two streams on two CUDA streams.
    // 0 = one CUDA stream; 1 = two streams; -1 = the value of ModelRunner::prefill_pair2_env(). Costs
    // ModelRunner::prefill_pair2_extra_bytes of VRAM (second phase union for stream B). 5 (tests only) = two
    // streams without the alternate MLP controller buffers of stream A (the event rule is used in their place).
    int prefill_pair2 = -1;
    // INK4060_PF_SELF (needs moe_prefill_batch): a prefill_with_taps call of more than one chunk runs its chunks
    // two at a time as self pairs (ModelRunner::prefill_pair_with_taps with PrefillPairSlice::follows_a).
    // 0 = off; 1 = on; -1 = the value of ModelRunner::prefill_self_pair_env(). No extra VRAM.
    int prefill_self_pair = -1;
    // INK4060_PF_EMBED_PRE: second host-pinned embed stage for each prefill slot, so that the embed rows of the next
    // chunk are looked up while the GPU runs the present chunk. No VRAM; B * C * 2 bytes of pinned host memory for
    // each slot (one slot, two with moe_prefill_batch).
    bool embed_prestage = true;
};

struct RunnerTimings {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int prefill_tokens = 0;
    int reused_tokens = 0;
    int decode_tokens = 0;
};

struct ControllerWeights {
    const LoadedTensor* down = nullptr;
    const LoadedTensor* forget = nullptr;
    const LoadedTensor* gain = nullptr;
};

struct LayerWeights {
    const LoadedTensor* wq_du = nullptr;
    const LoadedTensor* wk_dv = nullptr;
    const LoadedTensor* wv_dv = nullptr;
    const LoadedTensor* wo_ud = nullptr;
    const LoadedTensor* gate_attn = nullptr;
    const LoadedTensor* wr_du = nullptr;

    const LoadedTensor* attn_sink_proj = nullptr;
    const LoadedTensor* q_l2_clip_scale = nullptr;
    const LoadedTensor* rel_l2_clip_scale = nullptr;
    const LoadedTensor* rel_logits_proj = nullptr;

    const LoadedTensor* attn_sconv_w = nullptr;
    const LoadedTensor* mlp_sconv_w = nullptr;
    const LoadedTensor* k_sconv_w = nullptr;      // .weight (local) or .static_w (global)
    const LoadedTensor* k_sconv_proj = nullptr;   // .weight_proj (global only)
    const LoadedTensor* v_sconv_w = nullptr;      // .weight (local) or .static_w (global)
    const LoadedTensor* v_sconv_proj = nullptr;   // .weight_proj (global only)

    const LoadedTensor* attn_norm = nullptr;      // local only
    const LoadedTensor* q_input_norm = nullptr;   // global only
    const LoadedTensor* k_input_norm = nullptr;   // global only
    const LoadedTensor* v_input_norm = nullptr;   // global only
    const LoadedTensor* mlp_norm = nullptr;

    const LoadedTensor* moe_gate_w = nullptr;
    const LoadedTensor* moe_gate_b = nullptr;
    const LoadedTensor* moe_w13 = nullptr;
    const LoadedTensor* moe_w2 = nullptr;

    bool has_controllers = false;
    ControllerWeights ctrl_attn;
    ControllerWeights ctrl_k;
    ControllerWeights ctrl_v;
    ControllerWeights ctrl_mlp;
};

// INK4060_MULTI_PROF=1 (or ModelRunner::set_multi_prof): eager 4-way draft and verify rounds with a cudaEvent mark
// after every kernel class (diagnostic only). A spin kernel holds the stream while the host queues the launches,
// so the event deltas are device time. Each mark also adds its launch count and the weight bytes that the class
// reads, so the report gives the launch-overhead floor and the DRAM-bandwidth bound of every class.
struct MultiProf {
    enum Class { kArPre, kCtrlPre, kNormPre, kLinQkvrg, kRowdot, kKvSconv, kKvWriteLocal, kRelTab, kAttnLocal,
                 kSwaCommit, kKvWriteGlobal, kAttnGlobal, kWo, kAoSconv, kArMlp, kCtrlMlp, kNormMlp, kRouter, kTopk,
                 kPlan, kMoeW13, kMoeW2, kMoeNf3W13, kMoeNf3W2, kCombine, kMlpSconv, kFinalAr, kUnembed, kTop1,
                 kBackup, kDrInit, kDrNorm, kDrQkv, kDrAttn, kDrO, kDrMlp, kDrUnembed, kDrMarkovCtx, kDrMarkovStep,
                 kDrMarkovTop1, kProfCopy, kNumClasses };
    static constexpr int kFirstDraftClass = kDrInit;
    static constexpr int kMaxMarks = 4096;
    static MultiProf* from_env();
    static MultiProf* create();
    void begin(cudaStream_t stream);
    void mark(int cls, cudaStream_t stream, int launches = 1, double weight_bytes = 0.0);
    // Close a draft phase (is_verify = false) or a verify phase; a verify phase ends one round.
    void end_phase(cudaStream_t stream, bool is_verify);
    void print() const;
    void reset_stats();
    std::vector<cudaEvent_t> events_;
    int cls_[kMaxMarks] = {};
    int launches_[kMaxMarks] = {};
    double bytes_[kMaxMarks] = {};
    int n_ = 0;
    int rounds_ = 0;
    int print_every_ = 32;
    double null_launch_us_ = 0.0;       // device time of one empty 1-block kernel in a queued stream
    double mark_us_ = 0.0;              // added device time of one event record after a kernel
    double graph_node_us_ = 0.0;        // device time of one empty kernel node in a CUDA graph replay
    double phase_ms_[2] = {};           // [draft, verify]
    double sum_ms_[kNumClasses] = {};
    double sum_bytes_[kNumClasses] = {};
    long long sum_launches_[kNumClasses] = {};
    long long count_[kNumClasses] = {};
    // MoE bytes: distinct items (= distinct experts for <= 16 rows) per visit, copied D2H during profiled rounds.
    int32_t* h_items_ = nullptr;        // pinned [64]
    int32_t* d_items_ = nullptr;        // device [64]
    int item_fmt_[64] = {};             // 0 = NVFP4, 1 = NF3
    int n_items_ = 0;
    double moe_items_[2] = {};
    void note_items(int fmt, const int32_t* d_item_count, cudaStream_t stream);
};

// INK4060_HASH_TRACE diagnostic: write a run marker record into the hash trace file (no-op when off).
void hash_trace_mark(int run);

class ModelRunner {
public:
    ModelRunner() = default;
    ~ModelRunner();

    ModelRunner(const ModelRunner&) = delete;
    ModelRunner& operator=(const ModelRunner&) = delete;

    // Bind loaded .ik4060 weights + DynamicKvPool + CUDA stream and allocate scratch workspaces.
    bool init(const Ik4060ModelWeights& weights,
              DynamicKvPool& kv_pool,
              std::shared_ptr<CudaMemoryBackend> cuda_backend,
              const RunnerConfig& rcfg,
              std::string* err = nullptr);

    void shutdown();

    // Runtime toggles for A/B benchmarking (CUDA Graph & 32 MB L2 Persistent Pinning).
    void set_cuda_graph(bool enabled);
    bool cuda_graph_enabled() const { return rcfg_.use_cuda_graph; }
    bool set_l2_pinning(bool enabled, std::string* err = nullptr);
    bool l2_pinning_enabled() const { return l2_ctrl_.is_enabled(); }
    size_t l2_pinned_bytes() const { return l2_ctrl_.pinned_bytes(); }
    void* scratch_slab() const { return scratch_slab_; }
    size_t scratch_vram_bytes() const { return scratch_bytes_; }
    size_t graph_num_nodes() const;
    size_t verify_graph_num_nodes(int count = 5) const;
    void set_prefix_cache(PrefixCache* pc) { prefix_cache_ = pc; }
    cudaStream_t stream() const { return stream_; }

    // Prefill `tokens[0..tokens.size()-1]` starting at `seq.num_tokens`.
    // Advances `seq.num_tokens` and `slot->current_pos`.
    // Optional `image_embeds` injects visual embeddings at matching absolute token positions.
    // If `out_last_logits` != nullptr, copies the final token's FP32 logits [unpadded_vocab_size] to host.
    // Returns greedy Top-1 next token ID (if `compute_logits` is true), or -1 if `compute_logits` is false.
    bool prefill(SequenceKvState& seq,
                 const int32_t* tokens,
                 int num_tokens,
                 bool compute_logits,
                 int32_t* out_next_token,
                 std::vector<float>* out_last_logits = nullptr,
                 std::string* err = nullptr,
                 const std::vector<ImageEmbedSpan>* image_embeds = nullptr);

    // Prefill with per-chunk DSpark tap callback: cb(d_taps_bf16 [chunk, 4, C], pos0, chunk).
    using TapChunkCallback = std::function<bool(const __nv_bfloat16*, int, int, std::string*)>;
    bool prefill_with_taps(SequenceKvState& seq,
                           const int32_t* tokens,
                           int num_tokens,
                           bool compute_logits,
                           const TapChunkCallback& tap_cb,
                           int32_t* out_next_token,
                           std::vector<float>* out_last_logits = nullptr,
                           std::string* err = nullptr,
                           const std::vector<ImageEmbedSpan>* image_embeds = nullptr);

    // ---- INK4060_MOE_PF_BATCH (off by default): one prefill chunk of two streams in lockstep ----
    // Each visit runs the attention part of stream A, then of stream B (each with its own rows, position, KV and
    // ShortConv state, as in prefill_with_taps), then ONE MoE plan + W13 + W2 + combine over the rows of both, so
    // the weights of an expert are staged and decoded once for both streams. MoE has no dependence on position.
    // The members of an expert stay in ascending row order, so the rows of A keep their position in the 64-row
    // items and the rows of B move by the count of A; a row's result does not depend on that position
    // (bench/mb_bench.cu, tests/test_e2e_mini.cu GATE 3c).
    struct PrefillPairSlice {
        SequenceKvState* seq = nullptr;
        const int32_t* tokens = nullptr;
        int num_tokens = 0;
        TapChunkCallback tap_cb;
        bool ok = false;
        std::string err;
        // Slice B only (self pair, INK4060_PF_SELF): the chunk of the SAME sequence right after slice A
        // (seq == a.seq, tokens == a.tokens + a.num_tokens). The two chunks then run in lockstep on one CUDA
        // stream: in each visit B reads the KV, the local ring and the ShortConv state that A wrote in that
        // visit, as in two prefill_with_taps calls one after the other, and the MoE launches are shared.
        bool follows_a = false;
    };
    // True when INK4060_MOE_PF_BATCH is exactly "1", the master switch INK4060_REFERENCE_KERNELS is off and
    // INK4060_MOE_PF_TR is not set to a mask.
    static bool moe_prefill_batch_env();
    // Extra scratch VRAM of RunnerConfig::moe_prefill_batch (0 when the chunk is too small to pair).
    // multi_drafts = draft count for each stream of the runner (RunnerConfig::multi_drafts_per_stream in force).
    // It includes prefill_pair2_extra_bytes when `pair2` is not 0 (default: the value of prefill_pair2_env()).
    static size_t moe_prefill_batch_extra_bytes(const InklingConfig& cfg, int max_prefill_chunk, bool enable_dspark,
                                                int multi_drafts = kDefaultMultiDraftsPerStream, int pair2 = -1);

    // ---- INK4060_PF_PAIR2 (off by default): prefill_pair_with_taps on two CUDA streams ----
    // The visits stay in lockstep and the MoE stays one batched call (the join of the two CUDA streams). Between two
    // joins the launches of stream A go to the engine's CUDA stream and those of stream B to a second one. The
    // launches are enqueued in the order A part 1 (.. attention), B part 1, A part 2 (Wo .. top-k), B part 2: the
    // launches that follow an attention launch in the queue are those of the other stream, and they run on the SMs
    // that the last wave of the attention kernel leaves idle (measured with tools/pair2/pair2_bench.cu; with A's
    // own part 2 next in the queue nothing runs there). Each launch has the same output bytes as on one CUDA
    // stream; stream B has its own phase union. Shared by the two streams and ordered with events:
    //   - d_rel_tab_ (rel table, or the compact bias of the attention launch): B writes it after A's attention of
    //     the visit ended; A writes it again in the next visit, after the join. Stream A's sub-phase A1 buffers
    //     lie over the table: its MLP controller role (which runs beside B's attention) uses buffers of A's
    //     union that are free at that time and are not in the table, or waits for the end of B's attention;
    //   - d_pair_x_ / d_pair_pick_ / d_pair_wts_: each stream writes its own rows; the MoE reads them after the join;
    //   - the 2B-row MoE work area lies over both phase unions and is used only between the join and the next visit.
    // 1 when INK4060_PF_PAIR2 is exactly "1", INK4060_MOE_PF_BATCH is in force and the master switch is off; else 0.
    static int prefill_pair2_env();
    // Extra scratch VRAM of RunnerConfig::prefill_pair2 on top of the pair prefill scratch.
    static size_t prefill_pair2_extra_bytes(const InklingConfig& cfg, int max_prefill_chunk, bool enable_dspark,
                                            int multi_drafts = kDefaultMultiDraftsPerStream);
    bool prefill_pair2_ready() const { return pair2_stream_ != nullptr; }
    // Schedule in force (0 = one CUDA stream). set_prefill_pair2 changes it at run time when the scratch exists
    // (tests, A/B in one process); it returns the value in force.
    int prefill_pair2() const { return pair2_mask_; }
    int set_prefill_pair2(int mask);
    // Number of chunk pairs that ran on two CUDA streams (process total).
    static uint64_t prefill_pair2_pairs();

    // ---- INK4060_PF_SELF (off by default): two chunks of ONE sequence as a pair (PrefillPairSlice::follows_a) ----
    // True when INK4060_PF_SELF is exactly "1" or "2" and INK4060_MOE_PF_BATCH is in force.
    static bool prefill_self_pair_env();
    // prefill_with_taps pairs the chunks of one call (tests, A/B in one process); returns the value in force.
    bool prefill_self_pair_calls() const { return prefill_self_pair_calls_; }
    bool set_prefill_self_pair_calls(bool on) {
        prefill_self_pair_calls_ = on && moe_prefill_batch_ready();
        return prefill_self_pair_calls_;
    }
    // Number of self pairs (process total; each also counts in moe_prefill_batch_pairs).
    static uint64_t prefill_self_pairs();

    // ---- INK4060_PF_EMBED_PRE (on by default): embed double buffer ----
    // Tells the runner the tokens of the chunk that the NEXT prefill call will get for a slot (slot 0: the sequence
    // of prefill_with_taps or slice `a` of prefill_pair_with_taps; slot 1: slice `b`). The next prefill call looks
    // these rows up after its last launch and before its last synchronisation; the call after it uses them when its
    // tokens are equal (compared id by id), else it does its own lookup. The ids are copied here. Without a hint
    // nothing changes. A prefill call with more than one chunk does this for
    // its own chunks without a hint.
    void hint_next_prefill(const int32_t* tokens, int rows, int slot = 0);
    static bool embed_prestage_env();
    // Number of chunks whose embed rows were ready before the call (process total).
    static uint64_t embed_prestage_hits();
    // Row rule of a pair: each chunk uses the 64-row-tile MoE prefill kernels in its own call (more than 12 rows)
    // and fits in one chunk.
    // Host-time counters of the prefill calls of this process (src/core/host_times.hpp).
    static RunnerHostTimes host_times();

    static bool prefill_pair_rows_ok(int rows_a, int rows_b, int max_prefill_chunk) {
        return rows_a > 12 && rows_b > 12 && rows_a <= max_prefill_chunk && rows_b <= max_prefill_chunk;
    }
    bool moe_prefill_batch_ready() const { return d_pair_x_ != nullptr; }
    // Number of chunk pairs that ran with the batched MoE launches (process total).
    static uint64_t moe_prefill_batch_pairs();
    // One chunk (no logits) for each of two sequences. Each slice gets `ok` / `err`. When the pair cannot run
    // batched (scratch not allocated, row rule, same or missing resident slot, MoE trace on) each slice runs
    // through prefill_with_taps, A then B, and *batched is false.
    void prefill_pair_with_taps(PrefillPairSlice& a, PrefillPairSlice& b, bool* batched = nullptr);

    // Single-token decode step at position `seq.num_tokens` for `token_id`.
    // Uses WDDM CUDA Graph when enabled; advances `seq.num_tokens` by 1.
    bool decode_step(SequenceKvState& seq,
                     int32_t token_id,
                     const SamplingParams& sp,
                     int32_t* out_next_token,
                     std::vector<float>* out_logits = nullptr,
                     std::string* err = nullptr,
                     const std::unordered_map<int32_t, int>* token_counts = nullptr);

    // DSpark Block-K verification (count <= 8, tokens[0]=anchor, tokens[1..count-1]=drafts).
    // Performs exact ShortConv + SWA-1024 + Global KV rewind on partial rejection!
    // Emits `out_emitted_tokens` (length = accepted_drafts + 1 bonus token = out_accepted_kv_count).
    // On return, `d_tap_buf()` holds the committed tokens' 4 target taps [out_accepted_kv_count, 4, C] on GPU.
    bool verify_block(SequenceKvState& seq,
                      const int32_t* tokens,
                      int count,
                      const SamplingParams& sp,
                      const std::vector<std::vector<float>>* draft_probs,
                      int* out_accepted_kv_count,
                      std::vector<int32_t>* out_emitted_tokens,
                      std::string* err = nullptr);

    // Dual-Stream Fused Joint Verification (countA + countB <= 8, typically 4 + 4 = 8 rows).
    // Shares all 48-visit QKV/Rel/Gate/Wo/MoE/Unembed weight loads across both sequences!
    // On return, `d_tap_buf()` holds seqA's taps at [0 .. countA-1] and seqB's taps at [countA .. countA+countB-1].
    bool verify_block_pair(SequenceKvState& seqA,
                           const int32_t* tokensA,
                           int countA,
                           const SamplingParams& spA,
                           const std::vector<std::vector<float>>* draft_probsA,
                           int* out_accepted_kv_countA,
                           std::vector<int32_t>* out_emitted_tokensA,
                           SequenceKvState& seqB,
                           const int32_t* tokensB,
                           int countB,
                           const SamplingParams& spB,
                           const std::vector<std::vector<float>>* draft_probsB,
                           int* out_accepted_kv_countB,
                           std::vector<int32_t>* out_emitted_tokensB,
                           std::string* err = nullptr);

    struct VerifyStreamSlice {
        SequenceKvState* seq = nullptr;
        const int32_t* tokens = nullptr;
        int count = 0;
        SamplingParams sp{};
        const std::vector<std::vector<float>>* draft_probs = nullptr;
        int* out_accepted_kv_count = nullptr;
        std::vector<int32_t>* out_emitted_tokens = nullptr;
    };

    // N-Way (2 <= num_streams <= 4) Fused Joint Verification (count <= multi_rows_per_stream() for each stream to
    // use the CUDA graph; sum(count) <= multi_verify_rows()).
    // Shares all 48-visit QKV/Rel/Gate/Wo/MoE/Unembed weight loads across all active sequences!
    bool verify_block_multi(VerifyStreamSlice* slices,
                            int num_streams,
                            std::string* err = nullptr);

    // ---- INK4060_SPEC_DEPTH (off by default): 5..8 verify rows for each stream in fused rounds ----
    // Depth in force from the environment: INK4060_SPEC_DEPTH=4..7, else 3; 3 with INK4060_REFERENCE_KERNELS=1.
    static int spec_depth_env();
    // INK4060_SPEC_SMALL in force by the process switches (0, 1 or 16; spec_small_in_force with
    // INK4060_REFERENCE_KERNELS and one_row_class_env(); not set = 16 with the row class), and so the draft counts
    // that size the runner buffers and the Markov head of the drafter.
    static int spec_small_env();
    // INK4060_ROWCLASS16 in force with the experts on the m16 family: the kernels of the row class are in use. Only
    // the time model of the draft rules reads it (SmallRoundCfg::c16). It is NOT the guard of the rules: see below.
    static bool rowclass16_env();
    // "One row class for decode launches of 1..16 rows is in force" (engine/row_class.hpp): the guard of the default
    // of INK4060_SPEC_SMALL, of the promotion of INK4060_SPEC_SMALL=1 to the budget of 16 rows and of
    // INK4060_DRAFT_CONF_RULE.
    //   row_class_env_inputs() / one_row_class_env(): the process switches only, with the start configuration of
    //     production. The value of the first call stays (read at start; a later test override is not seen). It
    //     sizes the buffers (spec_small_env()) before a runner exists.
    //   row_class_inputs() / one_row_class(): the same switches (as read at init()) and the start configuration of
    //     this runner (model tensors, KV layout, device; CUDA graphs and the MoE trace as they are at the call). The
    //     drafter asks it for each round.
    static RowClassInputs row_class_env_inputs();
    static bool one_row_class_env();
    // True when INK4060_SPEC_SMALL or INK4060_DRAFT_CONF_RULE is in force by the process switches (the values that
    // size the buffers; on by default with one_row_class_env()). The value of the first call stays.
    static bool draft_rules_env();
    RowClassInputs row_class_inputs() const;
    bool one_row_class() const { return row_class_static_ok_ && rcfg_.use_cuda_graph && d_moe_trace_ == nullptr; }
    // Byte limit of the decode CUDA graphs, fused rounds and single-stream steps (engine/graph_budget.hpp): INK4060_GRAPH_CACHE_MIB, else
    // 120 MiB when the depth in force is above 3 or a draft rule is in force by the process switches
    // (draft_rules_env(): the code default), else 0 = no byte budget. The server takes it out of the KV pool
    // only with INK4060_GRAPH_CACHE_CHARGE=1. The limit follows the process switches, as the row buffers do: it is
    // also 120 MiB for a runner whose row class guard is false (its rounds then have the shapes of before).
    // The depth in force follows the chunk rule (a prefill chunk below 64 rows keeps depth 3); without DSpark or
    // without CUDA graphs there are no fused-round graphs and the limit is 0.
    static size_t graph_cache_limit_bytes(int max_prefill_chunk, bool fused_graphs);
    // Largest draft count / verify row count of a stream and largest row count of a fused verify of this runner.
    // Depth of the depth rules (INK4060_SPEC_DEPTH in force). The row limits below follow the buffers, which
    // INK4060_SPEC_SMALL can make larger than the rule depth.
    int multi_drafts_per_stream() const { return rule_drafts_; }
    int spec_small() const { return spec_small_; }
    int multi_rows_per_stream() const { return multi_drafts_ + 1; }
    int multi_verify_rows() const { return 4 * (multi_drafts_ + 1); }
    // Row class of a fused round with `ref_rows` rows in total (spec_row_class with the kernel selection in force):
    // rounds with a total row count in [*lo, *hi] give the same bits for each row as that round.
    static void fused_row_class(int ref_rows, int* lo, int* hi);
    // Smallest total row count of a fused round whose MoE runs on the tensor-core kernels (INK4060_MOE16,
    // INK4060_MOE_M16_MIN_ROWS); kSpecMaxRows + 1 when no round does.
    static int moe_tc_min_rows_in_force();
    // Rounds above 16 rows: number of rounds, and of launches that ran in two halves to keep the bits of the 16-row
    // round (process totals).
    static uint64_t spec_deep_rounds();
    static uint64_t spec_split_launches();
    // Route of rounds above 16 rows (tests, measurement tools): 2 = VerifyRows32Scope (node SPEC-K kernels), 1 = row-dot
    // and loop gate in two halves, 0 = one launch without the scope (other kernels, other bits; diagnostic),
    // -1 = the default (INK4060_SPEC_ROWS32).
    static void set_spec_split_override(int mode);
    // Single-stream verify blocks of 2..8 rows on the body of the fused round with one stream (same output bits;
    // fewer launches for each step). On by default; INK4060_SOLO_FUSED=0 (text that starts with the character 0) or
    // INK4060_REFERENCE_KERNELS=1 keeps the single-stream body. set_solo_fused_override: -1 = environment, 0 = off,
    // 1 = on (the master switch still wins). solo_fused_route(count) returns the selection for a block of `count`
    // rows and counts the call when it is true (a graph capture counts once); solo_fused_launches() is that count.
    static void set_solo_fused_override(int mode);
    static bool solo_fused_route(int count);
    static uint64_t solo_fused_launches();

    const __nv_bfloat16* d_tap_buf() const { return d_tap_buf_; }

    // Diagnostics (CLI --round-profile). Null/off by default: no effect on graphs or the hot path.
    void set_round_profiler(RoundProfiler* p) { rprof_ = p; }
    // Per-class eager profile of the fused 4-way rounds (see MultiProf). Off: graph replay as usual.
    void set_multi_prof(bool on);
    MultiProf* multi_prof() const { return mprof_on_ ? mprof_ : nullptr; }
    // Diagnostic (CLI --dump-attn): the next eager multi-stream verify round (set_multi_prof(true)) writes the
    // inputs and the output of its global verify attention launches of the first and the last global visit to
    // <prefix>-v<global visit>-s<stream>.bin (engine/attn_dump.hpp), then the dump switches itself off.
    // An empty prefix switches it off. attn_dump_files() = number of files written so far.
    void set_attn_dump(const std::string& prefix) { attn_dump_prefix_ = prefix; }
    int attn_dump_files() const { return attn_dump_files_; }
    // MoE router trace: when enabled, every MoE visit with rows <= kMoeTraceMaxRows copies its top-k ids
    // (D2D) into a trace buffer, and decode_step / verify_block / verify_block_multi bypass CUDA Graph replay
    // so that no captured graph ever contains the trace copies.
    static constexpr int kMoeTraceMaxRows = 16;
    bool set_moe_trace(bool enabled, std::string* err = nullptr);
    bool moe_trace_enabled() const { return d_moe_trace_ != nullptr; }
    // After a traced call: host copy of the ids [num_visits][rows][top_k] of the last traced forward pass.
    bool fetch_moe_trace(std::vector<int32_t>& out_ids, int& out_rows, int& out_top_k, std::string* err = nullptr);

    // Convenience: evaluate negative log-likelihood / teacher-forced logits over a sequence.
    bool eval_perplexity(SequenceKvState& seq,
                         const std::vector<int32_t>& tokens,
                         double& out_ppl,
                         double& out_avg_nll,
                         std::string* err = nullptr);

    // Diagnostic: CUDA-event per-component timing breakdown over all 48 visits for `rows` tokens.
    bool profile_forward(SequenceKvState& seq,
                         const int32_t* tokens,
                         int rows,
                         std::string* err = nullptr);

    // Deterministic host temperature + top-k + min-p + top-p + repetition/presence/frequency penalty sampler.
    static void compute_sampling_probs(const float* logits, int vocab_size, float temperature, float top_p,
                                       std::vector<float>& out_probs);
    static void compute_sampling_probs(const float* logits, int vocab_size, const SamplingParams& sp,
                                       std::vector<float>& out_probs,
                                       const std::unordered_map<int32_t, int>* token_counts = nullptr);
    static int32_t sample_logits_host(const float* logits, int vocab_size, const SamplingParams& sp,
                                      uint64_t step_salt,
                                      const std::unordered_map<int32_t, int>* token_counts = nullptr);

private:
    bool bind_weights(std::string* err);
    bool alloc_scratch(std::string* err);
    void free_scratch();

    void launch_linear(const __nv_bfloat16* x,
                       const LoadedTensor* w,
                       __nv_bfloat16* out_bf16,
                       float* out_fp32,
                       int rows, int N, int K,
                       cudaStream_t stream) const;

    struct LinearJob {
        const __nv_bfloat16* x;
        const LoadedTensor* w;
        __nv_bfloat16* out_bf16;
        float* out_fp32;
        int N;
    };
    // Same results as launch_linear for each job; Q6_G32 jobs with rows 9..16 run as one grouped launch.
    void launch_linears(const LinearJob* jobs, int n, int rows, int K, cudaStream_t stream) const;

    // Pair prefill: run only visit `visit` up to the router top-k (MoE input, picks and weights go to x / pick /
    // wts), or with visit == num_visits only the part after the visits.
    struct PrefillPairCtx {
        int visit;
        __nv_bfloat16* x;
        int32_t* pick;
        float* wts;
        // Two CUDA streams (INK4060_PF_PAIR2): index of this stream (0 = A, 1 = B), and pre_only = stop after the
        // attention of the visit (the caller enqueues the rest with enqueue_post_attn).
        int stream_idx = 0;
        bool two_streams = false;
        bool pre_only = false;
    };
    void enqueue_48_visits(int rows,
                           int pos0,
                           bool use_decode_meta,
                           bool compute_logits,
                           bool collect_taps,
                           bool verify_all_rows,
                           ActiveLocalSlot* slot,
                           cudaStream_t stream,
                           bool use_verify_meta = false,
                           bool skip_embed_norm = false,
                           const PrefillPairCtx* pair = nullptr);
    // Part of visit v after the attention up to the router top-k: Wo, attention ShortConv, pre-MLP AttnRes, MLP
    // controller role, MLP RMSNorm, router, top-k. saved_x: ShortConv rewind buffer of the visit or nullptr.
    void enqueue_post_attn(int v, int rows, ActiveLocalSlot* slot, cudaStream_t stream, __nv_bfloat16* saved_x,
                           const PrefillPairCtx* pair);
    // Two CUDA streams: cross-stream orderings at a point of a visit (no-op on one CUDA stream).
    enum Pair2Point { kPair2Rel = 0, kPair2PostCtrl = 1 };
    void pair2_point(const PrefillPairCtx* pair, Pair2Point point, cudaStream_t stream);
    bool pair2_ctrl_alt(const PrefillPairCtx* pair) const;
    void pair2_note(cudaError_t ce) {
        if (ce != cudaSuccess && pair2_err_ == cudaSuccess) pair2_err_ = ce;
    }
    // Exchanges the phase union pointers (all but d_rel_tab_) with the second set of INK4060_PF_PAIR2.
    void swap_pair2_union_bufs();
    // Embed double buffer: rows of `tokens` into the spare host buffer of `slot`.
    void prestage_embed(int slot, const int32_t* tokens, int rows);
    void copy_embed_rows(__nv_bfloat16* dst, const int32_t* tokens, int rows) const;
    // MoE experts of a prefill chunk (rows > 12): plan with 64-row items, W13 + SwiGLU, W2, combine.
    // This is the one place where the MoE prefill launchers are called, for one stream (rows of a chunk) and for a
    // pair (rows of both chunks, on the engine's CUDA stream after the join).
    void enqueue_moe_prefill(const LayerWeights& lw, const __nv_bfloat16* x, const int32_t* pick, const float* wts,
                             int32_t* items, int32_t* members, int32_t* item_count,
                             __nv_bfloat16* act, __nv_bfloat16* w2, __nv_bfloat16* out, int rows, cudaStream_t stream);
    // MLP ShortConv of visit v (the last launch of a visit).
    void enqueue_mlp_sconv(int v, int rows, const __nv_bfloat16* moe_out, ActiveLocalSlot* slot, cudaStream_t stream);
    // Exchanges the per-stream buffers (blocks, partial, residual, message banks, taps, block table, embed stage)
    // with the second set of the pair prefill.
    void swap_pair_stream_bufs();

    void enqueue_48_visits_multi(int num_streams,
                                 const int* counts,
                                 const int* pos0s,
                                 ActiveLocalSlot* const* slots,
                                 cudaStream_t stream,
                                 bool use_verify_meta = false);

    bool ensure_seq_blocks(SequenceKvState& seq, int target_tokens);
    void upload_block_table(const SequenceKvState& seq, cudaStream_t stream);
    void lookup_embed_to_device(const int32_t* tokens, int rows, cudaStream_t stream, int slot = -1);

    const Ik4060ModelWeights* weights_ = nullptr;
    DynamicKvPool* kv_pool_ = nullptr;
    PrefixCache* prefix_cache_ = nullptr;
    std::shared_ptr<CudaMemoryBackend> cuda_backend_;
    InklingConfig cfg_;
    RunnerConfig rcfg_;
    cudaStream_t stream_ = nullptr;
    int multi_drafts_ = kDefaultMultiDraftsPerStream;   // draft count that sizes the row buffers of a stream
    int rule_drafts_ = kDefaultMultiDraftsPerStream;    // RunnerConfig::multi_drafts_per_stream in force
    int spec_small_ = 0;                                // RunnerConfig::spec_small in force
    RowClassInputs row_class_in_{};                     // row_class_inputs() without the graph state, set by init()
    bool row_class_static_ok_ = false;                  // one_row_class(row_class_in_)

    // Bound global weights
    const LoadedTensor* t_embed_ = nullptr;
    const LoadedTensor* t_embed_norm_ = nullptr;
    const LoadedTensor* t_output_query_ = nullptr;
    const LoadedTensor* t_cross_pass_q_ = nullptr;
    const LoadedTensor* t_cross_pass_kv_q_ = nullptr;
    const LoadedTensor* t_final_norm_ = nullptr;
    const LoadedTensor* t_unembed_ = nullptr;
    std::vector<const LoadedTensor*> t_attn_queries_;
    std::vector<const LoadedTensor*> t_mlp_queries_;
    std::vector<LayerWeights> layers_;

    // L2 persistence & per-resident-slot CUDA Graphs (zero recapture across virtual slots!)
    L2PersistController l2_ctrl_;
    std::vector<std::unique_ptr<DecodeCudaGraph>> decode_graphs_;
    std::vector<std::array<std::unique_ptr<DecodeCudaGraph>, 9>> verify_graphs_;
    std::unordered_map<int, std::unique_ptr<DecodeCudaGraph>> verify_multi_graphs_;

    // Diagnostics (see set_round_profiler / set_moe_trace)
    RoundProfiler* rprof_ = nullptr;
    MultiProf* mprof_ = MultiProf::from_env();
    bool mprof_on_ = (mprof_ != nullptr);
    std::string attn_dump_prefix_;
    int attn_dump_files_ = 0;
    // INK4060_HASH_TRACE=<file> diagnostic: per (visit, site, stream) buffer hashes of every multi verify round.
    static constexpr int kHashSites = 12;
    static constexpr int kHashSlots = (48 + 1) * kHashSites * 4;
    unsigned long long* d_hash_ = nullptr;
    unsigned long long* h_hash_ = nullptr;
    int32_t* d_moe_trace_ = nullptr;   // [num_visits, kMoeTraceMaxRows, top_k], cudaMalloc'd only when tracing
    int moe_trace_rows_ = 0;
    void trace_moe_pick(int visit, int rows, cudaStream_t stream);

    // Device scratch slab & typed pointers
    uint8_t* scratch_slab_ = nullptr;
    size_t scratch_bytes_ = 0;

    // Host-pinned tiny staging buffers for zero-stall decode H2D/D2H
    __nv_bfloat16* h_embed_stage_ = nullptr;
    DecodeStepMeta* h_meta_stage_ = nullptr;
    int32_t* h_top1_id_stage_ = nullptr;
    int32_t* h_verify_top1_ids_ = nullptr;
    int32_t* h_block_table_stage_ = nullptr;
    int max_blocks_ = 0;

    // Scratch views inside scratch_slab_
    __nv_bfloat16* d_embed_in_ = nullptr;        // [B, C] (aliased with d_uq_)
    __nv_bfloat16* d_blocks_[8] = {};            // max_phys_blocks * [B, C]
    __nv_bfloat16* d_partial_bf16_ = nullptr;    // [B, C]
    float* d_resid_fp32_ = nullptr;              // [B, C]
    __nv_bfloat16* d_msg_bank0_ = nullptr;       // [B, C] snapshot of core bank 0
    __nv_bfloat16* d_msg_bank1_ = nullptr;       // [B, C] snapshot of core bank 1
    float* d_ar_out_ = nullptr;                  // [3, B, C]
    float* d_msg_single_ = nullptr;              // [B, C] on-the-fly single-role message (L2-hot!)
    float* d_gated_tmp_ = nullptr;               // [B, C] single controller gate output
    __nv_bfloat16* d_zeta_ = nullptr;            // [B, rank]
    __nv_bfloat16* d_ctrl_in_ = nullptr;         // [B, 2 * C] normalized concat for TC gate_down
    __nv_bfloat16* d_uq_ = nullptr;              // [B, C]
    __nv_bfloat16* d_uk_ = nullptr;              // [B, C]
    __nv_bfloat16* d_uv_ = nullptr;              // [B, C]
    __nv_bfloat16* d_q_raw_ = nullptr;           // [B, q_width]
    __nv_bfloat16* d_k_raw_ = nullptr;           // [B, kv_width]
    __nv_bfloat16* d_v_raw_ = nullptr;           // [B, kv_width]
    __nv_bfloat16* d_k_conv_ = nullptr;          // [B, kv_width]
    __nv_bfloat16* d_v_conv_ = nullptr;          // [B, kv_width]
    float* d_k_dyn_ = nullptr;                   // [B, kv_heads * 4]
    float* d_v_dyn_ = nullptr;                   // [B, kv_heads * 4]
    __nv_bfloat16* d_rel_raw_ = nullptr;         // [B, heads * d_rel]
    __nv_bfloat16* d_rel_tab_ = nullptr;         // [B, heads * rel_extent]
    __nv_bfloat16* d_gate_buf_ = nullptr;        // [B, q_width]
    __nv_bfloat16* d_sink_buf_ = nullptr;        // [B, heads]
    __nv_bfloat16* d_attn_out_ = nullptr;        // [B, q_width]
    __nv_bfloat16* d_proj_out_ = nullptr;        // [B, C]
    float* d_attn_part_o_ = nullptr;             // [heads, kAttnMaxSplits, 128]
    float2* d_attn_part_ml_ = nullptr;           // [heads, kAttnMaxSplits]
    float* d_router_scores_ = nullptr;           // [B, E]
    int32_t* d_moe_pick_ = nullptr;              // [B, top_k]
    float* d_moe_wts_ = nullptr;                 // [B, top_k]
    int32_t* d_moe_items_ = nullptr;             // [3 * max_items]
    int32_t* d_moe_members_ = nullptr;           // [B * top_k]
    int32_t* d_moe_item_count_ = nullptr;        // [1]
    __nv_bfloat16* d_moe_act_ = nullptr;         // [B * top_k, M]
    __nv_bfloat16* d_moe_w2_ = nullptr;          // [B * top_k, C]
    __nv_bfloat16* d_moe_out_ = nullptr;         // [B, C]
    float* d_logits_ = nullptr;                  // [unpadded_vocab_size]
    float* d_top1_val_ = nullptr;                // [1]
    int32_t* d_top1_id_ = nullptr;               // [1]
    DecodeStepMeta* d_step_meta_ = nullptr;      // [1]
    int32_t* d_block_table_ = nullptr;           // [max_blocks]
    uint8_t* d_swa_chunk_kv_ = nullptr;          // [B, kv_heads * 208] linear staging for SWA prefill

    // Optional DSpark tap & Block-8/16 verify rewind scratch (allocated only when rcfg_.enable_dspark)
    __nv_bfloat16* d_tap_buf_ = nullptr;                 // [B, 4, C] target taps at visits 5, 23, 41, 48
    uint8_t* d_swa_backup_ = nullptr;                    // alias for d_swa_backup_multi_[0]
    uint8_t* d_swa_backup_multi_[4] = {};                // [4][40, 8 (streams 1..3: multi_rows_per_stream()), kv_heads * 208] SWA backup per stream 0..3
    __nv_bfloat16* d_verify_sconv_x_ = nullptr;          // alias for d_verify_sconv_x_multi_[0]
    __nv_bfloat16* d_verify_sconv_x_multi_[4] = {};      // [4][48, 8 * (2*C + 2*KV)] pre-conv inputs per stream 0..3
    int32_t* d_block_table_multi_[4] = {};               // [4][max_blocks] per stream 0..3 ([0] aliases d_block_table_)
    DecodeStepMeta* d_step_meta_multi_[4] = {};          // [4][1] per stream 0..3 ([0] aliases d_step_meta_)
    float* d_verify_logits_ = nullptr;                   // [max(16, multi_verify_rows()), VOCAB] FP32 verify logits
    float* d_verify_top1_val_ = nullptr;                 // [max(16, multi_verify_rows())]
    int32_t* d_verify_top1_id_ = nullptr;                // [max(16, multi_verify_rows())]

    // Pair prefill scratch (allocated only when rcfg_.moe_prefill_batch)
    __nv_bfloat16* d_pair_blocks_[8] = {};       // second stream: blocks
    __nv_bfloat16* d_pair_partial_ = nullptr;    // second stream: [B, C]
    float* d_pair_resid_ = nullptr;              // second stream: [B, C]
    __nv_bfloat16* d_pair_bank0_ = nullptr;      // second stream: [B, C]
    __nv_bfloat16* d_pair_bank1_ = nullptr;      // second stream: [B, C]
    __nv_bfloat16* d_pair_taps_ = nullptr;       // second stream: [B, 4, C] (DSpark only; in the verify rewind buffers when it fits)
    int32_t* d_pair_block_table_ = nullptr;      // second stream: alias of d_block_table_multi_[1]
    __nv_bfloat16* h_pair_embed_stage_ = nullptr;  // second stream: host-pinned [B, C]
    int32_t* h_pair_block_table_stage_ = nullptr;  // second stream: alias inside h_block_table_stage_
    __nv_bfloat16* d_pair_x_ = nullptr;          // [2B, C] MoE input of both streams (outside the phase union)
    int32_t* d_pair_pick_ = nullptr;             // [2B, top_k]
    float* d_pair_wts_ = nullptr;                // [2B, top_k]
    int32_t* d_pair_items_ = nullptr;            // 2B-row MoE work area inside the phase union (from d_uq_ on)
    int32_t* d_pair_members_ = nullptr;
    int32_t* d_pair_item_count_ = nullptr;
    __nv_bfloat16* d_pair_act_ = nullptr;        // [2B * top_k, M]
    __nv_bfloat16* d_pair_w2_ = nullptr;         // [2B * top_k, C]
    __nv_bfloat16* d_pair_out_ = nullptr;        // [2B, C] MoE output = d_pair_x_ (the combine overwrites the input)

    // INK4060_PF_PAIR2: second CUDA stream, its events and the phase union of stream B (allocated only when
    // rcfg_.prefill_pair2 and the pair prefill scratch exist)
    struct Pair2Union {
        __nv_bfloat16 *uq = nullptr, *uk = nullptr, *uv = nullptr;
        float *ar_out = nullptr, *msg_single = nullptr, *gated_tmp = nullptr;
        __nv_bfloat16 *zeta = nullptr, *ctrl_in = nullptr;
        __nv_bfloat16 *q_raw = nullptr, *k_raw = nullptr, *v_raw = nullptr, *k_conv = nullptr, *v_conv = nullptr;
        float *k_dyn = nullptr, *v_dyn = nullptr;
        __nv_bfloat16 *rel_raw = nullptr, *gate_buf = nullptr, *sink_buf = nullptr, *attn_out = nullptr, *proj_out = nullptr;
        uint8_t* swa_chunk_kv = nullptr;
        float* router_scores = nullptr;
    };
    enum Pair2Event { kPair2EvAttn = 0, kPair2EvDone = 1, kPair2EvJoin = 2, kPair2Events = 3 };
    Pair2Union pair2_union_;
    cudaStream_t pair2_stream_ = nullptr;
    cudaEvent_t pair2_ev_[2][kPair2Events] = {};
    int pair2_mask_ = 0;
    bool prefill_self_pair_calls_ = false;   // INK4060_PF_SELF for the chunks of one prefill_with_taps call
    cudaError_t pair2_err_ = cudaSuccess;
    // Layout facts of stream A's phase union against the shared d_rel_tab_ (set in alloc_scratch): the launches of
    // enqueue_post_attn before the MLP controller role / from that role on write inside the table's bytes.
    bool pair2_post_hits_tab_ = false;
    bool pair2_ctrl_hits_tab_ = false;
    // d_uq_ + d_uk_ (message), d_uv_ (zeta) and d_gate_buf_ + d_sink_buf_ + d_attn_out_ (norm-concat input) of
    // stream A's union are large enough, contiguous and outside the table: its MLP controller role can use them.
    bool pair2_ctrl_alt_ok_ = false;

    // INK4060_PF_EMBED_PRE: spare host-pinned embed stage of each prefill slot and what it holds
    struct EmbedSpare {
        __nv_bfloat16* buf = nullptr;
        std::vector<int32_t> tokens;   // ids of the rows in buf (empty: nothing ready)
    };
    EmbedSpare embed_spare_[2];
    std::vector<int32_t> embed_hint_[2];   // copy of the ids given to hint_next_prefill (empty: no hint)
};

}  // namespace ink4060
