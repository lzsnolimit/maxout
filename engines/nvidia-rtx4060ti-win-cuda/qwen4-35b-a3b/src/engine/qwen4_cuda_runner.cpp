#include "engine/qwen4_cuda_runner.hpp"
#include "engine/prefill_split.hpp"
#include "kernels/exl3_gemv_gemm.cuh"
#include "kernels/qwen4_ops.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
static inline void cpu_relax() { _mm_pause(); }
#else
static inline void cpu_relax() {}
#endif

namespace qwen4 {

namespace {

// Runs a callable at scope exit.
template <typename F>
struct ScopeExit {
    explicit ScopeExit(F& fn) : fn_(fn) {}
    ~ScopeExit() { fn_(); }
    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;
    F& fn_;
};

inline float fp16_bits_to_f32_runner(uint16_t h) {
    uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            int shift = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++shift; }
            m &= 0x3ffu;
            f = s | (static_cast<uint32_t>(127 - 14 - shift) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

constexpr uint64_t kFnv1aOffset = 14695981039346656037ULL;
constexpr uint64_t kFnv1aPrime  = 1099511628211ULL;

inline uint64_t fnv1a_update(uint64_t h, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnv1aPrime;
    }
    return h;
}

template <typename T>
inline uint64_t fnv1a_pod(uint64_t h, const T& v) {
    return fnv1a_update(h, &v, sizeof(T));
}

inline uint32_t crc32_update(uint32_t crc, const void* data, size_t len) {
    static const uint32_t* tbl = []() -> const uint32_t* {
        static uint32_t t[256];
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

struct SsdCheckpointHeader {
    char magic[8];               // "Q4PFX002"
    uint32_t version;            // 2
    uint32_t header_bytes;       // 96
    uint64_t model_fingerprint;
    uint64_t token_hash;
    uint64_t payload_bytes;
    int32_t seq_pos;
    int32_t mtp_seq_pos;
    int32_t has_mtp_prev_streams;
    int32_t ple_token_hist[2];
    uint32_t num_tokens;
    uint32_t num_pages;
    uint32_t num_trunk_qsa;
    uint32_t kv_page_bytes;
    uint32_t pk_page_bytes;
    uint32_t mtp_kv_bytes;
    uint32_t mtp_ring_stride;
    uint32_t payload_crc32;
    uint32_t flags;
};
static_assert(sizeof(SsdCheckpointHeader) == 96, "SsdCheckpointHeader must be 96 bytes");

bool atomic_replace_file(const std::filesystem::path& tmp_path, const std::filesystem::path& dst_path, std::string* err) {
#ifdef _WIN32
    const std::wstring wtmp = tmp_path.wstring();
    const std::wstring wdst = dst_path.wstring();
    if (!MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        if (err) *err = "MoveFileExW failed (winerr=" + std::to_string(GetLastError()) + ")";
        return false;
    }
    return true;
#else
    std::error_code ec;
    std::filesystem::rename(tmp_path, dst_path, ec);
    if (ec) {
        if (err) *err = "rename failed: " + ec.message();
        return false;
    }
    return true;
#endif
}

struct ScopedGpuTimer {
    bool enabled = false;
    cudaStream_t stream = nullptr;
    double* accum_ms = nullptr;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;

    ScopedGpuTimer(bool en, cudaStream_t st, double* acc) : enabled(en), stream(st), accum_ms(acc) {
        if (enabled) {
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            cudaEventRecord(ev0, stream);
        }
    }
    ~ScopedGpuTimer() {
        if (enabled) {
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            *accum_ms += static_cast<double>(ms);
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        }
    }
};

}  // namespace

Qwen4CudaRunner::~Qwen4CudaRunner() {
    shutdown();
}

bool Qwen4CudaRunner::ensure_fork_resources() {
    if (fork_ready_) return true;
    bool ok = (cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming) == cudaSuccess);
    for (int i = 0; i < kForkAux && ok; ++i) {
        ok = (cudaStreamCreate(&fork_stream_[i]) == cudaSuccess) &&
             (cudaEventCreateWithFlags(&join_ev_[i], cudaEventDisableTiming) == cudaSuccess);
    }
    if (!ok) {
        (void)cudaGetLastError();
        return false;   // handles made up to here are released in shutdown()
    }
    fork_ready_ = true;
    hc_inj_fork_.aux = fork_stream_[2];
    hc_inj_fork_.fork_ev = fork_ev_;
    hc_inj_fork_.join_ev = join_ev_[2];
    return true;
}

void Qwen4CudaRunner::invalidate_all_graphs() {
    invalidate_single_stream_graphs();
    for (int w = 0; w < kMaxSlots; ++w) {
        multi_plain_a_[w].reset();
        multi_plain_b_[w].reset();
        multi_mtp_draft_[w].reset();
        multi_mtp_draft_sampled_[w].reset();
        multi_verify_a_[w].reset();
        multi_verify_b_[w].reset();
        captured_multi_k_[w] = 0;
        captured_multi_sampled_k_[w] = 0;
    }
}

bool Qwen4CudaRunner::set_graph_fork(int mask) {
    if (stream_) cudaStreamSynchronize(stream_);
    invalidate_all_graphs();
    const int want = mask & kGraphForkDefault;
    int eff = want;
    if (eff && !ensure_fork_resources()) eff = 0;
    graph_fork_ = eff;
    return eff == want;
}

void Qwen4CudaRunner::invalidate_single_stream_graphs() {
    decode_graph_a_.reset();
    decode_graph_b_.reset();
    mtp_draft_graph_.reset();
    mtp_tree_p1_graph_.reset();
    for (int i = 0; i < 3; ++i) mtp_tree_p2_graphs_[i].reset();
    mtp_tree_p2_lin6_graph_.reset();
    mtp_tree_beam3_graph_.reset();
    mtp_adapt_p1_graph_.reset();
    mtp_adapt_beam2_graph_.reset();
    mtp_adapt_lin4_graph_.reset();
    mtp_adapt_lin5_graph_.reset();
    verify_graph_a_.reset();
    verify_graph_b_.reset();
    verify_tree_graph_a_.reset();
    verify_tree_graph_b_.reset();
    for (int i = 0; i < 3; ++i) {
        verify_adapt_a_[i].reset();
        verify_adapt_b_[i].reset();
    }
    captured_mtp_k_ = 0;
    captured_tree_t_ = 0;
    captured_single_slot_ = -1;
}

void Qwen4CudaRunner::shutdown() {
    invalidate_single_stream_graphs();
    for (int w = 0; w < kMaxSlots; ++w) {
        multi_plain_a_[w].reset();
        multi_plain_b_[w].reset();
        multi_mtp_draft_[w].reset();
        multi_mtp_draft_sampled_[w].reset();
        multi_verify_a_[w].reset();
        multi_verify_b_[w].reset();
        captured_multi_k_[w] = 0;
        captured_multi_sampled_k_[w] = 0;
    }
    if (stream_) {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    for (int i = 0; i < kForkAux; ++i) {
        if (fork_stream_[i]) { cudaStreamDestroy(fork_stream_[i]); fork_stream_[i] = nullptr; }
        if (join_ev_[i]) { cudaEventDestroy(join_ev_[i]); join_ev_[i] = nullptr; }
    }
    if (fork_ev_) { cudaEventDestroy(fork_ev_); fork_ev_ = nullptr; }
    fork_ready_ = false;
    graph_fork_ = 0;
    hc_inj_fork_ = HcInjectFork{};
    if (cublas_) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    if (prefill_slab_) {
        cudaFree(prefill_slab_);
        prefill_slab_ = nullptr;
    }
    if (scratch_slab_) {
        cudaFree(scratch_slab_);
        scratch_slab_ = nullptr;
    }
    if (state_slab_) {
        cudaFree(state_slab_);
        state_slab_ = nullptr;
    }
    if (h_draft_mirror_) {
        cudaFreeHost(h_draft_mirror_);
        h_draft_mirror_ = nullptr;
    }
    prefill_slab_bytes_ = 0;
    scratch_slab_bytes_ = 0;
    state_slab_bytes_ = 0;
    host_pages_.clear();
    for (int s = 0; s < kMaxSlots; ++s) {
        slots_[s].host_pages.clear();
        slots_[s].seq_pos = 0;
        slots_[s].mtp_seq_pos = 0;
        slots_[s].has_mtp_prev_streams = false;
    }
    if (ple_lookahead_.valid && ple_lookahead_.fut.valid()) ple_lookahead_.fut.wait();
    ple_lookahead_ = PleLookahead{};
    kv_pool_.shutdown();
    ple_reader_.close();
    weights_.unload();
    seq_pos_ = 0;
    max_slots_ = 1;
    active_slot_ = 0;
}

bool Qwen4CudaRunner::init(
    const std::string& model_dir,
    int kv_capacity_tokens,
    bool load_mtp,
    int max_chunk,
    std::string* err,
    int max_slots
) {
    shutdown();
    max_slots_ = std::max(1, std::min(kMaxSlots, max_slots));
    active_slot_ = 0;
    max_chunk_ = std::max(kMaxSpecT, max_chunk);

    if (!load_qwen4_config(model_dir, cfg_, err)) return false;

    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        if (err) *err = "cudaStreamCreate failed";
        return false;
    }
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        if (err) *err = "cublasCreate failed";
        shutdown();
        return false;
    }
    cublasSetMathMode(cublas_, CUBLAS_TENSOR_OP_MATH);

    // 1. Open Direct-NVMe PLE reader (0 MiB VRAM, 0 MiB RAM cache)
    const std::string ngram_path = (std::filesystem::path(model_dir) / "ngram_embedding.safetensors").string();
    if (!ple_reader_.open(ngram_path, cfg_.eos_token_id, err)) {
        shutdown();
        return false;
    }

    // 2. Load flat EXL3 GPU weight slab (Vision skipped = 0 MiB VRAM)
    if (!weights_.load(model_dir, cfg_, load_mtp, "", err)) {
        shutdown();
        return false;
    }

    // 3. Allocate full-VRAM k4v4 Paged KV pool (<= 15.50 GiB WDDM zero-spill budget!)
    //    kv_capacity_tokens <= 0 auto-sizes: 300,032 for 1-slot, 267,776 for 4-slot (~15.49 GiB VRAM).
    if (const char* e = std::getenv("QWEN4_PREFILL_WIDE")) {
        if (e[0] == '1') prefill_wide_ = true;
    }
    pf_cap_ = prefill_wide_ ? kPrefillChunkWide : kPrefillChunk;
    int eff_kv_tokens = kv_capacity_tokens;
    if (eff_kv_tokens <= 0) {
        eff_kv_tokens = 300032 - (max_slots_ - 1) * 10752;
        // The wide prefill slab needs 44.3 MiB more: give back 7,680 KV tokens so that VRAM does not grow (measured
        // at 4 slots: 15,492.4 -> 15,488.4 MiB). An explicit kv_capacity_tokens is not changed: VRAM grows by 44.3 MiB.
        if (prefill_wide_) eff_kv_tokens -= 7680;
    }
    if (!kv_pool_.init(cfg_, eff_kv_tokens, load_mtp && weights_.mtp().loaded, err, 4096)) {
        shutdown();
        return false;
    }
    mtp_ring_stride_ = std::max(64, kv_pool_.mtp_capacity_tokens() / max_slots_);

    const char* g_env = std::getenv("QWEN4_CUDA_GRAPH");
    use_cuda_graph_ = !(g_env && g_env[0] == '0');
    const char* s_env = std::getenv("QWEN4_SUFFIX_DRAFT");
    use_suffix_draft_ = !(s_env && s_env[0] == '0');
    // Parallel graph branches (bit mask, see fork_on). They do not change the output bits, so the default is on.
    // QWEN4_GRAPH_FORK=0 is the reference path: one chain of nodes.
    const char* gf_env = std::getenv("QWEN4_GRAPH_FORK");
    graph_fork_ = gf_env ? (std::atoi(gf_env) & kGraphForkDefault) : kGraphForkDefault;
    if (graph_fork_ && !ensure_fork_resources()) graph_fork_ = 0;
    // Early PLE read of the draft tokens (QWEN4_PLE_EARLY=0 is the reference path: all draft rows behind layer 0).
    const char* pe_env = std::getenv("QWEN4_PLE_EARLY");
    ple_early_read_ = !(pe_env && pe_env[0] == '0');
    if (ple_early_read_ && !h_draft_mirror_) {
        void* hp = nullptr;
        if (cudaMallocHost(&hp, kDraftMirrorInts * sizeof(int32_t)) == cudaSuccess) {
            h_draft_mirror_ = static_cast<int32_t*>(hp);
            for (int i = 0; i < kDraftMirrorInts; ++i) h_draft_mirror_[i] = -1;
        } else {
            (void)cudaGetLastError();
            ple_early_read_ = false;
        }
    }
    // Reference switches of the slot table (host bookkeeping only; kernel inputs are the same on both paths).
    const char* ls_env = std::getenv("QWEN4_SLOT_SYNC_LEGACY");
    legacy_slot_sync_ = (ls_env && ls_env[0] == '1');
    const char* lg_env = std::getenv("QWEN4_GRAPH_SLOT_LAZY");
    lazy_graph_slot_ = !(lg_env && lg_env[0] == '0');
    serving_counters_ = ServingCounters{};

    // 4. Allocate multi-slot recurrent states + reusable activation scratch slab
    if (!alloc_state_and_scratch(err)) {
        shutdown();
        return false;
    }

    // Upload tiny PLE head_bias [16, 128] FP16 (4 KiB)
    if (cudaMemcpy(ple_head_bias_, ple_reader_.head_bias_f16().data(),
                   ple_reader_.head_bias_f16().size() * sizeof(uint16_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        if (err) *err = "failed to upload PLE head_bias";
        shutdown();
        return false;
    }

    for (int s = max_slots_ - 1; s >= 0; --s) {
        reset_slot(s);
    }
    bind_slot(0);

    // Deterministic model + quantization + KV-layout fingerprint for SSD checkpoint validation.
    uint64_t fp = kFnv1aOffset;
    fp = fnv1a_pod(fp, cfg_.num_hidden_layers);
    fp = fnv1a_pod(fp, cfg_.hidden_size);
    fp = fnv1a_pod(fp, cfg_.vocab_size);
    fp = fnv1a_pod(fp, cfg_.num_attention_heads);
    fp = fnv1a_pod(fp, cfg_.num_key_value_heads);
    fp = fnv1a_pod(fp, cfg_.head_dim);
    fp = fnv1a_pod(fp, cfg_.indexer_head_dim);
    fp = fnv1a_pod(fp, cfg_.rope_theta);
    fp = fnv1a_pod(fp, cfg_.mtp_rope_theta);
    const uint64_t w_bytes = weights_.slab_bytes();
    const uint64_t ple_rows = ple_reader_.total_rows();
    const uint32_t n_trunk = static_cast<uint32_t>(kv_pool_.num_trunk_qsa_layers());
    const uint32_t kv_pb = static_cast<uint32_t>(kv_pool_.kv_page_bytes());
    const uint32_t pk_pb = static_cast<uint32_t>(kv_pool_.pk_page_bytes());
    const uint8_t mtp_on = weights_.mtp().loaded ? 1u : 0u;
    fp = fnv1a_pod(fp, w_bytes);
    fp = fnv1a_pod(fp, ple_rows);
    fp = fnv1a_pod(fp, n_trunk);
    fp = fnv1a_pod(fp, kv_pb);
    fp = fnv1a_pod(fp, pk_pb);
    fp = fnv1a_pod(fp, mtp_on);
    {
        std::vector<std::pair<std::string, uint64_t>> sf_entries;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(std::filesystem::path(model_dir), ec)) {
            if (!de.is_regular_file(ec)) continue;
            const auto ext = de.path().extension().string();
            if (ext == ".safetensors" || de.path().filename().string() == "config.json") {
                sf_entries.emplace_back(de.path().filename().string(), static_cast<uint64_t>(de.file_size(ec)));
            }
        }
        std::sort(sf_entries.begin(), sf_entries.end());
        for (const auto& [name, sz] : sf_entries) {
            fp = fnv1a_update(fp, name.data(), name.size());
            fp = fnv1a_pod(fp, sz);
        }
    }
    model_fingerprint_ = fp;
    return true;
}

bool Qwen4CudaRunner::alloc_state_and_scratch(std::string* err) {
    const int n_gdn = cfg_.num_linear_layers();
    const int n_qsa = kv_pool_.num_layers();
    max_pages_bt_ = kv_pool_.num_pages();

    // --- Contiguous multi-slot State slab (slot s at +s * slot_stride) ---
    size_t st_off = 0;
    auto st_alloc = [&](size_t bytes) -> size_t {
        st_off = align_up(st_off, 256);
        size_t cur = st_off;
        st_off += bytes;
        return cur;
    };

    const size_t n_slots = static_cast<size_t>(max_slots_);
    const size_t gdn_ssm_pool_off = st_alloc(n_slots * static_cast<size_t>(n_gdn) * 32ULL * 128ULL * 128ULL * sizeof(float));
    const size_t gdn_conv_pool_off = st_alloc(n_slots * static_cast<size_t>(n_gdn) * 8192ULL * 3ULL * sizeof(half));
    const size_t qsa_tail_pool_off = st_alloc(n_slots * static_cast<size_t>(n_qsa) * 4ULL * 128ULL * sizeof(half));
    const size_t ple_conv_pool_off = st_alloc(n_slots * 9ULL * 8192ULL * sizeof(half));
    const size_t ple_bias_off = st_alloc(16ULL * 128ULL * sizeof(half));
    const size_t bt_all_off = st_alloc(n_slots * static_cast<size_t>(max_pages_bt_) * sizeof(int32_t));
    const size_t mtp_prev_pool_off = st_alloc(n_slots * 8192ULL * sizeof(float));
    const size_t pos_off = st_alloc(sizeof(int32_t));
    const size_t mpos_off = st_alloc(sizeof(int32_t));
    const size_t mtok_off = st_alloc(static_cast<size_t>(kMaxSpecT) * sizeof(int32_t));
    const size_t vmask_off = st_alloc(static_cast<size_t>(maxout::SuffixDraftIndex::kVocabBlockWords) * sizeof(uint64_t));
    const size_t mmeta_off = st_alloc(sizeof(MultiSlotBatchMeta));
    const size_t glw_off = st_alloc(static_cast<size_t>(n_gdn) * sizeof(GdnLayerWeightEntry));
    const size_t qic_off = st_alloc(static_cast<size_t>(cfg_.num_full_layers()) * sizeof(QsaIdxCommitLayerEntry));
    state_slab_bytes_ = align_up(st_off, 4096);

    if (cudaMalloc(&state_slab_, state_slab_bytes_) != cudaSuccess) {
        if (err) *err = "cudaMalloc failed for state_slab";
        return false;
    }
    uint8_t* sb = static_cast<uint8_t*>(state_slab_);
    gdn_ssm_pool_ = reinterpret_cast<float*>(sb + gdn_ssm_pool_off);
    gdn_conv_pool_ = reinterpret_cast<half*>(sb + gdn_conv_pool_off);
    qsa_tail_pool_ = reinterpret_cast<half*>(sb + qsa_tail_pool_off);
    ple_conv_pool_ = reinterpret_cast<half*>(sb + ple_conv_pool_off);
    ple_head_bias_ = reinterpret_cast<half*>(sb + ple_bias_off);
    d_block_tables_all_ = reinterpret_cast<int32_t*>(sb + bt_all_off);
    d_mtp_prev_streams_pool_ = reinterpret_cast<float*>(sb + mtp_prev_pool_off);
    d_seq_pos_ = reinterpret_cast<int32_t*>(sb + pos_off);
    d_mtp_pos_ = reinterpret_cast<int32_t*>(sb + mpos_off);
    d_mtp_draft_tokens_ = reinterpret_cast<int32_t*>(sb + mtok_off);
    d_active_vocab_mask_ = reinterpret_cast<uint64_t*>(sb + vmask_off);
    d_multi_meta_ = reinterpret_cast<void*>(sb + mmeta_off);
    d_gdn_layer_weights_ = reinterpret_cast<void*>(sb + glw_off);
    d_qsa_idx_commit_entries_ = reinterpret_cast<void*>(sb + qic_off);

    gdn_ssm_.resize(static_cast<size_t>(n_gdn));
    gdn_conv_.resize(static_cast<size_t>(n_gdn));
    qsa_raw_k_tail_.resize(static_cast<size_t>(n_qsa));
    for (int i = 0; i < n_gdn; ++i) {
        gdn_ssm_[static_cast<size_t>(i)] = gdn_ssm_pool_ + static_cast<size_t>(i) * (32ULL * 128ULL * 128ULL);
        gdn_conv_[static_cast<size_t>(i)] = gdn_conv_pool_ + static_cast<size_t>(i) * (8192ULL * 3ULL);
    }
    for (int i = 0; i < n_qsa; ++i) {
        qsa_raw_k_tail_[static_cast<size_t>(i)] = qsa_tail_pool_ + static_cast<size_t>(i) * (4ULL * 128ULL);
    }
    ple_conv_state_ = ple_conv_pool_;
    d_block_table_ = d_block_tables_all_;
    d_mtp_prev_streams_ = d_mtp_prev_streams_pool_;

    // Populate GDN layer weight pointer table once (for multi-slot commit!)
    {
        std::vector<GdnLayerWeightEntry> glw(static_cast<size_t>(n_gdn));
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& lw = weights_.layers()[static_cast<size_t>(l)];
            if (!lw.is_linear) continue;
            glw[static_cast<size_t>(lw.gdn_idx)] = GdnLayerWeightEntry{lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr};
        }
        cudaMemcpy(d_gdn_layer_weights_, glw.data(), glw.size() * sizeof(GdnLayerWeightEntry), cudaMemcpyHostToDevice);
    }
    // Populate trunk QSA indexer commit pointer table once (for multi-slot sparse pk_pool commit!)
    {
        std::vector<QsaIdxCommitLayerEntry> qic(static_cast<size_t>(cfg_.num_full_layers()));
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& lw = weights_.layers()[static_cast<size_t>(l)];
            if (lw.is_linear) continue;
            qic[static_cast<size_t>(lw.qsa_idx)] = QsaIdxCommitLayerEntry{
                lw.qsa.index_k_norm.ptr,
                kv_pool_.pk_layer_ptr(lw.qsa_idx)
            };
        }
        cudaMemcpy(d_qsa_idx_commit_entries_, qic.data(), qic.size() * sizeof(QsaIdxCommitLayerEntry), cudaMemcpyHostToDevice);
    }

    // --- Activation scratch slab (compact for <= 15.52 GiB WDDM zero-spill budget!) ---
    const size_t C = static_cast<size_t>(max_chunk_);
    size_t sc_off = 0;
    auto sc_alloc = [&](size_t bytes) -> size_t {
        sc_off = align_up(sc_off, 256);
        size_t cur = sc_off;
        sc_off += bytes;
        return cur;
    };

    size_t o_tok = sc_alloc(C * sizeof(int32_t));
    size_t o_arg = sc_alloc(sizeof(int32_t));
    size_t o_str = sc_alloc(C * 8192ULL * sizeof(float));
    size_t o_emb = sc_alloc(C * 2048ULL * sizeof(half));
    size_t o_mix = sc_alloc(C * 2048ULL * sizeof(half));
    size_t o_br  = sc_alloc(C * 2048ULL * sizeof(half));
    size_t o_pst = sc_alloc(C * 4ULL * sizeof(float));
    size_t o_hcn = sc_alloc(C * 8192ULL * sizeof(half));
    size_t o_hcl = sc_alloc(C * 256ULL * sizeof(half));
    size_t o_hcu = sc_alloc(C * 8192ULL * sizeof(half));
    size_t o_hci = sc_alloc(C * 16ULL * sizeof(float));

    size_t o_xh  = sc_alloc(std::max(C * 8192ULL, 2ULL * static_cast<size_t>(kMaxSpecT) * 8ULL * 2048ULL) * sizeof(half));
    // d_exl3_yh_, d_idx_scores_, and d_logits_ alias disjoint slices of 28 MiB d_pf_union_ (saves 9.2 MiB VRAM!)
    size_t o_wr  = sc_alloc(4096ULL * 128ULL * sizeof(half));   // 1 MiB (128-col ref slices for K<=4096)

    size_t o_qkv = sc_alloc(C * 8192ULL * sizeof(half));
    size_t o_qkc = sc_alloc(C * 8192ULL * sizeof(half));
    size_t o_z   = sc_alloc(C * 4096ULL * sizeof(half));
    size_t o_ga  = sc_alloc(C * 32ULL * sizeof(half));
    size_t o_gb  = sc_alloc(C * 32ULL * sizeof(half));
    size_t o_q   = sc_alloc(C * 4096ULL * sizeof(half));
    size_t o_qg  = sc_alloc(C * 4096ULL * sizeof(half));
    size_t o_k   = sc_alloc(C * 512ULL * sizeof(half));
    size_t o_v   = sc_alloc(C * 512ULL * sizeof(half));
    size_t o_iqk = sc_alloc(C * 640ULL * sizeof(half));
    size_t o_iq  = sc_alloc(C * 512ULL * sizeof(half));
    size_t o_sb  = sc_alloc(C * 512ULL * sizeof(int32_t));

    size_t o_pp  = sc_alloc(C * 16ULL * 65ULL * sizeof(uint16_t));
    size_t o_ph  = sc_alloc(C * 16ULL * sizeof(uint8_t));
    size_t o_pi  = sc_alloc(C * 16ULL * sizeof(int32_t));
    size_t o_pu  = sc_alloc(C * 16ULL * 128ULL * sizeof(half));
    size_t o_pe  = sc_alloc(C * 2048ULL * sizeof(half));
    size_t o_pk  = sc_alloc(C * 8192ULL * sizeof(half));
    size_t o_pv  = sc_alloc(C * 2048ULL * sizeof(half));
    size_t o_pgv = sc_alloc(C * 8192ULL * sizeof(half));
    size_t o_pnc = sc_alloc(C * 8192ULL * sizeof(half));

    size_t o_rl  = sc_alloc(4ULL * C * 256ULL * sizeof(float));
    size_t o_ti  = sc_alloc(C * 8ULL * sizeof(int32_t));
    size_t o_tw  = sc_alloc(C * 8ULL * sizeof(float));
    size_t o_mm  = sc_alloc(std::max<size_t>(C, static_cast<size_t>(kMaxSpecT)) * 8ULL * 512ULL * sizeof(half));
    size_t o_sg  = sc_alloc(C * 512ULL * sizeof(half));
    size_t o_su  = sc_alloc(C * 512ULL * sizeof(half));
    size_t o_so  = sc_alloc(C * 2048ULL * sizeof(half));
    size_t o_sgt = sc_alloc(C * sizeof(half));

    // Compact MTP + Speculative Verify-K buffers (supports up to K=12 -> T=13; GDN save buffers aliased in d_pf_streams_!)
    size_t o_cws = sc_alloc(2ULL << 20);  // dedicated 2 MiB cuBLAS workspace (zero aliasing with o_wr!)
    size_t o_ms  = sc_alloc(static_cast<size_t>(kMaxSpecT) * 8192ULL * sizeof(float));
    size_t o_mhn = sc_alloc(static_cast<size_t>(kMaxSpecT) * 8192ULL * sizeof(half));
    size_t o_mph = sc_alloc(static_cast<size_t>(kMaxSpecT) * 8192ULL * sizeof(half));
    size_t o_mpe = sc_alloc(static_cast<size_t>(kMaxSpecT) * 2048ULL * sizeof(half));
    size_t o_mbt = sc_alloc(1024ULL * sizeof(int32_t));
    size_t o_sga = sc_alloc(static_cast<size_t>(n_gdn) * kMaxSpecT * 32ULL * sizeof(half));
    size_t o_sgb = sc_alloc(static_cast<size_t>(n_gdn) * kMaxSpecT * 32ULL * sizeof(half));
    size_t o_spg = sc_alloc(static_cast<size_t>(kMaxSpecT) * 8192ULL * sizeof(half));
    size_t o_spn = sc_alloc(static_cast<size_t>(kMaxSpecT) * 8192ULL * sizeof(half));
    size_t o_sqt = sc_alloc(static_cast<size_t>(n_qsa) * 4ULL * 128ULL * sizeof(half));
    size_t o_sqik = sc_alloc(static_cast<size_t>(cfg_.num_full_layers()) * kMaxSpecT * 128ULL * sizeof(half));
    size_t o_sa  = sc_alloc(static_cast<size_t>(kMaxSpecT) * sizeof(int32_t));
    size_t o_mu  = sc_alloc(2304ULL * sizeof(int32_t));
    size_t o_gce = sc_alloc(static_cast<size_t>(n_gdn) * sizeof(GdnCommitLayerEntry));
    size_t o_stm = sc_alloc(sizeof(SpecTreeMeta));
    size_t o_mbm = sc_alloc(sizeof(MtpBeamMeta));
    size_t o_qce = sc_alloc(static_cast<size_t>(n_qsa) * sizeof(QsaCompactLayerEntry));
    size_t o_wn  = sc_alloc(16ULL * sizeof(int8_t));
    size_t o_mt2 = sc_alloc(static_cast<size_t>(kMaxSpecT) * sizeof(int32_t));
    size_t o_mmg = sc_alloc(static_cast<size_t>(kMaxSpecT) * sizeof(float));
    size_t o_mp2 = sc_alloc(16ULL * sizeof(int32_t));

    scratch_slab_bytes_ = align_up(sc_off, 4096);
    if (cudaMalloc(&scratch_slab_, scratch_slab_bytes_) != cudaSuccess) {
        if (err) {
            std::ostringstream oss;
            oss << "cudaMalloc(" << (scratch_slab_bytes_ / (1024.0 * 1024.0)) << " MiB) failed for scratch_slab";
            *err = oss.str();
        }
        return false;
    }

    // --- Compact phase-aliased prefill slab (C=1024 MoE + 28 MiB union for 512-GDN & 1024-HC/Shared!) ---
    size_t pf_off = 0;
    auto pf_alloc = [&](size_t bytes) -> size_t {
        pf_off = align_up(pf_off, 256);
        size_t cur = pf_off;
        pf_off += bytes;
        return cur;
    };
    // Wide prefill: streams, mixed, branch, post and top-8 hold 2,048 rows; the router logits stay 1,024 rows (sliced);
    // the MoE metadata grows to 272 KiB and the union to 32 MiB (wide MoE layout, 2 x 16 MiB).
    const size_t PC = static_cast<size_t>(pf_cap_);
    size_t p_tok   = pf_alloc(PC * sizeof(int32_t));
    size_t p_str   = pf_alloc(PC * 8192ULL * sizeof(float));
    size_t p_mix   = pf_alloc(PC * 2048ULL * sizeof(half));
    size_t p_br    = pf_alloc(PC * 2048ULL * sizeof(half));
    size_t p_pst   = pf_alloc(PC * 4ULL * sizeof(float));
    size_t p_rl    = pf_alloc(static_cast<size_t>(kPrefillChunk) * 256ULL * sizeof(float));
    size_t p_ti    = pf_alloc(PC * 8ULL * sizeof(int32_t));
    size_t p_tw    = pf_alloc(PC * 8ULL * sizeof(float));
    size_t p_mmeta = pf_alloc((prefill_wide_ ? 272ULL : 192ULL) << 10);
    size_t p_union = pf_alloc((prefill_wide_ ? 32ULL : 28ULL) << 20);
    prefill_slab_bytes_ = align_up(pf_off, 4096);
    if (cudaMalloc(&prefill_slab_, prefill_slab_bytes_) != cudaSuccess) {
        if (err) {
            std::ostringstream oss;
            oss << "cudaMalloc(" << (prefill_slab_bytes_ / (1024.0 * 1024.0)) << " MiB) failed for prefill_slab";
            *err = oss.str();
        }
        return false;
    }
    uint8_t* pb = static_cast<uint8_t*>(prefill_slab_);
    d_pf_token_ids_     = reinterpret_cast<int32_t*>(pb + p_tok);
    d_pf_streams_       = reinterpret_cast<float*>(pb + p_str);
    d_pf_mixed_         = reinterpret_cast<half*>(pb + p_mix);
    d_pf_branch_        = reinterpret_cast<half*>(pb + p_br);
    d_pf_post_          = reinterpret_cast<float*>(pb + p_pst);
    d_pf_router_logits_ = reinterpret_cast<float*>(pb + p_rl);
    d_pf_top8_ids_      = reinterpret_cast<int32_t*>(pb + p_ti);
    d_pf_top8_w_        = reinterpret_cast<float*>(pb + p_tw);
    d_pf_moe_meta_      = reinterpret_cast<void*>(pb + p_mmeta);
    d_pf_union_         = pb + p_union;

    uint8_t* x = static_cast<uint8_t*>(scratch_slab_);
    d_token_ids_ = reinterpret_cast<int32_t*>(x + o_tok);
    d_argmax_out_ = reinterpret_cast<int32_t*>(x + o_arg);
    d_streams_ = reinterpret_cast<float*>(x + o_str);
    d_emb_ = reinterpret_cast<half*>(x + o_emb);
    d_mixed_ = reinterpret_cast<half*>(x + o_mix);
    d_branch_ = reinterpret_cast<half*>(x + o_br);
    d_post_ = reinterpret_cast<float*>(x + o_pst);
    d_hc_normed_ = reinterpret_cast<half*>(x + o_hcn);
    d_hc_low_ = reinterpret_cast<half*>(x + o_hcl);
    d_hc_up_ = reinterpret_cast<half*>(x + o_hcu);
    d_hc_inj_ = reinterpret_cast<half*>(x + o_hci);

    d_exl3_xh_ = reinterpret_cast<half*>(x + o_xh);
    // Disjoint slices inside 28 MiB d_pf_union_ (100% dead during decode/verify/MTP and post-loop logits!):
    // During layers 0..39, d_idx_scores_ spans [8..28M) = 20 MiB (fits M=16 x 75,008 blocks = 4.80 MiB).
    // After layer 39, d_logits_ spans [12..20M) and d_target_probs_ spans [0..12M) (fits W=4 x 248,320 = 3.79 MiB).
    d_exl3_yh_ = reinterpret_cast<half*>(d_pf_union_ + (0ULL << 20));       // [0..8M)
    d_idx_scores_ = reinterpret_cast<float*>(d_pf_union_ + (8ULL << 20));   // [8..28M) during QSA
    d_logits_ = reinterpret_cast<half*>(d_pf_union_ + (12ULL << 20));       // [12..20M) after L39
    idx_score_stride_ = std::max(1, (kv_pool_.capacity_tokens() + 3) >> 2);
    d_exl3_w_recon_ = reinterpret_cast<half*>(x + o_wr);
    // Scratch of the auxiliary fork branches: [24..28M) of d_pf_union_ (no new VRAM). In decode this union holds
    // d_exl3_yh_ [0..8M), the index scores from 8M, and behind the last layer d_logits_ [12..20M) and
    // d_target_probs_ [0..12M). The index-score kernels and the kernels behind the last layer never run while a
    // branch is open (each branch is joined inside its emit helper), so the lifetimes do not overlap; prefill uses
    // the whole union and never runs beside a branch.
    for (int i = 0; i < kForkAux; ++i) {
        uint8_t* b = d_pf_union_ + (24ULL << 20) + static_cast<size_t>(i) * ((1ULL << 20) + (128ULL << 10));
        d_fork_xh_[i] = reinterpret_cast<half*>(b);                    // 128 KiB = kMaxSpecT x 4096 FP16
        d_fork_yh_[i] = reinterpret_cast<half*>(b + (128ULL << 10));   // 1 MiB (split-K sums need 512 KiB at most)
    }

    d_qkv_ = reinterpret_cast<half*>(x + o_qkv);
    d_qkv_conv_ = reinterpret_cast<half*>(x + o_qkc);
    d_z_ = reinterpret_cast<half*>(x + o_z);
    d_gdn_a_ = reinterpret_cast<half*>(x + o_ga);
    d_gdn_b_ = reinterpret_cast<half*>(x + o_gb);
    d_q_ = reinterpret_cast<half*>(x + o_q);
    d_q_gate_ = reinterpret_cast<half*>(x + o_qg);
    d_k_ = reinterpret_cast<half*>(x + o_k);
    d_v_ = reinterpret_cast<half*>(x + o_v);
    d_idx_qk_ = reinterpret_cast<half*>(x + o_iqk);
    d_idx_q_ = reinterpret_cast<half*>(x + o_iq);
    d_sel_blocks_ = reinterpret_cast<int32_t*>(x + o_sb);

    d_ple_packed_ = reinterpret_cast<uint16_t*>(x + o_pp);
    d_ple_uheads_ = reinterpret_cast<uint8_t*>(x + o_ph);
    d_ple_inv_ = reinterpret_cast<int32_t*>(x + o_pi);
    d_ple_urows_ = reinterpret_cast<half*>(x + o_pu);
    d_ple_emb_ = reinterpret_cast<half*>(x + o_pe);
    d_ple_keys_ = reinterpret_cast<half*>(x + o_pk);
    d_ple_vals_ = reinterpret_cast<half*>(x + o_pv);
    d_ple_gval_ = reinterpret_cast<half*>(x + o_pgv);
    d_ple_nconv_ = reinterpret_cast<half*>(x + o_pnc);

    d_router_logits_ = reinterpret_cast<float*>(x + o_rl);
    d_top8_ids_ = reinterpret_cast<int32_t*>(x + o_ti);
    d_top8_w_ = reinterpret_cast<float*>(x + o_tw);
    d_moe_mid_ = reinterpret_cast<half*>(x + o_mm);
    d_shared_g_ = reinterpret_cast<half*>(x + o_sg);
    d_shared_u_ = reinterpret_cast<half*>(x + o_su);
    d_shared_out_ = reinterpret_cast<half*>(x + o_so);
    d_shared_gate_ = reinterpret_cast<half*>(x + o_sgt);

    // d_mtp_prev_streams_ lives in state_slab_ (per-slot pool!); d_mtp_bt_base_ holds full 256-page MTP ring
    d_mtp_streams_ = reinterpret_cast<float*>(x + o_ms);
    d_mtp_hid_norm_ = reinterpret_cast<half*>(x + o_mhn);
    d_mtp_proj_h_ = reinterpret_cast<half*>(x + o_mph);
    d_mtp_proj_e_ = reinterpret_cast<half*>(x + o_mpe);
    d_mtp_bt_base_ = reinterpret_cast<int32_t*>(x + o_mbt);
    d_mtp_bt_ = d_mtp_bt_base_;
    // Alias speculative GDN qkv/conv buffers (2 x 7.50 MiB for kMaxSpecT=16) into 32 MiB d_pf_streams_ [1..16.5 MiB)!
    d_spec_gdn_qkv_ = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(d_pf_streams_) + (1ULL << 20));
    d_spec_gdn_conv_ = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(d_pf_streams_) + (9ULL << 20));
    d_spec_gdn_a_ = reinterpret_cast<half*>(x + o_sga);
    d_spec_gdn_b_ = reinterpret_cast<half*>(x + o_sgb);
    d_spec_ple_gval_ = reinterpret_cast<half*>(x + o_spg);
    d_spec_ple_nconv_ = reinterpret_cast<half*>(x + o_spn);
    d_spec_qsa_tail_bak_ = reinterpret_cast<half*>(x + o_sqt);
    d_spec_qsa_idx_k_ = reinterpret_cast<half*>(x + o_sqik);
    d_spec_argmax_ = reinterpret_cast<int32_t*>(x + o_sa);
    d_moe_u_buf_ = reinterpret_cast<int32_t*>(x + o_mu);
    d_gdn_commit_entries_ = reinterpret_cast<void*>(x + o_gce);
    d_spec_tree_meta_ = reinterpret_cast<void*>(x + o_stm);
    d_mtp_beam_meta_ = reinterpret_cast<void*>(x + o_mbm);
    d_qsa_compact_entries_ = reinterpret_cast<void*>(x + o_qce);
    d_win_nodes_ = reinterpret_cast<int8_t*>(x + o_wn);
    d_mtp_top2_tokens_ = reinterpret_cast<int32_t*>(x + o_mt2);
    d_mtp_margins_ = reinterpret_cast<float*>(x + o_mmg);
    d_mtp_p2_tokens_ = reinterpret_cast<int32_t*>(x + o_mp2);

    // Wave S4: Zero-extra-VRAM aliased buffers for GPU stochastic speculative rejection sampling!
    // d_pf_streams_ [1..16.5 MiB) holds d_spec_gdn_qkv_/conv_; [512 KiB..1 MiB) and [17..32 MiB) are 100% disjoint!
    {
        uint8_t* pfs_b = reinterpret_cast<uint8_t*>(d_pf_streams_);
        d_draft_probs_        = reinterpret_cast<float*>(pfs_b + (17ULL << 20));
        d_target_probs_       = reinterpret_cast<float*>(d_pf_union_ + (0ULL << 20));
        d_sample_meta_        = reinterpret_cast<void*>(pfs_b + (512ULL << 10));
        d_sample_pen_ids_     = reinterpret_cast<int32_t*>(pfs_b + (528ULL << 10));
        d_sample_pen_counts_  = reinterpret_cast<int32_t*>(pfs_b + (592ULL << 10));
        d_sample_out_emitted_ = reinterpret_cast<int32_t*>(pfs_b + (656ULL << 10));
        d_sample_out_nacc_    = reinterpret_cast<int32_t*>(pfs_b + (660ULL << 10));
    }

    // Populate single-launch multi-layer QSA KV compaction table once (160 B)!
    {
        std::vector<QsaCompactLayerEntry> qentries;
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& lw = weights_.layers()[static_cast<size_t>(l)];
            if (lw.is_linear) continue;
            qentries.push_back(QsaCompactLayerEntry{
                kv_pool_.k_layer_ptr(lw.qsa_idx),
                kv_pool_.v_layer_ptr(lw.qsa_idx)
            });
        }
        cudaMemcpy(d_qsa_compact_entries_, qentries.data(),
                   qentries.size() * sizeof(QsaCompactLayerEntry), cudaMemcpyHostToDevice);
    }

    // Populate single-launch multi-layer GDN commit table once!
    {
        std::vector<GdnCommitLayerEntry> entries(static_cast<size_t>(n_gdn));
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& lw = weights_.layers()[static_cast<size_t>(l)];
            if (!lw.is_linear) continue;
            const int g = lw.gdn_idx;
            const size_t g_off_qkv = static_cast<size_t>(g) * kMaxSpecT * 8192ULL + 8192ULL;
            const size_t g_off_ab  = static_cast<size_t>(g) * kMaxSpecT * 32ULL + 32ULL;
            entries[static_cast<size_t>(g)] = GdnCommitLayerEntry{
                lw.gdn.conv1d.ptr,
                lw.gdn.A_log.ptr,
                lw.gdn.dt_bias.ptr,
                gdn_conv_[static_cast<size_t>(g)],
                gdn_ssm_[static_cast<size_t>(g)],
                d_spec_gdn_qkv_ + g_off_qkv,
                d_spec_gdn_conv_ + g_off_qkv,
                d_spec_gdn_a_ + g_off_ab,
                d_spec_gdn_b_ + g_off_ab
            };
        }
        cudaMemcpy(d_gdn_commit_entries_, entries.data(),
                   entries.size() * sizeof(GdnCommitLayerEntry), cudaMemcpyHostToDevice);
    }

    // Initialize identity page table [0..mtp_num_pages-1] for MTP sliding KV ring buffer
    {
        int np = std::min(1024, std::max(1, kv_pool_.mtp_num_pages()));
        std::vector<int32_t> id_bt(static_cast<size_t>(np));
        for (int i = 0; i < np; ++i) id_bt[static_cast<size_t>(i)] = i;
        cudaMemcpy(d_mtp_bt_base_, id_bt.data(), static_cast<size_t>(np) * sizeof(int32_t), cudaMemcpyHostToDevice);
    }
    // Bind cuBLAS workspace to dedicated 2 MiB buffer (prevents hidden 32-64 MiB cuBLAS cudaMalloc & zero aliasing!)
    cublasSetWorkspace(cublas_, x + o_cws, 2ULL << 20);
    return true;
}

void Qwen4CudaRunner::sync_active_slot_to_table() {
    if (active_slot_ < 0 || active_slot_ >= max_slots_) return;
    auto& st = slots_[active_slot_];
    st.seq_pos = seq_pos_;
    st.mtp_seq_pos = mtp_seq_pos_;
    st.has_mtp_prev_streams = has_mtp_prev_streams_;
    st.ple_token_hist[0] = ple_token_hist_[0];
    st.ple_token_hist[1] = ple_token_hist_[1];
    st.host_pages = host_pages_;
    if (legacy_slot_sync_) {
        st.suffix_idx = suffix_idx_legacy_;
        serving_counters_.suffix_sync_copies += 1;
    }
}

void Qwen4CudaRunner::sync_table_to_active_slot() {
    if (active_slot_ < 0 || active_slot_ >= max_slots_) return;
    const auto& st = slots_[active_slot_];
    seq_pos_ = st.seq_pos;
    mtp_seq_pos_ = st.mtp_seq_pos;
    has_mtp_prev_streams_ = st.has_mtp_prev_streams;
    ple_token_hist_[0] = st.ple_token_hist[0];
    ple_token_hist_[1] = st.ple_token_hist[1];
    host_pages_ = st.host_pages;
    if (legacy_slot_sync_) {
        suffix_idx_legacy_ = st.suffix_idx;
        serving_counters_.suffix_sync_copies += 1;
    }
}

// The draft graphs copy the tokens of each draft step to pinned host memory (h_draft_mirror_). The host reads the
// mirror while the graph runs and starts the PLE read of a draft token before the draft is complete.
void Qwen4CudaRunner::emit_draft_mirror_copy(const int32_t* d_tokens, int first, int count, int mirror_base) {
    if (!ple_early_read_ || !h_draft_mirror_ || first < 0 || mirror_base + first + count > kDraftMirrorInts) return;
    cudaMemcpyAsync(h_draft_mirror_ + mirror_base + first, d_tokens + first,
                    static_cast<size_t>(count) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
}

void Qwen4CudaRunner::reset_draft_mirror(int first, int count) {
    if (!h_draft_mirror_) return;
    for (int i = first; i < first + count && i < kDraftMirrorInts; ++i) h_draft_mirror_[i] = -1;
}

bool Qwen4CudaRunner::draft_mirror_ready(int first, int count) const {
    if (!h_draft_mirror_ || first < 0 || first + count > kDraftMirrorInts) return false;
    const volatile int32_t* m = h_draft_mirror_;
    for (int i = first; i < first + count; ++i) {
        if (m[i] < 0) return false;
    }
    return true;
}

// Spins until the tokens [first, first + count) are in the mirror. Returns false when the stream has no work
// left and the tokens did not arrive (the caller then uses the normal copy after the stream sync).
bool Qwen4CudaRunner::wait_draft_mirror(int first, int count) {
    for (uint32_t spin = 0;; ++spin) {
        if (draft_mirror_ready(first, count)) return true;
        if ((spin & 255u) == 255u) {
            // Stream idle: the tokens are there or they do not come. A stream error (device lost, launch failure)
            // also ends the wait; the caller then takes the normal copy after the stream sync, which reports it.
            const cudaError_t q = cudaStreamQuery(stream_);
            if (q != cudaErrorNotReady) return q == cudaSuccess && draft_mirror_ready(first, count);
        }
        cpu_relax();
    }
}

bool Qwen4CudaRunner::bind_slot(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots_) return false;
    if (slot_id != active_slot_) {
        sync_active_slot_to_table();
        active_slot_ = slot_id;
        sync_table_to_active_slot();
    }
    const int n_gdn = cfg_.num_linear_layers();
    const int n_qsa = kv_pool_.num_layers();
    const size_t s = static_cast<size_t>(active_slot_);
    for (int i = 0; i < n_gdn; ++i) {
        gdn_ssm_[static_cast<size_t>(i)] =
            gdn_ssm_pool_ + (s * static_cast<size_t>(n_gdn) + static_cast<size_t>(i)) * (32ULL * 128ULL * 128ULL);
        gdn_conv_[static_cast<size_t>(i)] =
            gdn_conv_pool_ + (s * static_cast<size_t>(n_gdn) + static_cast<size_t>(i)) * (8192ULL * 3ULL);
    }
    for (int i = 0; i < n_qsa; ++i) {
        qsa_raw_k_tail_[static_cast<size_t>(i)] =
            qsa_tail_pool_ + (s * static_cast<size_t>(n_qsa) + static_cast<size_t>(i)) * (4ULL * 128ULL);
    }
    ple_conv_state_ = ple_conv_pool_ + s * (9ULL * 8192ULL);
    d_block_table_ = d_block_tables_all_ + s * static_cast<size_t>(max_pages_bt_);
    d_mtp_prev_streams_ = d_mtp_prev_streams_pool_ + s * 8192ULL;
    d_mtp_bt_ = d_mtp_bt_base_ + s * static_cast<size_t>(mtp_ring_stride_ / 16);

    if (!lazy_graph_slot_) claim_single_stream_graphs();

    // Keep single-stream GDN commit table pointed at active_slot_!
    if (state_slab_ && d_gdn_commit_entries_) {
        std::vector<GdnCommitLayerEntry> entries(static_cast<size_t>(n_gdn));
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& lw = weights_.layers()[static_cast<size_t>(l)];
            if (!lw.is_linear) continue;
            const int g = lw.gdn_idx;
            const size_t g_off_qkv = static_cast<size_t>(g) * kMaxSpecT * 8192ULL + 8192ULL;
            const size_t g_off_ab  = static_cast<size_t>(g) * kMaxSpecT * 32ULL + 32ULL;
            entries[static_cast<size_t>(g)] = GdnCommitLayerEntry{
                lw.gdn.conv1d.ptr,
                lw.gdn.A_log.ptr,
                lw.gdn.dt_bias.ptr,
                gdn_conv_[static_cast<size_t>(g)],
                gdn_ssm_[static_cast<size_t>(g)],
                d_spec_gdn_qkv_ + g_off_qkv,
                d_spec_gdn_conv_ + g_off_qkv,
                d_spec_gdn_a_ + g_off_ab,
                d_spec_gdn_b_ + g_off_ab
            };
        }
        cudaMemcpyAsync(d_gdn_commit_entries_, entries.data(),
                        entries.size() * sizeof(GdnCommitLayerEntry), cudaMemcpyHostToDevice, stream_);
    }
    return true;
}

void Qwen4CudaRunner::claim_single_stream_graphs() {
    if (captured_single_slot_ != -1 && captured_single_slot_ != active_slot_) {
        invalidate_single_stream_graphs();
        serving_counters_.single_graph_invalidations += 1;
    }
    captured_single_slot_ = active_slot_;
}

void Qwen4CudaRunner::reset_slot(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots_) return;
    const int prev_slot = active_slot_;
    bind_slot(slot_id);
    reset_sequence();
    sync_active_slot_to_table();
    if (prev_slot != slot_id && prev_slot >= 0 && prev_slot < max_slots_) {
        bind_slot(prev_slot);
    }
}

int Qwen4CudaRunner::slot_seq_pos(int slot_id) const {
    if (slot_id < 0 || slot_id >= max_slots_) return 0;
    if (slot_id == active_slot_) return seq_pos_;
    return slots_[slot_id].seq_pos;
}

int Qwen4CudaRunner::slot_mtp_seq_pos(int slot_id) const {
    if (slot_id < 0 || slot_id >= max_slots_) return 0;
    if (slot_id == active_slot_) return mtp_seq_pos_;
    return slots_[slot_id].mtp_seq_pos;
}

void Qwen4CudaRunner::seed_slot_suffix(int slot_id, const int32_t* tokens, int count) {
    if (slot_id < 0 || slot_id >= max_slots_ || !tokens || count <= 0) return;
    if (legacy_slot_sync_ && slot_id == active_slot_) {
        suffix_idx_legacy_.append_tokens(tokens, count);
        slots_[slot_id].suffix_idx = suffix_idx_legacy_;
        serving_counters_.suffix_sync_copies += 1;
    } else {
        slots_[slot_id].suffix_idx.append_tokens(tokens, count);
    }
}

void Qwen4CudaRunner::reset_sequence() {
    if (!host_pages_.empty()) {
        kv_pool_.release_pages(host_pages_);
        host_pages_.clear();
    }
    seq_pos_ = 0;
    mtp_seq_pos_ = 0;
    has_mtp_prev_streams_ = false;
    active_suffix().reset();
    ple_token_hist_[0] = cfg_.eos_token_id;
    ple_token_hist_[1] = cfg_.eos_token_id;
    if (state_slab_) {
        if (const char* env_mb = std::getenv("QWEN4_MTP_CORE_BLOCKS")) {
            int nb = std::atoi(env_mb);
            if (nb >= 64) active_suffix().set_default_core_blocks(nb);
        }
        cudaMemcpyAsync(d_active_vocab_mask_, active_suffix().active_vocab_blocks(),
                        static_cast<size_t>(maxout::SuffixDraftIndex::kVocabBlockWords) * sizeof(uint64_t),
                        cudaMemcpyHostToDevice, stream_);
        // Zero recurrent states while keeping ple_head_bias intact
        for (float* p : gdn_ssm_) cudaMemsetAsync(p, 0, 32ULL * 128ULL * 128ULL * sizeof(float), stream_);
        for (half* p : gdn_conv_) cudaMemsetAsync(p, 0, 8192ULL * 3ULL * sizeof(half), stream_);
        for (half* p : qsa_raw_k_tail_) cudaMemsetAsync(p, 0, 4ULL * 128ULL * sizeof(half), stream_);
        cudaMemsetAsync(ple_conv_state_, 0, 9ULL * 8192ULL * sizeof(half), stream_);
        cudaStreamSynchronize(stream_);
    }
    sync_active_slot_to_table();
}

bool Qwen4CudaRunner::ensure_pages_for_slot(int slot_id, int target_len, std::string* err) {
    if (slot_id < 0 || slot_id >= max_slots_) return false;
    if (slot_id == active_slot_) {
        slots_[slot_id].host_pages = host_pages_;
        slots_[slot_id].seq_pos = seq_pos_;
    }
    std::vector<int32_t>& pages = slots_[slot_id].host_pages;
    const int cur_pos = slots_[slot_id].seq_pos;
    int32_t* bt_dev = d_block_tables_all_ + static_cast<size_t>(slot_id) * static_cast<size_t>(max_pages_bt_);

    // CoW safety: if writing into a shared partial last page (cur_pos % 16 != 0 && ref_count > 1), split it first!
    if (!pages.empty() && (cur_pos % Qwen4CudaKvPool::kPageTokens) != 0) {
        const int32_t last_pg = pages.back();
        if (kv_pool_.ref_count(last_pg) > 1) {
            std::vector<int32_t> fresh;
            if (!kv_pool_.alloc_pages(1, fresh)) {
                if (err) *err = "KV pool exhausted during CoW last-page split";
                return false;
            }
            if (!kv_pool_.copy_page_async(fresh[0], last_pg, stream_, err)) {
                kv_pool_.release_pages(fresh);
                return false;
            }
            std::vector<int32_t> rel = {last_pg};
            kv_pool_.release_pages(rel);
            pages.back() = fresh[0];
            cudaMemcpyAsync(bt_dev + (pages.size() - 1), &pages.back(), sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        }
    }

    const int need_pages = (target_len + Qwen4CudaKvPool::kPageTokens - 1) / Qwen4CudaKvPool::kPageTokens;
    if (need_pages > static_cast<int>(pages.size())) {
        const int add = need_pages - static_cast<int>(pages.size());
        const size_t prev_sz = pages.size();
        if (!kv_pool_.alloc_pages(add, pages)) {
            if (err) *err = "KV pool exhausted at " + std::to_string(target_len) + " tokens";
            return false;
        }
        cudaMemcpyAsync(
            bt_dev + prev_sz,
            pages.data() + prev_sz,
            static_cast<size_t>(add) * sizeof(int32_t),
            cudaMemcpyHostToDevice,
            stream_
        );
    }
    if (slot_id == active_slot_) {
        host_pages_ = pages;
    }
    return true;
}

bool Qwen4CudaRunner::ensure_pages_for(int target_len, std::string* err) {
    return ensure_pages_for_slot(active_slot_, target_len, err);
}

bool Qwen4CudaRunner::debug_dump_layers(const int32_t* tokens, int T, std::string* err) {
    reset_sequence();
    if (!ensure_pages_for(T, err)) return false;

    auto dump_f32 = [&](const char* tag, const float* d_ptr, int n) {
        std::vector<float> h(static_cast<size_t>(n));
        cudaStreamSynchronize(stream_);
        cudaMemcpy(h.data(), d_ptr, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost);
        double sq = 0.0;
        float mx = 0.0f;
        for (float v : h) { sq += static_cast<double>(v) * v; mx = std::max(mx, std::fabs(v)); }
        std::printf("[DBG %-14s] rms=%.5f max=%.4f first4=[%.5f, %.5f, %.5f, %.5f]\n",
                    tag, std::sqrt(sq / n), mx, h[0], h[1], h[2], h[3]);
    };
    auto dump_f16 = [&](const char* tag, const half* d_ptr, int n) {
        std::vector<half> h(static_cast<size_t>(n));
        cudaStreamSynchronize(stream_);
        cudaMemcpy(h.data(), d_ptr, static_cast<size_t>(n) * sizeof(half), cudaMemcpyDeviceToHost);
        double sq = 0.0;
        float mx = 0.0f;
        for (half v : h) { float f = __half2float(v); sq += static_cast<double>(f) * f; mx = std::max(mx, std::fabs(f)); }
        std::printf("[DBG %-14s] rms=%.5f max=%.4f first4=[%.5f, %.5f, %.5f, %.5f]\n",
                    tag, std::sqrt(sq / n), mx,
                    __half2float(h[0]), __half2float(h[1]), __half2float(h[2]), __half2float(h[3]));
    };

    std::vector<int32_t> hist(static_cast<size_t>(T + 2));
    hist[0] = ple_token_hist_[0];
    hist[1] = ple_token_hist_[1];
    for (int i = 0; i < T; ++i) hist[static_cast<size_t>(i + 2)] = tokens[i];
    std::vector<int64_t> ple_rids;
    std::vector<uint8_t> ple_hids, ple_uheads;
    std::vector<uint16_t> ple_packed;
    std::vector<int32_t> ple_inv;
    ple_reader_.compute_ngram_ids(hist.data(), T + 2, T, ple_rids, ple_hids);
    if (!ple_reader_.gather_unique_rows(ple_rids, ple_hids, ple_packed, ple_uheads, ple_inv, 32, err)) return false;

    cudaMemcpyAsync(d_token_ids_, tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_packed_, ple_packed.data(), ple_packed.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_uheads_, ple_uheads.data(), ple_uheads.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_inv_, ple_inv.data(), ple_inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_token_ids_, d_emb_, T, stream_);
    dump_f16("embed_last", d_emb_ + static_cast<size_t>(T - 1) * 2048, 2048);
    launch_hc_expand_f32(d_emb_, d_streams_, T, cfg_.hidden_size, stream_);

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = weights_.layers()[static_cast<size_t>(l)];
        if (lw.ple.present) {
            launch_ng8_ple_dequant_f16(d_ple_packed_, d_ple_uheads_, ple_head_bias_,
                                       d_ple_urows_, static_cast<int>(ple_uheads.size()), stream_);
            launch_ple_scatter_f16(d_ple_urows_, d_ple_inv_, d_ple_emb_, T, stream_);
            dump_f16("ple_emb_last", d_ple_emb_ + static_cast<size_t>(T - 1) * 2048, 2048);
            launch_dense_linear_f16(cublas_, d_ple_emb_, reinterpret_cast<const half*>(lw.ple.key_proj.ptr),
                                    d_ple_keys_, T, 2048, 8192, stream_);
            launch_dense_linear_f16(cublas_, d_ple_emb_, reinterpret_cast<const half*>(lw.ple.value_proj.ptr),
                                    d_ple_vals_, T, 2048, 2048, stream_);
            launch_ple_gate_norm_f16(d_ple_keys_, d_ple_vals_, d_streams_,
                                     lw.ple.norm_key.ptr, lw.ple.norm_query.ptr, lw.ple.norm_conv.ptr,
                                     d_ple_gval_, d_ple_nconv_, T, cfg_.rms_norm_eps, stream_);
            launch_ple_dilated_conv_add_f32(d_streams_, ple_conv_state_, d_ple_gval_, d_ple_nconv_,
                                            lw.ple.conv1d.ptr, T, stream_);
            dump_f32("after_L1_ple", d_streams_ + static_cast<size_t>(T - 1) * 8192, 8192);
        }
        launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_);
        if (l == 0) dump_f16("L0_attn_mix", d_mixed_ + static_cast<size_t>(T - 1) * 2048, 2048);
        if (lw.is_linear) {
            launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_qkv, d_mixed_, d_qkv_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_z, d_mixed_, d_z_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_dense_linear_f16(cublas_, d_mixed_, reinterpret_cast<const half*>(lw.gdn.in_proj_a.ptr), d_gdn_a_, T, 2048, 32, stream_);
            launch_dense_linear_f16(cublas_, d_mixed_, reinterpret_cast<const half*>(lw.gdn.in_proj_b.ptr), d_gdn_b_, T, 2048, 32, stream_);
            launch_gdn_conv1d_silu_f16(d_qkv_, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)], d_qkv_conv_, T, 8192, stream_);
            launch_gdn_recurrence_f32(d_qkv_conv_, d_gdn_a_, d_gdn_b_, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                      gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, T, stream_);
            launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, T, cfg_.rms_norm_eps, stream_);
            launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            if (l == 0) dump_f16("L0_gdn_out", d_branch_ + static_cast<size_t>(T - 1) * 2048, 2048);
        } else {
            if (l == 3) dump_f16("L3_attn_mix", d_mixed_ + static_cast<size_t>(T - 1) * 2048, 2048);
            launch_exl3_linear_f16(cublas_, lw.qsa.q_proj, d_mixed_, d_qkv_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.index_qk_proj, d_mixed_, d_idx_qk_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            if (l == 3) {
                dump_f16("L3_q_raw", d_qkv_ + static_cast<size_t>(T - 1) * 8192, 8192);
                dump_f16("L3_k_raw", d_k_ + static_cast<size_t>(T - 1) * 512, 512);
                dump_f16("L3_v_raw", d_v_ + static_cast<size_t>(T - 1) * 512, 512);
            }
            launch_qsa_prep_and_write_k4v4(
                d_qkv_, d_k_, d_v_, d_idx_qk_,
                lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
                d_q_, d_q_gate_, d_idx_q_,
                kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                kv_pool_.pk_layer_ptr(lw.qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(lw.qsa_idx)],
                d_block_table_, T, 0, cfg_.rope_theta, cfg_.rms_norm_eps, stream_);
            if (l == 3) {
                dump_f16("L3_q_rope", d_q_ + static_cast<size_t>(T - 1) * 4096, 4096);
                dump_f16("L3_q_gate", d_q_gate_ + static_cast<size_t>(T - 1) * 4096, 4096);
            }
            launch_qsa_attn_k4v4_paged(
                d_q_, d_q_gate_, kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                d_block_table_, nullptr, d_z_, T, 0, cfg_.indexer_block_topk(), stream_);
            if (l == 3) dump_f16("L3_attn_gated", d_z_ + static_cast<size_t>(T - 1) * 4096, 4096);
            launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            if (l == 3) dump_f16("L3_qsa_out", d_branch_ + static_cast<size_t>(T - 1) * 2048, 2048);
        }
        launch_hc_apply_f32(d_streams_, d_branch_, d_post_, T, cfg_.hc_count, cfg_.hidden_size, stream_);
        launch_hc_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_mixed_, d_post_,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_);
        launch_dense_linear_f16_to_f32(cublas_, d_mixed_, reinterpret_cast<const half*>(lw.moe.router_gate.ptr), d_router_logits_, T, 2048, 256, stream_);
        launch_moe_router_top8_f32(d_router_logits_, d_top8_ids_, d_top8_w_, T, cfg_.norm_topk_prob, stream_);
        launch_moe_top8_exl3_gemv(lw.moe, d_mixed_, d_top8_ids_, d_top8_w_, d_branch_, d_moe_mid_, d_exl3_xh_, d_exl3_yh_, T, stream_);
        launch_dense_linear_f16(cublas_, d_mixed_, reinterpret_cast<const half*>(lw.moe.shared_expert_gate.ptr), d_shared_gate_, T, 2048, 1, stream_);
        launch_exl3_linear_f16(cublas_, lw.moe.shared_gate, d_mixed_, d_shared_g_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        launch_exl3_linear_f16(cublas_, lw.moe.shared_up, d_mixed_, d_shared_u_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        launch_silu_mul_f16(d_shared_g_, d_shared_u_, d_shared_g_, T * 512, stream_);
        launch_exl3_linear_f16(cublas_, lw.moe.shared_down, d_shared_g_, d_shared_out_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        launch_moe_add_shared_f16(d_branch_, d_shared_out_, d_shared_gate_, T, stream_);
        if (l == 0) dump_f16("L0_moe_out", d_branch_ + static_cast<size_t>(T - 1) * 2048, 2048);
        launch_hc_apply_f32(d_streams_, d_branch_, d_post_, T, cfg_.hc_count, cfg_.hidden_size, stream_);
        if (l == 0) dump_f32("after_L0", d_streams_ + static_cast<size_t>(T - 1) * 8192, 8192);
        if (l == 1) dump_f32("after_L1", d_streams_ + static_cast<size_t>(T - 1) * 8192, 8192);
        if (l == 3) dump_f32("after_L3", d_streams_ + static_cast<size_t>(T - 1) * 8192, 8192);
        if (l == 39) dump_f32("after_L39", d_streams_ + static_cast<size_t>(T - 1) * 8192, 8192);
    }
    launch_hc_mix_f16(cublas_, weights_.final_mixer(), d_streams_ + static_cast<size_t>(T - 1) * 8192,
                      d_mixed_, nullptr, d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
    dump_f16("final_mixed", d_mixed_, 2048);
    launch_exl3_linear_f16(cublas_, weights_.lm_head(), d_mixed_, d_logits_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    dump_f16("logits_0_3", d_logits_, 248320);
    return true;
}

bool Qwen4CudaRunner::forward_tokens(
    const int32_t* tokens,
    int T,
    int32_t& out_next_token,
    std::vector<uint16_t>* out_last_logits_f16,
    bool profile_nodes,
    std::string* err,
    bool fill_mtp_kv,
    int lookahead_tokens
) {
    if (T <= 0) return false;
    active_suffix().append_tokens(tokens, T);
    // Fast path 1: single-token decode via 2-Graph WDDM CUDA Graph + async overlapped Direct-NVMe PLE (0..300K ctx!)
    if (T == 1 && !fill_mtp_kv && use_cuda_graph_ && !profile_nodes && !exl3_force_reference()) {
        return forward_decode_m1_graph(tokens[0], out_next_token, out_last_logits_f16, err);
    }

    // Fast path 2: Chunk-256 Tensor-Core Prefill with async overlapped Direct-NVMe PLE prefetch!
    if (T > 8 && !exl3_force_reference() && prefill_slab_ != nullptr) {
        int chunk_cap = pf_cap_;
        if (const char* env_c = std::getenv("QWEN4_PREFILL_CHUNK")) {
            int v = std::atoi(env_c);
            if (v >= 16 && v <= pf_cap_) chunk_cap = v;
        }

        auto launch_ple_async = [&](const int32_t* chunk_toks, int chunk_len, int32_t h0, int32_t h1) {
            return launch_ple_gather_async(chunk_toks, chunk_len, h0, h1);
        };

        // Full 1024-token chunks avoid extra EXL3 weight reads (with 544 MiB Hot-PLE cache, ple_nvme wait is 0.01 ms);
        // optional chunk-0/1 micro-split remains overrideable via QWEN4_PREFILL_FIRST_CHUNK / QWEN4_PREFILL_SECOND_CHUNK.
        int first_cap = chunk_cap;
        if (const char* env_f = std::getenv("QWEN4_PREFILL_FIRST_CHUNK")) {
            int v = std::atoi(env_f);
            if (v >= 64 && v <= chunk_cap) first_cap = v;
        }
        int second_cap = chunk_cap;
        if (const char* env_s = std::getenv("QWEN4_PREFILL_SECOND_CHUNK")) {
            int v = std::atoi(env_s);
            if (v >= 64 && v <= chunk_cap) second_cap = v;
        }
        auto next_step_for = [&](int off) -> int {
            const int rem = T - off;
            if (off == 0) return std::min(rem, first_cap);
            if (off == first_cap && second_cap < chunk_cap) {
                return std::min(rem, second_cap);
            }
            return std::min(rem, chunk_cap);
        };

        int offset = 0;
        const int first_step = next_step_for(0);
        int32_t h0 = ple_token_hist_[0];
        int32_t h1 = ple_token_hist_[1];
        // Use the lookahead gather of the call before when it is for exactly these tokens at this position.
        std::future<PleBatch> cur_ple_fut;
        if (ple_lookahead_.valid) {
            PleLookahead& la = ple_lookahead_;
            const bool match = la.slot == active_slot_ && la.seq_pos == seq_pos_ && la.h0 == h0 && la.h1 == h1 &&
                               static_cast<int>(la.toks.size()) == first_step &&
                               std::memcmp(la.toks.data(), tokens, static_cast<size_t>(first_step) * sizeof(int32_t)) == 0;
            if (match) {
                cur_ple_fut = std::move(la.fut);
                ++ple_lookahead_hits_;
            } else {
                if (la.fut.valid()) la.fut.wait();
                ++ple_lookahead_misses_;
            }
            la = PleLookahead{};
        }
        if (!cur_ple_fut.valid()) cur_ple_fut = launch_ple_async(tokens, first_step, h0, h1);
        const int call_start_pos = seq_pos_;

        // Keep double-buffered host PleBatch alive until its async H2D DMA completes (prevents stack UAF on multi-chunk prefill!)
        PleBatch ple_hold[2];
        cudaEvent_t ple_ev[2] = {nullptr, nullptr};
        bool ple_ev_armed[2] = {false, false};
        cudaEventCreateWithFlags(&ple_ev[0], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ple_ev[1], cudaEventDisableTiming);
        auto cleanup_ple_events = [&]() {
            cudaStreamSynchronize(stream_);
            if (ple_ev[0]) cudaEventDestroy(ple_ev[0]);
            if (ple_ev[1]) cudaEventDestroy(ple_ev[1]);
        };

        const bool trace_chunks = (std::getenv("QWEN4_PREFILL_TRACE") != nullptr);
        int chunk_idx = 0;
        while (offset < T) {
            const int step = next_step_for(offset);
            const auto trace_t0 = std::chrono::steady_clock::now();
            const int trace_pos = seq_pos_;
            const bool is_last = (offset + step == T);
            const int pslot = chunk_idx & 1;
            if (ple_ev_armed[pslot]) {
                cudaEventSynchronize(ple_ev[pslot]);
                ple_ev_armed[pslot] = false;
            }

            // Compute next chunk's PLE history BEFORE running chunk so on_ple_done can prefetch cleanly!
            const int32_t next_h0 = (step >= 2) ? tokens[offset + step - 2] : ((step == 1) ? h1 : h0);
            const int32_t next_h1 = tokens[offset + step - 1];
            ple_token_hist_[0] = next_h0;
            ple_token_hist_[1] = next_h1;

            std::future<PleBatch> next_ple_fut;
            bool started_next = false;
            auto on_ple_done = [&]() {
                if (!is_last) {
                    const int next_off = offset + step;
                    const int next_step = next_step_for(next_off);
                    next_ple_fut = launch_ple_async(tokens + next_off, next_step, next_h0, next_h1);
                    started_next = true;
                } else if (lookahead_tokens > 8) {
                    // The reader is idle now: read the PLE rows of the first chunk of the next call.
                    const int la_len = std::min(lookahead_tokens, first_cap);
                    PleLookahead& la = ple_lookahead_;
                    la.slot = active_slot_;
                    la.seq_pos = call_start_pos + T;
                    la.h0 = next_h0;
                    la.h1 = next_h1;
                    la.toks.assign(tokens + T, tokens + T + la_len);
                    la.fut = launch_ple_async(tokens + T, la_len, next_h0, next_h1);
                    la.valid = true;
                }
            };

            if (!forward_prefill_chunk(tokens + offset, step, &cur_ple_fut, on_ple_done,
                                       &ple_hold[pslot], ple_ev[pslot], is_last,
                                       out_next_token, is_last ? out_last_logits_f16 : nullptr,
                                       profile_nodes, err, fill_mtp_kv)) {
                if (started_next && next_ple_fut.valid()) next_ple_fut.wait();
                if (cur_ple_fut.valid()) cur_ple_fut.wait();
                cleanup_ple_events();
                return false;
            }
            ple_ev_armed[pslot] = true;
            if (trace_chunks) {
                cudaStreamSynchronize(stream_);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - trace_t0).count();
                std::printf("[PF-TRACE] pos=%d T=%d ms=%.2f\n", trace_pos, step, ms);
            }
            if (started_next) cur_ple_fut = std::move(next_ple_fut);
            h0 = next_h0;
            h1 = next_h1;
            offset += step;
            ++chunk_idx;
        }
        cleanup_ple_events();
        return true;
    }

    int offset = 0;
    while (offset < T) {
        const int step = std::min(T - offset, 8);
        const bool is_last = (offset + step == T);
        if (!forward_chunk(tokens + offset, step, is_last, out_next_token,
                           is_last ? out_last_logits_f16 : nullptr, profile_nodes, err, fill_mtp_kv)) {
            return false;
        }
        offset += step;
    }
    return true;
}

std::future<Qwen4CudaRunner::PleBatch> Qwen4CudaRunner::launch_ple_gather_async(
    const int32_t* chunk_toks, int chunk_len, int32_t h0, int32_t h1
) {
    std::vector<int32_t> hist(static_cast<size_t>(chunk_len + 2));
    hist[0] = h0;
    hist[1] = h1;
    std::memcpy(hist.data() + 2, chunk_toks, static_cast<size_t>(chunk_len) * sizeof(int32_t));
    return std::async(std::launch::async, [this, hist = std::move(hist), chunk_len]() mutable -> PleBatch {
        PleBatch b;
        auto t0 = std::chrono::steady_clock::now();
        std::vector<int64_t> rids;
        std::vector<uint8_t> hids;
        // One gather for each 1,024 tokens (the GPU PLE scratch holds the rows of 1,024 tokens).
        const int n_parts = (chunk_len + kPrefillChunk - 1) / kPrefillChunk;
        b.more.resize(static_cast<size_t>(std::max(0, n_parts - 1)));
        bool all_ok = true;
        for (int pi = 0; pi < n_parts && all_ok; ++pi) {
            const int off = pi * kPrefillChunk;
            const int n = std::min(kPrefillChunk, chunk_len - off);
            PleBatch& d = (pi == 0) ? b : b.more[static_cast<size_t>(pi - 1)];
            ple_reader_.compute_ngram_ids(hist.data() + off, n + 2, n, rids, hids);
            std::string perr;
            d.ok = ple_reader_.gather_unique_rows(rids, hids, d.packed, d.uheads, d.inv, 128, &perr);
            if (!d.ok) {
                all_ok = false;
                b.err = perr;
            }
        }
        b.ok = all_ok;
        auto t1 = std::chrono::steady_clock::now();
        b.io_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return b;
    });
}

bool Qwen4CudaRunner::forward_prefill_chunk(
    const int32_t* tokens,
    int T,
    std::future<PleBatch>* cur_ple_fut,
    const std::function<void()>& on_ple_done,
    PleBatch* ple_hold,
    cudaEvent_t ple_h2d_ev,
    bool compute_logits,
    int32_t& out_next_token,
    std::vector<uint16_t>* out_last_logits_f16,
    bool profile_nodes,
    std::string* err,
    bool fill_mtp_kv
) {
    if (T <= 0 || T > pf_cap_) {
        if (err) *err = "forward_prefill_chunk: invalid T";
        return false;
    }
    if (!ensure_pages_for(seq_pos_ + T, err)) return false;

    // Disjoint phase-aliased views into d_pf_union_ (28 MiB: C=1024 MoE/HC/Shared + 512-sliced GDN/QSA!):
    uint8_t* U = d_pf_union_;
    // Embed phase (4 MiB for T<=1024):
    half* pf_emb          = reinterpret_cast<half*>(U + (0ULL << 20));
    // PLE phase (24 MiB exact for T<=1024; key/val/gate/conv sliced <= 256 tokens):
    uint16_t* pf_ple_pk   = reinterpret_cast<uint16_t*>(U + (0ULL << 20));                 // <= 2.03M
    uint8_t*  pf_ple_uh   = reinterpret_cast<uint8_t*>(U + (2ULL << 20) + (512ULL << 10)); // 16K
    int32_t*  pf_ple_inv  = reinterpret_cast<int32_t*>(U + (2ULL << 20) + (576ULL << 10)); // 64K
    half*     pf_ple_ur   = reinterpret_cast<half*>(U + (3ULL << 20));                     // 4M [16384, 128]
    half*     pf_ple_emb  = reinterpret_cast<half*>(U + (7ULL << 20));                     // 4M [1024, 2048]
    half*     pf_ple_keys = reinterpret_cast<half*>(U + (11ULL << 20));                    // 4M [256, 8192]
    half*     pf_ple_vals = reinterpret_cast<half*>(U + (15ULL << 20));                    // 1M [256, 2048]
    half*     pf_ple_gval = reinterpret_cast<half*>(U + (16ULL << 20));                    // 4M [256, 8192]
    half*     pf_ple_nconv= reinterpret_cast<half*>(U + (20ULL << 20));                    // 4M [256, 8192]
    // Wave P4 HC phase: fused TC hc_up_collapse eliminates scratch_up -> full T=1024 in 16.5 MiB!
    const int hc_slice    = exl3_force_reference() ? 512 : 1024;
    half* pf_hc_normed    = reinterpret_cast<half*>(U + (0ULL << 20));                     // 16M [1024, 8192] (8M if ref)
    half* pf_hc_low       = reinterpret_cast<half*>(U + (exl3_force_reference() ? (8ULL << 20) : (16ULL << 20)));
    half* pf_hc_up        = reinterpret_cast<half*>(U + (9ULL << 20));                     // only used when ref (hc_slice=512)
    half* pf_hc_inj       = reinterpret_cast<half*>(U + (17ULL << 20));                    // 8K [1024, 4]
    // Wave P4 GDN phase (512-sliced -> 2x fewer EXL3 weight reads + exact 16.0 MiB NC=4 Batched-128 WY-GDN!):
    half* pf_qkv          = reinterpret_cast<half*>(U + (0ULL << 20));                     // 8M [512, 8192]
    half* pf_gdn_q        = reinterpret_cast<half*>(U + (8ULL << 20));                     // 4M [512, 4096]
    half* pf_gdn_z        = reinterpret_cast<half*>(U + (0ULL << 20));                     // 4M [512, 4096] (computed AFTER WY, reuses dead pf_qkv!)
    uint8_t* pf_meta_b    = static_cast<uint8_t*>(d_pf_moe_meta_);                         // 192 KiB dead during GDN!
    half* pf_gdn_a        = reinterpret_cast<half*>(pf_meta_b + 0ULL);                     // 32K [512, 32]
    half* pf_gdn_b        = reinterpret_cast<half*>(pf_meta_b + 32768ULL);                 // 32K [512, 32]
    void* pf_gdn_wy_meta  = reinterpret_cast<void*>(pf_meta_b + 65536ULL);                 // 128K (holds 64.5K G/beta/Gend)
    half* pf_gdn_xh_in    = reinterpret_cast<half*>(U + (12ULL << 20));                    // 2M [512, 2048]
    half* pf_gdn_yh_in    = reinterpret_cast<half*>(U + (14ULL << 20));                    // 8M [512, 8192]
    void* pf_gdn_wy_sc    = reinterpret_cast<void*>(U + (12ULL << 20));                    // 16.0M exact [12..28M) for NC=4 WY-GDN!
    half* pf_gdn_xh_out   = reinterpret_cast<half*>(U + (0ULL << 20));                     // 4M [512, 4096] (after gated_rmsnorm)
    half* pf_gdn_yh_out   = reinterpret_cast<half*>(U + (4ULL << 20));                     // 2M [512, 2048]
    // QSA phase (20 MiB for slice <= 512):
    half*    pf_k         = reinterpret_cast<half*>(U + (8ULL << 20));                     // 512K
    half*    pf_v         = reinterpret_cast<half*>(U + (8ULL << 20) + (512ULL << 10));    // 512K
    half*    pf_idx_qk    = reinterpret_cast<half*>(U + (9ULL << 20));                     // 640K
    half*    pf_qsa_xh_in = reinterpret_cast<half*>(U + (10ULL << 20));                    // 2M [512, 2048]
    half*    pf_qsa_yh_in = reinterpret_cast<half*>(U + (12ULL << 20));                    // 8M [512, 8192]
    half*    pf_q         = reinterpret_cast<half*>(U + (10ULL << 20));                    // 4M [512, 4096] (after proj)
    half*    pf_q_gate    = reinterpret_cast<half*>(U + (14ULL << 20));                    // 4M [512, 4096]
    half*    pf_idx_q     = reinterpret_cast<half*>(U + (18ULL << 20));                    // 512K
    // Indexer scores: [18.5M .. 28M) is free in the QSA phase (9.5 MiB). The old 4 MiB view at [0 .. 4M) made the
    // query batch smaller than one 64-row Tensor Core tile above 64K context tokens (QWEN4_IDX_SCRATCH_OLD=1).
    // Default: the 9.5 MiB view with the score kernel of each row as the 4 MiB split chose it (same bits as the old
    // path; above 262,144 context tokens that is the scalar kernel for all rows). QWEN4_IDX_KERNEL_BY_BATCH=1 lets
    // the new batch size choose the kernel (Tensor Core also above 262,144 tokens; score bits of those rows differ).
    static const bool idx_scratch_old = (std::getenv("QWEN4_IDX_SCRATCH_OLD") != nullptr);
    static const bool idx_kernel_by_batch = []() {
        const char* e = std::getenv("QWEN4_IDX_KERNEL_BY_BATCH");
        return e != nullptr && e[0] == '1';
    }();
    float*   pf_idx_sc    = idx_scratch_old ? reinterpret_cast<float*>(U + (0ULL << 20))
                                            : reinterpret_cast<float*>(U + (18ULL << 20) + (512ULL << 10));
    const size_t pf_idx_sc_elems = idx_scratch_old ? (1ULL << 20) : ((19ULL << 19) / sizeof(float));  // 4 MiB or 9.5 MiB
    int32_t* pf_sel_blk   = reinterpret_cast<int32_t*>(U + (4ULL << 20));                  // 1M [512, 512]
    half*    pf_qsa_z     = reinterpret_cast<half*>(U + (5ULL << 20));                     // 4M [512, 4096]
    half*    pf_qsa_xh_o  = reinterpret_cast<half*>(U + (10ULL << 20));                    // 4M [512, 4096]
    half*    pf_qsa_yh_o  = reinterpret_cast<half*>(U + (14ULL << 20));                    // 2M [512, 2048]
    // Wave P4 Shared Expert views (full T=1024 in 14.0 MiB -> 2x fewer K=6.0 weight reads!):
    half* pf_sh_xh        = reinterpret_cast<half*>(U + (0ULL << 20));                     // 4M [1024, 2048]
    half* pf_sh_yh        = reinterpret_cast<half*>(U + (4ULL << 20));                     // 4M [1024, 2048]
    half* pf_sh_g         = reinterpret_cast<half*>(U + (8ULL << 20));                     // 1M [1024, 512]
    half* pf_sh_u         = reinterpret_cast<half*>(U + (9ULL << 20));                     // 1M [1024, 512]
    half* pf_sh_out       = reinterpret_cast<half*>(U + (10ULL << 20));                    // 4M [1024, 2048]
    half* pf_sh_gate      = reinterpret_cast<half*>(U + (14ULL << 20));                    // 2K [1024, 1]

    cudaMemcpyAsync(d_pf_token_ids_, tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    {
        ScopedGpuTimer tm(profile_nodes, stream_, &timing_.embed);
        for (int s0 = 0; s0 < T; s0 += kPrefillChunk) {
            const int st = std::min(kPrefillChunk, T - s0);
            launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_pf_token_ids_ + s0, pf_emb, st, stream_);
            launch_hc_expand_f32(pf_emb, d_pf_streams_ + static_cast<size_t>(s0) * 8192ULL, st, cfg_.hidden_size, stream_);
        }
    }

    PleBatch fallback_ple;
    PleBatch& local_ple = ple_hold ? *ple_hold : fallback_ple;
    bool pending_mlp_apply = false;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = weights_.layers()[static_cast<size_t>(l)];

        if (lw.ple.present) {
            {
                auto tw0 = std::chrono::steady_clock::now();
                local_ple = cur_ple_fut->get();
                auto tw1 = std::chrono::steady_clock::now();
                if (!local_ple.ok) {
                    if (err) *err = local_ple.err;
                    return false;
                }
                if (profile_nodes) {
                    timing_.ple_nvme += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
                }
            }
            // ple_reader_ is now 100% idle -> immediately kick off NEXT chunk's async NVMe PLE gather!
            if (on_ple_done) on_ple_done();

            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.ple_gpu);
            // One part for each 1,024 tokens (a wide chunk has 2 parts); the PLE scratch is used again for each part.
            const int n_parts = (T + kPrefillChunk - 1) / kPrefillChunk;
            if (static_cast<int>(local_ple.more.size()) != n_parts - 1) {
                if (err) *err = "forward_prefill_chunk: PLE batch does not match the chunk";
                return false;
            }
            for (int pi = 0; pi < n_parts; ++pi) {
                const PleBatch& part = (pi == 0) ? local_ple : local_ple.more[static_cast<size_t>(pi - 1)];
                const int ps0 = pi * kPrefillChunk;
                const int pT = std::min(kPrefillChunk, T - ps0);
                float* part_streams = d_pf_streams_ + static_cast<size_t>(ps0) * 8192ULL;
                cudaMemcpyAsync(pf_ple_pk, part.packed.data(), part.packed.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(pf_ple_uh, part.uheads.data(), part.uheads.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(pf_ple_inv, part.inv.data(), part.inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
                if (ple_h2d_ev && pi == n_parts - 1) cudaEventRecord(ple_h2d_ev, stream_);
                launch_ng8_ple_dequant_f16(pf_ple_pk, pf_ple_uh, ple_head_bias_,
                                           pf_ple_ur, static_cast<int>(part.uheads.size()), stream_);
                launch_ple_scatter_f16(pf_ple_ur, pf_ple_inv, pf_ple_emb, pT, stream_);
                for (int p0 = 0; p0 < pT; p0 += 256) {
                    const int pt = std::min(256, pT - p0);
                    launch_dense_linear_f16(cublas_, pf_ple_emb + static_cast<size_t>(p0) * 2048ULL,
                                            reinterpret_cast<const half*>(lw.ple.key_proj.ptr),
                                            pf_ple_keys, pt, 2048, 8192, stream_);
                    launch_dense_linear_f16(cublas_, pf_ple_emb + static_cast<size_t>(p0) * 2048ULL,
                                            reinterpret_cast<const half*>(lw.ple.value_proj.ptr),
                                            pf_ple_vals, pt, 2048, 2048, stream_);
                    launch_ple_gate_norm_f16(pf_ple_keys, pf_ple_vals, part_streams + static_cast<size_t>(p0) * 8192ULL,
                                             lw.ple.norm_key.ptr, lw.ple.norm_query.ptr, lw.ple.norm_conv.ptr,
                                             pf_ple_gval, pf_ple_nconv, pt, cfg_.rms_norm_eps, stream_);
                    launch_ple_dilated_conv_add_f32(part_streams + static_cast<size_t>(p0) * 8192ULL,
                                                    ple_conv_state_, pf_ple_gval, pf_ple_nconv,
                                                    lw.ple.conv1d.ptr, pt, stream_);
                }
            }
        }

        // A wide chunk (> 1,024 tokens) goes through the mixers of this layer in units of 1,024 tokens, in the same
        // order of launches as two 1,024-token chunks; only the routed MoE node below runs on all rows of the chunk.
        const bool do_prev_apply = pending_mlp_apply;
        for (int u0 = 0; u0 < T; u0 += kPrefillChunk) {
            const int uT = std::min(kPrefillChunk, T - u0);
            const int u_pos = seq_pos_ + u0;
            float* u_streams = d_pf_streams_ + static_cast<size_t>(u0) * 8192ULL;
            half* u_mixed = d_pf_mixed_ + static_cast<size_t>(u0) * 2048ULL;
            half* u_branch = d_pf_branch_ + static_cast<size_t>(u0) * 2048ULL;
            float* u_post = d_pf_post_ + static_cast<size_t>(u0) * 4ULL;
            int32_t* u_top8_ids = d_pf_top8_ids_ + static_cast<size_t>(u0) * 8ULL;
            float* u_top8_w = d_pf_top8_w_ + static_cast<size_t>(u0) * 8ULL;
            // Attention Hyper-Connection Mix (fused with previous layer's MLP residual apply; full T=1024 in 1 pass!)
            {
                ScopedGpuTimer tm(profile_nodes, stream_, &timing_.hc);
                for (int s0 = 0; s0 < uT; s0 += hc_slice) {
                    const int st = std::min(hc_slice, uT - s0);
                    if (do_prev_apply) {
                        launch_hc_apply_and_mix_f16(
                            cublas_, lw.attn_hc,
                            u_streams + static_cast<size_t>(s0) * 8192ULL,
                            u_branch + static_cast<size_t>(s0) * 2048ULL,
                            u_post + static_cast<size_t>(s0) * 4ULL,
                            u_mixed + static_cast<size_t>(s0) * 2048ULL,
                            u_post + static_cast<size_t>(s0) * 4ULL,
                            pf_hc_normed, pf_hc_low, pf_hc_up, pf_hc_inj, st, cfg_.rms_norm_eps, stream_);
                    } else {
                        launch_hc_mix_f16(
                            cublas_, lw.attn_hc,
                            u_streams + static_cast<size_t>(s0) * 8192ULL,
                            u_mixed + static_cast<size_t>(s0) * 2048ULL,
                            u_post + static_cast<size_t>(s0) * 4ULL,
                            pf_hc_normed, pf_hc_low, pf_hc_up, pf_hc_inj, st, cfg_.rms_norm_eps, stream_);
                    }
                }
            }

            if (lw.is_linear) {
                // Wave P4: 512-sliced GDN (2x fewer EXL3 weight reads) + NC=4 Batched-128 WY-GDN + deferred in_proj_z!
                for (int s0 = 0; s0 < uT; s0 += 512) {
                    const int st = std::min(512, uT - s0);
                    const half* mix_s = u_mixed + static_cast<size_t>(s0) * 2048ULL;
                    half* br_s = u_branch + static_cast<size_t>(s0) * 2048ULL;
                    {
                        ScopedGpuTimer tm(profile_nodes, stream_, &timing_.gdn_proj);
                        launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_qkv, mix_s, pf_qkv,
                                               pf_gdn_xh_in, pf_gdn_yh_in, d_exl3_w_recon_, st, stream_);
                        launch_dense_linear_f16(cublas_, mix_s, reinterpret_cast<const half*>(lw.gdn.in_proj_a.ptr),
                                                pf_gdn_a, st, 2048, 32, stream_);
                        launch_dense_linear_f16(cublas_, mix_s, reinterpret_cast<const half*>(lw.gdn.in_proj_b.ptr),
                                                pf_gdn_b, st, 2048, 32, stream_);
                    }
                    {
                        ScopedGpuTimer tm(profile_nodes, stream_, &timing_.gdn_rec);
                        launch_gdn_conv1d_silu_f16(pf_qkv, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)],
                                                   pf_qkv, st, 8192, stream_);
                        launch_gdn_recurrence_chunk64_wy(cublas_, pf_qkv, pf_gdn_a, pf_gdn_b,
                                                         lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                                         gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], pf_gdn_q,
                                                         pf_gdn_wy_sc, st, stream_, pf_gdn_wy_meta);
                    }
                    {
                        ScopedGpuTimer tm(profile_nodes, stream_, &timing_.gdn_proj);
                        // pf_qkv [0..8M) is now dead -> write pf_gdn_z into [0..4M)!
                        launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_z, mix_s, pf_gdn_z,
                                               pf_gdn_xh_in, pf_gdn_yh_in, d_exl3_w_recon_, st, stream_);
                    }
                    {
                        ScopedGpuTimer tm(profile_nodes, stream_, &timing_.gdn_rec);
                        launch_gdn_gated_rmsnorm_f16(pf_gdn_q, pf_gdn_z, lw.gdn.norm.ptr, st, cfg_.rms_norm_eps, stream_);
                    }
                    {
                        ScopedGpuTimer tm(profile_nodes, stream_, &timing_.gdn_proj);
                        launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, pf_gdn_q, br_s,
                                               pf_gdn_xh_out, pf_gdn_yh_out, d_exl3_w_recon_, st, stream_);
                    }
                }
            } else {
                for (int s0 = 0; s0 < uT; s0 += 512) {
                    const int st = std::min(512, uT - s0);
                    const int slice_pos = u_pos + s0;
                    const half* mix_s = u_mixed + static_cast<size_t>(s0) * 2048ULL;
                    half* br_s = u_branch + static_cast<size_t>(s0) * 2048ULL;
                    {
                        ScopedGpuTimer tm(profile_nodes, stream_, &timing_.qsa_proj);
                        launch_exl3_linear_f16(cublas_, lw.qsa.q_proj, mix_s, pf_qkv,
                                               pf_qsa_xh_in, pf_qsa_yh_in, d_exl3_w_recon_, st, stream_);
                        launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, mix_s, pf_k,
                                               pf_qsa_xh_in, pf_qsa_yh_in, d_exl3_w_recon_, st, stream_);
                        launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, mix_s, pf_v,
                                               pf_qsa_xh_in, pf_qsa_yh_in, d_exl3_w_recon_, st, stream_);
                        launch_exl3_linear_f16(cublas_, lw.qsa.index_qk_proj, mix_s, pf_idx_qk,
                                               pf_qsa_xh_in, pf_qsa_yh_in, d_exl3_w_recon_, st, stream_);
                    }
                    {
                        ScopedGpuTimer tm(profile_nodes, stream_, &timing_.qsa_attn);
                        launch_qsa_prep_and_write_k4v4(
                            pf_qkv, pf_k, pf_v, pf_idx_qk,
                            lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
                            pf_q, pf_q_gate, pf_idx_q,
                            kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                            kv_pool_.pk_layer_ptr(lw.qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(lw.qsa_idx)],
                            d_block_table_, st, slice_pos, cfg_.rope_theta, cfg_.rms_norm_eps, stream_
                        );
                        const int kv_len_max = slice_pos + st;
                        const int32_t* sel_ptr = nullptr;
                        if (kv_len_max > cfg_.indexer_budget) {
                            ScopedGpuTimer tm_idx(profile_nodes, stream_, &timing_.qsa_idx);
                            const int max_blocks = (kv_len_max + 3) >> 2;
                            const auto idx_launch = [&](int t0, int tb, int score_kernel) {
                                launch_qsa_indexer_topk(
                                    pf_idx_q + static_cast<size_t>(t0) * 512ULL,
                                    kv_pool_.pk_layer_ptr(lw.qsa_idx),
                                    d_block_table_,
                                    pf_idx_sc,
                                    pf_sel_blk + static_cast<size_t>(t0) * static_cast<size_t>(cfg_.indexer_block_topk()),
                                    tb, slice_pos + t0, cfg_.indexer_block_topk(), stream_, score_kernel
                                );
                            };
                            if (idx_scratch_old) {
                                const int t_batch = qwen4::prefill::indexer_batch_v1(st, max_blocks);
                                for (int t0 = 0; t0 < st; t0 += t_batch) {
                                    idx_launch(t0, std::min(t_batch, st - t0), kIndexerScoreAuto);
                                }
                            } else if (idx_kernel_by_batch) {
                                const int t_batch = qwen4::prefill::indexer_batch_wide(st, max_blocks, pf_idx_sc_elems);
                                for (int t0 = 0; t0 < st; t0 += t_batch) {
                                    idx_launch(t0, std::min(t_batch, st - t0), kIndexerScoreAuto);
                                }
                            } else {
                                // Larger batches, but each row keeps the score kernel that the 4 MiB split gave it.
                                const int tc_rows = qwen4::prefill::indexer_tc_rows_v1(st, max_blocks);
                                if (tc_rows > 0) {
                                    const int t_batch = qwen4::prefill::indexer_batch_wide(tc_rows, max_blocks, pf_idx_sc_elems);
                                    for (int t0 = 0; t0 < tc_rows; t0 += t_batch) {
                                        idx_launch(t0, std::min(t_batch, tc_rows - t0), kIndexerScoreTc);
                                    }
                                }
                                if (tc_rows < st) {
                                    const int t_batch = std::max(1, std::min(st - tc_rows, static_cast<int>(
                                        pf_idx_sc_elems / static_cast<size_t>(std::max(max_blocks, 1)))));
                                    for (int t0 = tc_rows; t0 < st; t0 += t_batch) {
                                        idx_launch(t0, std::min(t_batch, st - t0), kIndexerScoreScalar);
                                    }
                                }
                            }
                            sel_ptr = pf_sel_blk;
                        }
                        launch_qsa_attn_k4v4_paged(
                            pf_q, pf_q_gate, kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                            d_block_table_, sel_ptr, pf_qsa_z, st, slice_pos, cfg_.indexer_block_topk(), stream_
                        );
                    }
                    {
                        ScopedGpuTimer tm(profile_nodes, stream_, &timing_.qsa_proj);
                        launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, pf_qsa_z, br_s,
                                               pf_qsa_xh_o, pf_qsa_yh_o, d_exl3_w_recon_, st, stream_);
                    }
                }
            }

            // Apply Attention Residual + MLP Hyper-Connection Mix (fused, full T=1024 in 1 pass!)
            {
                ScopedGpuTimer tm(profile_nodes, stream_, &timing_.hc);
                for (int s0 = 0; s0 < uT; s0 += hc_slice) {
                    const int st = std::min(hc_slice, uT - s0);
                    launch_hc_apply_and_mix_f16(
                        cublas_, lw.mlp_hc,
                        u_streams + static_cast<size_t>(s0) * 8192ULL,
                        u_branch + static_cast<size_t>(s0) * 2048ULL,
                        u_post + static_cast<size_t>(s0) * 4ULL,
                        u_mixed + static_cast<size_t>(s0) * 2048ULL,
                        u_post + static_cast<size_t>(s0) * 4ULL,
                        pf_hc_normed, pf_hc_low, pf_hc_up, pf_hc_inj, st, cfg_.rms_norm_eps, stream_);
                }
            }

            // MoE Router (exact FP32 logits across FULL T <= 1024!)
            {
                ScopedGpuTimer tm(profile_nodes, stream_, &timing_.moe_router);
                for (int s0 = 0; s0 < uT; s0 += kPrefillChunk) {
                    const int st = std::min(kPrefillChunk, uT - s0);
                    launch_dense_linear_f16_to_f32(cublas_, u_mixed + static_cast<size_t>(s0) * 2048ULL,
                                                   reinterpret_cast<const half*>(lw.moe.router_gate.ptr),
                                                   d_pf_router_logits_, st, 2048, 256, stream_);
                    launch_moe_router_top8_f32(d_pf_router_logits_, u_top8_ids + static_cast<size_t>(s0) * 8ULL,
                                               u_top8_w + static_cast<size_t>(s0) * 8ULL, st, cfg_.norm_topk_prob, stream_);
                }
            }

        }
        pending_mlp_apply = false;

        // MoE Routed Top-8 Experts (FULL T <= 1024, BM=64 x BN=128 Fused TC MMA, 24 MiB workspace!)
        {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.moe_routed);
            launch_moe_top8_prefill_mma(lw.moe, d_pf_mixed_, d_pf_top8_ids_, d_pf_top8_w_, d_pf_branch_,
                                        d_pf_moe_meta_, d_pf_union_, T, stream_);
        }

        // Shared Expert (EXL3 K=6.0 Tensor Core MMA, FULL T <= 1024 in 1 pass!) + Sigmoid Gate Combine
        {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.moe_shared);
            for (int s0 = 0; s0 < T; s0 += kPrefillChunk) {
                const int st = std::min(kPrefillChunk, T - s0);
                const half* mix_s = d_pf_mixed_ + static_cast<size_t>(s0) * 2048ULL;
                launch_dense_linear_f16(cublas_, mix_s, reinterpret_cast<const half*>(lw.moe.shared_expert_gate.ptr),
                                        pf_sh_gate, st, 2048, 1, stream_);
                launch_exl3_linear_f16(cublas_, lw.moe.shared_gate, mix_s, pf_sh_g,
                                       pf_sh_xh, pf_sh_yh, d_exl3_w_recon_, st, stream_);
                launch_exl3_linear_f16(cublas_, lw.moe.shared_up, mix_s, pf_sh_u,
                                       pf_sh_xh, pf_sh_yh, d_exl3_w_recon_, st, stream_);
                launch_silu_mul_f16(pf_sh_g, pf_sh_u, pf_sh_g, st * 512, stream_);
                launch_exl3_linear_f16(cublas_, lw.moe.shared_down, pf_sh_g, pf_sh_out,
                                       pf_sh_xh, pf_sh_yh, d_exl3_w_recon_, st, stream_);
                launch_moe_add_shared_f16(d_pf_branch_ + static_cast<size_t>(s0) * 2048ULL, pf_sh_out, pf_sh_gate, st, stream_);
            }
        }

        // Defer MLP Residual Apply to fuse with next layer's Attention HC Mix whenever next layer has no PLE!
        if (l + 1 < cfg_.num_hidden_layers && !weights_.layers()[static_cast<size_t>(l + 1)].ple.present) {
            pending_mlp_apply = true;
        } else {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.hc);
            launch_hc_apply_f32(d_pf_streams_, d_pf_branch_, d_pf_post_, T, cfg_.hc_count, cfg_.hidden_size, stream_);
            pending_mlp_apply = false;
        }
    }

    seq_pos_ += T;

    // Optional: populate 1207 MTP KV cache across prompt pairs in batched M<=16 slices (disjoint scratch_slab_!)
    if (fill_mtp_kv && weights_.mtp().loaded) {
        // Tokens [0, skip) of this chunk are older than the MTP ring window that the caller needs (set_mtp_fill_from):
        // their MTP positions advance without a KV write.
        const int chunk_start = seq_pos_ - T;
        const int skip = std::max(0, std::min(T, mtp_fill_from_abs_ - chunk_start));
        if (has_mtp_prev_streams_) {
            if (skip == 0) {
                fill_mtp_kv_token(d_pf_token_ids_, mtp_seq_pos_, d_mtp_prev_streams_);
            } else {
                mtp_fill_skipped_tokens_ += 1;
            }
            ++mtp_seq_pos_;
        }
        // The batches start on the 16-pair grid of the full fill, so each launch has the row count (and thus the
        // kernel path) of the same launch of the full fill. At most 15 pairs before the window are written too.
        int i = 0;
        if (skip > 1) {
            i = qwen4::prefill::mtp_tail_fill_first_pair(skip, kMaxSpecT);
            mtp_seq_pos_ += i;
            mtp_fill_skipped_tokens_ += static_cast<uint64_t>(i);
        }
        while (i + 1 < T) {
            const int b = std::min(kMaxSpecT, (T - 1) - i);
            fill_mtp_kv_batch(d_pf_token_ids_ + (i + 1), mtp_seq_pos_,
                              d_pf_streams_ + static_cast<size_t>(i) * 8192ULL, b);
            mtp_seq_pos_ += b;
            i += b;
        }
        cudaMemcpyAsync(d_mtp_prev_streams_,
                        d_pf_streams_ + static_cast<size_t>(T - 1) * 8192ULL,
                        8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
        has_mtp_prev_streams_ = true;
    }

    if (compute_logits) {
        cudaMemcpyAsync(d_mtp_prev_streams_,
                        d_pf_streams_ + static_cast<size_t>(T - 1) * 8192ULL,
                        8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
        has_mtp_prev_streams_ = true;
        {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.hc);
            launch_hc_mix_f16(cublas_, weights_.final_mixer(),
                              d_pf_streams_ + static_cast<size_t>(T - 1) * 8192ULL,
                              d_mixed_, nullptr,
                              d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
        }
        {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.lm_head);
            launch_exl3_linear_f16(cublas_, weights_.lm_head(), d_mixed_, d_logits_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
            launch_argmax_f16(d_logits_, d_argmax_out_, 1, cfg_.vocab_size, stream_);
        }
        cudaMemcpyAsync(&out_next_token, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        if (out_last_logits_f16) {
            out_last_logits_f16->resize(static_cast<size_t>(cfg_.vocab_size));
            cudaMemcpyAsync(out_last_logits_f16->data(), d_logits_,
                            static_cast<size_t>(cfg_.vocab_size) * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream_);
        }
        cudaStreamSynchronize(stream_);
        if (profile_nodes) timing_.steps += 1;
    }

    return true;
}

// A CUDA error in a fork or join call turns the branches off for the process (the chain path stays correct).
// The capture that is open at that time can fail one time; the next capture is a chain.
bool Qwen4CudaRunner::fork_check(cudaError_t ce) {
    if (ce == cudaSuccess) return true;
    (void)cudaGetLastError();
    graph_fork_ = 0;
    fork_faults_.fetch_add(1, std::memory_order_relaxed);
    return false;
}

bool Qwen4CudaRunner::fork_capturing() const {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream_, &st) == cudaSuccess && st == cudaStreamCaptureStatusActive;
}

bool Qwen4CudaRunner::fork_begin(int n_aux) {
    bool ok = fork_check(cudaEventRecord(fork_ev_, stream_));
    for (int i = 0; i < n_aux && ok; ++i) ok = fork_check(cudaStreamWaitEvent(fork_stream_[i], fork_ev_, 0));
    if (!ok) {
        fork_join(n_aux);   // close what is open; the caller launches on the main stream
        return false;
    }
    fork_regions_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void Qwen4CudaRunner::fork_join(int n_aux) {
    for (int i = 0; i < n_aux; ++i) {
        if (fork_check(cudaEventRecord(join_ev_[i], fork_stream_[i]))) {
            fork_check(cudaStreamWaitEvent(stream_, join_ev_[i], 0));
        }
    }
}

// GDN input projections of one layer: in_proj_qkv, in_proj_z and in_proj_a/b read d_mixed_ and write 3 outputs.
void Qwen4CudaRunner::emit_gdn_in_proj(const Qwen4LayerWeights& lw, half* qkv_dst, half* a_dst, half* b_dst, int M) {
    const bool par = fork_on(M, 1) && !exl3_force_reference() && fork_begin(2);
    cudaStream_t s_z = par ? fork_stream_[0] : stream_;
    cudaStream_t s_ab = par ? fork_stream_[1] : stream_;
    launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_qkv, d_mixed_, qkv_dst, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M, stream_);
    launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_z, d_mixed_, d_z_,
                           par ? d_fork_xh_[0] : d_exl3_xh_, par ? d_fork_yh_[0] : d_exl3_yh_, d_exl3_w_recon_, M, s_z);
    launch_gdn_proj_ab_m_fast(d_mixed_,
                              reinterpret_cast<const half*>(lw.gdn.in_proj_a.ptr),
                              reinterpret_cast<const half*>(lw.gdn.in_proj_b.ptr),
                              a_dst, b_dst, M, s_ab);
    if (par) fork_join(2);
}

// QSA input projections of one layer: q, k, v (and the index projection) read d_mixed_ and write 3 or 4 outputs.
void Qwen4CudaRunner::emit_qsa_in_proj(const Qwen4LayerWeights& lw, int M, bool with_index) {
    const int n_aux = with_index ? 3 : 2;
    const bool par = fork_on(M, 1) && !exl3_force_reference() && fork_begin(n_aux);
    auto st = [&](int i) { return par ? fork_stream_[i] : stream_; };
    auto xh = [&](int i) { return par ? d_fork_xh_[i] : d_exl3_xh_; };
    auto yh = [&](int i) { return par ? d_fork_yh_[i] : d_exl3_yh_; };
    launch_exl3_linear_f16(cublas_, lw.qsa.q_proj, d_mixed_, d_qkv_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M, stream_);
    launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_, xh(0), yh(0), d_exl3_w_recon_, M, st(0));
    launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_, xh(1), yh(1), d_exl3_w_recon_, M, st(1));
    if (with_index) {
        launch_exl3_linear_f16(cublas_, lw.qsa.index_qk_proj, d_mixed_, d_idx_qk_, xh(2), yh(2), d_exl3_w_recon_, M, st(2));
    }
    if (par) fork_join(n_aux);
}

// MoE of one layer: router + routed experts (write d_branch_) and the shared expert (adds into d_branch_ at the end).
void Qwen4CudaRunner::emit_moe(const Qwen4LayerWeights& lw, int M) {
    const bool par = fork_on(M, 2) && !exl3_force_reference() && fork_begin(1);
    if (par) {
        launch_moe_shared_m_fast(lw.moe, d_mixed_, d_branch_, d_fork_xh_[0], d_fork_yh_[0], d_shared_gate_, M, fork_stream_[0], 1);
    }
    launch_moe_router_m_fast(d_mixed_, reinterpret_cast<const half*>(lw.moe.router_gate.ptr),
                             d_router_logits_, d_top8_ids_, d_top8_w_, M, cfg_.norm_topk_prob, stream_);
    launch_moe_top8_exl3_gemv(lw.moe, d_mixed_, d_top8_ids_, d_top8_w_, d_branch_,
                              d_moe_mid_, d_exl3_xh_, d_exl3_yh_, M, stream_, d_moe_u_buf_);
    if (par) {
        fork_join(1);
        launch_moe_shared_m_fast(lw.moe, d_mixed_, d_branch_, d_fork_xh_[0], d_fork_yh_[0], d_shared_gate_, M, stream_, 2);
    } else {
        launch_moe_shared_m_fast(lw.moe, d_mixed_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_shared_gate_, M, stream_);
    }
}

void Qwen4CudaRunner::emit_embed_and_layer0_m1() {
    launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_token_ids_, d_emb_, 1, stream_);
    launch_hc_expand_f32(d_emb_, d_streams_, 1, cfg_.hidden_size, stream_);

    const auto& lw = weights_.layers()[0];
    launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_, hc_fork(1));
    // Layer 0 is linear_attention (GDN)
    emit_gdn_in_proj(lw, d_qkv_, d_gdn_a_, d_gdn_b_, 1);
    launch_gdn_conv1d_silu_f16(d_qkv_, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)],
                               d_qkv_conv_, 1, 8192, stream_);
    launch_gdn_recurrence_verify_k_f32(d_qkv_conv_, d_gdn_a_, d_gdn_b_, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                       gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, 1, stream_);
    launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, 1, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_,
                           d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_, hc_fork(1));
    emit_moe(lw, 1);
    launch_hc_apply_f32(d_streams_, d_branch_, d_post_, 1, cfg_.hc_count, cfg_.hidden_size, stream_);
}

void Qwen4CudaRunner::emit_layers1_to_end_m1(bool use_devpos) {
    bool pending_mlp_apply = false;   // residual apply of layer l fused into the first norm of layer l + 1
    for (int l = 1; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = weights_.layers()[static_cast<size_t>(l)];
        if (lw.ple.present) {
            launch_ng8_ple_dequant_f16(d_ple_packed_, d_ple_uheads_, ple_head_bias_,
                                       d_ple_urows_, 16, stream_);
            launch_ple_scatter_f16(d_ple_urows_, d_ple_inv_, d_ple_emb_, 1, stream_);
            launch_ple_kv_proj_m_fast(d_ple_emb_,
                                      reinterpret_cast<const half*>(lw.ple.key_proj.ptr),
                                      reinterpret_cast<const half*>(lw.ple.value_proj.ptr),
                                      d_ple_keys_, d_ple_vals_, 1, stream_);
            launch_ple_gate_norm_f16(d_ple_keys_, d_ple_vals_, d_streams_,
                                     lw.ple.norm_key.ptr, lw.ple.norm_query.ptr, lw.ple.norm_conv.ptr,
                                     d_ple_gval_, d_ple_nconv_, 1, cfg_.rms_norm_eps, stream_);
            launch_ple_dilated_conv_add_f32(d_streams_, ple_conv_state_, d_ple_gval_, d_ple_nconv_,
                                            lw.ple.conv1d.ptr, 1, stream_);
        }

        if (pending_mlp_apply) {
            launch_hc_apply_and_mix_f16(cublas_, lw.attn_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                        d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_, hc_fork(1));
        } else {
            launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                              d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_, hc_fork(1));
        }
        pending_mlp_apply = false;

        if (lw.is_linear) {
            emit_gdn_in_proj(lw, d_qkv_, d_gdn_a_, d_gdn_b_, 1);
            launch_gdn_conv1d_silu_f16(d_qkv_, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)],
                                       d_qkv_conv_, 1, 8192, stream_);
            launch_gdn_recurrence_verify_k_f32(d_qkv_conv_, d_gdn_a_, d_gdn_b_, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                               gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, 1, stream_);
            launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, 1, cfg_.rms_norm_eps, stream_);
            launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
        } else {
            emit_qsa_in_proj(lw, 1, true);
            if (use_devpos) {
                launch_qsa_prep_and_write_k4v4_devpos(
                    d_qkv_, d_k_, d_v_, d_idx_qk_,
                    lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
                    d_q_, d_q_gate_, d_idx_q_,
                    kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                    kv_pool_.pk_layer_ptr(lw.qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(lw.qsa_idx)],
                    d_block_table_, d_seq_pos_, cfg_.rope_theta, cfg_.rms_norm_eps, stream_
                );
                launch_qsa_indexer_topk_devpos(
                    d_idx_q_, kv_pool_.pk_layer_ptr(lw.qsa_idx), d_block_table_,
                    d_idx_scores_, d_sel_blocks_, 1, d_seq_pos_, idx_score_stride_,
                    cfg_.indexer_block_topk(), stream_
                );
                launch_qsa_attn_k4v4_paged_devpos(
                    d_q_, d_q_gate_, kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                    d_block_table_, d_sel_blocks_, d_z_, d_seq_pos_, cfg_.indexer_block_topk(), stream_
                );
            }
            launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
        }

        launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_, hc_fork(1));
        emit_moe(lw, 1);
        if ((graph_fork_ & 16) != 0 && l + 1 < cfg_.num_hidden_layers &&
            !weights_.layers()[static_cast<size_t>(l + 1)].ple.present) {
            pending_mlp_apply = true;   // as emit_multi_w_layers1_to_end
        } else {
            launch_hc_apply_f32(d_streams_, d_branch_, d_post_, 1, cfg_.hc_count, cfg_.hidden_size, stream_);
        }
    }

    launch_hc_mix_f16(cublas_, weights_.final_mixer(), d_streams_, d_mixed_, nullptr,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, weights_.lm_head(), d_mixed_, d_logits_,
                           d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_argmax_f16(d_logits_, d_argmax_out_, 1, cfg_.vocab_size, stream_);
}

bool Qwen4CudaRunner::forward_decode_m1_graph(
    int32_t token_id,
    int32_t& out_next_token,
    std::vector<uint16_t>* out_last_logits_f16,
    std::string* err
) {
    claim_single_stream_graphs();
    if (!ensure_pages_for(seq_pos_ + 1, err)) return false;

    int32_t hist[3] = {ple_token_hist_[0], ple_token_hist_[1], token_id};
    ple_token_hist_[0] = ple_token_hist_[1];
    ple_token_hist_[1] = token_id;

    // 1. Kick off async Direct-NVMe PLE gather on background thread (overlaps Graph A Layer 0!)
    std::vector<uint16_t> ple_packed;
    std::vector<uint8_t> ple_uheads;
    std::vector<int32_t> ple_inv;
    std::string ple_err;
    auto ple_fut = std::async(std::launch::async, [&]() -> bool {
        std::vector<int64_t> rids;
        std::vector<uint8_t> hids;
        ple_reader_.compute_ngram_ids(hist, 3, 1, rids, hids);
        return ple_reader_.gather_unique_rows(rids, hids, ple_packed, ple_uheads, ple_inv, 16, &ple_err);
    });

    // 2. Upload 4-byte token_id & 4-byte seq_pos, then launch or capture Graph A (embed + Layer 0)
    const int32_t cur_pos = seq_pos_;
    cudaMemcpyAsync(d_token_ids_, &token_id, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_seq_pos_, &cur_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    // Free MTP graphs when returning to plain M=1 graph decode (zero extra simultaneous graph VRAM!)
    if (mtp_draft_graph_.is_captured() || verify_graph_a_.is_captured()) {
        mtp_draft_graph_.reset();
        verify_graph_a_.reset();
        verify_graph_b_.reset();
        captured_mtp_k_ = 0;
    }
    if (!decode_graph_a_.is_captured()) {
        cudaStreamSynchronize(stream_);
        if (!decode_graph_a_.begin_capture(stream_, err)) return false;
        emit_embed_and_layer0_m1();
        if (!decode_graph_a_.end_capture(stream_, 0, err)) return false;
    }
    if (!decode_graph_a_.launch(stream_, err)) return false;

    // 3. Join async PLE gather (0.00 ms stall once Layer 0 GPU compute finishes!) and H2D copy 2 KiB
    if (!ple_fut.get()) {
        if (err) *err = ple_err;
        return false;
    }
    cudaMemcpyAsync(d_ple_packed_, ple_packed.data(), ple_packed.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_uheads_, ple_uheads.data(), ple_uheads.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_inv_, ple_inv.data(), ple_inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    // 4. Launch or capture Graph B (Layer 1 PLE + Layers 1..39 + mixer + lm_head + argmax)
    if (!decode_graph_b_.is_captured()) {
        cudaStreamSynchronize(stream_);
        if (!decode_graph_b_.begin_capture(stream_, err)) return false;
        emit_layers1_to_end_m1(true);
        if (!decode_graph_b_.end_capture(stream_, 1, err)) return false;
    }
    if (!decode_graph_b_.launch(stream_, err)) return false;

    cudaMemcpyAsync(d_mtp_prev_streams_, d_streams_, 8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    has_mtp_prev_streams_ = true;
    seq_pos_ += 1;
    cudaMemcpyAsync(&out_next_token, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    if (out_last_logits_f16) {
        out_last_logits_f16->resize(static_cast<size_t>(cfg_.vocab_size));
        cudaMemcpyAsync(out_last_logits_f16->data(), d_logits_,
                        static_cast<size_t>(cfg_.vocab_size) * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, stream_);
    }
    cudaStreamSynchronize(stream_);
    return true;
}

bool Qwen4CudaRunner::forward_chunk(
    const int32_t* tokens,
    int T,
    bool compute_logits,
    int32_t& out_next_token,
    std::vector<uint16_t>* out_last_logits_f16,
    bool profile_nodes,
    std::string* err,
    bool fill_mtp_kv
) {
    if (!ensure_pages_for(seq_pos_ + T, err)) return false;

    // 1. Gather PLE NG8 rows directly from NVMe SSD (0 MiB VRAM, 0 MiB OS RAM cache)
    std::vector<int32_t> hist(static_cast<size_t>(T + 2));
    hist[0] = ple_token_hist_[0];
    hist[1] = ple_token_hist_[1];
    for (int i = 0; i < T; ++i) hist[static_cast<size_t>(i + 2)] = tokens[i];
    ple_token_hist_[0] = hist[static_cast<size_t>(T)];
    ple_token_hist_[1] = hist[static_cast<size_t>(T + 1)];

    std::vector<int64_t> ple_rids;
    std::vector<uint8_t> ple_hids, ple_uheads;
    std::vector<uint16_t> ple_packed;
    std::vector<int32_t> ple_inv;
    {
        auto t0 = std::chrono::steady_clock::now();
        ple_reader_.compute_ngram_ids(hist.data(), T + 2, T, ple_rids, ple_hids);
        if (!ple_reader_.gather_unique_rows(ple_rids, ple_hids, ple_packed, ple_uheads, ple_inv, 32, err)) {
            return false;
        }
        if (profile_nodes) {
            auto t1 = std::chrono::steady_clock::now();
            timing_.ple_nvme += std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
    }

    // 2. Upload tokens & PLE rows, decode embeddings -> expand 4 FP32 streams
    cudaMemcpyAsync(d_token_ids_, tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_packed_, ple_packed.data(), ple_packed.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_uheads_, ple_uheads.data(), ple_uheads.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_inv_, ple_inv.data(), ple_inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    {
        ScopedGpuTimer tm(profile_nodes, stream_, &timing_.embed);
        launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_token_ids_, d_emb_, T, stream_);
        launch_hc_expand_f32(d_emb_, d_streams_, T, cfg_.hidden_size, stream_);
    }

    // 3. 40 Transformer Layers
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = weights_.layers()[static_cast<size_t>(l)];

        // Optional PLE injection before layer 1 (1-based ple_layer_ids = [2])
        if (lw.ple.present) {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.ple_gpu);
            launch_ng8_ple_dequant_f16(d_ple_packed_, d_ple_uheads_, ple_head_bias_,
                                       d_ple_urows_, static_cast<int>(ple_uheads.size()), stream_);
            launch_ple_scatter_f16(d_ple_urows_, d_ple_inv_, d_ple_emb_, T, stream_);
            if (T <= 9 && !exl3_force_reference()) {
                launch_ple_kv_proj_m_fast(d_ple_emb_,
                                          reinterpret_cast<const half*>(lw.ple.key_proj.ptr),
                                          reinterpret_cast<const half*>(lw.ple.value_proj.ptr),
                                          d_ple_keys_, d_ple_vals_, T, stream_);
            } else {
                launch_dense_linear_f16(cublas_, d_ple_emb_, reinterpret_cast<const half*>(lw.ple.key_proj.ptr),
                                        d_ple_keys_, T, 2048, 8192, stream_);
                launch_dense_linear_f16(cublas_, d_ple_emb_, reinterpret_cast<const half*>(lw.ple.value_proj.ptr),
                                        d_ple_vals_, T, 2048, 2048, stream_);
            }
            launch_ple_gate_norm_f16(d_ple_keys_, d_ple_vals_, d_streams_,
                                     lw.ple.norm_key.ptr, lw.ple.norm_query.ptr, lw.ple.norm_conv.ptr,
                                     d_ple_gval_, d_ple_nconv_, T, cfg_.rms_norm_eps, stream_);
            launch_ple_dilated_conv_add_f32(d_streams_, ple_conv_state_, d_ple_gval_, d_ple_nconv_,
                                            lw.ple.conv1d.ptr, T, stream_);
        }

        // Attention Hyper-Connection Mix
        {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.hc);
            launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                              d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_);
        }

        // GDN or QSA Attention Sublayer
        if (lw.is_linear) {
            {
                ScopedGpuTimer tm(profile_nodes, stream_, &timing_.gdn_proj);
                launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_qkv, d_mixed_, d_qkv_,
                                       d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
                launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_z, d_mixed_, d_z_,
                                       d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
                if (T <= 9 && !exl3_force_reference()) {
                    launch_gdn_proj_ab_m_fast(d_mixed_,
                                              reinterpret_cast<const half*>(lw.gdn.in_proj_a.ptr),
                                              reinterpret_cast<const half*>(lw.gdn.in_proj_b.ptr),
                                              d_gdn_a_, d_gdn_b_, T, stream_);
                } else {
                    launch_dense_linear_f16(cublas_, d_mixed_, reinterpret_cast<const half*>(lw.gdn.in_proj_a.ptr),
                                            d_gdn_a_, T, 2048, 32, stream_);
                    launch_dense_linear_f16(cublas_, d_mixed_, reinterpret_cast<const half*>(lw.gdn.in_proj_b.ptr),
                                            d_gdn_b_, T, 2048, 32, stream_);
                }
            }
            {
                ScopedGpuTimer tm(profile_nodes, stream_, &timing_.gdn_rec);
                launch_gdn_conv1d_silu_f16(d_qkv_, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)],
                                           d_qkv_conv_, T, 8192, stream_);
                if (!exl3_force_reference()) {
                    launch_gdn_recurrence_commit_f32(d_qkv_conv_, d_gdn_a_, d_gdn_b_, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                                     gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, T, stream_);
                } else {
                    launch_gdn_recurrence_f32(d_qkv_conv_, d_gdn_a_, d_gdn_b_, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                              gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, T, stream_);
                }
                launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, T, cfg_.rms_norm_eps, stream_);
            }
            {
                ScopedGpuTimer tm(profile_nodes, stream_, &timing_.gdn_proj);
                launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_,
                                       d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            }
        } else {
            {
                ScopedGpuTimer tm(profile_nodes, stream_, &timing_.qsa_proj);
                launch_exl3_linear_f16(cublas_, lw.qsa.q_proj, d_mixed_, d_qkv_,
                                       d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
                launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_,
                                       d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
                launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_,
                                       d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
                launch_exl3_linear_f16(cublas_, lw.qsa.index_qk_proj, d_mixed_, d_idx_qk_,
                                       d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            }
            {
                ScopedGpuTimer tm(profile_nodes, stream_, &timing_.qsa_attn);
                launch_qsa_prep_and_write_k4v4(
                    d_qkv_, d_k_, d_v_, d_idx_qk_,
                    lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
                    d_q_, d_q_gate_, d_idx_q_,
                    kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                    kv_pool_.pk_layer_ptr(lw.qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(lw.qsa_idx)],
                    d_block_table_, T, seq_pos_, cfg_.rope_theta, cfg_.rms_norm_eps, stream_
                );
                const int kv_len_max = seq_pos_ + T;
                const int32_t* sel_ptr = nullptr;
                if (kv_len_max > cfg_.indexer_budget) {
                    launch_qsa_indexer_topk(d_idx_q_, kv_pool_.pk_layer_ptr(lw.qsa_idx), d_block_table_,
                                            d_idx_scores_, d_sel_blocks_, T, seq_pos_, cfg_.indexer_block_topk(), stream_);
                    sel_ptr = d_sel_blocks_;
                }
                launch_qsa_attn_k4v4_paged(
                    d_q_, d_q_gate_, kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                    d_block_table_, sel_ptr, d_z_, T, seq_pos_, cfg_.indexer_block_topk(), stream_
                );
            }
            {
                ScopedGpuTimer tm(profile_nodes, stream_, &timing_.qsa_proj);
                launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_,
                                       d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            }
        }

        // Apply Attention Residual + MLP Hyper-Connection Mix (fused!)
        {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.hc);
            launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                        d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_);
        }

        // MoE Router (exact FP32 logits!)
        {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.moe_router);
            if (T <= 9 && !exl3_force_reference()) {
                launch_moe_router_m_fast(d_mixed_, reinterpret_cast<const half*>(lw.moe.router_gate.ptr),
                                         d_router_logits_, d_top8_ids_, d_top8_w_, T, cfg_.norm_topk_prob, stream_);
            } else {
                launch_dense_linear_f16_to_f32(cublas_, d_mixed_, reinterpret_cast<const half*>(lw.moe.router_gate.ptr),
                                               d_router_logits_, T, 2048, 256, stream_);
                launch_moe_router_top8_f32(d_router_logits_, d_top8_ids_, d_top8_w_, T, cfg_.norm_topk_prob, stream_);
            }
        }

        // MoE Routed Top-8 Experts (EXL3 K=2.5)
        {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.moe_routed);
            launch_moe_top8_exl3_gemv(lw.moe, d_mixed_, d_top8_ids_, d_top8_w_, d_branch_,
                                      d_moe_mid_, d_exl3_xh_, d_exl3_yh_, T, stream_, d_moe_u_buf_);
        }

        // Shared Expert (EXL3 K=6.0) + Sigmoid Gate Combine
        {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.moe_shared);
            if (T <= 9 && !exl3_force_reference()) {
                launch_moe_shared_m_fast(lw.moe, d_mixed_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_shared_gate_, T, stream_);
            } else {
                launch_dense_linear_f16(cublas_, d_mixed_, reinterpret_cast<const half*>(lw.moe.shared_expert_gate.ptr),
                                        d_shared_gate_, T, 2048, 1, stream_);
                launch_exl3_linear_f16(cublas_, lw.moe.shared_gate, d_mixed_, d_shared_g_,
                                       d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
                launch_exl3_linear_f16(cublas_, lw.moe.shared_up, d_mixed_, d_shared_u_,
                                       d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
                launch_silu_mul_f16(d_shared_g_, d_shared_u_, d_shared_g_, T * 512, stream_);
                launch_exl3_linear_f16(cublas_, lw.moe.shared_down, d_shared_g_, d_shared_out_,
                                       d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
                launch_moe_add_shared_f16(d_branch_, d_shared_out_, d_shared_gate_, T, stream_);
            }
        }

        // Apply MLP Residual
        {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.hc);
            launch_hc_apply_f32(d_streams_, d_branch_, d_post_, T, cfg_.hc_count, cfg_.hidden_size, stream_);
        }
    }

    seq_pos_ += T;

    // Optional: populate 1207 MTP 16K QSA KV cache across prompt pairs (trunk_hidden[i], token[i+1])!
    if (fill_mtp_kv && weights_.mtp().loaded) {
        if (has_mtp_prev_streams_) {
            fill_mtp_kv_token(d_token_ids_, mtp_seq_pos_++, d_mtp_prev_streams_);
        }
        for (int i = 0; i + 1 < T; ++i) {
            fill_mtp_kv_token(d_token_ids_ + (i + 1), mtp_seq_pos_++, d_streams_ + static_cast<size_t>(i) * 8192ULL);
        }
        cudaMemcpyAsync(d_mtp_prev_streams_,
                        d_streams_ + static_cast<size_t>(T - 1) * 8192ULL,
                        8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
        has_mtp_prev_streams_ = true;
    }

    // 4. Final Hyper-Connection Mixer + LM Head (for the last token only!)
    if (compute_logits) {
        // Save pre-mixer stream stack of the last token for 1207 MTP draft step 0!
        cudaMemcpyAsync(d_mtp_prev_streams_,
                        d_streams_ + static_cast<size_t>(T - 1) * 8192,
                        8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
        has_mtp_prev_streams_ = true;
        {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.hc);
            launch_hc_mix_f16(cublas_, weights_.final_mixer(),
                              d_streams_ + static_cast<size_t>(T - 1) * 8192,
                              d_mixed_, nullptr,
                              d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
        }
        {
            ScopedGpuTimer tm(profile_nodes, stream_, &timing_.lm_head);
            launch_exl3_linear_f16(cublas_, weights_.lm_head(), d_mixed_, d_logits_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
            launch_argmax_f16(d_logits_, d_argmax_out_, 1, cfg_.vocab_size, stream_);
        }
        cudaMemcpyAsync(&out_next_token, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        if (out_last_logits_f16) {
            out_last_logits_f16->resize(static_cast<size_t>(cfg_.vocab_size));
            cudaMemcpyAsync(out_last_logits_f16->data(), d_logits_,
                            static_cast<size_t>(cfg_.vocab_size) * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream_);
        }
        cudaStreamSynchronize(stream_);
        if (profile_nodes) timing_.steps += 1;
    }

    return true;
}

void Qwen4CudaRunner::fill_mtp_kv_token(const int32_t* d_tok_ptr, int mtp_pos, const float* prev_streams_f32) {
    const auto& mtp = weights_.mtp();
    const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
    const int mod_cap = mtp_ring_stride_;

    launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_tok_ptr, d_emb_, 1, stream_);
    launch_rmsnorm_gemma_f16(d_emb_, mtp.pre_fc_norm_embedding.ptr, true, d_mixed_, 1, 2048, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, mtp.fc_embedding, d_mixed_, d_mtp_proj_e_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_rmsnorm_gemma_f32_to_f16(prev_streams_f32, mtp.pre_fc_norm_hidden.ptr, d_mtp_hid_norm_, 1, 8192, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, mtp.fc_hidden, d_mtp_hid_norm_, d_mtp_proj_h_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 4, stream_);
    launch_mtp_combine_streams_f32(d_mtp_proj_h_, d_mtp_proj_e_, d_mtp_streams_, 1, stream_);

    const auto& lw = mtp.layer0;
    launch_hc_mix_f16(cublas_, lw.attn_hc, d_mtp_streams_, d_mixed_, d_post_,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
    // Skip dead 12.58 MB q_proj & dead index_qk_proj (MTP ring <= 4096 uses sliding dense ring)!
    launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_qsa_kv_only_write_k4v4(
        d_k_, d_v_, nullptr,
        lw.qsa.k_norm.ptr, lw.qsa.index_k_norm.ptr,
        kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
        kv_pool_.pk_layer_ptr(mtp_qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(mtp_qsa_idx)],
        d_mtp_bt_, 1, mtp_pos, cfg_.mtp_rope_theta, cfg_.rms_norm_eps, stream_, mod_cap);
}

void Qwen4CudaRunner::fill_mtp_kv_batch(const int32_t* d_tok_ptr, int mtp_pos_start, const float* prev_streams_f32, int n_tok) {
    if (n_tok <= 0) return;
    const int mod_cap = mtp_ring_stride_;
    if (n_tok == 1 || n_tok > kMaxSpecT) {
        for (int i = 0; i < n_tok; ++i) {
            fill_mtp_kv_token(d_tok_ptr + i, mtp_pos_start + i, prev_streams_f32 + static_cast<size_t>(i) * 8192ULL);
        }
        return;
    }
    const auto& mtp = weights_.mtp();
    const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
    launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_tok_ptr, d_emb_, n_tok, stream_);
    launch_rmsnorm_gemma_f16(d_emb_, mtp.pre_fc_norm_embedding.ptr, true, d_mixed_, n_tok, 2048, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, mtp.fc_embedding, d_mixed_, d_mtp_proj_e_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, n_tok, stream_);
    launch_rmsnorm_gemma_f32_to_f16(prev_streams_f32, mtp.pre_fc_norm_hidden.ptr, d_mtp_hid_norm_, n_tok, 8192, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, mtp.fc_hidden, d_mtp_hid_norm_, d_mtp_proj_h_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, n_tok * 4, stream_);
    launch_mtp_combine_streams_f32(d_mtp_proj_h_, d_mtp_proj_e_, d_mtp_streams_, n_tok, stream_);

    const auto& lw = mtp.layer0;
    launch_hc_mix_f16(cublas_, lw.attn_hc, d_mtp_streams_, d_mixed_, d_post_,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, n_tok, cfg_.rms_norm_eps, stream_);
    // Skip dead 12.58 MB q_proj & dead index_qk_proj (MTP ring <= 4096 uses sliding dense ring)!
    launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, n_tok, stream_);
    launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, n_tok, stream_);
    launch_qsa_kv_only_write_k4v4(
        d_k_, d_v_, nullptr,
        lw.qsa.k_norm.ptr, lw.qsa.index_k_norm.ptr,
        kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
        kv_pool_.pk_layer_ptr(mtp_qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(mtp_qsa_idx)],
        d_mtp_bt_, n_tok, mtp_pos_start, cfg_.mtp_rope_theta, cfg_.rms_norm_eps, stream_, mod_cap);
}

bool Qwen4CudaRunner::forward_mtp_draft_step(
    int32_t token_id,
    int mtp_pos,
    const float* in_streams_f32,
    float* out_streams_f32,
    int32_t& out_draft_token,
    std::string* err
) {
    if (!weights_.mtp().loaded) {
        if (err) *err = "MTP weights not loaded";
        return false;
    }
    const auto& mtp = weights_.mtp();
    const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
    const int mod_cap = mtp_ring_stride_;
    const int pos_ring = (mod_cap > 0) ? (mtp_pos % mod_cap) : mtp_pos;

    cudaMemcpyAsync(d_token_ids_, &token_id, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    // 1. Token embedding -> pre_fc_norm_embedding (BF16 GemmaRMSNorm) -> fc_embedding (K=4)
    launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_token_ids_, d_emb_, 1, stream_);
    launch_rmsnorm_gemma_f16(d_emb_, mtp.pre_fc_norm_embedding.ptr, true, d_mixed_, 1, 2048, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, mtp.fc_embedding, d_mixed_, d_mtp_proj_e_,
                           d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);

    // 2. Pre-mixer 4-stream stack [8192] FP32 -> pre_fc_norm_hidden (F16 GemmaRMSNorm over 8192!) -> fc_hidden [4, 2048]
    launch_rmsnorm_gemma_f32_to_f16(in_streams_f32, mtp.pre_fc_norm_hidden.ptr, d_mtp_hid_norm_, 1, 8192, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, mtp.fc_hidden, d_mtp_hid_norm_, d_mtp_proj_h_,
                           d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 4, stream_);

    // 3. Stream-tap combine: out_streams[4, 2048] = proj_h[4, 2048] + proj_e[2048]
    launch_mtp_combine_streams_f32(d_mtp_proj_h_, d_mtp_proj_e_, out_streams_f32, 1, stream_);

    // 4. 1 QSA + MoE layer (mtp.layer0) using modular 16K MTP KV ring buffer
    const auto& lw = mtp.layer0;
    launch_hc_mix_f16(cublas_, lw.attn_hc, out_streams_f32, d_mixed_, d_post_,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, lw.qsa.q_proj, d_mixed_, d_qkv_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_exl3_linear_f16(cublas_, lw.qsa.index_qk_proj, d_mixed_, d_idx_qk_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_qsa_prep_and_write_k4v4(
        d_qkv_, d_k_, d_v_, d_idx_qk_,
        lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
        d_q_, d_q_gate_, d_idx_q_,
        kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
        kv_pool_.pk_layer_ptr(mtp_qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(mtp_qsa_idx)],
        d_mtp_bt_, 1, pos_ring, cfg_.mtp_rope_theta, cfg_.rms_norm_eps, stream_);
    const int32_t* sel_ptr = nullptr;
    if (pos_ring + 1 > cfg_.indexer_budget) {
        launch_qsa_indexer_topk(d_idx_q_, kv_pool_.pk_layer_ptr(mtp_qsa_idx), d_mtp_bt_,
                                d_idx_scores_, d_sel_blocks_, 1, pos_ring, cfg_.indexer_block_topk(), stream_);
        sel_ptr = d_sel_blocks_;
    }
    launch_qsa_attn_k4v4_paged(
        d_q_, d_q_gate_, kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
        d_mtp_bt_, sel_ptr, d_z_, 1, pos_ring, cfg_.indexer_block_topk(), stream_);
    launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);

    launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, out_streams_f32, d_branch_, d_post_, d_mixed_, d_post_,
                                d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
    launch_moe_router_m1_fast(d_mixed_, reinterpret_cast<const half*>(lw.moe.router_gate.ptr),
                              d_router_logits_, d_top8_ids_, d_top8_w_, cfg_.norm_topk_prob, stream_);
    launch_moe_top8_exl3_gemv(lw.moe, d_mixed_, d_top8_ids_, d_top8_w_, d_branch_,
                              d_moe_mid_, d_exl3_xh_, d_exl3_yh_, 1, stream_);
    launch_moe_shared_m1_fast(lw.moe, d_mixed_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_shared_gate_, stream_);
    launch_hc_apply_f32(out_streams_f32, d_branch_, d_post_, 1, cfg_.hc_count, cfg_.hidden_size, stream_);

    // 5. MTP final mixer + shared lm_head + argmax
    launch_hc_mix_f16(cublas_, mtp.final_mixer, out_streams_f32, d_mixed_, nullptr,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, weights_.lm_head(), d_mixed_, d_logits_,
                           d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_argmax_f16(d_logits_, d_argmax_out_, 1, cfg_.vocab_size, stream_);
    cudaMemcpyAsync(&out_draft_token, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    return true;
}

void Qwen4CudaRunner::emit_mtp_draft_chain(int K) {
    const auto& mtp = weights_.mtp();
    const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
    const int mod_cap = mtp_ring_stride_;
    const auto& lw = mtp.layer0;

    float* cur_streams = d_mtp_prev_streams_;
    float* next_streams = d_mtp_streams_;
    for (int k = 0; k < K; ++k) {
        launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_mtp_draft_tokens_ + k, d_emb_, 1, stream_);
        launch_rmsnorm_gemma_f16(d_emb_, mtp.pre_fc_norm_embedding.ptr, true, d_mixed_, 1, 2048, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_embedding, d_mixed_, d_mtp_proj_e_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
        launch_rmsnorm_gemma_f32_to_f16(cur_streams, mtp.pre_fc_norm_hidden.ptr, d_mtp_hid_norm_, 1, 8192, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_hidden, d_mtp_hid_norm_, d_mtp_proj_h_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 4, stream_);
        launch_mtp_combine_streams_f32(d_mtp_proj_h_, d_mtp_proj_e_, next_streams, 1, stream_);

        launch_hc_mix_f16(cublas_, lw.attn_hc, next_streams, d_mixed_, d_post_,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_, hc_fork(1));
        emit_qsa_in_proj(lw, 1, false);
        launch_qsa_prep_and_write_k4v4_devpos_ring(
            d_qkv_, d_k_, d_v_, nullptr,
            lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
            d_q_, d_q_gate_, d_idx_q_,
            kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            kv_pool_.pk_layer_ptr(mtp_qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(mtp_qsa_idx)],
            d_mtp_bt_, d_mtp_pos_, k, mod_cap, cfg_.mtp_rope_theta, cfg_.rms_norm_eps, stream_);
        launch_qsa_attn_k4v4_paged_devpos_ring(
            d_q_, d_q_gate_, kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            d_mtp_bt_, d_z_, d_mtp_pos_, k, mod_cap, cfg_.indexer_block_topk(), stream_);
        launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);

        launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, next_streams, d_branch_, d_post_, d_mixed_, d_post_,
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_, hc_fork(1));
        emit_moe(lw, 1);
        launch_hc_apply_f32(next_streams, d_branch_, d_post_, 1, cfg_.hc_count, cfg_.hidden_size, stream_);

        launch_hc_mix_f16(cublas_, mtp.final_mixer, next_streams, d_mixed_, nullptr,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
        launch_exl3_lm_head_masked_m1(weights_.lm_head(), d_mixed_, d_logits_, d_exl3_xh_, d_active_vocab_mask_, stream_);
        launch_argmax_f16_masked(d_logits_, d_mtp_draft_tokens_ + (k + 1), cfg_.vocab_size, d_active_vocab_mask_, stream_);
        std::swap(cur_streams, next_streams);
    }
}

void Qwen4CudaRunner::emit_verify_embed_and_layer0(int T) {
    launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_token_ids_, d_emb_, T, stream_);
    launch_hc_expand_f32(d_emb_, d_streams_, T, cfg_.hidden_size, stream_);

    const auto& lw = weights_.layers()[0];
    launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_, hc_fork(T));
    const size_t g_off_qkv = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 8192ULL;
    const size_t g_off_ab  = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 32ULL;
    half* qkv_dst = d_spec_gdn_qkv_ + g_off_qkv;
    half* conv_dst = d_spec_gdn_conv_ + g_off_qkv;
    half* a_dst = d_spec_gdn_a_ + g_off_ab;
    half* b_dst = d_spec_gdn_b_ + g_off_ab;
    emit_gdn_in_proj(lw, qkv_dst, a_dst, b_dst, T);
    launch_gdn_conv1d_silu_verify_k_f16(qkv_dst, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)], conv_dst, T, 8192, stream_);
    launch_gdn_recurrence_verify_k_f32(conv_dst, a_dst, b_dst, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                       gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, T, stream_);
    launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, T, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);

    launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_, hc_fork(T));
    emit_moe(lw, T);
    launch_hc_apply_f32(d_streams_, d_branch_, d_post_, T, cfg_.hc_count, cfg_.hidden_size, stream_);
}

void Qwen4CudaRunner::emit_verify_layers1_to_end(int T) {
    bool pending_mlp_apply = false;   // residual apply of layer l fused into the first norm of layer l + 1
    for (int l = 1; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = weights_.layers()[static_cast<size_t>(l)];
        if (lw.ple.present) {
            launch_ng8_ple_dequant_f16(d_ple_packed_, d_ple_uheads_, ple_head_bias_,
                                       d_ple_urows_, T * 16, stream_);
            launch_ple_scatter_f16(d_ple_urows_, d_ple_inv_, d_ple_emb_, T, stream_);
            launch_ple_kv_proj_m_fast(d_ple_emb_,
                                      reinterpret_cast<const half*>(lw.ple.key_proj.ptr),
                                      reinterpret_cast<const half*>(lw.ple.value_proj.ptr),
                                      d_ple_keys_, d_ple_vals_, T, stream_);
            launch_ple_gate_norm_f16(d_ple_keys_, d_ple_vals_, d_streams_,
                                     lw.ple.norm_key.ptr, lw.ple.norm_query.ptr, lw.ple.norm_conv.ptr,
                                     d_spec_ple_gval_, d_spec_ple_nconv_, T, cfg_.rms_norm_eps, stream_);
            launch_ple_dilated_conv_verify_k_f32(d_streams_, ple_conv_state_, d_spec_ple_gval_, d_spec_ple_nconv_, lw.ple.conv1d.ptr, T, stream_);
        }

        if (pending_mlp_apply) {
            launch_hc_apply_and_mix_f16(cublas_, lw.attn_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                        d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_, hc_fork(T));
        } else {
            launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                              d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_, hc_fork(T));
        }
        pending_mlp_apply = false;
        if (lw.is_linear) {
            const size_t g_off_qkv = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 8192ULL;
            const size_t g_off_ab  = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 32ULL;
            half* qkv_dst = d_spec_gdn_qkv_ + g_off_qkv;
            half* conv_dst = d_spec_gdn_conv_ + g_off_qkv;
            half* a_dst = d_spec_gdn_a_ + g_off_ab;
            half* b_dst = d_spec_gdn_b_ + g_off_ab;
            emit_gdn_in_proj(lw, qkv_dst, a_dst, b_dst, T);
            launch_gdn_conv1d_silu_verify_k_f16(qkv_dst, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)], conv_dst, T, 8192, stream_);
            launch_gdn_recurrence_verify_k_f32(conv_dst, a_dst, b_dst, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                               gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, T, stream_);
            launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, T, cfg_.rms_norm_eps, stream_);
            launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        } else {
            emit_qsa_in_proj(lw, T, true);
            half* spec_idx_k = d_spec_qsa_idx_k_ + static_cast<size_t>(lw.qsa_idx) * kMaxSpecT * 128ULL;
            launch_qsa_prep_and_write_k4v4_batch_devpos(
                d_qkv_, d_k_, d_v_, d_idx_qk_,
                lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
                d_q_, d_q_gate_, d_idx_q_,
                kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                kv_pool_.pk_layer_ptr(lw.qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(lw.qsa_idx)],
                d_block_table_, T, d_seq_pos_, cfg_.rope_theta, cfg_.rms_norm_eps, stream_, spec_idx_k);
            launch_qsa_indexer_topk_devpos(
                d_idx_q_, kv_pool_.pk_layer_ptr(lw.qsa_idx), d_block_table_,
                d_idx_scores_, d_sel_blocks_, T, d_seq_pos_, idx_score_stride_,
                cfg_.indexer_block_topk(), stream_);
            launch_qsa_attn_k4v4_paged_batch_devpos(
                d_q_, d_q_gate_, kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                d_block_table_, d_sel_blocks_, d_z_, T, d_seq_pos_, cfg_.indexer_block_topk(), stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        }

        launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_, hc_fork(T));
        emit_moe(lw, T);
        if ((graph_fork_ & 16) != 0 && l + 1 < cfg_.num_hidden_layers &&
            !weights_.layers()[static_cast<size_t>(l + 1)].ple.present) {
            pending_mlp_apply = true;   // as emit_multi_w_layers1_to_end
        } else {
            launch_hc_apply_f32(d_streams_, d_branch_, d_post_, T, cfg_.hc_count, cfg_.hidden_size, stream_);
        }
    }

    launch_hc_mix_f16(cublas_, weights_.final_mixer(), d_streams_, d_mixed_, nullptr,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, weights_.lm_head(), d_mixed_, d_logits_,
                           d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
    launch_argmax_f16(d_logits_, d_spec_argmax_, T, cfg_.vocab_size, stream_);
}

bool Qwen4CudaRunner::forward_verify_batch(
    const int32_t* tokens,
    int T,
    std::vector<int32_t>& out_verified_tokens,
    std::string* err
) {
    claim_single_stream_graphs();
    if (T < 1 || T > kMaxSpecT) {
        if (err) *err = "forward_verify_batch: invalid T";
        return false;
    }
    if (!ensure_pages_for(seq_pos_ + T, err)) return false;

    // Fast path: 2-Graph WDDM CUDA-Graphed Verify-K (0..300K ctx!) with ZERO-thread-spawn NVMe PLE overlap!
    if (use_cuda_graph_ && !exl3_force_reference()) {
        const int32_t cur_pos = seq_pos_;
        cudaMemcpyAsync(d_token_ids_, tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_seq_pos_, &cur_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

        if (!verify_graph_a_.is_captured()) {
            cudaStreamSynchronize(stream_);
            if (!verify_graph_a_.begin_capture(stream_, err)) return false;
            emit_verify_embed_and_layer0(T);
            if (!verify_graph_a_.end_capture(stream_, 2, err)) return false;
        }
        if (!verify_graph_a_.launch(stream_, err)) return false;
        // Flush WDDM command queue so Layer 0 runs on GPU IMMEDIATELY while CPU performs Direct-NVMe PLE I/O!
        (void)cudaStreamQuery(stream_);

        int32_t hist[kMaxSpecT + 2];
        hist[0] = ple_token_hist_[0];
        hist[1] = ple_token_hist_[1];
        for (int i = 0; i < T; ++i) hist[i + 2] = tokens[i];

        std::vector<int64_t> rids;
        std::vector<uint8_t> hids, ple_uheads;
        std::vector<uint16_t> ple_packed;
        std::vector<int32_t> ple_inv;
        ple_reader_.compute_ngram_ids(hist, T + 2, T, rids, hids);
        if (!ple_reader_.gather_unique_rows(rids, hids, ple_packed, ple_uheads, ple_inv, 64, err)) {
            return false;
        }
        // Pad unique PLE rows up to fixed T*16 so verify_graph_b_ grid is 100% static!
        const size_t fixed_u = static_cast<size_t>(T) * 16ULL;
        const size_t got_u = ple_uheads.size();
        if (got_u < fixed_u && got_u > 0) {
            ple_uheads.resize(fixed_u, ple_uheads[0]);
            ple_packed.resize(fixed_u * 65ULL);
            for (size_t u = got_u; u < fixed_u; ++u) {
                std::memcpy(ple_packed.data() + u * 65ULL, ple_packed.data(), 65ULL * sizeof(uint16_t));
            }
        }
        cudaMemcpyAsync(d_ple_packed_, ple_packed.data(), fixed_u * 65ULL * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_ple_uheads_, ple_uheads.data(), fixed_u * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_ple_inv_, ple_inv.data(), ple_inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

        if (!verify_graph_b_.is_captured()) {
            cudaStreamSynchronize(stream_);
            if (!verify_graph_b_.begin_capture(stream_, err)) return false;
            emit_verify_layers1_to_end(T);
            if (!verify_graph_b_.end_capture(stream_, 3, err)) return false;
        }
        if (!verify_graph_b_.launch(stream_, err)) return false;

        out_verified_tokens.resize(static_cast<size_t>(T));
        cudaMemcpyAsync(out_verified_tokens.data(), d_spec_argmax_, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        return true;
    }

    // Eager fallback (for > 2048 sparse indexer or QWEN4_CUDA_REF=1 / QWEN4_CUDA_GRAPH=0)

    // 1. Gather PLE NG8 rows for all T tokens
    int32_t hist[kMaxSpecT + 2];
    hist[0] = ple_token_hist_[0];
    hist[1] = ple_token_hist_[1];
    for (int i = 0; i < T; ++i) hist[i + 2] = tokens[i];

    std::vector<int64_t> ple_rids;
    std::vector<uint8_t> ple_hids, ple_uheads;
    std::vector<uint16_t> ple_packed;
    std::vector<int32_t> ple_inv;
    ple_reader_.compute_ngram_ids(hist, T + 2, T, ple_rids, ple_hids);
    if (!ple_reader_.gather_unique_rows(ple_rids, ple_hids, ple_packed, ple_uheads, ple_inv, 32, err)) return false;

    cudaMemcpyAsync(d_token_ids_, tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_packed_, ple_packed.data(), ple_packed.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_uheads_, ple_uheads.data(), ple_uheads.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_inv_, ple_inv.data(), ple_inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_token_ids_, d_emb_, T, stream_);
    launch_hc_expand_f32(d_emb_, d_streams_, T, cfg_.hidden_size, stream_);

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = weights_.layers()[static_cast<size_t>(l)];
        if (lw.ple.present) {
            launch_ng8_ple_dequant_f16(d_ple_packed_, d_ple_uheads_, ple_head_bias_,
                                       d_ple_urows_, static_cast<int>(ple_uheads.size()), stream_);
            launch_ple_scatter_f16(d_ple_urows_, d_ple_inv_, d_ple_emb_, T, stream_);
            launch_dense_linear_f16(cublas_, d_ple_emb_, reinterpret_cast<const half*>(lw.ple.key_proj.ptr), d_ple_keys_, T, 2048, 8192, stream_);
            launch_dense_linear_f16(cublas_, d_ple_emb_, reinterpret_cast<const half*>(lw.ple.value_proj.ptr), d_ple_vals_, T, 2048, 2048, stream_);
            launch_ple_gate_norm_f16(d_ple_keys_, d_ple_vals_, d_streams_,
                                     lw.ple.norm_key.ptr, lw.ple.norm_query.ptr, lw.ple.norm_conv.ptr,
                                     d_ple_gval_, d_ple_nconv_, T, cfg_.rms_norm_eps, stream_);
            cudaMemcpyAsync(d_spec_ple_gval_, d_ple_gval_, static_cast<size_t>(T) * 8192ULL * sizeof(half), cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(d_spec_ple_nconv_, d_ple_nconv_, static_cast<size_t>(T) * 8192ULL * sizeof(half), cudaMemcpyDeviceToDevice, stream_);
            launch_ple_dilated_conv_verify_k_f32(d_streams_, ple_conv_state_, d_ple_gval_, d_ple_nconv_, lw.ple.conv1d.ptr, T, stream_);
        }

        launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_);
        if (lw.is_linear) {
            const size_t g_off_qkv = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 8192ULL;
            const size_t g_off_ab  = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 32ULL;
            launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_qkv, d_mixed_, d_qkv_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_z, d_mixed_, d_z_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_dense_linear_f16(cublas_, d_mixed_, reinterpret_cast<const half*>(lw.gdn.in_proj_a.ptr), d_gdn_a_, T, 2048, 32, stream_);
            launch_dense_linear_f16(cublas_, d_mixed_, reinterpret_cast<const half*>(lw.gdn.in_proj_b.ptr), d_gdn_b_, T, 2048, 32, stream_);
            // Save tiny conv input + a/b for accepted-row commit (zero 60 MiB SSM copy!)
            cudaMemcpyAsync(d_spec_gdn_qkv_ + g_off_qkv, d_qkv_, static_cast<size_t>(T) * 8192ULL * sizeof(half), cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(d_spec_gdn_a_ + g_off_ab, d_gdn_a_, static_cast<size_t>(T) * 32ULL * sizeof(half), cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(d_spec_gdn_b_ + g_off_ab, d_gdn_b_, static_cast<size_t>(T) * 32ULL * sizeof(half), cudaMemcpyDeviceToDevice, stream_);
            launch_gdn_conv1d_silu_verify_k_f16(d_qkv_, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)], d_qkv_conv_, T, 8192, stream_);
            cudaMemcpyAsync(d_spec_gdn_conv_ + g_off_qkv, d_qkv_conv_, static_cast<size_t>(T) * 8192ULL * sizeof(half), cudaMemcpyDeviceToDevice, stream_);
            launch_gdn_recurrence_verify_k_f32(d_qkv_conv_, d_gdn_a_, d_gdn_b_, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                               gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, T, stream_);
            launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, T, cfg_.rms_norm_eps, stream_);
            launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        } else {
            launch_exl3_linear_f16(cublas_, lw.qsa.q_proj, d_mixed_, d_qkv_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.index_qk_proj, d_mixed_, d_idx_qk_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            const int32_t cur_pos_e = seq_pos_;
            cudaMemcpyAsync(d_seq_pos_, &cur_pos_e, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            half* spec_idx_k = d_spec_qsa_idx_k_ + static_cast<size_t>(lw.qsa_idx) * kMaxSpecT * 128ULL;
            launch_qsa_prep_and_write_k4v4_batch_devpos(
                d_qkv_, d_k_, d_v_, d_idx_qk_,
                lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
                d_q_, d_q_gate_, d_idx_q_,
                kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                kv_pool_.pk_layer_ptr(lw.qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(lw.qsa_idx)],
                d_block_table_, T, d_seq_pos_, cfg_.rope_theta, cfg_.rms_norm_eps, stream_, spec_idx_k);
            const int32_t* sel_ptr = nullptr;
            if (seq_pos_ + T > cfg_.indexer_budget) {
                launch_qsa_indexer_topk(d_idx_q_, kv_pool_.pk_layer_ptr(lw.qsa_idx), d_block_table_,
                                        d_idx_scores_, d_sel_blocks_, T, seq_pos_, cfg_.indexer_block_topk(), stream_);
                sel_ptr = d_sel_blocks_;
            }
            launch_qsa_attn_k4v4_paged(
                d_q_, d_q_gate_, kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                d_block_table_, sel_ptr, d_z_, T, seq_pos_, cfg_.indexer_block_topk(), stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        }

        launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_);
        launch_dense_linear_f16_to_f32(cublas_, d_mixed_, reinterpret_cast<const half*>(lw.moe.router_gate.ptr),
                                       d_router_logits_, T, 2048, 256, stream_);
        launch_moe_router_top8_f32(d_router_logits_, d_top8_ids_, d_top8_w_, T, cfg_.norm_topk_prob, stream_);
        launch_moe_top8_exl3_gemv(lw.moe, d_mixed_, d_top8_ids_, d_top8_w_, d_branch_,
                                  d_moe_mid_, d_exl3_xh_, d_exl3_yh_, T, stream_);
        launch_dense_linear_f16(cublas_, d_mixed_, reinterpret_cast<const half*>(lw.moe.shared_expert_gate.ptr),
                                d_shared_gate_, T, 2048, 1, stream_);
        launch_exl3_linear_f16(cublas_, lw.moe.shared_gate, d_mixed_, d_shared_g_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        launch_exl3_linear_f16(cublas_, lw.moe.shared_up, d_mixed_, d_shared_u_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        launch_silu_mul_f16(d_shared_g_, d_shared_u_, d_shared_g_, T * 512, stream_);
        launch_exl3_linear_f16(cublas_, lw.moe.shared_down, d_shared_g_, d_shared_out_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        launch_moe_add_shared_f16(d_branch_, d_shared_out_, d_shared_gate_, T, stream_);
        launch_hc_apply_f32(d_streams_, d_branch_, d_post_, T, cfg_.hc_count, cfg_.hidden_size, stream_);
    }

    // Final mixer + ONE batched T-row lm_head + argmax (reads 243 MiB lm_head ONCE for all T rows! Saves ~2.8 ms/round!)
    launch_hc_mix_f16(cublas_, weights_.final_mixer(), d_streams_, d_mixed_, nullptr,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, weights_.lm_head(), d_mixed_, d_logits_,
                           d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
    launch_argmax_f16(d_logits_, d_spec_argmax_, T, cfg_.vocab_size, stream_);
    out_verified_tokens.resize(static_cast<size_t>(T));
    cudaMemcpyAsync(out_verified_tokens.data(), d_spec_argmax_, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    return true;
}

bool Qwen4CudaRunner::decode_mtp_round(
    int32_t current_token,
    int k_draft,
    std::vector<int32_t>& out_emitted,
    int& accepted_drafts,
    std::string* err
) {
    claim_single_stream_graphs();
    out_emitted.clear();
    accepted_drafts = 0;
    if (!weights_.mtp().loaded || !has_mtp_prev_streams_ || k_draft <= 0) {
        int32_t nxt = 0;
        if (!forward_tokens(&current_token, 1, nxt, nullptr, false, err)) return false;
        out_emitted.push_back(nxt);
        return true;
    }
    const int K = std::min(k_draft, kMaxSpecT - 1);

    // 1. Hybrid Draft: 0-GPU-cost SuffixDraftIndex (>= 4-gram exact match) OR Active-Vocab Masked 1207 MTP!
    std::vector<int32_t> batch_tokens(static_cast<size_t>(K + 1), 0);
    batch_tokens[0] = current_token;
    auto t_ph0 = std::chrono::steady_clock::now();

    if (use_cuda_graph_ && !exl3_force_reference()) {
        if (decode_graph_a_.is_captured() || decode_graph_b_.is_captured()) {
            decode_graph_a_.reset();
            decode_graph_b_.reset();
        }
        if (captured_mtp_k_ != K) {
            mtp_draft_graph_.reset();
            verify_graph_a_.reset();
            verify_graph_b_.reset();
            captured_mtp_k_ = K;
        }
    }

    bool used_suffix = false;
    int matched_ng = 0;
    if (use_suffix_draft_) {
        std::vector<int32_t> suf_drafts;
        const int n_suf = active_suffix().draft(current_token, K, 4, suf_drafts, false, &matched_ng);
        if (n_suf >= K && matched_ng >= 4) {
            used_suffix = true;
            for (int k = 0; k < K; ++k) batch_tokens[static_cast<size_t>(k + 1)] = suf_drafts[static_cast<size_t>(k)];
        }
    }

    if (!used_suffix) {
        active_suffix().mark_vocab_token(current_token);
        cudaMemcpyAsync(d_active_vocab_mask_, active_suffix().active_vocab_blocks(),
                        static_cast<size_t>(maxout::SuffixDraftIndex::kVocabBlockWords) * sizeof(uint64_t),
                        cudaMemcpyHostToDevice, stream_);

        if (use_cuda_graph_ && !exl3_force_reference()) {
            const int32_t mpos = mtp_seq_pos_;
            cudaMemcpyAsync(d_mtp_draft_tokens_, &current_token, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(d_mtp_pos_, &mpos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            if (!mtp_draft_graph_.is_captured()) {
                cudaStreamSynchronize(stream_);
                if (!mtp_draft_graph_.begin_capture(stream_, err)) return false;
                emit_mtp_draft_chain(K);
                if (!mtp_draft_graph_.end_capture(stream_, 4, err)) return false;
            }
            if (!mtp_draft_graph_.launch(stream_, err)) return false;
            cudaMemcpyAsync(batch_tokens.data(), d_mtp_draft_tokens_, static_cast<size_t>(K + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
        } else {
            float* cur_streams = d_mtp_prev_streams_;
            float* next_streams = d_mtp_streams_;
            int32_t tok_in = current_token;
            int draft_pos = mtp_seq_pos_;
            for (int k = 0; k < K; ++k) {
                int32_t dtok = 0;
                if (!forward_mtp_draft_step(tok_in, draft_pos + k, cur_streams, next_streams, dtok, err)) return false;
                batch_tokens[static_cast<size_t>(k + 1)] = dtok;
                tok_in = dtok;
                std::swap(cur_streams, next_streams);
            }
        }
    }
    auto t_ph1 = std::chrono::steady_clock::now();

    // 2. Verify all K+1 tokens in ONE batched trunk pass (100% unmasked -> strictly lossless!)
    std::vector<int32_t> verified;
    if (!forward_verify_batch(batch_tokens.data(), K + 1, verified, err)) return false;
    auto t_ph2 = std::chrono::steady_clock::now();

    // 3. Exact greedy acceptance check
    int n_acc = 0;
    while (n_acc < K && verified[static_cast<size_t>(n_acc)] == batch_tokens[static_cast<size_t>(n_acc + 1)]) {
        out_emitted.push_back(batch_tokens[static_cast<size_t>(n_acc + 1)]);
        ++n_acc;
    }
    // Always append bonus verified token at position n_acc!
    out_emitted.push_back(verified[static_cast<size_t>(n_acc)]);
    accepted_drafts = n_acc;

    // 4. Refresh MTP KV cache positions with TRUE trunk hidden states BEFORE updating d_mtp_prev_streams_!
    // When Suffix skipped MTP draft, position mtp_seq_pos_+0 was not written yet -> refresh it too!
    if (used_suffix) {
        fill_mtp_kv_token(d_token_ids_, mtp_seq_pos_, d_mtp_prev_streams_);
    }
    if (n_acc > 0) {
        fill_mtp_kv_batch(d_token_ids_ + 1, mtp_seq_pos_ + 1, d_streams_, n_acc);
    }
    // Snapshot accepted pre-mixer stream stack for the next round!
    cudaMemcpyAsync(d_mtp_prev_streams_,
                    d_streams_ + static_cast<size_t>(n_acc) * 8192ULL,
                    8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    if (profile_mtp_) cudaStreamSynchronize(stream_);
    auto t_ph3 = std::chrono::steady_clock::now();

    // 5. Advance PLE + ALL 30 GDN recurrent states by accepted rows [1..n_acc] in 3 GPU launches total!
    if (n_acc > 0) {
        const auto& lw_ple = weights_.layers()[1];
        if (lw_ple.ple.present) {
            launch_ple_dilated_conv_add_f32(
                d_streams_,  // already snapshotted & used by fill_mtp_kv_batch above
                ple_conv_state_,
                d_spec_ple_gval_ + 8192,
                d_spec_ple_nconv_ + 8192,
                lw_ple.ple.conv1d.ptr, n_acc, stream_);
        }
        launch_gdn_commit_all30_f32(
            reinterpret_cast<const GdnCommitLayerEntry*>(d_gdn_commit_entries_),
            static_cast<int>(gdn_ssm_.size()), n_acc, stream_);
        launch_qsa_pool_index_keys_commit_all10_tree(
            reinterpret_cast<const QsaIdxCommitLayerEntry*>(d_qsa_idx_commit_entries_),
            qsa_raw_k_tail_[0], d_spec_qsa_idx_k_, kMaxSpecT, d_block_table_,
            nullptr, cfg_.num_full_layers(), seq_pos_, n_acc,
            cfg_.rope_theta, cfg_.rms_norm_eps, stream_);
    }

    // 6. Update Suffix index, active vocab chunks, PLE 2-token history & drift-free sequence positions
    active_suffix().append_tokens(batch_tokens.data(), n_acc + 1);
    active_suffix().mark_vocab_token(verified[static_cast<size_t>(n_acc)]);
    active_suffix().note_round_outcome(used_suffix, matched_ng, n_acc);

    std::vector<int32_t> full_hist = {ple_token_hist_[0], ple_token_hist_[1]};
    for (int i = 0; i <= n_acc; ++i) full_hist.push_back(batch_tokens[static_cast<size_t>(i)]);
    ple_token_hist_[0] = full_hist[full_hist.size() - 2];
    ple_token_hist_[1] = full_hist[full_hist.size() - 1];

    seq_pos_ += (n_acc + 1);
    mtp_seq_pos_ += (n_acc + 1);
    cudaStreamSynchronize(stream_);
    if (profile_mtp_) {
        auto t_ph4 = std::chrono::steady_clock::now();
        mtp_timing_.draft  += std::chrono::duration<double, std::milli>(t_ph1 - t_ph0).count();
        mtp_timing_.verify += std::chrono::duration<double, std::milli>(t_ph2 - t_ph1).count();
        mtp_timing_.mtp_kv += std::chrono::duration<double, std::milli>(t_ph3 - t_ph2).count();
        mtp_timing_.commit += std::chrono::duration<double, std::milli>(t_ph4 - t_ph3).count();
        mtp_timing_.rounds += 1;
        mtp_timing_.emitted += (n_acc + 1);
        if (used_suffix) mtp_timing_.suffix_rounds += 1;
    }
    return true;
}

// =============================================================================
// Wave D7b: Zero-Extra-VRAM Lossless Adaptive 1-Fork / 2-Fork Speculative Tree Verify (T = 9!)
// =============================================================================
namespace {

void build_spec_tree_meta(const int8_t* parent, int T, SpecTreeMeta& out) {
    std::memset(&out, 0, sizeof(out));
    out.fork_save_at[0] = -1; out.fork_save_at[1] = -1;
    out.fork_load_at[0] = -1; out.fork_load_at[1] = -1;
    out.fork_load_slot[0] = 0; out.fork_load_slot[1] = 0;

    int num_saves = 0;
    int num_loads = 0;
    for (int t = 0; t < T; ++t) {
        out.parent[t] = parent[t];
        if (t == 0) {
            out.depth[0] = 0;
            out.anc_mask[0] = 1u;
        } else {
            const int p = static_cast<int>(parent[t]);
            out.depth[t] = static_cast<int8_t>(out.depth[p] + 1);
            out.anc_mask[t] = static_cast<uint16_t>(out.anc_mask[p] | (1u << t));
            if (p != t - 1 && num_loads < 2) {
                int slot = -1;
                for (int s = 0; s < num_saves; ++s) {
                    if (out.fork_save_at[s] == p) { slot = s; break; }
                }
                if (slot < 0 && num_saves < 2) {
                    slot = num_saves++;
                    out.fork_save_at[slot] = static_cast<int8_t>(p);
                }
                if (slot >= 0) {
                    out.fork_load_at[num_loads] = static_cast<int8_t>(t);
                    out.fork_load_slot[num_loads] = static_cast<int8_t>(slot);
                    ++num_loads;
                }
            }
        }
        // Walk ancestors backwards up to 9 steps to fill gdn_anc[t][0..2] (3,2,1-ago) and ple_anc[t][0..2] (9,6,3-ago)
        int cur = t;
        int steps_back[10];
        for (int k = 1; k <= 9; ++k) {
            if (cur >= 0) cur = static_cast<int>(parent[cur]);
            else          cur -= 1;
            steps_back[k] = cur;
        }
        out.gdn_anc[t][0] = static_cast<int8_t>(steps_back[3]);
        out.gdn_anc[t][1] = static_cast<int8_t>(steps_back[2]);
        out.gdn_anc[t][2] = static_cast<int8_t>(steps_back[1]);
        out.ple_anc[t][0] = static_cast<int8_t>(steps_back[9]);
        out.ple_anc[t][1] = static_cast<int8_t>(steps_back[6]);
        out.ple_anc[t][2] = static_cast<int8_t>(steps_back[3]);
    }
}

}  // namespace

void Qwen4CudaRunner::emit_mtp_tree_phase1(int L1) {
    const auto& mtp = weights_.mtp();
    const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
    const int mod_cap = mtp_ring_stride_;
    const auto& lw = mtp.layer0;

    for (int k = 0; k < L1; ++k) {
        const float* in_streams = (k == 0) ? d_mtp_prev_streams_ : (d_mtp_streams_ + static_cast<size_t>(k - 1) * 8192ULL);
        float* out_streams = d_mtp_streams_ + static_cast<size_t>(k) * 8192ULL;

        launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_mtp_draft_tokens_ + k, d_emb_, 1, stream_);
        launch_rmsnorm_gemma_f16(d_emb_, mtp.pre_fc_norm_embedding.ptr, true, d_mixed_, 1, 2048, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_embedding, d_mixed_, d_mtp_proj_e_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
        launch_rmsnorm_gemma_f32_to_f16(in_streams, mtp.pre_fc_norm_hidden.ptr, d_mtp_hid_norm_, 1, 8192, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_hidden, d_mtp_hid_norm_, d_mtp_proj_h_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 4, stream_);
        launch_mtp_combine_streams_f32(d_mtp_proj_h_, d_mtp_proj_e_, out_streams, 1, stream_);

        launch_hc_mix_f16(cublas_, lw.attn_hc, out_streams, d_mixed_, d_post_,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_, hc_fork(1));
        emit_qsa_in_proj(lw, 1, false);
        launch_qsa_prep_and_write_k4v4_devpos_ring(
            d_qkv_, d_k_, d_v_, nullptr,
            lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
            d_q_, d_q_gate_, d_idx_q_,
            kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            kv_pool_.pk_layer_ptr(mtp_qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(mtp_qsa_idx)],
            d_mtp_bt_, d_mtp_pos_, k, mod_cap, cfg_.mtp_rope_theta, cfg_.rms_norm_eps, stream_);
        launch_qsa_attn_k4v4_paged_devpos_ring(
            d_q_, d_q_gate_, kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            d_mtp_bt_, d_z_, d_mtp_pos_, k, mod_cap, cfg_.indexer_block_topk(), stream_);
        launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);

        launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, out_streams, d_branch_, d_post_, d_mixed_, d_post_,
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_, hc_fork(1));
        emit_moe(lw, 1);
        launch_hc_apply_f32(out_streams, d_branch_, d_post_, 1, cfg_.hc_count, cfg_.hidden_size, stream_);

        launch_hc_mix_f16(cublas_, mtp.final_mixer, out_streams, d_mixed_, nullptr,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
        launch_exl3_lm_head_masked_m1(weights_.lm_head(), d_mixed_, d_logits_, d_exl3_xh_, d_active_vocab_mask_, stream_);
        launch_argmax_f16_masked_top2(
            d_logits_,
            d_mtp_draft_tokens_ + (k + 1),
            d_mtp_top2_tokens_ + (k + 1),
            d_mtp_margins_ + k,
            cfg_.vocab_size,
            d_active_vocab_mask_,
            stream_
        );
        emit_draft_mirror_copy(d_mtp_draft_tokens_, k + 1, 1, 0);
    }
}

void Qwen4CudaRunner::emit_mtp_tree_phase2(int n_steps) {
    const auto& mtp = weights_.mtp();
    const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
    const int mod_cap = mtp_ring_stride_;
    const auto& lw = mtp.layer0;

    float* cur_streams = d_mtp_streams_ + 10ULL * 8192ULL;
    float* next_streams = d_mtp_streams_ + 11ULL * 8192ULL;
    for (int k = 0; k < n_steps; ++k) {
        launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_mtp_p2_tokens_ + k, d_emb_, 1, stream_);
        launch_rmsnorm_gemma_f16(d_emb_, mtp.pre_fc_norm_embedding.ptr, true, d_mixed_, 1, 2048, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_embedding, d_mixed_, d_mtp_proj_e_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
        launch_rmsnorm_gemma_f32_to_f16(cur_streams, mtp.pre_fc_norm_hidden.ptr, d_mtp_hid_norm_, 1, 8192, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_hidden, d_mtp_hid_norm_, d_mtp_proj_h_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 4, stream_);
        launch_mtp_combine_streams_f32(d_mtp_proj_h_, d_mtp_proj_e_, next_streams, 1, stream_);

        launch_hc_mix_f16(cublas_, lw.attn_hc, next_streams, d_mixed_, d_post_,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_, hc_fork(1));
        emit_qsa_in_proj(lw, 1, false);
        launch_qsa_prep_and_write_k4v4_devpos_ring(
            d_qkv_, d_k_, d_v_, nullptr,
            lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
            d_q_, d_q_gate_, d_idx_q_,
            kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            kv_pool_.pk_layer_ptr(mtp_qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(mtp_qsa_idx)],
            d_mtp_bt_, d_mtp_pos_, k, mod_cap, cfg_.mtp_rope_theta, cfg_.rms_norm_eps, stream_);
        launch_qsa_attn_k4v4_paged_devpos_ring(
            d_q_, d_q_gate_, kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            d_mtp_bt_, d_z_, d_mtp_pos_, k, mod_cap, cfg_.indexer_block_topk(), stream_);
        launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);

        launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, next_streams, d_branch_, d_post_, d_mixed_, d_post_,
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_, hc_fork(1));
        emit_moe(lw, 1);
        launch_hc_apply_f32(next_streams, d_branch_, d_post_, 1, cfg_.hc_count, cfg_.hidden_size, stream_);

        launch_hc_mix_f16(cublas_, mtp.final_mixer, next_streams, d_mixed_, nullptr,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
        launch_exl3_lm_head_masked_m1(weights_.lm_head(), d_mixed_, d_logits_, d_exl3_xh_, d_active_vocab_mask_, stream_);
        launch_argmax_f16_masked(d_logits_, d_mtp_p2_tokens_ + (k + 1), cfg_.vocab_size, d_active_vocab_mask_, stream_);
        emit_draft_mirror_copy(d_mtp_p2_tokens_, k + 1, 1, kDraftMirrorP2Base);
        std::swap(cur_streams, next_streams);
    }
}

void Qwen4CudaRunner::emit_mtp_tree_phase2_beam(int num_beams, int n_steps) {
    const auto& mtp = weights_.mtp();
    const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
    const int mod_cap = mtp_ring_stride_;
    const auto& lw = mtp.layer0;
    const auto* d_beam = reinterpret_cast<const MtpBeamMeta*>(d_mtp_beam_meta_);

    float* cur_streams = d_mtp_streams_ + 4ULL * 8192ULL;   // slots 4..6
    float* next_streams = d_mtp_streams_ + 7ULL * 8192ULL;  // slots 7..9
    for (int s = 0; s < n_steps; ++s) {
        launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_mtp_p2_tokens_ + s * num_beams, d_emb_, num_beams, stream_);
        launch_rmsnorm_gemma_f16(d_emb_, mtp.pre_fc_norm_embedding.ptr, true, d_mixed_, num_beams, 2048, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_embedding, d_mixed_, d_mtp_proj_e_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, num_beams, stream_);
        launch_rmsnorm_gemma_f32_to_f16(cur_streams, mtp.pre_fc_norm_hidden.ptr, d_mtp_hid_norm_, num_beams, 8192, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_hidden, d_mtp_hid_norm_, d_mtp_proj_h_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, num_beams * 4, stream_);
        launch_mtp_combine_streams_f32(d_mtp_proj_h_, d_mtp_proj_e_, next_streams, num_beams, stream_);

        launch_hc_mix_f16(cublas_, lw.attn_hc, next_streams, d_mixed_, d_post_,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, num_beams, cfg_.rms_norm_eps, stream_, hc_fork(num_beams));
        emit_qsa_in_proj(lw, num_beams, false);
        launch_qsa_prep_and_write_k4v4_mtp_beam(
            d_qkv_, d_k_, d_v_, nullptr,
            lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr,
            d_q_, d_q_gate_, d_idx_q_,
            kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            d_mtp_bt_, d_beam, s, mod_cap, cfg_.mtp_rope_theta, cfg_.rms_norm_eps, stream_, num_beams);
        launch_qsa_attn_k4v4_paged_mtp_beam(
            d_q_, d_q_gate_, kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            d_mtp_bt_, d_z_, d_beam, s, mod_cap, stream_, num_beams);
        launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, num_beams, stream_);

        launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, next_streams, d_branch_, d_post_, d_mixed_, d_post_,
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, num_beams, cfg_.rms_norm_eps, stream_, hc_fork(num_beams));
        emit_moe(lw, num_beams);
        launch_hc_apply_f32(next_streams, d_branch_, d_post_, num_beams, cfg_.hc_count, cfg_.hidden_size, stream_);

        launch_hc_mix_f16(cublas_, mtp.final_mixer, next_streams, d_mixed_, nullptr,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, num_beams, cfg_.rms_norm_eps, stream_);
        launch_exl3_lm_head_masked_m16(weights_.lm_head(), d_mixed_, d_logits_, d_exl3_xh_, d_active_vocab_mask_, num_beams, stream_);
        launch_argmax_f16_masked_batch(d_logits_, d_mtp_p2_tokens_ + (s + 1) * num_beams, num_beams, cfg_.vocab_size, d_active_vocab_mask_, stream_);
        std::swap(cur_streams, next_streams);
    }
}

void Qwen4CudaRunner::emit_verify_tree_embed_and_layer0(int T) {
    const auto* d_meta = reinterpret_cast<const SpecTreeMeta*>(d_spec_tree_meta_);
    launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_token_ids_, d_emb_, T, stream_);
    launch_hc_expand_f32(d_emb_, d_streams_, T, cfg_.hidden_size, stream_);

    const auto& lw = weights_.layers()[0];
    launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_, hc_fork(T));
    const size_t g_off_qkv = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 8192ULL;
    const size_t g_off_ab  = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 32ULL;
    half* qkv_dst = d_spec_gdn_qkv_ + g_off_qkv;
    half* conv_dst = d_spec_gdn_conv_ + g_off_qkv;
    half* a_dst = d_spec_gdn_a_ + g_off_ab;
    half* b_dst = d_spec_gdn_b_ + g_off_ab;
    emit_gdn_in_proj(lw, qkv_dst, a_dst, b_dst, T);
    launch_gdn_conv1d_silu_verify_tree_f16(qkv_dst, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)], conv_dst, d_meta, T, 8192, stream_);
    launch_gdn_recurrence_verify_tree_f32(conv_dst, a_dst, b_dst, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                          gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, d_meta, T, stream_);
    launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, T, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);

    launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_, hc_fork(T));
    emit_moe(lw, T);
    launch_hc_apply_f32(d_streams_, d_branch_, d_post_, T, cfg_.hc_count, cfg_.hidden_size, stream_);
}

void Qwen4CudaRunner::emit_verify_tree_layers1_to_end(int T) {
    const auto* d_meta = reinterpret_cast<const SpecTreeMeta*>(d_spec_tree_meta_);
    bool pending_mlp_apply = false;   // residual apply of layer l fused into the first norm of layer l + 1
    for (int l = 1; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = weights_.layers()[static_cast<size_t>(l)];
        if (lw.ple.present) {
            launch_ng8_ple_dequant_f16(d_ple_packed_, d_ple_uheads_, ple_head_bias_,
                                       d_ple_urows_, T * 16, stream_);
            launch_ple_scatter_f16(d_ple_urows_, d_ple_inv_, d_ple_emb_, T, stream_);
            launch_ple_kv_proj_m_fast(d_ple_emb_,
                                      reinterpret_cast<const half*>(lw.ple.key_proj.ptr),
                                      reinterpret_cast<const half*>(lw.ple.value_proj.ptr),
                                      d_ple_keys_, d_ple_vals_, T, stream_);
            launch_ple_gate_norm_f16(d_ple_keys_, d_ple_vals_, d_streams_,
                                     lw.ple.norm_key.ptr, lw.ple.norm_query.ptr, lw.ple.norm_conv.ptr,
                                     d_spec_ple_gval_, d_spec_ple_nconv_, T, cfg_.rms_norm_eps, stream_);
            launch_ple_dilated_conv_verify_tree_f32(d_streams_, ple_conv_state_, d_spec_ple_gval_, d_spec_ple_nconv_, lw.ple.conv1d.ptr, d_meta, T, stream_);
        }

        if (pending_mlp_apply) {
            launch_hc_apply_and_mix_f16(cublas_, lw.attn_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                        d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_, hc_fork(T));
        } else {
            launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                              d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_, hc_fork(T));
        }
        pending_mlp_apply = false;
        if (lw.is_linear) {
            const size_t g_off_qkv = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 8192ULL;
            const size_t g_off_ab  = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 32ULL;
            half* qkv_dst = d_spec_gdn_qkv_ + g_off_qkv;
            half* conv_dst = d_spec_gdn_conv_ + g_off_qkv;
            half* a_dst = d_spec_gdn_a_ + g_off_ab;
            half* b_dst = d_spec_gdn_b_ + g_off_ab;
            emit_gdn_in_proj(lw, qkv_dst, a_dst, b_dst, T);
            launch_gdn_conv1d_silu_verify_tree_f16(qkv_dst, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)], conv_dst, d_meta, T, 8192, stream_);
            launch_gdn_recurrence_verify_tree_f32(conv_dst, a_dst, b_dst, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                                  gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, d_meta, T, stream_);
            launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, T, cfg_.rms_norm_eps, stream_);
            launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        } else {
            emit_qsa_in_proj(lw, T, true);
            half* spec_idx_k = d_spec_qsa_idx_k_ + static_cast<size_t>(lw.qsa_idx) * kMaxSpecT * 128ULL;
            launch_qsa_prep_and_write_k4v4_batch_tree(
                d_qkv_, d_k_, d_v_, d_idx_qk_,
                lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
                d_q_, d_q_gate_, d_idx_q_,
                kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                kv_pool_.pk_layer_ptr(lw.qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(lw.qsa_idx)],
                d_block_table_, T, d_seq_pos_, d_meta, cfg_.rope_theta, cfg_.rms_norm_eps, stream_, spec_idx_k);
            launch_qsa_indexer_topk_tree_devpos(
                d_idx_q_, d_idx_qk_, lw.qsa.index_k_norm.ptr,
                qsa_raw_k_tail_[static_cast<size_t>(lw.qsa_idx)],
                kv_pool_.pk_layer_ptr(lw.qsa_idx), d_block_table_,
                d_idx_scores_, d_sel_blocks_, T, d_seq_pos_, d_meta,
                idx_score_stride_, cfg_.indexer_block_topk(), cfg_.rope_theta, cfg_.rms_norm_eps, stream_);
            launch_qsa_attn_k4v4_paged_batch_tree(
                d_q_, d_q_gate_, kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                d_block_table_, d_sel_blocks_, d_z_, T, d_seq_pos_, d_meta, cfg_.indexer_block_topk(), stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        }

        launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_, hc_fork(T));
        emit_moe(lw, T);
        if ((graph_fork_ & 16) != 0 && l + 1 < cfg_.num_hidden_layers &&
            !weights_.layers()[static_cast<size_t>(l + 1)].ple.present) {
            pending_mlp_apply = true;   // as emit_multi_w_layers1_to_end
        } else {
            launch_hc_apply_f32(d_streams_, d_branch_, d_post_, T, cfg_.hc_count, cfg_.hidden_size, stream_);
        }
    }

    launch_hc_mix_f16(cublas_, weights_.final_mixer(), d_streams_, d_mixed_, nullptr,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, weights_.lm_head(), d_mixed_, d_logits_,
                           d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
    launch_argmax_f16(d_logits_, d_spec_argmax_, T, cfg_.vocab_size, stream_);
}

bool Qwen4CudaRunner::decode_mtp_tree_round(
    int32_t current_token,
    std::vector<int32_t>& out_emitted,
    int& accepted_drafts,
    std::string* err,
    int tree_t
) {
    claim_single_stream_graphs();
    const int T = (tree_t == 9) ? 9 : 13;
    const int K = T - 1;
    const int L1 = (T == 9) ? 5 : 4;
    if (!weights_.mtp().loaded || !has_mtp_prev_streams_ || !use_cuda_graph_ ||
        exl3_force_reference()) {
        return decode_mtp_round(current_token, 4, out_emitted, accepted_drafts, err);
    }
    if (!ensure_pages_for(seq_pos_ + T, err)) return false;
    if (decode_graph_a_.is_captured() || decode_graph_b_.is_captured()) {
        decode_graph_a_.reset();
        decode_graph_b_.reset();
    }
    if (captured_tree_t_ != T) {
        mtp_tree_p1_graph_.reset();
        verify_tree_graph_a_.reset();
        verify_tree_graph_b_.reset();
        captured_tree_t_ = T;
    }

    out_emitted.clear();
    accepted_drafts = 0;

    float tau = (T == 9) ? 2.2f : 1.8f;
    if (const char* env_t = std::getenv("QWEN4_TREE_TAU")) {
        float v = static_cast<float>(std::atof(env_t));
        if (v > 0.0f) tau = v;
    }

    int32_t batch_tokens[kMaxSpecT] = {};
    int8_t  parent[kMaxSpecT] = {};
    for (int t = 0; t < T; ++t) parent[t] = static_cast<int8_t>(t - 1);
    batch_tokens[0] = current_token;

    // Combined PLE buffers filled incrementally across 3 overlapped GPU phases (0 exposed NVMe wait!)
    std::vector<uint16_t> comb_packed;
    std::vector<uint8_t>  comb_uheads;
    std::vector<int32_t>  comb_inv(static_cast<size_t>(T) * 16ULL, 0);
    comb_packed.reserve(static_cast<size_t>(T) * 16ULL * 65ULL);
    comb_uheads.reserve(static_cast<size_t>(T) * 16ULL);

    auto fetch_ple_subset = [&](const int* nodes, int count) -> bool {
        if (count <= 0) return true;
        std::vector<int64_t> sub_rids;
        std::vector<uint8_t> sub_hids;
        sub_rids.reserve(static_cast<size_t>(count) * 16ULL);
        sub_hids.reserve(static_cast<size_t>(count) * 16ULL);
        std::vector<int64_t> r16;
        std::vector<uint8_t> h16;
        for (int i = 0; i < count; ++i) {
            const int t = nodes[i];
            const int p1 = static_cast<int>(parent[t]);
            const int32_t tok0 = batch_tokens[t];
            const int32_t tok1 = (p1 >= 0) ? batch_tokens[p1] : ple_token_hist_[1];
            const int p2 = (p1 >= 0) ? static_cast<int>(parent[p1]) : -2;
            const int32_t tok2 = (p2 >= 0) ? batch_tokens[p2] : ((p1 >= 0) ? ple_token_hist_[1] : ple_token_hist_[0]);
            const int32_t tri[3] = {tok2, tok1, tok0};
            ple_reader_.compute_ngram_ids(tri, 3, 1, r16, h16);
            sub_rids.insert(sub_rids.end(), r16.begin(), r16.end());
            sub_hids.insert(sub_hids.end(), h16.begin(), h16.end());
        }
        std::vector<uint16_t> sp;
        std::vector<uint8_t> su;
        std::vector<int32_t> si;
        if (!ple_reader_.gather_unique_rows(sub_rids, sub_hids, sp, su, si, 64, err)) return false;
        const int32_t u_base = static_cast<int32_t>(comb_uheads.size());
        comb_packed.insert(comb_packed.end(), sp.begin(), sp.end());
        comb_uheads.insert(comb_uheads.end(), su.begin(), su.end());
        for (int i = 0; i < count; ++i) {
            const int t = nodes[i];
            for (int h = 0; h < 16; ++h) {
                comb_inv[static_cast<size_t>(t) * 16ULL + h] = u_base + si[static_cast<size_t>(i) * 16ULL + h];
            }
        }
        return true;
    };

    auto t_ph0 = std::chrono::steady_clock::now();

    // 1. Suffix Fast Path: 0-GPU-cost >=4-gram match fills full K linear chain!
    bool used_suffix = false;
    int matched_ng = 0;
    int rem_nodes[kMaxSpecT];
    int rem_count = 0;
    if (use_suffix_draft_) {
        std::vector<int32_t> suf_drafts;
        const int n_suf = active_suffix().draft(current_token, K, 4, suf_drafts, false, &matched_ng);
        if (n_suf >= K && matched_ng >= 4) {
            used_suffix = true;
            for (int k = 0; k < K; ++k) batch_tokens[k + 1] = suf_drafts[static_cast<size_t>(k)];
            for (int t = 0; t < T; ++t) rem_nodes[rem_count++] = t;
        }
    }

    if (!used_suffix) {
        active_suffix().mark_vocab_token(current_token);
        cudaMemcpyAsync(d_active_vocab_mask_, active_suffix().active_vocab_blocks(),
                        static_cast<size_t>(maxout::SuffixDraftIndex::kVocabBlockWords) * sizeof(uint64_t),
                        cudaMemcpyHostToDevice, stream_);

        // Phase 1: Draft L1 primary tokens + top2 + margins inside static CUDA Graph!
        const int32_t mpos = mtp_seq_pos_;
        cudaMemcpyAsync(d_mtp_draft_tokens_, &current_token, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_mtp_pos_, &mpos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        if (!mtp_tree_p1_graph_.is_captured()) {
            cudaStreamSynchronize(stream_);
            if (!mtp_tree_p1_graph_.begin_capture(stream_, err)) return false;
            emit_mtp_tree_phase1(L1);
            if (!mtp_tree_p1_graph_.end_capture(stream_, 5, err)) return false;
        }
        if (!mtp_tree_p1_graph_.launch(stream_, err)) return false;
        (void)cudaStreamQuery(stream_);

        // OVERLAP 1: While Phase-1 MTP runs on GPU (~1.6 ms), fetch root Token 0's 16 PLE rows!
        const int root_only[1] = {0};
        if (!fetch_ple_subset(root_only, 1)) return false;

        int32_t top1_h[8] = {};
        int32_t top2_h[8] = {};
        float   margins_h[8] = {};
        cudaMemcpyAsync(top1_h, d_mtp_draft_tokens_, static_cast<size_t>(L1 + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(top2_h, d_mtp_top2_tokens_, static_cast<size_t>(L1 + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(margins_h, d_mtp_margins_, static_cast<size_t>(L1) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);

        for (int k = 1; k <= L1; ++k) batch_tokens[k] = top1_h[k];

        if (T == 13) {
            // Wave D8 Adaptive Parallel-Beam Tree (T=13, L1=4):
            // Find 2 lowest-margin positions (i0, i1) among 0..3 -> sort as b0 < b1
            int i0 = 0, i1 = 1;
            if (margins_h[1] < margins_h[0]) { i0 = 1; i1 = 0; }
            for (int k = 2; k < 4; ++k) {
                if (margins_h[k] < margins_h[i0]) { i1 = i0; i0 = k; }
                else if (margins_h[k] < margins_h[i1]) { i1 = k; }
            }
            const int b0 = std::min(i0, i1);
            const int b1 = std::max(i0, i1);
            const float min_m = margins_h[i0];

            if (min_m >= tau) {
                // High-Confidence Mode (e.g., json_tool): depth-10 linear spine (nodes 5..10) + 2 FREE top2 leaves (11, 12)!
                batch_tokens[11] = top2_h[b0 + 1]; parent[11] = static_cast<int8_t>(b0);
                batch_tokens[12] = top2_h[b1 + 1]; parent[12] = static_cast<int8_t>(b1);
                const int32_t p2_start_tok = batch_tokens[4];
                const int32_t p2_mtp_pos = mtp_seq_pos_ + 4;
                cudaMemcpyAsync(d_mtp_streams_ + 10ULL * 8192ULL,
                                d_mtp_streams_ + 3ULL * 8192ULL,
                                8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(d_mtp_p2_tokens_, &p2_start_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_mtp_pos_, &p2_mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
                if (!mtp_tree_p2_lin6_graph_.is_captured()) {
                    cudaStreamSynchronize(stream_);
                    if (!mtp_tree_p2_lin6_graph_.begin_capture(stream_, err)) return false;
                    emit_mtp_tree_phase2(6);
                    if (!mtp_tree_p2_lin6_graph_.end_capture(stream_, 12, err)) return false;
                }
                if (!mtp_tree_p2_lin6_graph_.launch(stream_, err)) return false;
                (void)cudaStreamQuery(stream_);

                // OVERLAP 2: Fetch PLE rows for all 6 known nodes {1, 2, 3, 4, 11, 12} during 6-step linear draft!
                const int p1_nodes[6] = {1, 2, 3, 4, 11, 12};
                if (!fetch_ple_subset(p1_nodes, 6)) return false;

                int32_t p2_out[7] = {};
                cudaMemcpyAsync(p2_out, d_mtp_p2_tokens_, 7ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                for (int i = 0; i < 6; ++i) {
                    batch_tokens[5 + i] = p2_out[i + 1];
                    rem_nodes[rem_count++] = 5 + i;
                }
            } else {
                // Branching Mode (code_edit, prose_tech): 2 batched M=3 MTP steps (~0.9 ms!) expand ALL 3 beams in parallel!
                // Beam 0 (main spine): 4 -> 5 -> 6
                // Beam 1 (Fork 0 @ b0): 7 (free top2) -> 8 -> 9
                // Beam 2 (Fork 1 @ b1): 10 (free top2) -> 11 -> 12
                parent[5] = 4; parent[6] = 5;
                batch_tokens[7] = top2_h[b0 + 1]; parent[7] = static_cast<int8_t>(b0); parent[8] = 7; parent[9] = 8;
                batch_tokens[10] = top2_h[b1 + 1]; parent[10] = static_cast<int8_t>(b1); parent[11] = 10; parent[12] = 11;

                MtpBeamMeta bm{};
                bm.prefix_len[0] = mtp_seq_pos_ + 4;
                bm.prefix_len[1] = mtp_seq_pos_ + b0 + 1;
                bm.prefix_len[2] = mtp_seq_pos_ + b1 + 1;
                bm.base_write_pos = mtp_seq_pos_ + 4;
                const int32_t beam_in[3] = {batch_tokens[4], batch_tokens[7], batch_tokens[10]};
                cudaMemcpyAsync(d_mtp_beam_meta_, &bm, sizeof(MtpBeamMeta), cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_mtp_p2_tokens_, beam_in, 3ULL * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_mtp_streams_ + 4ULL * 8192ULL, d_mtp_streams_ + 3ULL * 8192ULL, 8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(d_mtp_streams_ + 5ULL * 8192ULL, d_mtp_streams_ + static_cast<size_t>(b0) * 8192ULL, 8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(d_mtp_streams_ + 6ULL * 8192ULL, d_mtp_streams_ + static_cast<size_t>(b1) * 8192ULL, 8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);

                if (!mtp_tree_beam3_graph_.is_captured()) {
                    cudaStreamSynchronize(stream_);
                    if (!mtp_tree_beam3_graph_.begin_capture(stream_, err)) return false;
                    emit_mtp_tree_phase2_beam(3, 2);
                    if (!mtp_tree_beam3_graph_.end_capture(stream_, 13, err)) return false;
                }
                if (!mtp_tree_beam3_graph_.launch(stream_, err)) return false;
                (void)cudaStreamQuery(stream_);

                // OVERLAP 2: Fetch PLE rows for all 6 known nodes {1, 2, 3, 4, 7, 10} while batched M=3 runs (~0.9 ms)!
                const int p1_nodes[6] = {1, 2, 3, 4, 7, 10};
                if (!fetch_ple_subset(p1_nodes, 6)) return false;

                int32_t p2_out[9] = {};
                cudaMemcpyAsync(p2_out, d_mtp_p2_tokens_, 9ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                batch_tokens[5] = p2_out[3]; batch_tokens[6] = p2_out[6];
                batch_tokens[8] = p2_out[4]; batch_tokens[9] = p2_out[7];
                batch_tokens[11] = p2_out[5]; batch_tokens[12] = p2_out[8];
                const int new6[6] = {5, 6, 8, 9, 11, 12};
                for (int i = 0; i < 6; ++i) rem_nodes[rem_count++] = new6[i];
            }
        } else {
            // T == 9 legacy adaptive mode (L1=5) for direct A/B comparison!
            int b0 = -1, b1 = -1;
            for (int k = 0; k < L1; ++k) {
                if (margins_h[k] < tau) {
                    if (b0 < 0) b0 = k;
                    else if (b1 < 0) { b1 = k; break; }
                }
            }
            int p2_steps = 0;
            int p2_stream_src = 0;
            int32_t p2_start_tok = 0;
            int32_t p2_mtp_pos = 0;
            int p2_dst_nodes[3] = {6, 7, 8};
            int p1_ple_nodes[7];
            int p1_ple_count = 0;
            for (int k = 1; k <= L1; ++k) p1_ple_nodes[p1_ple_count++] = k;

            if (b0 < 0) {
                p2_steps = 3;
                p2_stream_src = L1 - 1;
                p2_start_tok = batch_tokens[L1];
                p2_mtp_pos = mtp_seq_pos_ + L1;
                parent[6] = 5; parent[7] = 6; parent[8] = 7;
            } else if (b1 < 0 || (b0 <= 1 && margins_h[b0] < 1.2f)) {
                batch_tokens[6] = top2_h[b0 + 1];
                parent[6] = static_cast<int8_t>(b0); parent[7] = 6; parent[8] = 7;
                p1_ple_nodes[p1_ple_count++] = 6;
                p2_steps = 2;
                p2_stream_src = b0;
                p2_start_tok = batch_tokens[6];
                p2_mtp_pos = mtp_seq_pos_ + b0 + 1;
                p2_dst_nodes[0] = 7; p2_dst_nodes[1] = 8;
            } else {
                batch_tokens[6] = top2_h[b0 + 1];
                parent[6] = static_cast<int8_t>(b0); parent[7] = 6;
                batch_tokens[8] = top2_h[b1 + 1];
                parent[8] = static_cast<int8_t>(b1);
                p1_ple_nodes[p1_ple_count++] = 6;
                p1_ple_nodes[p1_ple_count++] = 8;
                p2_steps = 1;
                p2_stream_src = b0;
                p2_start_tok = batch_tokens[6];
                p2_mtp_pos = mtp_seq_pos_ + b0 + 1;
                p2_dst_nodes[0] = 7;
            }
            cudaMemcpyAsync(d_mtp_streams_ + 10ULL * 8192ULL,
                            d_mtp_streams_ + static_cast<size_t>(p2_stream_src) * 8192ULL,
                            8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(d_mtp_p2_tokens_, &p2_start_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(d_mtp_pos_, &p2_mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            auto& g2 = mtp_tree_p2_graphs_[p2_steps - 1];
            if (!g2.is_captured()) {
                cudaStreamSynchronize(stream_);
                if (!g2.begin_capture(stream_, err)) return false;
                emit_mtp_tree_phase2(p2_steps);
                if (!g2.end_capture(stream_, 6 + p2_steps, err)) return false;
            }
            if (!g2.launch(stream_, err)) return false;
            (void)cudaStreamQuery(stream_);
            if (!fetch_ple_subset(p1_ple_nodes, p1_ple_count)) return false;
            int32_t p2_out[4] = {};
            cudaMemcpyAsync(p2_out, d_mtp_p2_tokens_, static_cast<size_t>(p2_steps + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            for (int i = 0; i < p2_steps; ++i) {
                batch_tokens[p2_dst_nodes[i]] = p2_out[i + 1];
                rem_nodes[rem_count++] = p2_dst_nodes[i];
            }
        }
    }
    auto t_ph1 = std::chrono::steady_clock::now();

    // 2. Verify ALL T tree nodes in ONE static 2-Graph unmasked trunk pass (100% strictly lossless!)
    SpecTreeMeta meta{};
    build_spec_tree_meta(parent, T, meta);
    const int32_t cur_pos = seq_pos_;
    cudaMemcpyAsync(d_spec_tree_meta_, &meta, sizeof(SpecTreeMeta), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_token_ids_, batch_tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_seq_pos_, &cur_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    if (!verify_tree_graph_a_.is_captured()) {
        cudaStreamSynchronize(stream_);
        if (!verify_tree_graph_a_.begin_capture(stream_, err)) return false;
        emit_verify_tree_embed_and_layer0(T);
        if (!verify_tree_graph_a_.end_capture(stream_, 10, err)) return false;
    }
    if (!verify_tree_graph_a_.launch(stream_, err)) return false;
    (void)cudaStreamQuery(stream_);

    // OVERLAP 3: While Layer 0 runs on GPU (~0.60 ms), fetch ONLY the remaining Phase-2 tokens' PLE rows!
    if (!fetch_ple_subset(rem_nodes, rem_count)) return false;

    const size_t fixed_u = static_cast<size_t>(T) * 16ULL;
    const size_t got_u = comb_uheads.size();
    if (got_u < fixed_u && got_u > 0) {
        comb_uheads.resize(fixed_u, comb_uheads[0]);
        comb_packed.resize(fixed_u * 65ULL);
        for (size_t u = got_u; u < fixed_u; ++u) {
            std::memcpy(comb_packed.data() + u * 65ULL, comb_packed.data(), 65ULL * sizeof(uint16_t));
        }
    }
    cudaMemcpyAsync(d_ple_packed_, comb_packed.data(), fixed_u * 65ULL * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_uheads_, comb_uheads.data(), fixed_u * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_inv_, comb_inv.data(), comb_inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    if (!verify_tree_graph_b_.is_captured()) {
        cudaStreamSynchronize(stream_);
        if (!verify_tree_graph_b_.begin_capture(stream_, err)) return false;
        emit_verify_tree_layers1_to_end(T);
        if (!verify_tree_graph_b_.end_capture(stream_, 11, err)) return false;
    }
    if (!verify_tree_graph_b_.launch(stream_, err)) return false;

    int32_t verified[kMaxSpecT] = {};
    cudaMemcpyAsync(verified, d_spec_argmax_, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    auto t_ph2 = std::chrono::steady_clock::now();

    // 3. Exact greedy tree walk starting at root node 0
    int8_t win_nodes[kMaxSpecT];
    int32_t win_toks[kMaxSpecT];
    int n_acc = 0;
    int cur = 0;
    bool fork_won = false;
    win_toks[0] = batch_tokens[0];
    while (true) {
        const int32_t target = verified[cur];
        int found = -1;
        for (int c = cur + 1; c < T; ++c) {
            if (parent[c] == cur && batch_tokens[c] == target) {
                found = c;
                break;
            }
        }
        if (found < 0) break;
        if (found != n_acc + 1) fork_won = true;
        win_nodes[n_acc] = static_cast<int8_t>(found);
        win_toks[n_acc + 1] = target;
        out_emitted.push_back(target);
        ++n_acc;
        cur = found;
    }
    out_emitted.push_back(verified[cur]);
    accepted_drafts = n_acc;

    // 4. Refresh MTP KV cache along winning path with TRUE trunk hidden states BEFORE updating d_mtp_prev_streams_!
    if (used_suffix) {
        fill_mtp_kv_token(d_token_ids_, mtp_seq_pos_, d_mtp_prev_streams_);
    }
    if (n_acc > 0) {
        if (!fork_won) {
            fill_mtp_kv_batch(d_token_ids_ + 1, mtp_seq_pos_ + 1, d_streams_, n_acc);
        } else {
            cudaMemcpyAsync(d_token_ids_ + 1, win_toks + 1, static_cast<size_t>(n_acc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            for (int i = 0; i < n_acc; ++i) {
                const int p_node = static_cast<int>(parent[win_nodes[i]]);
                cudaMemcpyAsync(d_pf_streams_ + static_cast<size_t>(i) * 8192ULL,
                                d_streams_ + static_cast<size_t>(p_node) * 8192ULL,
                                8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            }
            fill_mtp_kv_batch(d_token_ids_ + 1, mtp_seq_pos_ + 1, d_pf_streams_, n_acc);
        }
    }
    cudaMemcpyAsync(d_mtp_prev_streams_,
                    d_streams_ + static_cast<size_t>(cur) * 8192ULL,
                    8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    if (profile_mtp_) cudaStreamSynchronize(stream_);
    auto t_ph3 = std::chrono::steady_clock::now();

    // 5. Commit PLE + all 30 GDN layers along win_nodes + compact QSA KV slots if a fork branch won!
    if (n_acc > 0) {
        cudaMemcpyAsync(d_win_nodes_, win_nodes, static_cast<size_t>(n_acc) * sizeof(int8_t), cudaMemcpyHostToDevice, stream_);
        const auto& lw_ple = weights_.layers()[1];
        if (lw_ple.ple.present) {
            launch_ple_dilated_conv_commit_tree_f32(ple_conv_state_, d_spec_ple_nconv_, d_win_nodes_, n_acc, stream_);
        }
        launch_gdn_commit_all30_tree_f32(
            reinterpret_cast<const GdnCommitLayerEntry*>(d_gdn_commit_entries_),
            d_win_nodes_, static_cast<int>(gdn_ssm_.size()), n_acc, stream_);
        if (fork_won) {
            launch_qsa_kv_compact_tree(
                reinterpret_cast<const QsaCompactLayerEntry*>(d_qsa_compact_entries_),
                d_block_table_, d_win_nodes_, cfg_.num_full_layers(), seq_pos_, n_acc, stream_);
        }
        launch_qsa_pool_index_keys_commit_all10_tree(
            reinterpret_cast<const QsaIdxCommitLayerEntry*>(d_qsa_idx_commit_entries_),
            qsa_raw_k_tail_[0], d_spec_qsa_idx_k_, kMaxSpecT, d_block_table_,
            d_win_nodes_, cfg_.num_full_layers(), seq_pos_, n_acc,
            cfg_.rope_theta, cfg_.rms_norm_eps, stream_);
    }

    // 6. Update Suffix index, active vocab, PLE 2-token history & sequence positions
    active_suffix().append_tokens(win_toks, n_acc + 1);
    active_suffix().mark_vocab_token(verified[cur]);
    active_suffix().note_round_outcome(used_suffix, matched_ng, n_acc);

    std::vector<int32_t> full_hist = {ple_token_hist_[0], ple_token_hist_[1]};
    for (int i = 0; i <= n_acc; ++i) full_hist.push_back(win_toks[i]);
    ple_token_hist_[0] = full_hist[full_hist.size() - 2];
    ple_token_hist_[1] = full_hist[full_hist.size() - 1];

    seq_pos_ += (n_acc + 1);
    mtp_seq_pos_ += (n_acc + 1);
    cudaStreamSynchronize(stream_);
    if (profile_mtp_) {
        auto t_ph4 = std::chrono::steady_clock::now();
        mtp_timing_.draft  += std::chrono::duration<double, std::milli>(t_ph1 - t_ph0).count();
        mtp_timing_.verify += std::chrono::duration<double, std::milli>(t_ph2 - t_ph1).count();
        mtp_timing_.mtp_kv += std::chrono::duration<double, std::milli>(t_ph3 - t_ph2).count();
        mtp_timing_.commit += std::chrono::duration<double, std::milli>(t_ph4 - t_ph3).count();
        mtp_timing_.rounds += 1;
        mtp_timing_.emitted += (n_acc + 1);
        if (used_suffix) mtp_timing_.suffix_rounds += 1;
    }
    return true;
}

bool Qwen4CudaRunner::decode_mtp_adapt_tree_round(
    int32_t current_token,
    std::vector<int32_t>& out_emitted,
    int& accepted_drafts,
    std::string* err
) {
    claim_single_stream_graphs();
    constexpr int kMaxT = 9;
    constexpr int L1 = 3;
    if (!weights_.mtp().loaded || !has_mtp_prev_streams_ || !use_cuda_graph_ ||
        exl3_force_reference()) {
        return decode_mtp_round(current_token, 4, out_emitted, accepted_drafts, err);
    }
    if (!ensure_pages_for(seq_pos_ + kMaxT, err)) return false;
    if (decode_graph_a_.is_captured() || decode_graph_b_.is_captured()) {
        decode_graph_a_.reset();
        decode_graph_b_.reset();
    }

    out_emitted.clear();
    accepted_drafts = 0;

    float t1_lo = 1.3f;
    float t2_lo = 2.0f;
    if (const char* e1 = std::getenv("QWEN4_ADAPT_T1")) {
        float v = static_cast<float>(std::atof(e1));
        if (v > 0.0f) t1_lo = v;
    }
    if (const char* e2 = std::getenv("QWEN4_ADAPT_T2")) {
        float v = static_cast<float>(std::atof(e2));
        if (v > 0.0f) t2_lo = v;
    }

    int32_t batch_tokens[kMaxT] = {};
    int8_t  parent[kMaxT] = {-1, 0, 1, 2, 3, 4, 5, 6, 7};
    batch_tokens[0] = current_token;

    std::vector<uint16_t> comb_packed;
    std::vector<uint8_t>  comb_uheads;
    std::vector<int32_t>  comb_inv(static_cast<size_t>(kMaxT) * 16ULL, 0);
    comb_packed.reserve(static_cast<size_t>(kMaxT) * 16ULL * 65ULL);
    comb_uheads.reserve(static_cast<size_t>(kMaxT) * 16ULL);

    // Nodes whose PLE rows are read. With the early read, a draft node is read as soon as the draft graph has copied
    // its token to the host mirror, while the later draft steps run.
    // The reads of a part start at once (begin_gather) and run on the SSD while the host waits for the next tokens;
    // collect_ple() takes all results before the upload for layer 1.
    bool ple_done[kMaxT] = {};
    struct PlePart { int ticket; int count; int nodes[kMaxT]; };
    PlePart ple_parts[PleNvmeReader::kNumAsyncGathers];
    int n_ple_parts = 0;
    auto cancel_ple = [&]() {
        for (int i = 0; i < n_ple_parts; ++i) ple_reader_.cancel_gather(ple_parts[i].ticket);
        n_ple_parts = 0;
    };
    const ScopeExit ple_guard(cancel_ple);   // an error return must not leave a gather open
    auto fetch_ple_new = [&](const int* nodes, int count) -> bool {
        PlePart pp{};
        for (int i = 0; i < count; ++i) {
            if (!ple_done[nodes[i]]) {
                pp.nodes[pp.count++] = nodes[i];
                ple_done[nodes[i]] = true;
            }
        }
        if (pp.count == 0) return true;
        std::vector<int64_t> sub_rids;
        std::vector<uint8_t> sub_hids;
        std::vector<int64_t> r16;
        std::vector<uint8_t> h16;
        for (int i = 0; i < pp.count; ++i) {
            const int t = pp.nodes[i];
            const int p1 = static_cast<int>(parent[t]);
            const int32_t tok0 = batch_tokens[t];
            const int32_t tok1 = (p1 >= 0) ? batch_tokens[p1] : ple_token_hist_[1];
            const int p2 = (p1 >= 0) ? static_cast<int>(parent[p1]) : -2;
            const int32_t tok2 = (p2 >= 0) ? batch_tokens[p2] : ((p1 >= 0) ? ple_token_hist_[1] : ple_token_hist_[0]);
            const int32_t tri[3] = {tok2, tok1, tok0};
            ple_reader_.compute_ngram_ids(tri, 3, 1, r16, h16);
            sub_rids.insert(sub_rids.end(), r16.begin(), r16.end());
            sub_hids.insert(sub_hids.end(), h16.begin(), h16.end());
        }
        pp.ticket = ple_reader_.begin_gather(sub_rids, sub_hids, err);
        if (pp.ticket < 0 || n_ple_parts >= PleNvmeReader::kNumAsyncGathers) {
            if (pp.ticket >= 0) ple_reader_.cancel_gather(pp.ticket);
            cancel_ple();
            return false;
        }
        ple_parts[n_ple_parts++] = pp;
        return true;
    };
    auto collect_ple = [&]() -> bool {
        std::vector<uint16_t> sp;
        std::vector<uint8_t> su;
        std::vector<int32_t> si;
        for (int pi = 0; pi < n_ple_parts; ++pi) {
            const PlePart& pp = ple_parts[pi];
            if (!ple_reader_.finish_gather(pp.ticket, sp, su, si, err)) {
                for (int j = pi + 1; j < n_ple_parts; ++j) ple_reader_.cancel_gather(ple_parts[j].ticket);
                n_ple_parts = 0;
                return false;
            }
            const int32_t u_base = static_cast<int32_t>(comb_uheads.size());
            comb_packed.insert(comb_packed.end(), sp.begin(), sp.end());
            comb_uheads.insert(comb_uheads.end(), su.begin(), su.end());
            for (int i = 0; i < pp.count; ++i) {
                for (int h = 0; h < 16; ++h) {
                    comb_inv[static_cast<size_t>(pp.nodes[i]) * 16ULL + h] = u_base + si[static_cast<size_t>(i) * 16ULL + h];
                }
            }
        }
        n_ple_parts = 0;
        return true;
    };
    const bool early = ple_early_read_;
    int n_early = 0;

    auto t_ph0 = std::chrono::steady_clock::now();

    bool used_suffix = false;
    int matched_ng = 0;
    int rem_nodes[kMaxT];
    int rem_count = 0;
    int tier = 2;  // 0 -> T=5, 1 -> T=7, 2 -> T=9
    int T = 9;

    if (use_suffix_draft_) {
        std::vector<int32_t> suf_drafts;
        const int n_suf = active_suffix().draft(current_token, 8, 4, suf_drafts, false, &matched_ng);
        if (n_suf >= 8 && matched_ng >= 4) {
            used_suffix = true;
            tier = 2; T = 9;
            for (int k = 0; k < 8; ++k) batch_tokens[k + 1] = suf_drafts[static_cast<size_t>(k)];
            for (int t = 0; t < T; ++t) rem_nodes[rem_count++] = t;
        }
    }

    if (!used_suffix) {
        active_suffix().mark_vocab_token(current_token);
        cudaMemcpyAsync(d_active_vocab_mask_, active_suffix().active_vocab_blocks(),
                        static_cast<size_t>(maxout::SuffixDraftIndex::kVocabBlockWords) * sizeof(uint64_t),
                        cudaMemcpyHostToDevice, stream_);

        // Phase 1: Fast L1=3 primary draft + top2 + margins (~1.25 ms!)
        const int32_t mpos = mtp_seq_pos_;
        cudaMemcpyAsync(d_mtp_draft_tokens_, &current_token, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_mtp_pos_, &mpos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        reset_draft_mirror(1, L1);
        if (!mtp_adapt_p1_graph_.is_captured()) {
            cudaStreamSynchronize(stream_);
            if (!mtp_adapt_p1_graph_.begin_capture(stream_, err)) return false;
            emit_mtp_tree_phase1(L1);
            if (!mtp_adapt_p1_graph_.end_capture(stream_, 20, err)) return false;
        }
        if (!mtp_adapt_p1_graph_.launch(stream_, err)) return false;
        (void)cudaStreamQuery(stream_);

        // OVERLAP 1: Fetch root Token 0's PLE rows while L1=3 MTP runs (~1.25 ms)!
        const int root_only[1] = {0};
        if (!fetch_ple_new(root_only, 1)) return false;
        if (early) {
            // Nodes 1..L1-1 while the later Phase-1 steps run. Node L1 arrives with the end of the graph.
            for (int k = 1; k < L1; ++k) {
                if (!wait_draft_mirror(k, 1)) break;
                batch_tokens[k] = h_draft_mirror_[k];
                const int one[1] = {k};
                if (!fetch_ple_new(one, 1)) return false;
                ++n_early;
            }
        }

        int32_t top1_h[4] = {};
        int32_t top2_h[4] = {};
        float   margins_h[3] = {};
        cudaMemcpyAsync(top1_h, d_mtp_draft_tokens_, 4ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(top2_h, d_mtp_top2_tokens_, 4ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(margins_h, d_mtp_margins_, 3ULL * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);

        for (int k = 1; k <= L1; ++k) {
            if (ple_done[k] && batch_tokens[k] != top1_h[k]) {
                if (err) *err = "decode_mtp_adapt_tree_round: host mirror of the draft tokens differs from the device";
                return false;
            }
            batch_tokens[k] = top1_h[k];
        }

        int b0 = 0;
        for (int k = 1; k < L1; ++k) {
            if (margins_h[k] < margins_h[b0]) b0 = k;
        }
        const float min_m = margins_h[b0];

        if (margins_h[0] < t1_lo || min_m < 0.7f) {
            // Tier 0 (T=5): Ultra-fast uncertain round -> 0 extra MTP steps! (3 primary + 1 FREE top2 leaf!)
            tier = 0; T = 5;
            batch_tokens[4] = top2_h[b0 + 1];
            parent[4] = static_cast<int8_t>(b0);
            rem_nodes[0] = 1; rem_nodes[1] = 2; rem_nodes[2] = 3; rem_nodes[3] = 4;
            rem_count = 4;
        } else if (min_m < t2_lo) {
            // Tier 1 (T=7): Medium confidence -> 1 single batched M=2 MTP step (~0.42 ms!) expands main + fork!
            tier = 1; T = 7;
            parent[4] = 3;
            batch_tokens[5] = top2_h[b0 + 1]; parent[5] = static_cast<int8_t>(b0);
            parent[6] = 5;

            MtpBeamMeta bm{};
            bm.prefix_len[0] = mtp_seq_pos_ + 3;
            bm.prefix_len[1] = mtp_seq_pos_ + b0 + 1;
            bm.prefix_len[2] = mtp_seq_pos_ + 3;
            bm.base_write_pos = mtp_seq_pos_ + 3;
            const int32_t beam_in[2] = {batch_tokens[3], batch_tokens[5]};
            cudaMemcpyAsync(d_mtp_beam_meta_, &bm, sizeof(MtpBeamMeta), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(d_mtp_p2_tokens_, beam_in, 2ULL * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(d_mtp_streams_ + 4ULL * 8192ULL, d_mtp_streams_ + 2ULL * 8192ULL, 8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(d_mtp_streams_ + 5ULL * 8192ULL, d_mtp_streams_ + static_cast<size_t>(b0) * 8192ULL, 8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);

            if (!mtp_adapt_beam2_graph_.is_captured()) {
                cudaStreamSynchronize(stream_);
                if (!mtp_adapt_beam2_graph_.begin_capture(stream_, err)) return false;
                emit_mtp_tree_phase2_beam(2, 1);
                if (!mtp_adapt_beam2_graph_.end_capture(stream_, 21, err)) return false;
            }
            if (!mtp_adapt_beam2_graph_.launch(stream_, err)) return false;
            (void)cudaStreamQuery(stream_);

            // OVERLAP 2: Fetch PLE rows for {1, 2, 3, 5} during batched M=2 step!
            const int p1_nodes[4] = {1, 2, 3, 5};
            if (!fetch_ple_new(p1_nodes, 4)) return false;

            int32_t p2_out[4] = {};
            cudaMemcpyAsync(p2_out, d_mtp_p2_tokens_, 4ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            batch_tokens[4] = p2_out[2];
            batch_tokens[6] = p2_out[3];
            rem_nodes[0] = 4; rem_nodes[1] = 6; rem_count = 2;
        } else {
            // Tier 2 (T=9): High confidence (e.g., json_tool & easy code!) -> depth 8 linear OR depth 7 + 1 FREE leaf!
            tier = 2; T = 9;
            const bool full_lin = (min_m >= 3.0f);
            const int p2_steps = full_lin ? 5 : 4;
            if (!full_lin) {
                batch_tokens[8] = top2_h[b0 + 1];
                parent[8] = static_cast<int8_t>(b0);
            }
            const int32_t p2_start_tok = batch_tokens[3];
            const int32_t p2_mtp_pos = mtp_seq_pos_ + 3;
            cudaMemcpyAsync(d_mtp_streams_ + 10ULL * 8192ULL, d_mtp_streams_ + 2ULL * 8192ULL, 8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(d_mtp_p2_tokens_, &p2_start_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(d_mtp_pos_, &p2_mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

            auto& g2 = full_lin ? mtp_adapt_lin5_graph_ : mtp_adapt_lin4_graph_;
            reset_draft_mirror(kDraftMirrorP2Base + 1, p2_steps);
            if (!g2.is_captured()) {
                cudaStreamSynchronize(stream_);
                if (!g2.begin_capture(stream_, err)) return false;
                emit_mtp_tree_phase2(p2_steps);
                if (!g2.end_capture(stream_, full_lin ? 23 : 22, err)) return false;
            }
            if (!g2.launch(stream_, err)) return false;
            (void)cudaStreamQuery(stream_);

            const int p1_nodes[4] = {1, 2, 3, 8};
            if (!fetch_ple_new(p1_nodes, full_lin ? 3 : 4)) return false;
            if (early) {
                // Phase-2 nodes 4..(4 + p2_steps - 2) while the later Phase-2 steps run.
                for (int i = 0; i + 1 < p2_steps; ++i) {
                    if (!wait_draft_mirror(kDraftMirrorP2Base + i + 1, 1)) break;
                    batch_tokens[4 + i] = h_draft_mirror_[kDraftMirrorP2Base + i + 1];
                    const int one[1] = {4 + i};
                    if (!fetch_ple_new(one, 1)) return false;
                    ++n_early;
                }
            }

            int32_t p2_out[6] = {};
            cudaMemcpyAsync(p2_out, d_mtp_p2_tokens_, static_cast<size_t>(p2_steps + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
            for (int i = 0; i < p2_steps; ++i) {
                if (ple_done[4 + i] && batch_tokens[4 + i] != p2_out[i + 1]) {
                    if (err) *err = "decode_mtp_adapt_tree_round: host mirror of the Phase-2 tokens differs from the device";
                    return false;
                }
                batch_tokens[4 + i] = p2_out[i + 1];
                rem_nodes[rem_count++] = 4 + i;
            }
        }
    }
    auto t_ph1 = std::chrono::steady_clock::now();

    // 2. Verify T in {5, 7, 9} inside static 2-Graph unmasked trunk pass (100% strictly lossless!)
    SpecTreeMeta meta{};
    build_spec_tree_meta(parent, T, meta);
    const int32_t cur_pos = seq_pos_;
    cudaMemcpyAsync(d_spec_tree_meta_, &meta, sizeof(SpecTreeMeta), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_token_ids_, batch_tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_seq_pos_, &cur_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    auto& ga = verify_adapt_a_[tier];
    auto& gb = verify_adapt_b_[tier];
    if (!ga.is_captured()) {
        cudaStreamSynchronize(stream_);
        if (!ga.begin_capture(stream_, err)) return false;
        emit_verify_tree_embed_and_layer0(T);
        if (!ga.end_capture(stream_, 30 + tier * 2, err)) return false;
    }
    if (!ga.launch(stream_, err)) return false;
    (void)cudaStreamQuery(stream_);

    // OVERLAP 3: Fetch remaining PLE rows while Layer 0 executes!
    int n_late = 0;
    for (int i = 0; i < rem_count; ++i) n_late += ple_done[rem_nodes[i]] ? 0 : 1;
    if (!fetch_ple_new(rem_nodes, rem_count)) return false;
    if (!collect_ple()) return false;
    ple_early_stats_.rounds += 1;
    ple_early_stats_.early_tokens += static_cast<uint64_t>(n_early);
    ple_early_stats_.late_tokens += static_cast<uint64_t>(n_late);

    const size_t fixed_u = static_cast<size_t>(T) * 16ULL;
    const size_t got_u = comb_uheads.size();
    if (got_u < fixed_u && got_u > 0) {
        comb_uheads.resize(fixed_u, comb_uheads[0]);
        comb_packed.resize(fixed_u * 65ULL);
        for (size_t u = got_u; u < fixed_u; ++u) {
            std::memcpy(comb_packed.data() + u * 65ULL, comb_packed.data(), 65ULL * sizeof(uint16_t));
        }
    }
    cudaMemcpyAsync(d_ple_packed_, comb_packed.data(), fixed_u * 65ULL * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_uheads_, comb_uheads.data(), fixed_u * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_inv_, comb_inv.data(), static_cast<size_t>(T) * 16ULL * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    if (!gb.is_captured()) {
        cudaStreamSynchronize(stream_);
        if (!gb.begin_capture(stream_, err)) return false;
        emit_verify_tree_layers1_to_end(T);
        if (!gb.end_capture(stream_, 31 + tier * 2, err)) return false;
    }
    if (!gb.launch(stream_, err)) return false;

    int32_t verified[kMaxT] = {};
    cudaMemcpyAsync(verified, d_spec_argmax_, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    auto t_ph2 = std::chrono::steady_clock::now();

    // 3. Exact greedy tree walk starting at root node 0
    int8_t win_nodes[kMaxT];
    int32_t win_toks[kMaxT];
    int n_acc = 0;
    int cur = 0;
    bool fork_won = false;
    win_toks[0] = batch_tokens[0];
    while (true) {
        const int32_t target = verified[cur];
        int found = -1;
        for (int c = cur + 1; c < T; ++c) {
            if (parent[c] == cur && batch_tokens[c] == target) {
                found = c;
                break;
            }
        }
        if (found < 0) break;
        if (found != n_acc + 1) fork_won = true;
        win_nodes[n_acc] = static_cast<int8_t>(found);
        win_toks[n_acc + 1] = target;
        out_emitted.push_back(target);
        ++n_acc;
        cur = found;
    }
    out_emitted.push_back(verified[cur]);
    accepted_drafts = n_acc;

    // 4. Refresh MTP KV cache along winning path
    if (used_suffix) {
        fill_mtp_kv_token(d_token_ids_, mtp_seq_pos_, d_mtp_prev_streams_);
    }
    if (n_acc > 0) {
        if (!fork_won) {
            fill_mtp_kv_batch(d_token_ids_ + 1, mtp_seq_pos_ + 1, d_streams_, n_acc);
        } else {
            cudaMemcpyAsync(d_token_ids_ + 1, win_toks + 1, static_cast<size_t>(n_acc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            for (int i = 0; i < n_acc; ++i) {
                const int p_node = static_cast<int>(parent[win_nodes[i]]);
                cudaMemcpyAsync(d_pf_streams_ + static_cast<size_t>(i) * 8192ULL,
                                d_streams_ + static_cast<size_t>(p_node) * 8192ULL,
                                8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            }
            fill_mtp_kv_batch(d_token_ids_ + 1, mtp_seq_pos_ + 1, d_pf_streams_, n_acc);
        }
    }
    cudaMemcpyAsync(d_mtp_prev_streams_,
                    d_streams_ + static_cast<size_t>(cur) * 8192ULL,
                    8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    if (profile_mtp_) cudaStreamSynchronize(stream_);
    auto t_ph3 = std::chrono::steady_clock::now();

    // 5. Commit PLE + all 30 GDN layers along win_nodes + compact QSA KV if fork won!
    if (n_acc > 0) {
        cudaMemcpyAsync(d_win_nodes_, win_nodes, static_cast<size_t>(n_acc) * sizeof(int8_t), cudaMemcpyHostToDevice, stream_);
        const auto& lw_ple = weights_.layers()[1];
        if (lw_ple.ple.present) {
            launch_ple_dilated_conv_commit_tree_f32(ple_conv_state_, d_spec_ple_nconv_, d_win_nodes_, n_acc, stream_);
        }
        launch_gdn_commit_all30_tree_f32(
            reinterpret_cast<const GdnCommitLayerEntry*>(d_gdn_commit_entries_),
            d_win_nodes_, static_cast<int>(gdn_ssm_.size()), n_acc, stream_);
        if (fork_won) {
            launch_qsa_kv_compact_tree(
                reinterpret_cast<const QsaCompactLayerEntry*>(d_qsa_compact_entries_),
                d_block_table_, d_win_nodes_, cfg_.num_full_layers(), seq_pos_, n_acc, stream_);
        }
        launch_qsa_pool_index_keys_commit_all10_tree(
            reinterpret_cast<const QsaIdxCommitLayerEntry*>(d_qsa_idx_commit_entries_),
            qsa_raw_k_tail_[0], d_spec_qsa_idx_k_, kMaxSpecT, d_block_table_,
            d_win_nodes_, cfg_.num_full_layers(), seq_pos_, n_acc,
            cfg_.rope_theta, cfg_.rms_norm_eps, stream_);
    }

    active_suffix().append_tokens(win_toks, n_acc + 1);
    active_suffix().mark_vocab_token(verified[cur]);
    active_suffix().note_round_outcome(used_suffix, matched_ng, n_acc);

    std::vector<int32_t> full_hist = {ple_token_hist_[0], ple_token_hist_[1]};
    for (int i = 0; i <= n_acc; ++i) full_hist.push_back(win_toks[i]);
    ple_token_hist_[0] = full_hist[full_hist.size() - 2];
    ple_token_hist_[1] = full_hist[full_hist.size() - 1];

    seq_pos_ += (n_acc + 1);
    mtp_seq_pos_ += (n_acc + 1);
    cudaStreamSynchronize(stream_);
    if (profile_mtp_) {
        auto t_ph4 = std::chrono::steady_clock::now();
        mtp_timing_.draft  += std::chrono::duration<double, std::milli>(t_ph1 - t_ph0).count();
        mtp_timing_.verify += std::chrono::duration<double, std::milli>(t_ph2 - t_ph1).count();
        mtp_timing_.mtp_kv += std::chrono::duration<double, std::milli>(t_ph3 - t_ph2).count();
        mtp_timing_.commit += std::chrono::duration<double, std::milli>(t_ph4 - t_ph3).count();
        mtp_timing_.rounds += 1;
        mtp_timing_.emitted += (n_acc + 1);
        if (used_suffix) mtp_timing_.suffix_rounds += 1;
    }
    return true;
}

// =============================================================================
// Wave S1: Exact Slot Checkpoint Export / Restore (CoW KV + Exact FP32 GDN/PLE)
// =============================================================================
bool Qwen4CudaRunner::export_slot_checkpoint(int slot_id, SlotCheckpoint& out, std::string* err) {
    if (slot_id < 0 || slot_id >= max_slots_) {
        if (err) *err = "export_slot_checkpoint: invalid slot_id";
        return false;
    }
    if (slot_id == active_slot_) sync_active_slot_to_table();
    const auto& st = slots_[slot_id];
    const int n_gdn = cfg_.num_linear_layers();
    const int n_qsa = kv_pool_.num_layers();
    const size_t s = static_cast<size_t>(slot_id);

    release_checkpoint(out);
    out.seq_pos = st.seq_pos;
    out.mtp_seq_pos = st.mtp_seq_pos;
    out.has_mtp_prev_streams = st.has_mtp_prev_streams;
    out.ple_token_hist[0] = st.ple_token_hist[0];
    out.ple_token_hist[1] = st.ple_token_hist[1];
    out.pages = st.host_pages;
    if (!out.pages.empty()) kv_pool_.retain_pages(out.pages);

    const size_t ssm_n = static_cast<size_t>(n_gdn) * 32ULL * 128ULL * 128ULL;
    const size_t conv_n = static_cast<size_t>(n_gdn) * 8192ULL * 3ULL;
    const size_t ple_n = 9ULL * 8192ULL;
    const size_t qtail_n = static_cast<size_t>(n_qsa) * 4ULL * 128ULL;
    out.gdn_ssm.resize(ssm_n);
    out.gdn_conv.resize(conv_n);
    out.ple_conv.resize(ple_n);
    out.qsa_tail.resize(qtail_n);
    out.mtp_prev_streams.resize(8192);

    cudaMemcpyAsync(out.gdn_ssm.data(), gdn_ssm_pool_ + s * ssm_n, ssm_n * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(out.gdn_conv.data(), gdn_conv_pool_ + s * conv_n, conv_n * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(out.ple_conv.data(), ple_conv_pool_ + s * ple_n, ple_n * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(out.qsa_tail.data(), qsa_tail_pool_ + s * qtail_n, qtail_n * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(out.mtp_prev_streams.data(), d_mtp_prev_streams_pool_ + s * 8192ULL, 8192ULL * sizeof(float), cudaMemcpyDeviceToHost, stream_);

    // Wave S2: Persist slot's warm MTP k4v4 KV ring (<= 576 KiB total!) so prefix-cache hits keep full MTP acceptance!
    if (weights_.mtp().loaded && st.mtp_seq_pos > 0 && mtp_ring_stride_ >= Qwen4CudaKvPool::kPageTokens) {
        const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
        const int ring_pages = mtp_ring_stride_ / Qwen4CudaKvPool::kPageTokens;
        const int used_pages = std::min(
            ring_pages, (st.mtp_seq_pos + Qwen4CudaKvPool::kPageTokens - 1) / Qwen4CudaKvPool::kPageTokens);
        const size_t base_off = s * static_cast<size_t>(ring_pages) * kv_pool_.kv_page_bytes();
        const size_t copy_bytes = static_cast<size_t>(used_pages) * kv_pool_.kv_page_bytes();
        out.mtp_kv_k.resize(copy_bytes);
        out.mtp_kv_v.resize(copy_bytes);
        cudaMemcpyAsync(out.mtp_kv_k.data(), kv_pool_.k_layer_ptr(mtp_qsa_idx) + base_off, copy_bytes, cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(out.mtp_kv_v.data(), kv_pool_.v_layer_ptr(mtp_qsa_idx) + base_off, copy_bytes, cudaMemcpyDeviceToHost, stream_);
    }
    cudaStreamSynchronize(stream_);
    return true;
}

bool Qwen4CudaRunner::restore_slot_checkpoint(int slot_id, const SlotCheckpoint& ckpt, std::string* err) {
    if (slot_id < 0 || slot_id >= max_slots_) {
        if (err) *err = "restore_slot_checkpoint: invalid slot_id";
        return false;
    }
    if (slot_id == active_slot_) sync_active_slot_to_table();
    auto& st = slots_[slot_id];
    if (!st.host_pages.empty()) {
        kv_pool_.release_pages(st.host_pages);
        st.host_pages.clear();
    }
    st.seq_pos = ckpt.seq_pos;
    st.mtp_seq_pos = 0;
    st.has_mtp_prev_streams = ckpt.has_mtp_prev_streams;
    st.ple_token_hist[0] = ckpt.ple_token_hist[0];
    st.ple_token_hist[1] = ckpt.ple_token_hist[1];
    st.host_pages = ckpt.pages;
    if (!st.host_pages.empty()) kv_pool_.retain_pages(st.host_pages);
    st.suffix_idx.reset();

    const int n_gdn = cfg_.num_linear_layers();
    const int n_qsa = kv_pool_.num_layers();
    const size_t s = static_cast<size_t>(slot_id);
    const size_t ssm_n = static_cast<size_t>(n_gdn) * 32ULL * 128ULL * 128ULL;
    const size_t conv_n = static_cast<size_t>(n_gdn) * 8192ULL * 3ULL;
    const size_t ple_n = 9ULL * 8192ULL;
    const size_t qtail_n = static_cast<size_t>(n_qsa) * 4ULL * 128ULL;

    if (!st.host_pages.empty()) {
        int32_t* bt_dev = d_block_tables_all_ + s * static_cast<size_t>(max_pages_bt_);
        cudaMemcpyAsync(bt_dev, st.host_pages.data(), st.host_pages.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    }
    if (ckpt.gdn_ssm.size() == ssm_n) {
        cudaMemcpyAsync(gdn_ssm_pool_ + s * ssm_n, ckpt.gdn_ssm.data(), ssm_n * sizeof(float), cudaMemcpyHostToDevice, stream_);
    }
    if (ckpt.gdn_conv.size() == conv_n) {
        cudaMemcpyAsync(gdn_conv_pool_ + s * conv_n, ckpt.gdn_conv.data(), conv_n * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
    }
    if (ckpt.ple_conv.size() == ple_n) {
        cudaMemcpyAsync(ple_conv_pool_ + s * ple_n, ckpt.ple_conv.data(), ple_n * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
    }
    if (ckpt.qsa_tail.size() == qtail_n) {
        cudaMemcpyAsync(qsa_tail_pool_ + s * qtail_n, ckpt.qsa_tail.data(), qtail_n * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
    }
    if (ckpt.mtp_prev_streams.size() == 8192) {
        cudaMemcpyAsync(d_mtp_prev_streams_pool_ + s * 8192ULL, ckpt.mtp_prev_streams.data(), 8192ULL * sizeof(float), cudaMemcpyHostToDevice, stream_);
    }
    if (weights_.mtp().loaded && ckpt.mtp_seq_pos > 0 && !ckpt.mtp_kv_k.empty() &&
        ckpt.mtp_kv_k.size() == ckpt.mtp_kv_v.size()) {
        const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
        const int ring_pages = mtp_ring_stride_ / Qwen4CudaKvPool::kPageTokens;
        const size_t max_ring_bytes = static_cast<size_t>(ring_pages) * kv_pool_.kv_page_bytes();
        if (ckpt.mtp_kv_k.size() <= max_ring_bytes) {
            const size_t base_off = s * max_ring_bytes;
            cudaMemcpyAsync(kv_pool_.k_layer_ptr(mtp_qsa_idx) + base_off, ckpt.mtp_kv_k.data(), ckpt.mtp_kv_k.size(), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(kv_pool_.v_layer_ptr(mtp_qsa_idx) + base_off, ckpt.mtp_kv_v.data(), ckpt.mtp_kv_v.size(), cudaMemcpyHostToDevice, stream_);
            st.mtp_seq_pos = ckpt.mtp_seq_pos;
        }
    }
    if (slot_id == active_slot_) sync_table_to_active_slot();
    cudaStreamSynchronize(stream_);
    return true;
}

void Qwen4CudaRunner::release_checkpoint(SlotCheckpoint& ckpt) {
    if (!ckpt.pages.empty()) {
        kv_pool_.release_pages(ckpt.pages);
        ckpt.pages.clear();
    }
    ckpt.gdn_ssm.clear();
    ckpt.gdn_conv.clear();
    ckpt.ple_conv.clear();
    ckpt.qsa_tail.clear();
    ckpt.mtp_prev_streams.clear();
    ckpt.mtp_kv_k.clear();
    ckpt.mtp_kv_v.clear();
    ckpt.seq_pos = 0;
    ckpt.mtp_seq_pos = 0;
}

// =============================================================================
// Wave S3: Persistent Tier-3 SSD Hybrid Prefix Checkpoints (Atomic + IEEE CRC32)
// =============================================================================
uint64_t Qwen4CudaRunner::hash_tokens_fnv1a(const int32_t* tokens, size_t count) {
    return fnv1a_update(kFnv1aOffset, tokens, count * sizeof(int32_t));
}

bool Qwen4CudaRunner::snapshot_checkpoint_for_ssd(
    const SlotCheckpoint& ckpt,
    const std::vector<int32_t>& tokens,
    SsdCheckpointPayload& out,
    std::string* err
) {
    if (tokens.empty() || ckpt.seq_pos != static_cast<int>(tokens.size())) {
        if (err) *err = "snapshot_checkpoint_for_ssd: token count / seq_pos mismatch";
        return false;
    }
    const uint32_t expected_pages = static_cast<uint32_t>(
        (tokens.size() + Qwen4CudaKvPool::kPageTokens - 1) / Qwen4CudaKvPool::kPageTokens);
    if (ckpt.pages.size() < expected_pages) {
        if (err) *err = "snapshot_checkpoint_for_ssd: checkpoint pages fewer than seq_pos";
        return false;
    }
    std::vector<int32_t> active_pages(ckpt.pages.begin(), ckpt.pages.begin() + expected_pages);

    out = SsdCheckpointPayload{};
    out.tokens = tokens;
    out.ckpt.seq_pos = ckpt.seq_pos;
    out.ckpt.mtp_seq_pos = ckpt.mtp_seq_pos;
    out.ckpt.has_mtp_prev_streams = ckpt.has_mtp_prev_streams;
    out.ckpt.ple_token_hist[0] = ckpt.ple_token_hist[0];
    out.ckpt.ple_token_hist[1] = ckpt.ple_token_hist[1];
    out.ckpt.gdn_ssm = ckpt.gdn_ssm;
    out.ckpt.gdn_conv = ckpt.gdn_conv;
    out.ckpt.ple_conv = ckpt.ple_conv;
    out.ckpt.qsa_tail = ckpt.qsa_tail;
    out.ckpt.mtp_prev_streams = ckpt.mtp_prev_streams;
    out.ckpt.mtp_kv_k = ckpt.mtp_kv_k;
    out.ckpt.mtp_kv_v = ckpt.mtp_kv_v;
    out.model_fingerprint = model_fingerprint_;
    out.num_pages = expected_pages;
    out.num_trunk_qsa = static_cast<uint32_t>(kv_pool_.num_trunk_qsa_layers());
    out.kv_page_bytes = static_cast<uint32_t>(kv_pool_.kv_page_bytes());
    out.pk_page_bytes = static_cast<uint32_t>(kv_pool_.pk_page_bytes());
    out.mtp_ring_stride = static_cast<uint32_t>(mtp_ring_stride_);

    if (!kv_pool_.export_pages_to_host(active_pages, out.qsa_k, out.qsa_v, out.qsa_pk, stream_, err)) {
        out = SsdCheckpointPayload{};
        return false;
    }
    return true;
}

uint64_t Qwen4CudaRunner::estimate_ssd_checkpoint_bytes(const SsdCheckpointPayload& snap) {
    const uint64_t tok_bytes = static_cast<uint64_t>(snap.tokens.size()) * sizeof(int32_t);
    const uint64_t ssm_bytes = static_cast<uint64_t>(snap.ckpt.gdn_ssm.size()) * sizeof(float);
    const uint64_t conv_bytes = static_cast<uint64_t>(snap.ckpt.gdn_conv.size()) * sizeof(uint16_t);
    const uint64_t ple_bytes = static_cast<uint64_t>(snap.ckpt.ple_conv.size()) * sizeof(uint16_t);
    const uint64_t qtail_bytes = static_cast<uint64_t>(snap.ckpt.qsa_tail.size()) * sizeof(uint16_t);
    const uint64_t mprev_bytes = static_cast<uint64_t>(snap.ckpt.mtp_prev_streams.size()) * sizeof(float);
    const uint64_t mkv_bytes = static_cast<uint64_t>(snap.ckpt.mtp_kv_k.size());
    const uint64_t qk_bytes = static_cast<uint64_t>(snap.qsa_k.size());
    const uint64_t qv_bytes = static_cast<uint64_t>(snap.qsa_v.size());
    const uint64_t qpk_bytes = static_cast<uint64_t>(snap.qsa_pk.size());
    return sizeof(SsdCheckpointHeader) + tok_bytes + ssm_bytes + conv_bytes + ple_bytes +
           qtail_bytes + mprev_bytes + 2ULL * mkv_bytes + qk_bytes + qv_bytes + qpk_bytes;
}

bool Qwen4CudaRunner::write_ssd_checkpoint_file(
    const SsdCheckpointPayload& snap,
    const std::string& path,
    size_t* out_file_bytes,
    std::string* err
) {
    if (snap.tokens.empty() || snap.ckpt.mtp_kv_k.size() != snap.ckpt.mtp_kv_v.size()) {
        if (err) *err = "write_ssd_checkpoint_file: invalid snapshot payload";
        return false;
    }
    const uint64_t tok_bytes = static_cast<uint64_t>(snap.tokens.size()) * sizeof(int32_t);
    const uint64_t ssm_bytes = static_cast<uint64_t>(snap.ckpt.gdn_ssm.size()) * sizeof(float);
    const uint64_t conv_bytes = static_cast<uint64_t>(snap.ckpt.gdn_conv.size()) * sizeof(uint16_t);
    const uint64_t ple_bytes = static_cast<uint64_t>(snap.ckpt.ple_conv.size()) * sizeof(uint16_t);
    const uint64_t qtail_bytes = static_cast<uint64_t>(snap.ckpt.qsa_tail.size()) * sizeof(uint16_t);
    const uint64_t mprev_bytes = static_cast<uint64_t>(snap.ckpt.mtp_prev_streams.size()) * sizeof(float);
    const uint64_t mkv_bytes = static_cast<uint64_t>(snap.ckpt.mtp_kv_k.size());
    const uint64_t qk_bytes = static_cast<uint64_t>(snap.qsa_k.size());
    const uint64_t qv_bytes = static_cast<uint64_t>(snap.qsa_v.size());
    const uint64_t qpk_bytes = static_cast<uint64_t>(snap.qsa_pk.size());

    const uint64_t payload_bytes =
        tok_bytes + ssm_bytes + conv_bytes + ple_bytes + qtail_bytes + mprev_bytes +
        2ULL * mkv_bytes + qk_bytes + qv_bytes + qpk_bytes;

    uint32_t crc = 0;
    crc = crc32_update(crc, snap.tokens.data(), static_cast<size_t>(tok_bytes));
    crc = crc32_update(crc, snap.ckpt.gdn_ssm.data(), static_cast<size_t>(ssm_bytes));
    crc = crc32_update(crc, snap.ckpt.gdn_conv.data(), static_cast<size_t>(conv_bytes));
    crc = crc32_update(crc, snap.ckpt.ple_conv.data(), static_cast<size_t>(ple_bytes));
    crc = crc32_update(crc, snap.ckpt.qsa_tail.data(), static_cast<size_t>(qtail_bytes));
    crc = crc32_update(crc, snap.ckpt.mtp_prev_streams.data(), static_cast<size_t>(mprev_bytes));
    if (mkv_bytes > 0) {
        crc = crc32_update(crc, snap.ckpt.mtp_kv_k.data(), static_cast<size_t>(mkv_bytes));
        crc = crc32_update(crc, snap.ckpt.mtp_kv_v.data(), static_cast<size_t>(mkv_bytes));
    }
    crc = crc32_update(crc, snap.qsa_k.data(), static_cast<size_t>(qk_bytes));
    crc = crc32_update(crc, snap.qsa_v.data(), static_cast<size_t>(qv_bytes));
    crc = crc32_update(crc, snap.qsa_pk.data(), static_cast<size_t>(qpk_bytes));

    SsdCheckpointHeader hdr{};
    std::memcpy(hdr.magic, "Q4PFX002", 8);
    hdr.version = 2;
    hdr.header_bytes = sizeof(SsdCheckpointHeader);
    hdr.model_fingerprint = snap.model_fingerprint;
    hdr.token_hash = hash_tokens_fnv1a(snap.tokens.data(), snap.tokens.size());
    hdr.payload_bytes = payload_bytes;
    hdr.seq_pos = snap.ckpt.seq_pos;
    hdr.mtp_seq_pos = snap.ckpt.mtp_seq_pos;
    hdr.has_mtp_prev_streams = snap.ckpt.has_mtp_prev_streams ? 1 : 0;
    hdr.ple_token_hist[0] = snap.ckpt.ple_token_hist[0];
    hdr.ple_token_hist[1] = snap.ckpt.ple_token_hist[1];
    hdr.num_tokens = static_cast<uint32_t>(snap.tokens.size());
    hdr.num_pages = snap.num_pages;
    hdr.num_trunk_qsa = snap.num_trunk_qsa;
    hdr.kv_page_bytes = snap.kv_page_bytes;
    hdr.pk_page_bytes = snap.pk_page_bytes;
    hdr.mtp_kv_bytes = static_cast<uint32_t>(mkv_bytes);
    hdr.mtp_ring_stride = snap.mtp_ring_stride;
    hdr.payload_crc32 = crc;
    hdr.flags = 0;

    const std::filesystem::path dst_path(path);
    const std::filesystem::path tmp_path(path + ".tmp");
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            if (err) *err = "failed to open temp checkpoint file for write: " + tmp_path.string();
            return false;
        }
        auto write_chunk = [&](const void* p, uint64_t n) -> bool {
            if (n == 0) return true;
            ofs.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
            return static_cast<bool>(ofs);
        };
        bool ok = write_chunk(&hdr, sizeof(hdr)) &&
                  write_chunk(snap.tokens.data(), tok_bytes) &&
                  write_chunk(snap.ckpt.gdn_ssm.data(), ssm_bytes) &&
                  write_chunk(snap.ckpt.gdn_conv.data(), conv_bytes) &&
                  write_chunk(snap.ckpt.ple_conv.data(), ple_bytes) &&
                  write_chunk(snap.ckpt.qsa_tail.data(), qtail_bytes) &&
                  write_chunk(snap.ckpt.mtp_prev_streams.data(), mprev_bytes) &&
                  write_chunk(snap.ckpt.mtp_kv_k.data(), mkv_bytes) &&
                  write_chunk(snap.ckpt.mtp_kv_v.data(), mkv_bytes) &&
                  write_chunk(snap.qsa_k.data(), qk_bytes) &&
                  write_chunk(snap.qsa_v.data(), qv_bytes) &&
                  write_chunk(snap.qsa_pk.data(), qpk_bytes);
        ofs.flush();
        if (!ok || !ofs.good()) {
            ofs.close();
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            if (err) *err = "failed while writing SSD checkpoint payload";
            return false;
        }
    }
    if (!atomic_replace_file(tmp_path, dst_path, err)) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    if (out_file_bytes) *out_file_bytes = static_cast<size_t>(sizeof(hdr) + payload_bytes);
    return true;
}

bool Qwen4CudaRunner::peek_ssd_checkpoint_file(
    const std::string& path,
    uint64_t expected_fingerprint,
    std::vector<int32_t>& out_tokens,
    uint64_t& out_file_bytes,
    std::string* err
) {
    out_tokens.clear();
    out_file_bytes = 0;
    std::error_code ec;
    const std::filesystem::path fpath(path);
    const uint64_t fsz = std::filesystem::file_size(fpath, ec);
    if (ec || fsz < sizeof(SsdCheckpointHeader)) {
        if (err) *err = "SSD checkpoint missing or truncated";
        return false;
    }
    std::ifstream ifs(fpath, std::ios::binary);
    if (!ifs) {
        if (err) *err = "failed to open SSD checkpoint for peek";
        return false;
    }
    SsdCheckpointHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        if (err) *err = "failed to read SSD checkpoint header";
        return false;
    }
    if (std::memcmp(hdr.magic, "Q4PFX002", 8) != 0 || hdr.version != 2 || hdr.header_bytes != sizeof(SsdCheckpointHeader)) {
        if (err) *err = "invalid SSD checkpoint magic/version";
        return false;
    }
    if (expected_fingerprint != 0 && hdr.model_fingerprint != expected_fingerprint) {
        if (err) *err = "SSD checkpoint model fingerprint mismatch";
        return false;
    }
    if (hdr.num_tokens == 0 || hdr.num_tokens > 524288u || hdr.seq_pos != static_cast<int32_t>(hdr.num_tokens)) {
        if (err) *err = "invalid SSD checkpoint token count";
        return false;
    }
    if (fsz != sizeof(SsdCheckpointHeader) + hdr.payload_bytes) {
        if (err) *err = "SSD checkpoint file size mismatch";
        return false;
    }
    const uint64_t tok_bytes = static_cast<uint64_t>(hdr.num_tokens) * sizeof(int32_t);
    if (tok_bytes > hdr.payload_bytes) {
        if (err) *err = "SSD checkpoint token section truncated";
        return false;
    }
    out_tokens.resize(hdr.num_tokens);
    if (!ifs.read(reinterpret_cast<char*>(out_tokens.data()), static_cast<std::streamsize>(tok_bytes))) {
        out_tokens.clear();
        if (err) *err = "failed to read SSD checkpoint tokens";
        return false;
    }
    if (hash_tokens_fnv1a(out_tokens.data(), out_tokens.size()) != hdr.token_hash) {
        out_tokens.clear();
        if (err) *err = "SSD checkpoint token hash mismatch";
        return false;
    }
    out_file_bytes = fsz;
    return true;
}

bool Qwen4CudaRunner::load_ssd_checkpoint_to_slot(
    int slot_id,
    const std::string& path,
    SlotCheckpoint* out_promote_ckpt,
    std::string* err,
    bool* out_file_invalid
) {
    if (out_file_invalid) *out_file_invalid = false;
    if (slot_id < 0 || slot_id >= max_slots_) {
        if (err) *err = "load_ssd_checkpoint_to_slot: invalid slot_id";
        return false;
    }
    auto mark_invalid = [&](const char* msg) -> bool {
        if (out_file_invalid) *out_file_invalid = true;
        if (err) *err = msg;
        return false;
    };
    std::error_code ec;
    const std::filesystem::path fpath(path);
    const uint64_t fsz = std::filesystem::file_size(fpath, ec);
    if (ec || fsz < sizeof(SsdCheckpointHeader)) {
        return mark_invalid("SSD checkpoint file missing or truncated");
    }
    std::ifstream ifs(fpath, std::ios::binary);
    if (!ifs) {
        if (err) *err = "failed to open SSD checkpoint for read";
        return false;
    }
    SsdCheckpointHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        return mark_invalid("failed to read SSD checkpoint header");
    }
    if (std::memcmp(hdr.magic, "Q4PFX002", 8) != 0 || hdr.version != 2 || hdr.header_bytes != sizeof(SsdCheckpointHeader)) {
        return mark_invalid("invalid SSD checkpoint magic/version");
    }
    if (hdr.model_fingerprint != model_fingerprint_) {
        return mark_invalid("SSD checkpoint model fingerprint mismatch");
    }
    if (hdr.num_tokens == 0 || hdr.num_tokens > 524288u || hdr.seq_pos != static_cast<int32_t>(hdr.num_tokens)) {
        return mark_invalid("invalid SSD checkpoint seq_pos / num_tokens");
    }
    const uint32_t expected_pages = (hdr.num_tokens + Qwen4CudaKvPool::kPageTokens - 1u) / Qwen4CudaKvPool::kPageTokens;
    if (hdr.num_pages != expected_pages ||
        hdr.num_trunk_qsa != static_cast<uint32_t>(kv_pool_.num_trunk_qsa_layers()) ||
        hdr.kv_page_bytes != static_cast<uint32_t>(kv_pool_.kv_page_bytes()) ||
        hdr.pk_page_bytes != static_cast<uint32_t>(kv_pool_.pk_page_bytes())) {
        return mark_invalid("SSD checkpoint KV layout mismatch");
    }

    const size_t n_gdn = static_cast<size_t>(cfg_.num_linear_layers());
    const size_t n_qsa = static_cast<size_t>(kv_pool_.num_layers());
    const size_t ssm_n = n_gdn * 32ULL * 128ULL * 128ULL;
    const size_t conv_n = n_gdn * 8192ULL * 3ULL;
    const size_t ple_n = 9ULL * 8192ULL;
    const size_t qtail_n = n_qsa * 4ULL * 128ULL;
    const size_t mprev_n = 8192ULL;

    const uint64_t tok_bytes = static_cast<uint64_t>(hdr.num_tokens) * sizeof(int32_t);
    const uint64_t ssm_bytes = static_cast<uint64_t>(ssm_n) * sizeof(float);
    const uint64_t conv_bytes = static_cast<uint64_t>(conv_n) * sizeof(uint16_t);
    const uint64_t ple_bytes = static_cast<uint64_t>(ple_n) * sizeof(uint16_t);
    const uint64_t qtail_bytes = static_cast<uint64_t>(qtail_n) * sizeof(uint16_t);
    const uint64_t mprev_bytes = static_cast<uint64_t>(mprev_n) * sizeof(float);
    const uint64_t mkv_bytes = static_cast<uint64_t>(hdr.mtp_kv_bytes);
    const uint64_t qk_bytes = static_cast<uint64_t>(hdr.num_trunk_qsa) * hdr.num_pages * hdr.kv_page_bytes;
    const uint64_t qv_bytes = qk_bytes;
    const uint64_t qpk_bytes = static_cast<uint64_t>(hdr.num_trunk_qsa) * hdr.num_pages * hdr.pk_page_bytes;
    const uint64_t expected_payload =
        tok_bytes + ssm_bytes + conv_bytes + ple_bytes + qtail_bytes + mprev_bytes +
        2ULL * mkv_bytes + qk_bytes + qv_bytes + qpk_bytes;
    if (hdr.payload_bytes != expected_payload || fsz != sizeof(SsdCheckpointHeader) + expected_payload) {
        return mark_invalid("SSD checkpoint payload size mismatch");
    }

    std::vector<int32_t> tokens(hdr.num_tokens);
    SlotCheckpoint tmp;
    tmp.seq_pos = hdr.seq_pos;
    tmp.mtp_seq_pos = (hdr.mtp_ring_stride == static_cast<uint32_t>(mtp_ring_stride_)) ? hdr.mtp_seq_pos : 0;
    tmp.has_mtp_prev_streams = (hdr.has_mtp_prev_streams != 0);
    tmp.ple_token_hist[0] = hdr.ple_token_hist[0];
    tmp.ple_token_hist[1] = hdr.ple_token_hist[1];
    tmp.gdn_ssm.resize(ssm_n);
    tmp.gdn_conv.resize(conv_n);
    tmp.ple_conv.resize(ple_n);
    tmp.qsa_tail.resize(qtail_n);
    tmp.mtp_prev_streams.resize(mprev_n);
    std::vector<uint8_t> mtp_k_buf(static_cast<size_t>(mkv_bytes));
    std::vector<uint8_t> mtp_v_buf(static_cast<size_t>(mkv_bytes));
    std::vector<uint8_t> qsa_k(static_cast<size_t>(qk_bytes));
    std::vector<uint8_t> qsa_v(static_cast<size_t>(qv_bytes));
    std::vector<uint8_t> qsa_pk(static_cast<size_t>(qpk_bytes));

    auto read_chunk = [&](void* p, uint64_t n) -> bool {
        if (n == 0) return true;
        return static_cast<bool>(ifs.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(n)));
    };
    if (!read_chunk(tokens.data(), tok_bytes) ||
        !read_chunk(tmp.gdn_ssm.data(), ssm_bytes) ||
        !read_chunk(tmp.gdn_conv.data(), conv_bytes) ||
        !read_chunk(tmp.ple_conv.data(), ple_bytes) ||
        !read_chunk(tmp.qsa_tail.data(), qtail_bytes) ||
        !read_chunk(tmp.mtp_prev_streams.data(), mprev_bytes) ||
        !read_chunk(mtp_k_buf.data(), mkv_bytes) ||
        !read_chunk(mtp_v_buf.data(), mkv_bytes) ||
        !read_chunk(qsa_k.data(), qk_bytes) ||
        !read_chunk(qsa_v.data(), qv_bytes) ||
        !read_chunk(qsa_pk.data(), qpk_bytes)) {
        return mark_invalid("failed to read SSD checkpoint payload");
    }

    uint32_t crc = 0;
    crc = crc32_update(crc, tokens.data(), static_cast<size_t>(tok_bytes));
    crc = crc32_update(crc, tmp.gdn_ssm.data(), static_cast<size_t>(ssm_bytes));
    crc = crc32_update(crc, tmp.gdn_conv.data(), static_cast<size_t>(conv_bytes));
    crc = crc32_update(crc, tmp.ple_conv.data(), static_cast<size_t>(ple_bytes));
    crc = crc32_update(crc, tmp.qsa_tail.data(), static_cast<size_t>(qtail_bytes));
    crc = crc32_update(crc, tmp.mtp_prev_streams.data(), static_cast<size_t>(mprev_bytes));
    if (mkv_bytes > 0) {
        crc = crc32_update(crc, mtp_k_buf.data(), static_cast<size_t>(mkv_bytes));
        crc = crc32_update(crc, mtp_v_buf.data(), static_cast<size_t>(mkv_bytes));
    }
    crc = crc32_update(crc, qsa_k.data(), static_cast<size_t>(qk_bytes));
    crc = crc32_update(crc, qsa_v.data(), static_cast<size_t>(qv_bytes));
    crc = crc32_update(crc, qsa_pk.data(), static_cast<size_t>(qpk_bytes));
    if (crc != hdr.payload_crc32) {
        return mark_invalid("SSD checkpoint CRC32 corruption detected");
    }
    if (hash_tokens_fnv1a(tokens.data(), tokens.size()) != hdr.token_hash) {
        return mark_invalid("SSD checkpoint token hash mismatch");
    }
    if (tmp.mtp_seq_pos > 0 && mkv_bytes > 0) {
        tmp.mtp_kv_k = std::move(mtp_k_buf);
        tmp.mtp_kv_v = std::move(mtp_v_buf);
    }

    if (!kv_pool_.import_pages_from_host(qsa_k, qsa_v, qsa_pk, static_cast<int>(hdr.num_pages), tmp.pages, stream_, err)) {
        return false;
    }
    if (!restore_slot_checkpoint(slot_id, tmp, err)) {
        release_checkpoint(tmp);
        return false;
    }
    if (out_promote_ckpt != nullptr) {
        release_checkpoint(*out_promote_ckpt);
        *out_promote_ckpt = std::move(tmp);
    } else {
        release_checkpoint(tmp);
    }
    return true;
}

// =============================================================================
// Wave S1: 4-Way Multi-Slot Fused Plain & Lossless 1207 MTP K=3 CUDA Graphs
// =============================================================================
void Qwen4CudaRunner::emit_multi_w_embed_and_layer0(int W, int T_w) {
    const int M = W * T_w;
    const MultiSlotBatchMeta* d_meta = reinterpret_cast<const MultiSlotBatchMeta*>(d_multi_meta_);
    launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_token_ids_, d_emb_, M, stream_);
    launch_hc_expand_f32(d_emb_, d_streams_, M, cfg_.hidden_size, stream_);

    const auto& lw = weights_.layers()[0];
    launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, M, cfg_.rms_norm_eps, stream_, hc_fork(M));
    if (lw.is_linear) {
        const size_t g_off_qkv = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 8192ULL;
        const size_t g_off_ab  = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 32ULL;
        half* qkv_dst  = (T_w > 1) ? (d_spec_gdn_qkv_ + g_off_qkv) : d_qkv_;
        half* conv_dst = (T_w > 1) ? (d_spec_gdn_conv_ + g_off_qkv) : d_qkv_conv_;
        half* a_dst    = (T_w > 1) ? (d_spec_gdn_a_ + g_off_ab) : d_gdn_a_;
        half* b_dst    = (T_w > 1) ? (d_spec_gdn_b_ + g_off_ab) : d_gdn_b_;

        emit_gdn_in_proj(lw, qkv_dst, a_dst, b_dst, M);
        launch_gdn_conv_and_ssm_multi_w_f32(
            qkv_dst, lw.gdn.conv1d.ptr, a_dst, b_dst, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
            gdn_conv_pool_, gdn_ssm_pool_, conv_dst, d_q_, lw.gdn_idx, d_meta, W, stream_,
            cfg_.num_linear_layers());
        launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, M, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M, stream_);
    }
    launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, M, cfg_.rms_norm_eps, stream_, hc_fork(M));
    emit_moe(lw, M);
    launch_hc_apply_f32(d_streams_, d_branch_, d_post_, M, cfg_.hc_count, cfg_.hidden_size, stream_);
}

void Qwen4CudaRunner::emit_multi_w_layers1_to_end(int W, int T_w, bool save_spec_gdn) {
    const int M = W * T_w;
    const MultiSlotBatchMeta* d_meta = reinterpret_cast<const MultiSlotBatchMeta*>(d_multi_meta_);
    bool pending_mlp_apply = false;

    for (int l = 1; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = weights_.layers()[static_cast<size_t>(l)];

        if (lw.ple.present) {
            half* nconv_dst = (T_w > 1) ? d_spec_ple_nconv_ : d_ple_nconv_;
            launch_ple_scatter_f16(d_ple_urows_, d_ple_inv_, d_ple_emb_, M, stream_);
            launch_ple_kv_proj_m_fast(d_ple_emb_, reinterpret_cast<const half*>(lw.ple.key_proj.ptr),
                                      reinterpret_cast<const half*>(lw.ple.value_proj.ptr),
                                      d_ple_keys_, d_ple_vals_, M, stream_);
            launch_ple_gate_norm_f16(d_ple_keys_, d_ple_vals_, d_streams_,
                                     lw.ple.norm_key.ptr, lw.ple.norm_query.ptr, lw.ple.norm_conv.ptr,
                                     d_ple_gval_, nconv_dst, M, cfg_.rms_norm_eps, stream_);
            launch_ple_dilated_conv_multi_w_f32(
                d_streams_, ple_conv_pool_, d_ple_gval_, nconv_dst, lw.ple.conv1d.ptr, d_meta, W, stream_);
        }

        if (pending_mlp_apply) {
            launch_hc_apply_and_mix_f16(cublas_, lw.attn_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                        d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, M, cfg_.rms_norm_eps, stream_, hc_fork(M));
        } else {
            launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                              d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, M, cfg_.rms_norm_eps, stream_, hc_fork(M));
        }
        pending_mlp_apply = false;

        if (lw.is_linear) {
            const size_t g_off_qkv = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 8192ULL;
            const size_t g_off_ab  = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 32ULL;
            half* qkv_dst  = save_spec_gdn ? (d_spec_gdn_qkv_ + g_off_qkv) : d_qkv_;
            half* conv_dst = save_spec_gdn ? (d_spec_gdn_conv_ + g_off_qkv) : d_qkv_conv_;
            half* a_dst    = save_spec_gdn ? (d_spec_gdn_a_ + g_off_ab) : d_gdn_a_;
            half* b_dst    = save_spec_gdn ? (d_spec_gdn_b_ + g_off_ab) : d_gdn_b_;

            emit_gdn_in_proj(lw, qkv_dst, a_dst, b_dst, M);
            launch_gdn_conv_and_ssm_multi_w_f32(
                qkv_dst, lw.gdn.conv1d.ptr, a_dst, b_dst, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                gdn_conv_pool_, gdn_ssm_pool_, conv_dst, d_q_, lw.gdn_idx, d_meta, W, stream_,
            cfg_.num_linear_layers());
            launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, M, cfg_.rms_norm_eps, stream_);
            launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M, stream_);
        } else {
            emit_qsa_in_proj(lw, M, true);
            half* spec_idx_k = save_spec_gdn
                ? (d_spec_qsa_idx_k_ + static_cast<size_t>(lw.qsa_idx) * kMaxSpecT * 128ULL)
                : nullptr;
            launch_qsa_prep_and_write_k4v4_multi_w(
                d_qkv_, d_k_, d_v_, d_idx_qk_,
                lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
                d_q_, d_q_gate_, d_idx_q_,
                kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                kv_pool_.pk_layer_ptr(lw.qsa_idx), qsa_tail_pool_, spec_idx_k,
                lw.qsa_idx, kv_pool_.num_layers(),
                d_block_tables_all_, d_meta, W, T_w, cfg_.rope_theta, cfg_.rms_norm_eps, stream_);
            const int block_topk = cfg_.indexer_block_topk();
            launch_qsa_indexer_topk_multi_w(
                d_idx_q_, kv_pool_.pk_layer_ptr(lw.qsa_idx), d_block_tables_all_,
                d_idx_scores_, d_sel_blocks_, d_meta, W, T_w, idx_score_stride_, block_topk, stream_);
            launch_qsa_attn_k4v4_paged_multi_w(
                d_q_, d_q_gate_, kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                d_block_tables_all_, d_sel_blocks_, d_z_, d_meta, W, T_w, block_topk, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M, stream_);
        }

        launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, M, cfg_.rms_norm_eps, stream_, hc_fork(M));
        emit_moe(lw, M);
        if (l + 1 < cfg_.num_hidden_layers && !weights_.layers()[static_cast<size_t>(l + 1)].ple.present) {
            pending_mlp_apply = true;
        } else {
            launch_hc_apply_f32(d_streams_, d_branch_, d_post_, M, cfg_.hc_count, cfg_.hidden_size, stream_);
        }
    }

    // Final mixer + unmasked LM Head + argmax for all M = W * T_w rows!
    launch_hc_mix_f16(cublas_, weights_.final_mixer(), d_streams_, d_mixed_, nullptr,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, M, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, weights_.lm_head(), d_mixed_, d_logits_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M, stream_);
    launch_argmax_f16(d_logits_, d_spec_argmax_, M, cfg_.vocab_size, stream_);
}

void Qwen4CudaRunner::emit_multi_w_mtp_draft_chain(int W, int K) {
    const auto& mtp = weights_.mtp();
    const auto& lw = mtp.layer0;
    const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
    const MultiSlotBatchMeta* d_meta = reinterpret_cast<const MultiSlotBatchMeta*>(d_multi_meta_);
    for (int k = 0; k < K; ++k) {
        launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_mtp_draft_tokens_ + k * W, d_emb_, W, stream_);
        launch_rmsnorm_gemma_f16(d_emb_, mtp.pre_fc_norm_embedding.ptr, true, d_mixed_, W, 2048, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_embedding, d_mixed_, d_mtp_proj_e_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, W, stream_);
        launch_rmsnorm_gemma_f32_to_f16(d_mtp_streams_, mtp.pre_fc_norm_hidden.ptr, d_mtp_hid_norm_, W, 8192, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_hidden, d_mtp_hid_norm_, d_mtp_proj_h_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, W * 4, stream_);
        launch_mtp_combine_streams_f32(d_mtp_proj_h_, d_mtp_proj_e_, d_mtp_streams_, W, stream_);

        launch_hc_mix_f16(cublas_, lw.attn_hc, d_mtp_streams_, d_mixed_, d_post_,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, W, cfg_.rms_norm_eps, stream_, hc_fork(W));
        emit_qsa_in_proj(lw, W, false);
        launch_qsa_prep_and_write_k4v4_mtp_multi_w(
            d_qkv_, d_k_, d_v_, lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr,
            d_q_, d_q_gate_, kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            d_mtp_bt_base_, d_meta, W, k, cfg_.mtp_rope_theta, cfg_.rms_norm_eps, stream_);
        launch_qsa_attn_k4v4_paged_mtp_multi_w(
            d_q_, d_q_gate_, kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            d_mtp_bt_base_, d_z_, d_meta, W, k, stream_);
        launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, W, stream_);

        launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_mtp_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, W, cfg_.rms_norm_eps, stream_, hc_fork(W));
        emit_moe(lw, W);
        launch_hc_apply_f32(d_mtp_streams_, d_branch_, d_post_, W, cfg_.hc_count, cfg_.hidden_size, stream_);

        launch_hc_mix_f16(cublas_, mtp.final_mixer, d_mtp_streams_, d_mixed_, nullptr,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, W, cfg_.rms_norm_eps, stream_);
        launch_exl3_lm_head_masked_m16(
            weights_.lm_head(), d_mixed_, d_logits_, d_exl3_xh_, d_active_vocab_mask_, W, stream_);
        launch_argmax_f16_masked_batch(
            d_logits_, d_mtp_draft_tokens_ + (k + 1) * W, W, cfg_.vocab_size, d_active_vocab_mask_, stream_);
        emit_draft_mirror_copy(d_mtp_draft_tokens_, (k + 1) * W, W, 0);
    }
}

bool Qwen4CudaRunner::forward_batch_plain_w(
    const int* slot_ids,
    const int32_t* tokens,
    int W,
    int32_t* out_next_tokens,
    std::vector<uint16_t>* out_logits_per_stream,
    std::string* err
) {
    if (W < 1 || W > max_slots_) {
        if (err) *err = "forward_batch_plain_w: invalid W";
        return false;
    }
    sync_active_slot_to_table();

    MultiSlotBatchMeta meta{};
    meta.num_streams = W;
    meta.t_per_stream = 1;
    meta.block_table_stride = max_pages_bt_;
    meta.mtp_ring_stride = mtp_ring_stride_;

    for (int w = 0; w < W; ++w) {
        const int s = slot_ids[w];
        if (s < 0 || s >= max_slots_) {
            if (err) *err = "forward_batch_plain_w: invalid slot id";
            return false;
        }
        if (!ensure_pages_for_slot(s, slots_[s].seq_pos + 1, err)) return false;
        meta.slot_id[w] = s;
        meta.seq_pos[w] = slots_[s].seq_pos;
        meta.mtp_pos[w] = slots_[s].mtp_seq_pos;
        meta.n_acc[w] = 0;
    }
    const bool use_graph = use_cuda_graph_ && !exl3_force_reference();

    cudaMemcpyAsync(d_multi_meta_, &meta, sizeof(MultiSlotBatchMeta), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_token_ids_, tokens, static_cast<size_t>(W) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    auto& ga = multi_plain_a_[W - 1];
    auto& gb = multi_plain_b_[W - 1];
    if (use_graph) {
        if (!ga.is_captured()) {
            cudaStreamSynchronize(stream_);
            if (!ga.begin_capture(stream_, err)) return false;
            emit_multi_w_embed_and_layer0(W, 1);
            if (!ga.end_capture(stream_, 40 + W, err)) return false;
        }
        if (!ga.launch(stream_, err)) return false;
        (void)cudaStreamQuery(stream_);
    } else {
        emit_multi_w_embed_and_layer0(W, 1);
    }

    // Overlap Direct-NVMe PLE gather for all W tokens while Layer 0 runs on GPU!
    std::vector<int64_t> rids;
    std::vector<uint8_t> hids;
    rids.reserve(static_cast<size_t>(W) * 16ULL);
    hids.reserve(static_cast<size_t>(W) * 16ULL);
    std::vector<int64_t> r16;
    std::vector<uint8_t> h16;
    for (int w = 0; w < W; ++w) {
        const int s = slot_ids[w];
        const int32_t tri[3] = {slots_[s].ple_token_hist[0], slots_[s].ple_token_hist[1], tokens[w]};
        ple_reader_.compute_ngram_ids(tri, 3, 1, r16, h16);
        rids.insert(rids.end(), r16.begin(), r16.end());
        hids.insert(hids.end(), h16.begin(), h16.end());
    }
    std::vector<uint16_t> packed;
    std::vector<uint8_t> uheads;
    std::vector<int32_t> inv;
    if (!ple_reader_.gather_unique_rows(rids, hids, packed, uheads, inv, 64, err)) return false;

    cudaMemcpyAsync(d_ple_packed_, packed.data(), packed.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_uheads_, uheads.data(), uheads.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_inv_, inv.data(), inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    launch_ng8_ple_dequant_f16(d_ple_packed_, d_ple_uheads_, ple_head_bias_, d_ple_urows_, static_cast<int>(uheads.size()), stream_);

    if (use_graph) {
        if (!gb.is_captured()) {
            cudaStreamSynchronize(stream_);
            if (!gb.begin_capture(stream_, err)) return false;
            emit_multi_w_layers1_to_end(W, 1, false);
            if (!gb.end_capture(stream_, 50 + W, err)) return false;
        }
        if (!gb.launch(stream_, err)) return false;
    } else {
        emit_multi_w_layers1_to_end(W, 1, false);
    }

    cudaMemcpyAsync(out_next_tokens, d_spec_argmax_, static_cast<size_t>(W) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    if (out_logits_per_stream != nullptr) {
        for (int w = 0; w < W; ++w) {
            out_logits_per_stream[w].resize(static_cast<size_t>(cfg_.vocab_size));
            cudaMemcpyAsync(out_logits_per_stream[w].data(),
                            d_logits_ + static_cast<size_t>(w) * static_cast<size_t>(cfg_.vocab_size),
                            static_cast<size_t>(cfg_.vocab_size) * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, stream_);
        }
    }

    // Update MTP KV & prev streams for any slot that has MTP enabled so future speculative rounds stay hot!
    if (weights_.mtp().loaded) {
        const auto& mtp = weights_.mtp();
        const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
        bool any_mtp_refresh = false;
        MultiSlotBatchMeta ref_meta = meta;
        for (int w = 0; w < W; ++w) {
            const int s = slot_ids[w];
            if (slots_[s].has_mtp_prev_streams) {
                any_mtp_refresh = true;
                ref_meta.n_acc[w] = 0;  // write lt==0
                cudaMemcpyAsync(d_mtp_streams_ + static_cast<size_t>(w) * 8192ULL,
                                d_mtp_prev_streams_pool_ + static_cast<size_t>(s) * 8192ULL,
                                8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            } else {
                ref_meta.n_acc[w] = -1; // skip
            }
        }
        if (any_mtp_refresh) {
            const auto& lw = mtp.layer0;
            cudaMemcpyAsync(d_multi_meta_, &ref_meta, sizeof(MultiSlotBatchMeta), cudaMemcpyHostToDevice, stream_);
            launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_token_ids_, d_emb_, W, stream_);
            launch_rmsnorm_gemma_f16(d_emb_, mtp.pre_fc_norm_embedding.ptr, true, d_mixed_, W, 2048, cfg_.rms_norm_eps, stream_);
            launch_exl3_linear_f16(cublas_, mtp.fc_embedding, d_mixed_, d_mtp_proj_e_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, W, stream_);
            launch_rmsnorm_gemma_f32_to_f16(d_mtp_streams_, mtp.pre_fc_norm_hidden.ptr, d_mtp_hid_norm_, W, 8192, cfg_.rms_norm_eps, stream_);
            launch_exl3_linear_f16(cublas_, mtp.fc_hidden, d_mtp_hid_norm_, d_mtp_proj_h_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, W * 4, stream_);
            launch_mtp_combine_streams_f32(d_mtp_proj_h_, d_mtp_proj_e_, d_mtp_streams_, W, stream_);
            launch_hc_mix_f16(cublas_, lw.attn_hc, d_mtp_streams_, d_mixed_, d_post_,
                              d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, W, cfg_.rms_norm_eps, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, W, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, W, stream_);
            launch_qsa_kv_only_write_k4v4_mtp_multi_w(
                d_k_, d_v_, lw.qsa.k_norm.ptr,
                kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
                d_mtp_bt_base_, reinterpret_cast<const MultiSlotBatchMeta*>(d_multi_meta_), W, 1,
                cfg_.mtp_rope_theta, cfg_.rms_norm_eps, stream_);
        }
        for (int w = 0; w < W; ++w) {
            const int s = slot_ids[w];
            if (slots_[s].has_mtp_prev_streams) slots_[s].mtp_seq_pos += 1;
            cudaMemcpyAsync(d_mtp_prev_streams_pool_ + static_cast<size_t>(s) * 8192ULL,
                            d_streams_ + static_cast<size_t>(w) * 8192ULL,
                            8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            slots_[s].has_mtp_prev_streams = true;
        }
    }

    for (int w = 0; w < W; ++w) {
        const int s = slot_ids[w];
        slots_[s].ple_token_hist[0] = slots_[s].ple_token_hist[1];
        slots_[s].ple_token_hist[1] = tokens[w];
        slots_[s].seq_pos += 1;
        slots_[s].suffix_idx.append_tokens(&tokens[w], 1);
        slots_[s].suffix_idx.mark_vocab_token(out_next_tokens[w]);
    }
    sync_table_to_active_slot();
    cudaStreamSynchronize(stream_);
    return true;
}

// Shared by the greedy and the sampled multi-stream round: gets the draft tokens, starts layer 0 of the verify
// pass, and reads the PLE rows of all M = W * (K + 1) rows.
bool Qwen4CudaRunner::multi_w_draft_tokens_and_ple(
    const int* slot_ids,
    const int32_t* current_tokens,
    int W,
    int K,
    bool all_suffix_hit,
    const bool* suf_hit,
    const std::vector<int32_t>* suf_drafts,
    bool use_graph_a,
    int32_t* batch_tokens,
    std::vector<uint16_t>& comb_packed,
    std::vector<uint8_t>& comb_uheads,
    std::vector<int32_t>& comb_inv,
    std::string* err
) {
    // PLE rows of the round. Row (w * T_w + k) is token k of stream w. The root rows (k = 0) are read while the draft
    // runs. With the early read (ple_early_read_), the rows of draft step k are read as soon as the draft graph has
    // copied the tokens of that step to the host mirror, thus while the later draft steps run. Without it, all
    // draft rows are read behind layer 0 of the verify pass, which is shorter than the SSD read of new text.
    const int T_w = K + 1;
    const int M = W * T_w;
    comb_packed.clear();
    comb_uheads.clear();
    comb_inv.assign(static_cast<size_t>(M) * 16ULL, 0);
    for (int w = 0; w < W; ++w) batch_tokens[w * T_w + 0] = current_tokens[w];
    // The reads of a part start at once and run on the SSD while the host waits for the next draft tokens.
    struct Part { int ticket; int k_from; int k_to; };
    Part parts[PleNvmeReader::kNumAsyncGathers];
    int n_parts = 0;
    auto cancel_parts = [&]() {
        for (int i = 0; i < n_parts; ++i) ple_reader_.cancel_gather(parts[i].ticket);
        n_parts = 0;
    };
    const ScopeExit parts_guard(cancel_parts);   // an error return must not leave a gather open
    auto begin_steps = [&](int k_from, int k_to) -> bool {
        if (k_from > k_to) return true;
        std::vector<int64_t> rids;
        std::vector<uint8_t> hids;
        std::vector<int64_t> r16;
        std::vector<uint8_t> h16;
        const size_t n_tok = static_cast<size_t>(W) * static_cast<size_t>(k_to - k_from + 1);
        rids.reserve(n_tok * 16ULL);
        hids.reserve(n_tok * 16ULL);
        for (int w = 0; w < W; ++w) {
            const int s = slot_ids[w];
            for (int k = k_from; k <= k_to; ++k) {
                const int32_t t0 = batch_tokens[w * T_w + k];
                const int32_t t1 = (k >= 1) ? batch_tokens[w * T_w + k - 1] : slots_[s].ple_token_hist[1];
                const int32_t t2 = (k >= 2) ? batch_tokens[w * T_w + k - 2]
                                            : ((k == 1) ? slots_[s].ple_token_hist[1] : slots_[s].ple_token_hist[0]);
                const int32_t tri[3] = {t2, t1, t0};
                ple_reader_.compute_ngram_ids(tri, 3, 1, r16, h16);
                rids.insert(rids.end(), r16.begin(), r16.end());
                hids.insert(hids.end(), h16.begin(), h16.end());
            }
        }
        const int ticket = ple_reader_.begin_gather(rids, hids, err);
        if (ticket < 0) {
            cancel_parts();
            return false;
        }
        parts[n_parts++] = Part{ticket, k_from, k_to};
        return true;
    };
    auto collect_parts = [&]() -> bool {
        std::vector<uint16_t> pk;
        std::vector<uint8_t> uh;
        std::vector<int32_t> inv;
        for (int pi = 0; pi < n_parts; ++pi) {
            const Part pt = parts[pi];
            if (!ple_reader_.finish_gather(pt.ticket, pk, uh, inv, err)) {
                for (int j = pi + 1; j < n_parts; ++j) ple_reader_.cancel_gather(parts[j].ticket);
                n_parts = 0;
                return false;
            }
            const int32_t u_base = static_cast<int32_t>(comb_uheads.size());
            comb_packed.insert(comb_packed.end(), pk.begin(), pk.end());
            comb_uheads.insert(comb_uheads.end(), uh.begin(), uh.end());
            size_t di = 0;
            for (int w = 0; w < W; ++w) {
                for (int k = pt.k_from; k <= pt.k_to; ++k, ++di) {
                    for (int h = 0; h < 16; ++h) {
                        comb_inv[static_cast<size_t>(w * T_w + k) * 16ULL + h] = u_base + inv[di * 16ULL + h];
                    }
                }
            }
        }
        n_parts = 0;
        return true;
    };

    // OVERLAP 1: root rows while the draft runs.
    if (!begin_steps(0, 0)) return false;

    // OVERLAP 1b: rows of the draft steps 1..K-1 while the later draft steps run.
    int next_k = 1;
    const bool early = ple_early_read_ && use_cuda_graph_ && !all_suffix_hit;
    if (early) {
        while (next_k < K && n_parts < PleNvmeReader::kNumAsyncGathers - 1) {
            if (!wait_draft_mirror(next_k * W, W)) break;          // stream idle and no tokens: leave to the sync below
            for (int w = 0; w < W; ++w) {
                batch_tokens[w * T_w + next_k] = suf_hit[w] ? suf_drafts[w][static_cast<size_t>(next_k - 1)]
                                                            : h_draft_mirror_[next_k * W + w];
            }
            if (!begin_steps(next_k, next_k)) return false;
            ple_early_stats_.early_tokens += static_cast<uint64_t>(W);
            ++next_k;
        }
    }

    int32_t draft_h[kMaxSpecT] = {};
    if (!all_suffix_hit) {
        cudaMemcpyAsync(draft_h, d_mtp_draft_tokens_, static_cast<size_t>((K + 1) * W) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
    }

    // Build flat Verify batch [W * (K+1)]: row (w * T_w + k) = token k of stream w
    for (int w = 0; w < W; ++w) {
        for (int k = 1; k <= K; ++k) {
            const int32_t tk = suf_hit[w] ? suf_drafts[w][static_cast<size_t>(k - 1)] : draft_h[k * W + w];
            if (k < next_k && batch_tokens[w * T_w + k] != tk) {
                if (err) *err = "multi_w_draft_tokens_and_ple: host mirror of the draft tokens differs from the device";
                cancel_parts();
                return false;
            }
            batch_tokens[w * T_w + k] = tk;
        }
    }

    // 2. Phase 2: Fused M = W * (K+1) <= 16 Trunk Verify 2-Graph (overlapping draft PLE fetch behind Layer 0!)
    cudaMemcpyAsync(d_token_ids_, batch_tokens, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    auto& va = multi_verify_a_[W - 1];
    if (use_graph_a) {
        if (!va.is_captured()) {
            cudaStreamSynchronize(stream_);
            if (!va.begin_capture(stream_, err)) { cancel_parts(); return false; }
            emit_multi_w_embed_and_layer0(W, T_w);
            if (!va.end_capture(stream_, 70 + W, err)) { cancel_parts(); return false; }
        }
        if (!va.launch(stream_, err)) { cancel_parts(); return false; }
        (void)cudaStreamQuery(stream_);
    } else {
        emit_multi_w_embed_and_layer0(W, T_w);
    }

    // OVERLAP 2: the draft rows that are not read yet, while Layer 0 runs on the GPU.
    if (!begin_steps(next_k, K)) return false;
    if (!collect_parts()) return false;
    ple_early_stats_.late_tokens += static_cast<uint64_t>(W) * static_cast<uint64_t>(K - next_k + 1);
    ple_early_stats_.rounds += 1;
    return true;
}

bool Qwen4CudaRunner::decode_mtp_batch_w_round(
    const int* slot_ids,
    const int32_t* current_tokens,
    int W,
    std::vector<int32_t>* out_emitted_per_stream,
    int* out_accepted_per_stream,
    std::string* err,
    int k_draft_override
) {
    if (W < 1 || W > max_slots_) {
        if (err) *err = "decode_mtp_batch_w_round: invalid W";
        return false;
    }
    sync_active_slot_to_table();

    // If MTP isn't loaded or any slot hasn't bootstrapped d_mtp_prev_streams yet, do 1 clean Plain-W step!
    bool all_ready = weights_.mtp().loaded;
    for (int w = 0; w < W; ++w) {
        const int s = slot_ids[w];
        if (s < 0 || s >= max_slots_) {
            if (err) *err = "decode_mtp_batch_w_round: invalid slot_id";
            return false;
        }
        if (!slots_[s].has_mtp_prev_streams) all_ready = false;
    }
    if (!all_ready) {
        int32_t next_toks[kMaxSlots] = {};
        if (!forward_batch_plain_w(slot_ids, current_tokens, W, next_toks, nullptr, err)) return false;
        for (int w = 0; w < W; ++w) {
            out_emitted_per_stream[w].clear();
            out_emitted_per_stream[w].push_back(next_toks[w]);
            out_accepted_per_stream[w] = 0;
        }
        return true;
    }

    // Wave S2: Dynamic W * (K + 1) <= 16 draft depth (fills Ada m16 Tensor Core tiles at every width W!):
    //   W=1 -> K=4 (M=5), W=2 -> K=5 (M=12), W=3 -> K=4 (M=15), W=4 -> K=3 (M=16).
    const int max_k = std::max(1, kMaxSpecT / W - 1);
    int K = k_draft_override;
    if (K <= 0) {
        static constexpr int kDefaultK[5] = {0, 4, 5, 4, 3};
        K = kDefaultK[std::min(W, 4)];
    }
    K = std::max(1, std::min(K, max_k));
    const int T_w = K + 1;
    const int M = W * T_w;

    if (captured_multi_k_[W - 1] != K) {
        multi_mtp_draft_[W - 1].reset();
        multi_mtp_draft_sampled_[W - 1].reset();
        multi_verify_a_[W - 1].reset();
        multi_verify_b_[W - 1].reset();
        captured_multi_k_[W - 1] = K;
        captured_multi_sampled_k_[W - 1] = 0;
    }

    MultiSlotBatchMeta meta{};
    meta.num_streams = W;
    meta.t_per_stream = T_w;
    meta.block_table_stride = max_pages_bt_;
    meta.mtp_ring_stride = mtp_ring_stride_;

    bool all_suffix_hit = use_suffix_draft_;
    bool suf_hit[kMaxSlots] = {};
    int suf_matched_ng[kMaxSlots] = {};
    std::vector<int32_t> suf_drafts[kMaxSlots];
    uint64_t union_mask[maxout::SuffixDraftIndex::kVocabBlockWords] = {};
    for (int w = 0; w < W; ++w) {
        const int s = slot_ids[w];
        if (!ensure_pages_for_slot(s, slots_[s].seq_pos + T_w, err)) return false;
        meta.slot_id[w] = s;
        meta.seq_pos[w] = slots_[s].seq_pos;
        meta.mtp_pos[w] = slots_[s].mtp_seq_pos;
        meta.n_acc[w] = 0;
        slots_[s].suffix_idx.mark_vocab_token(current_tokens[w]);
        if (use_suffix_draft_) {
            const int ns = slots_[s].suffix_idx.draft(current_tokens[w], K, 4, suf_drafts[w], false, &suf_matched_ng[w]);
            suf_hit[w] = (ns >= K && suf_matched_ng[w] >= 4);
        }
        if (!suf_hit[w]) all_suffix_hit = false;
        const uint64_t* sm = slots_[s].suffix_idx.active_vocab_blocks();
        for (int b = 0; b < maxout::SuffixDraftIndex::kVocabBlockWords; ++b) union_mask[b] |= sm[b];
    }
    const bool use_verify_graph = use_cuda_graph_ && !exl3_force_reference();

    // 1. Phase 1: Skip MTP draft entirely if all W streams hit >=4-gram Suffix match; else run batched M=W K-step MTP!
    cudaMemcpyAsync(d_multi_meta_, &meta, sizeof(MultiSlotBatchMeta), cudaMemcpyHostToDevice, stream_);
    if (!all_suffix_hit) {
        cudaMemcpyAsync(d_active_vocab_mask_, union_mask, sizeof(union_mask), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_mtp_draft_tokens_, current_tokens, static_cast<size_t>(W) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        for (int w = 0; w < W; ++w) {
            const int s = slot_ids[w];
            cudaMemcpyAsync(d_mtp_streams_ + static_cast<size_t>(w) * 8192ULL,
                            d_mtp_prev_streams_pool_ + static_cast<size_t>(s) * 8192ULL,
                            8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
        }

        auto& gd = multi_mtp_draft_[W - 1];
        reset_draft_mirror(W, K * W);
        if (use_cuda_graph_) {
            if (!gd.is_captured()) {
                cudaStreamSynchronize(stream_);
                if (!gd.begin_capture(stream_, err)) return false;
                emit_multi_w_mtp_draft_chain(W, K);
                if (!gd.end_capture(stream_, 60 + W, err)) return false;
            }
            if (!gd.launch(stream_, err)) return false;
            (void)cudaStreamQuery(stream_);
        } else {
            emit_multi_w_mtp_draft_chain(W, K);
        }
    }

    int32_t batch_tokens[kMaxSpecT] = {};
    std::vector<uint16_t> comb_packed;
    std::vector<uint8_t> comb_uheads;
    std::vector<int32_t> comb_inv;
    if (!multi_w_draft_tokens_and_ple(slot_ids, current_tokens, W, K, all_suffix_hit, suf_hit, suf_drafts,
                                      use_cuda_graph_, batch_tokens, comb_packed, comb_uheads, comb_inv, err)) {
        return false;
    }
    auto& vb = multi_verify_b_[W - 1];

    cudaMemcpyAsync(d_ple_packed_, comb_packed.data(), comb_packed.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_uheads_, comb_uheads.data(), comb_uheads.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_inv_, comb_inv.data(), comb_inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    launch_ng8_ple_dequant_f16(d_ple_packed_, d_ple_uheads_, ple_head_bias_, d_ple_urows_, static_cast<int>(comb_uheads.size()), stream_);

    if (use_verify_graph) {
        if (!vb.is_captured()) {
            cudaStreamSynchronize(stream_);
            if (!vb.begin_capture(stream_, err)) return false;
            emit_multi_w_layers1_to_end(W, T_w, true);
            if (!vb.end_capture(stream_, 80 + W, err)) return false;
        }
        if (!vb.launch(stream_, err)) return false;
    } else {
        emit_multi_w_layers1_to_end(W, T_w, true);
    }

    int32_t verified[kMaxSpecT] = {};
    cudaMemcpyAsync(verified, d_spec_argmax_, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    // 3. Exact Lossless Verification per stream!
    bool any_acc = false;
    for (int w = 0; w < W; ++w) {
        out_emitted_per_stream[w].clear();
        int n_acc = 0;
        for (int k = 0; k < K; ++k) {
            const int32_t vtok = verified[w * T_w + k];
            out_emitted_per_stream[w].push_back(vtok);
            if (vtok == batch_tokens[w * T_w + k + 1]) {
                ++n_acc;
            } else {
                break;
            }
        }
        if (n_acc == K) {
            out_emitted_per_stream[w].push_back(verified[w * T_w + K]);
        }
        meta.n_acc[w] = n_acc;
        out_accepted_per_stream[w] = n_acc;
        if (n_acc > 0) any_acc = true;
    }

    // 4. Batched MTP KV Refresh across all W streams (lt=0 uses old prev_streams, lt=1..n_acc uses d_streams_[lt-1])
    cudaMemcpyAsync(d_multi_meta_, &meta, sizeof(MultiSlotBatchMeta), cudaMemcpyHostToDevice, stream_);
    {
        const auto& mtp = weights_.mtp();
        const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
        for (int w = 0; w < W; ++w) {
            const int s = slot_ids[w];
            cudaMemcpyAsync(d_mtp_streams_ + static_cast<size_t>(w * T_w + 0) * 8192ULL,
                            d_mtp_prev_streams_pool_ + static_cast<size_t>(s) * 8192ULL,
                            8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            if (meta.n_acc[w] > 0) {
                cudaMemcpyAsync(d_mtp_streams_ + static_cast<size_t>(w * T_w + 1) * 8192ULL,
                                d_streams_ + static_cast<size_t>(w * T_w + 0) * 8192ULL,
                                static_cast<size_t>(meta.n_acc[w]) * 8192ULL * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream_);
            }
            // Update prev_streams for next round -> d_streams_[w*T_w + n_acc[w]]!
            cudaMemcpyAsync(d_mtp_prev_streams_pool_ + static_cast<size_t>(s) * 8192ULL,
                            d_streams_ + static_cast<size_t>(w * T_w + meta.n_acc[w]) * 8192ULL,
                            8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
        }
        const auto& lw = mtp.layer0;
        launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_token_ids_, d_emb_, M, stream_);
        launch_rmsnorm_gemma_f16(d_emb_, mtp.pre_fc_norm_embedding.ptr, true, d_mixed_, M, 2048, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_embedding, d_mixed_, d_mtp_proj_e_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M, stream_);
        launch_rmsnorm_gemma_f32_to_f16(d_mtp_streams_, mtp.pre_fc_norm_hidden.ptr, d_mtp_hid_norm_, M, 8192, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_hidden, d_mtp_hid_norm_, d_mtp_proj_h_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M * 4, stream_);
        launch_mtp_combine_streams_f32(d_mtp_proj_h_, d_mtp_proj_e_, d_mtp_streams_, M, stream_);
        launch_hc_mix_f16(cublas_, lw.attn_hc, d_mtp_streams_, d_mixed_, d_post_,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, M, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M, stream_);
        launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M, stream_);
        launch_qsa_kv_only_write_k4v4_mtp_multi_w(
            d_k_, d_v_, lw.qsa.k_norm.ptr,
            kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            d_mtp_bt_base_, reinterpret_cast<const MultiSlotBatchMeta*>(d_multi_meta_), W, T_w,
            cfg_.mtp_rope_theta, cfg_.rms_norm_eps, stream_);
    }

    // 5. Batched PLE + all-30-GDN + all-10-QSA-indexer Commit across all W streams!
    if (any_acc) {
        const auto& lw_ple = weights_.layers()[1];
        if (lw_ple.ple.present) {
            launch_ple_dilated_conv_commit_multi_w_f32(
                ple_conv_pool_, d_spec_ple_nconv_,
                reinterpret_cast<const MultiSlotBatchMeta*>(d_multi_meta_), W, stream_);
        }
        launch_gdn_commit_all30_multi_w_f32(
            reinterpret_cast<const GdnLayerWeightEntry*>(d_gdn_layer_weights_),
            gdn_conv_pool_, gdn_ssm_pool_,
            d_spec_gdn_qkv_, d_spec_gdn_conv_, d_spec_gdn_a_, d_spec_gdn_b_,
            kMaxSpecT, reinterpret_cast<const MultiSlotBatchMeta*>(d_multi_meta_),
            cfg_.num_linear_layers(), W, stream_);
        launch_qsa_pool_index_keys_commit_all10_multi_w(
            reinterpret_cast<const QsaIdxCommitLayerEntry*>(d_qsa_idx_commit_entries_),
            qsa_tail_pool_, d_spec_qsa_idx_k_, kMaxSpecT, d_block_tables_all_,
            reinterpret_cast<const MultiSlotBatchMeta*>(d_multi_meta_),
            cfg_.num_full_layers(), kv_pool_.num_layers(), W,
            cfg_.rope_theta, cfg_.rms_norm_eps, stream_);
    }

    // 6. Advance per-slot host metadata!
    for (int w = 0; w < W; ++w) {
        const int s = slot_ids[w];
        const int n_acc = meta.n_acc[w];
        slots_[s].suffix_idx.append_tokens(&batch_tokens[w * T_w], n_acc + 1);
        slots_[s].suffix_idx.mark_vocab_token(out_emitted_per_stream[w].back());
        std::vector<int32_t> fh = {slots_[s].ple_token_hist[0], slots_[s].ple_token_hist[1]};
        for (int i = 0; i <= n_acc; ++i) fh.push_back(batch_tokens[w * T_w + i]);
        slots_[s].ple_token_hist[0] = fh[fh.size() - 2];
        slots_[s].ple_token_hist[1] = fh[fh.size() - 1];
        slots_[s].seq_pos += (n_acc + 1);
        slots_[s].mtp_seq_pos += (n_acc + 1);
    }
    sync_table_to_active_slot();
    cudaStreamSynchronize(stream_);
    return true;
}

// =============================================================================
// Wave S4: Fused W-Way Exact Lossless Stochastic 1207 MTP Speculative Decode
// =============================================================================
void Qwen4CudaRunner::emit_multi_w_mtp_draft_chain_sampled(int W, int K) {
    const auto& mtp = weights_.mtp();
    const auto& lw = mtp.layer0;
    const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
    const MultiSlotBatchMeta* d_meta = reinterpret_cast<const MultiSlotBatchMeta*>(d_multi_meta_);
    const MultiSlotSampleMeta* d_smeta = reinterpret_cast<const MultiSlotSampleMeta*>(d_sample_meta_);
    const size_t V = static_cast<size_t>(cfg_.vocab_size);

    for (int k = 0; k < K; ++k) {
        launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_mtp_draft_tokens_ + k * W, d_emb_, W, stream_);
        launch_rmsnorm_gemma_f16(d_emb_, mtp.pre_fc_norm_embedding.ptr, true, d_mixed_, W, 2048, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_embedding, d_mixed_, d_mtp_proj_e_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, W, stream_);
        launch_rmsnorm_gemma_f32_to_f16(d_mtp_streams_, mtp.pre_fc_norm_hidden.ptr, d_mtp_hid_norm_, W, 8192, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_hidden, d_mtp_hid_norm_, d_mtp_proj_h_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, W * 4, stream_);
        launch_mtp_combine_streams_f32(d_mtp_proj_h_, d_mtp_proj_e_, d_mtp_streams_, W, stream_);

        launch_hc_mix_f16(cublas_, lw.attn_hc, d_mtp_streams_, d_mixed_, d_post_,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, W, cfg_.rms_norm_eps, stream_, hc_fork(W));
        emit_qsa_in_proj(lw, W, false);
        launch_qsa_prep_and_write_k4v4_mtp_multi_w(
            d_qkv_, d_k_, d_v_, lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr,
            d_q_, d_q_gate_, kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            d_mtp_bt_base_, d_meta, W, k, cfg_.mtp_rope_theta, cfg_.rms_norm_eps, stream_);
        launch_qsa_attn_k4v4_paged_mtp_multi_w(
            d_q_, d_q_gate_, kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            d_mtp_bt_base_, d_z_, d_meta, W, k, stream_);
        launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, W, stream_);

        launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_mtp_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, W, cfg_.rms_norm_eps, stream_, hc_fork(W));
        emit_moe(lw, W);
        launch_hc_apply_f32(d_mtp_streams_, d_branch_, d_post_, W, cfg_.hc_count, cfg_.hidden_size, stream_);

        launch_hc_mix_f16(cublas_, mtp.final_mixer, d_mtp_streams_, d_mixed_, nullptr,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, W, cfg_.rms_norm_eps, stream_);
        launch_exl3_lm_head_masked_m16(
            weights_.lm_head(), d_mixed_, d_logits_, d_exl3_xh_, d_active_vocab_mask_, W, stream_);
        launch_mtp_sample_draft_step_multi_w(
            d_logits_, d_active_vocab_mask_,
            d_draft_probs_ + static_cast<size_t>(k * W) * V,
            d_mtp_draft_tokens_ + (k + 1) * W,
            d_smeta, d_sample_pen_ids_, d_sample_pen_counts_, W, k, stream_);
        emit_draft_mirror_copy(d_mtp_draft_tokens_, (k + 1) * W, W, 0);
    }
}

bool Qwen4CudaRunner::decode_mtp_batch_w_sampled_round(
    const int* slot_ids,
    const int32_t* current_tokens,
    const maxout::SamplingParams* sp_per_stream,
    const uint64_t* step_salt_per_stream,
    const std::unordered_map<int32_t, int>* const* token_counts_per_stream,
    int W,
    std::vector<int32_t>* out_emitted_per_stream,
    int* out_accepted_per_stream,
    std::string* err,
    int k_draft_override
) {
    if (W < 1 || W > max_slots_ || !sp_per_stream || !step_salt_per_stream) {
        if (err) *err = "decode_mtp_batch_w_sampled_round: invalid args";
        return false;
    }
    sync_active_slot_to_table();

    bool all_ready = weights_.mtp().loaded;
    for (int w = 0; w < W; ++w) {
        const int s = slot_ids[w];
        if (s < 0 || s >= max_slots_) {
            if (err) *err = "decode_mtp_batch_w_sampled_round: invalid slot_id";
            return false;
        }
        if (!slots_[s].has_mtp_prev_streams) all_ready = false;
    }
    if (!all_ready) {
        int32_t next_toks[kMaxSlots] = {};
        std::vector<uint16_t> logits_per_stream[kMaxSlots];
        if (!forward_batch_plain_w(slot_ids, current_tokens, W, next_toks, logits_per_stream, err)) return false;
        auto fp16_to_f32 = [](uint16_t h) -> float {
            uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
            uint32_t exp = (h >> 10) & 0x1fu;
            uint32_t frac = h & 0x03ffu;
            uint32_t f = 0;
            if (exp == 0) {
                if (frac == 0) f = sign;
                else {
                    exp = 1;
                    while ((frac & 0x0400u) == 0) { frac <<= 1; --exp; }
                    frac &= 0x03ffu;
                    f = sign | ((exp + 112u) << 23) | (frac << 13);
                }
            } else if (exp == 31) {
                f = sign | 0x7f800000u | (frac << 13);
            } else {
                f = sign | ((exp + 112u) << 23) | (frac << 13);
            }
            float out = 0.0f;
            std::memcpy(&out, &f, sizeof(out));
            return out;
        };
        std::vector<float> lf32(static_cast<size_t>(cfg_.vocab_size));
        for (int w = 0; w < W; ++w) {
            out_emitted_per_stream[w].clear();
            out_accepted_per_stream[w] = 0;
            int32_t tok = next_toks[w];
            if (sp_per_stream[w].needs_host_sampling() && logits_per_stream[w].size() == lf32.size()) {
                for (size_t i = 0; i < lf32.size(); ++i) lf32[i] = fp16_to_f32(logits_per_stream[w][i]);
                const std::unordered_map<int32_t, int>* tc =
                    (token_counts_per_stream != nullptr) ? token_counts_per_stream[w] : nullptr;
                tok = maxout::sample_logits_host(
                    lf32.data(), cfg_.vocab_size, sp_per_stream[w], step_salt_per_stream[w], tc);
            }
            out_emitted_per_stream[w].push_back(tok);
        }
        return true;
    }

    // Dynamic W * (K + 1) <= 16 and W * K <= 12 (fits 12 * 248,320 * 4 = 11.37 MiB inside 15 MiB d_draft_probs_!)
    const int max_k = std::min(std::max(1, kMaxSpecT / W - 1), std::max(1, 12 / W));
    int K = k_draft_override;
    if (K <= 0) {
        static constexpr int kDefaultK[5] = {0, 4, 5, 4, 3};
        K = kDefaultK[std::min(W, 4)];
    }
    K = std::max(1, std::min(K, max_k));
    const int T_w = K + 1;
    const int M = W * T_w;

    if (captured_multi_k_[W - 1] != K) {
        multi_mtp_draft_[W - 1].reset();
        multi_mtp_draft_sampled_[W - 1].reset();
        multi_verify_a_[W - 1].reset();
        multi_verify_b_[W - 1].reset();
        captured_multi_k_[W - 1] = K;
        captured_multi_sampled_k_[W - 1] = K;
    } else if (captured_multi_sampled_k_[W - 1] != K) {
        multi_mtp_draft_sampled_[W - 1].reset();
        captured_multi_sampled_k_[W - 1] = K;
    }

    // Never silently truncate token_counts when penalties are active: if any stream exceeds the GPU
    // fixed penalty-table budget (kMaxSamplePenTokens - K - 2), route this round through the exact
    // full-map host sampler (forward_batch_plain_w + maxout::sample_logits_host) with zero quality loss.
    bool pen_overflow = false;
    if (token_counts_per_stream != nullptr) {
        const int max_pen = kMaxSamplePenTokens - K - 2;
        for (int w = 0; w < W; ++w) {
            const auto& sp = sp_per_stream[w];
            if (!sp.has_penalties() || token_counts_per_stream[w] == nullptr) continue;
            if (static_cast<int>(token_counts_per_stream[w]->size()) <= max_pen) continue;
            int valid_cnt = 0;
            for (const auto& kv : *token_counts_per_stream[w]) {
                if (kv.first >= 0 && kv.first < cfg_.vocab_size && kv.second > 0) {
                    if (++valid_cnt > max_pen) {
                        pen_overflow = true;
                        break;
                    }
                }
            }
            if (pen_overflow) break;
        }
    }
    if (pen_overflow) {
        int32_t greedy_dummy[kMaxSlots] = {};
        std::vector<uint16_t> logits_f16[kMaxSlots];
        if (!forward_batch_plain_w(slot_ids, current_tokens, W, greedy_dummy, logits_f16, err)) return false;
        std::vector<float> logits_f32(static_cast<size_t>(cfg_.vocab_size));
        for (int w = 0; w < W; ++w) {
            const int s = slot_ids[w];
            for (int i = 0; i < cfg_.vocab_size; ++i) {
                logits_f32[static_cast<size_t>(i)] = fp16_bits_to_f32_runner(logits_f16[w][static_cast<size_t>(i)]);
            }
            const int32_t tok = maxout::sample_logits_host(
                logits_f32.data(), cfg_.vocab_size, sp_per_stream[w],
                step_salt_per_stream[w],
                (token_counts_per_stream != nullptr) ? token_counts_per_stream[w] : nullptr);
            slots_[s].suffix_idx.mark_vocab_token(tok);
            out_emitted_per_stream[w].assign(1, tok);
            out_accepted_per_stream[w] = 0;
        }
        sync_table_to_active_slot();
        return true;
    }

    MultiSlotBatchMeta meta{};
    meta.num_streams = W;
    meta.t_per_stream = T_w;
    meta.block_table_stride = max_pages_bt_;
    meta.mtp_ring_stride = mtp_ring_stride_;

    MultiSlotSampleMeta smeta{};
    smeta.num_streams = W;
    smeta.k_draft = K;
    smeta.vocab_size = cfg_.vocab_size;
    smeta.pen_stride = kMaxSamplePenTokens;

    bool all_suffix_hit = use_suffix_draft_;
    bool suf_hit[kMaxSlots] = {};
    int suf_matched_ng[kMaxSlots] = {};
    std::vector<int32_t> suf_drafts[kMaxSlots];
    uint64_t union_mask[maxout::SuffixDraftIndex::kVocabBlockWords] = {};
    std::vector<int32_t> h_pen_ids;
    std::vector<int32_t> h_pen_counts;
    bool any_penalties = false;

    for (int w = 0; w < W; ++w) {
        const int s = slot_ids[w];
        if (!ensure_pages_for_slot(s, slots_[s].seq_pos + T_w, err)) return false;
        meta.slot_id[w] = s;
        meta.seq_pos[w] = slots_[s].seq_pos;
        meta.mtp_pos[w] = slots_[s].mtp_seq_pos;
        meta.n_acc[w] = 0;

        const auto& sp = sp_per_stream[w];
        smeta.sp[w].temperature = sp.temperature;
        smeta.sp[w].top_p = sp.top_p;
        smeta.sp[w].top_k = sp.top_k;
        smeta.sp[w].min_p = sp.min_p;
        smeta.sp[w].repetition_penalty = sp.repetition_penalty;
        smeta.sp[w].presence_penalty = sp.presence_penalty;
        smeta.sp[w].frequency_penalty = sp.frequency_penalty;
        smeta.sp[w].seed = sp.seed;
        smeta.step_salt[w] = step_salt_per_stream[w];

        slots_[s].suffix_idx.mark_vocab_token(current_tokens[w]);
        if (use_suffix_draft_) {
            const int ns = slots_[s].suffix_idx.draft(current_tokens[w], K, 4, suf_drafts[w], false, &suf_matched_ng[w]);
            suf_hit[w] = (ns >= K && suf_matched_ng[w] >= 4);
        }
        smeta.draft_is_delta[w] = suf_hit[w] ? 1 : 0;
        if (!suf_hit[w]) all_suffix_hit = false;

        const uint64_t* sm = slots_[s].suffix_idx.active_vocab_blocks();
        for (int b = 0; b < maxout::SuffixDraftIndex::kVocabBlockWords; ++b) union_mask[b] |= sm[b];

        smeta.pen_count[w] = 0;
        if (sp.has_penalties() && token_counts_per_stream != nullptr && token_counts_per_stream[w] != nullptr &&
            !token_counts_per_stream[w]->empty()) {
            any_penalties = true;
            if (h_pen_ids.empty()) {
                h_pen_ids.assign(static_cast<size_t>(W) * kMaxSamplePenTokens, 0);
                h_pen_counts.assign(static_cast<size_t>(W) * kMaxSamplePenTokens, 0);
            }
            int cnt = 0;
            const size_t base = static_cast<size_t>(w) * kMaxSamplePenTokens;
            for (const auto& kv : *token_counts_per_stream[w]) {
                if (kv.first < 0 || kv.first >= cfg_.vocab_size || kv.second <= 0) continue;
                h_pen_ids[base + cnt] = kv.first;
                h_pen_counts[base + cnt] = kv.second;
                ++cnt;
            }
            smeta.pen_count[w] = cnt;
        }
    }

    const bool use_graph = use_cuda_graph_ && !exl3_force_reference();

    // 1. Phase 1: Stochastic MTP Draft inside static CUDA Graph (writes exact q_k to d_draft_probs_ + samples x_d on GPU!)
    cudaMemcpyAsync(d_multi_meta_, &meta, sizeof(MultiSlotBatchMeta), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_sample_meta_, &smeta, sizeof(MultiSlotSampleMeta), cudaMemcpyHostToDevice, stream_);
    if (any_penalties) {
        cudaMemcpyAsync(d_sample_pen_ids_, h_pen_ids.data(), h_pen_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_sample_pen_counts_, h_pen_counts.data(), h_pen_counts.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    }

    if (!all_suffix_hit) {
        cudaMemcpyAsync(d_active_vocab_mask_, union_mask, sizeof(union_mask), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_mtp_draft_tokens_, current_tokens, static_cast<size_t>(W) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        for (int w = 0; w < W; ++w) {
            const int s = slot_ids[w];
            cudaMemcpyAsync(d_mtp_streams_ + static_cast<size_t>(w) * 8192ULL,
                            d_mtp_prev_streams_pool_ + static_cast<size_t>(s) * 8192ULL,
                            8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
        }

        auto& gd = multi_mtp_draft_sampled_[W - 1];
        reset_draft_mirror(W, K * W);
        if (use_graph) {
            if (!gd.is_captured()) {
                cudaStreamSynchronize(stream_);
                if (!gd.begin_capture(stream_, err)) return false;
                emit_multi_w_mtp_draft_chain_sampled(W, K);
                if (!gd.end_capture(stream_, 90 + W, err)) return false;
            }
            if (!gd.launch(stream_, err)) return false;
            (void)cudaStreamQuery(stream_);
        } else {
            emit_multi_w_mtp_draft_chain_sampled(W, K);
        }
    }

    int32_t batch_tokens[kMaxSpecT] = {};
    std::vector<uint16_t> comb_packed;
    std::vector<uint8_t> comb_uheads;
    std::vector<int32_t> comb_inv;
    if (!multi_w_draft_tokens_and_ple(slot_ids, current_tokens, W, K, all_suffix_hit, suf_hit, suf_drafts,
                                      use_graph, batch_tokens, comb_packed, comb_uheads, comb_inv, err)) {
        return false;
    }
    auto& vb = multi_verify_b_[W - 1];

    cudaMemcpyAsync(d_ple_packed_, comb_packed.data(), comb_packed.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_uheads_, comb_uheads.data(), comb_uheads.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_ple_inv_, comb_inv.data(), comb_inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    launch_ng8_ple_dequant_f16(d_ple_packed_, d_ple_uheads_, ple_head_bias_, d_ple_urows_, static_cast<int>(comb_uheads.size()), stream_);

    if (use_graph) {
        if (!vb.is_captured()) {
            cudaStreamSynchronize(stream_);
            if (!vb.begin_capture(stream_, err)) return false;
            emit_multi_w_layers1_to_end(W, T_w, true);
            if (!vb.end_capture(stream_, 80 + W, err)) return false;
        }
        if (!vb.launch(stream_, err)) return false;
    } else {
        emit_multi_w_layers1_to_end(W, T_w, true);
    }

    // 3. Phase 3: Exact Lossless GPU Speculative Rejection Sampling (ZERO host logit copies!)
    launch_spec_verify_reject_multi_w(
        d_logits_, d_draft_probs_, d_token_ids_, d_target_probs_,
        any_penalties ? d_sample_pen_ids_ : nullptr,
        any_penalties ? d_sample_pen_counts_ : nullptr,
        d_sample_out_emitted_, d_sample_out_nacc_,
        reinterpret_cast<const MultiSlotSampleMeta*>(d_sample_meta_), W, stream_);

    int32_t h_emitted[kMaxSpecT] = {};
    int32_t h_n_acc[kMaxSlots] = {};
    cudaMemcpyAsync(h_emitted, d_sample_out_emitted_, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(h_n_acc, d_sample_out_nacc_, static_cast<size_t>(W) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    bool any_acc = false;
    for (int w = 0; w < W; ++w) {
        const int n_acc = std::max(0, std::min(K, h_n_acc[w]));
        meta.n_acc[w] = n_acc;
        out_accepted_per_stream[w] = n_acc;
        out_emitted_per_stream[w].clear();
        for (int k = 0; k <= n_acc; ++k) {
            out_emitted_per_stream[w].push_back(h_emitted[w * T_w + k]);
        }
        if (n_acc > 0) any_acc = true;
    }

    // 4. Batched MTP KV Refresh across all W streams (identical to greedy multi-W!)
    cudaMemcpyAsync(d_multi_meta_, &meta, sizeof(MultiSlotBatchMeta), cudaMemcpyHostToDevice, stream_);
    {
        const auto& mtp = weights_.mtp();
        const int mtp_qsa_idx = kv_pool_.mtp_layer_index();
        for (int w = 0; w < W; ++w) {
            const int s = slot_ids[w];
            cudaMemcpyAsync(d_mtp_streams_ + static_cast<size_t>(w * T_w + 0) * 8192ULL,
                            d_mtp_prev_streams_pool_ + static_cast<size_t>(s) * 8192ULL,
                            8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            if (meta.n_acc[w] > 0) {
                cudaMemcpyAsync(d_mtp_streams_ + static_cast<size_t>(w * T_w + 1) * 8192ULL,
                                d_streams_ + static_cast<size_t>(w * T_w + 0) * 8192ULL,
                                static_cast<size_t>(meta.n_acc[w]) * 8192ULL * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream_);
            }
            cudaMemcpyAsync(d_mtp_prev_streams_pool_ + static_cast<size_t>(s) * 8192ULL,
                            d_streams_ + static_cast<size_t>(w * T_w + meta.n_acc[w]) * 8192ULL,
                            8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
        }
        const auto& lw = mtp.layer0;
        launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_token_ids_, d_emb_, M, stream_);
        launch_rmsnorm_gemma_f16(d_emb_, mtp.pre_fc_norm_embedding.ptr, true, d_mixed_, M, 2048, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_embedding, d_mixed_, d_mtp_proj_e_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M, stream_);
        launch_rmsnorm_gemma_f32_to_f16(d_mtp_streams_, mtp.pre_fc_norm_hidden.ptr, d_mtp_hid_norm_, M, 8192, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, mtp.fc_hidden, d_mtp_hid_norm_, d_mtp_proj_h_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M * 4, stream_);
        launch_mtp_combine_streams_f32(d_mtp_proj_h_, d_mtp_proj_e_, d_mtp_streams_, M, stream_);
        launch_hc_mix_f16(cublas_, lw.attn_hc, d_mtp_streams_, d_mixed_, d_post_,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, M, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M, stream_);
        launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, M, stream_);
        launch_qsa_kv_only_write_k4v4_mtp_multi_w(
            d_k_, d_v_, lw.qsa.k_norm.ptr,
            kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
            d_mtp_bt_base_, reinterpret_cast<const MultiSlotBatchMeta*>(d_multi_meta_), W, T_w,
            cfg_.mtp_rope_theta, cfg_.rms_norm_eps, stream_);
    }

    // 5. Batched PLE + all-30-GDN + all-10-QSA-indexer Commit across all W streams!
    if (any_acc) {
        const auto& lw_ple = weights_.layers()[1];
        if (lw_ple.ple.present) {
            launch_ple_dilated_conv_commit_multi_w_f32(
                ple_conv_pool_, d_spec_ple_nconv_,
                reinterpret_cast<const MultiSlotBatchMeta*>(d_multi_meta_), W, stream_);
        }
        launch_gdn_commit_all30_multi_w_f32(
            reinterpret_cast<const GdnLayerWeightEntry*>(d_gdn_layer_weights_),
            gdn_conv_pool_, gdn_ssm_pool_,
            d_spec_gdn_qkv_, d_spec_gdn_conv_, d_spec_gdn_a_, d_spec_gdn_b_,
            kMaxSpecT, reinterpret_cast<const MultiSlotBatchMeta*>(d_multi_meta_),
            cfg_.num_linear_layers(), W, stream_);
        launch_qsa_pool_index_keys_commit_all10_multi_w(
            reinterpret_cast<const QsaIdxCommitLayerEntry*>(d_qsa_idx_commit_entries_),
            qsa_tail_pool_, d_spec_qsa_idx_k_, kMaxSpecT, d_block_tables_all_,
            reinterpret_cast<const MultiSlotBatchMeta*>(d_multi_meta_),
            cfg_.num_full_layers(), kv_pool_.num_layers(), W,
            cfg_.rope_theta, cfg_.rms_norm_eps, stream_);
    }

    // 6. Advance per-slot host metadata!
    for (int w = 0; w < W; ++w) {
        const int s = slot_ids[w];
        const int n_acc = meta.n_acc[w];
        slots_[s].suffix_idx.append_tokens(&batch_tokens[w * T_w], n_acc + 1);
        slots_[s].suffix_idx.mark_vocab_token(out_emitted_per_stream[w].back());
        std::vector<int32_t> fh = {slots_[s].ple_token_hist[0], slots_[s].ple_token_hist[1]};
        for (int i = 0; i <= n_acc; ++i) fh.push_back(batch_tokens[w * T_w + i]);
        slots_[s].ple_token_hist[0] = fh[fh.size() - 2];
        slots_[s].ple_token_hist[1] = fh[fh.size() - 1];
        slots_[s].seq_pos += (n_acc + 1);
        slots_[s].mtp_seq_pos += (n_acc + 1);
    }
    sync_table_to_active_slot();
    cudaStreamSynchronize(stream_);
    return true;
}

}  // namespace qwen4
