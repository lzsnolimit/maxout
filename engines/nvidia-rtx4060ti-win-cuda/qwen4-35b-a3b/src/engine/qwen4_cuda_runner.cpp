#include "engine/qwen4_cuda_runner.hpp"
#include "kernels/exl3_gemv_gemm.cuh"
#include "kernels/qwen4_ops.cuh"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <sstream>

namespace qwen4 {

namespace {

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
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

void Qwen4CudaRunner::shutdown() {
    decode_graph_a_.reset();
    decode_graph_b_.reset();
    mtp_draft_graph_.reset();
    verify_graph_a_.reset();
    verify_graph_b_.reset();
    captured_mtp_k_ = 0;
    if (stream_) {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    if (cublas_) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    if (scratch_slab_) {
        cudaFree(scratch_slab_);
        scratch_slab_ = nullptr;
    }
    if (state_slab_) {
        cudaFree(state_slab_);
        state_slab_ = nullptr;
    }
    scratch_slab_bytes_ = 0;
    state_slab_bytes_ = 0;
    host_pages_.clear();
    kv_pool_.shutdown();
    ple_reader_.close();
    weights_.unload();
    seq_pos_ = 0;
}

bool Qwen4CudaRunner::init(
    const std::string& model_dir,
    int kv_capacity_tokens,
    bool load_mtp,
    int max_chunk,
    std::string* err
) {
    shutdown();
    max_chunk_ = std::max(8, max_chunk);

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

    // 3. Allocate full-VRAM k4v4 Paged KV pool (>= 300,032 trunk tokens + 4K MTP window, 0 historical raw_k!)
    if (!kv_pool_.init(cfg_, kv_capacity_tokens, load_mtp && weights_.mtp().loaded, err, 4096)) {
        shutdown();
        return false;
    }

    const char* g_env = std::getenv("QWEN4_CUDA_GRAPH");
    use_cuda_graph_ = !(g_env && g_env[0] == '0');

    // 4. Allocate recurrent states + reusable activation scratch slab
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

    reset_sequence();
    return true;
}

bool Qwen4CudaRunner::alloc_state_and_scratch(std::string* err) {
    const int n_gdn = cfg_.num_linear_layers();
    const int n_qsa = kv_pool_.num_layers();
    max_pages_bt_ = kv_pool_.num_pages();

    // --- State slab ---
    size_t st_off = 0;
    auto st_alloc = [&](size_t bytes) -> size_t {
        st_off = align_up(st_off, 256);
        size_t cur = st_off;
        st_off += bytes;
        return cur;
    };

    std::vector<size_t> gdn_ssm_off(static_cast<size_t>(n_gdn));
    std::vector<size_t> gdn_conv_off(static_cast<size_t>(n_gdn));
    for (int i = 0; i < n_gdn; ++i) {
        gdn_ssm_off[static_cast<size_t>(i)] = st_alloc(32ULL * 128ULL * 128ULL * sizeof(float));
        gdn_conv_off[static_cast<size_t>(i)] = st_alloc(8192ULL * 3ULL * sizeof(half));
    }
    std::vector<size_t> qsa_tail_off(static_cast<size_t>(n_qsa));
    for (int i = 0; i < n_qsa; ++i) {
        qsa_tail_off[static_cast<size_t>(i)] = st_alloc(4ULL * 128ULL * sizeof(half));
    }
    const size_t ple_conv_off = st_alloc(9ULL * 8192ULL * sizeof(half));
    const size_t ple_bias_off = st_alloc(16ULL * 128ULL * sizeof(half));
    const size_t bt_off = st_alloc(static_cast<size_t>(max_pages_bt_) * sizeof(int32_t));
    const size_t pos_off = st_alloc(sizeof(int32_t));
    const size_t mpos_off = st_alloc(sizeof(int32_t));
    const size_t mtok_off = st_alloc(static_cast<size_t>(kMaxSpecT) * sizeof(int32_t));
    state_slab_bytes_ = align_up(st_off, 4096);

    if (cudaMalloc(&state_slab_, state_slab_bytes_) != cudaSuccess) {
        if (err) *err = "cudaMalloc failed for state_slab";
        return false;
    }
    uint8_t* sb = static_cast<uint8_t*>(state_slab_);
    gdn_ssm_.resize(static_cast<size_t>(n_gdn));
    gdn_conv_.resize(static_cast<size_t>(n_gdn));
    for (int i = 0; i < n_gdn; ++i) {
        gdn_ssm_[static_cast<size_t>(i)] = reinterpret_cast<float*>(sb + gdn_ssm_off[static_cast<size_t>(i)]);
        gdn_conv_[static_cast<size_t>(i)] = reinterpret_cast<half*>(sb + gdn_conv_off[static_cast<size_t>(i)]);
    }
    qsa_raw_k_tail_.resize(static_cast<size_t>(n_qsa));
    for (int i = 0; i < n_qsa; ++i) {
        qsa_raw_k_tail_[static_cast<size_t>(i)] = reinterpret_cast<half*>(sb + qsa_tail_off[static_cast<size_t>(i)]);
    }
    ple_conv_state_ = reinterpret_cast<half*>(sb + ple_conv_off);
    ple_head_bias_ = reinterpret_cast<half*>(sb + ple_bias_off);
    d_block_table_ = reinterpret_cast<int32_t*>(sb + bt_off);
    d_seq_pos_ = reinterpret_cast<int32_t*>(sb + pos_off);
    d_mtp_pos_ = reinterpret_cast<int32_t*>(sb + mpos_off);
    d_mtp_draft_tokens_ = reinterpret_cast<int32_t*>(sb + mtok_off);

    // --- Activation scratch slab (compact for <= 15.4 GiB WDDM zero-spill budget!) ---
    const size_t C = static_cast<size_t>(max_chunk_);
    const size_t max_blocks = static_cast<size_t>((kv_pool_.capacity_tokens() + 3) / 4);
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
    size_t o_hci = sc_alloc(C * 4ULL * sizeof(half));

    size_t o_xh  = sc_alloc(std::max(C * 8192ULL, 2ULL * static_cast<size_t>(kMaxSpecT) * 8ULL * 2048ULL) * sizeof(half));
    size_t o_yh  = sc_alloc(std::max(C * 8192ULL, static_cast<size_t>(kMaxSpecT) * static_cast<size_t>(cfg_.vocab_size)) * sizeof(half));
    size_t o_wr  = sc_alloc(4096ULL * 1024ULL * sizeof(half));  // 8 MiB (1024-col slices for K<=4096; also cuBLAS workspace!)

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
    size_t o_isc = sc_alloc(static_cast<size_t>(kMaxSpecT) * max_blocks * sizeof(float));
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

    size_t o_rl  = sc_alloc(C * 256ULL * sizeof(float));
    size_t o_ti  = sc_alloc(C * 8ULL * sizeof(int32_t));
    size_t o_tw  = sc_alloc(C * 8ULL * sizeof(float));
    size_t o_mm  = sc_alloc(std::max<size_t>(C, 8) * 8ULL * 512ULL * sizeof(half));
    size_t o_sg  = sc_alloc(C * 512ULL * sizeof(half));
    size_t o_su  = sc_alloc(C * 512ULL * sizeof(half));
    size_t o_so  = sc_alloc(C * 2048ULL * sizeof(half));
    size_t o_sgt = sc_alloc(C * sizeof(half));
    size_t o_log = sc_alloc(static_cast<size_t>(kMaxSpecT) * static_cast<size_t>(cfg_.vocab_size) * sizeof(half));

    // Compact MTP + Speculative Verify-K buffers (~5.2 MiB total; zero 60 MiB SSM backup!)
    size_t o_cws = sc_alloc(2ULL << 20);  // dedicated 2 MiB cuBLAS workspace (zero aliasing with o_wr!)
    size_t o_mps = sc_alloc(8192ULL * sizeof(float));
    size_t o_ms  = sc_alloc(4ULL * 8192ULL * sizeof(float));
    size_t o_mhn = sc_alloc(4ULL * 8192ULL * sizeof(half));
    size_t o_mph = sc_alloc(4ULL * 8192ULL * sizeof(half));
    size_t o_mpe = sc_alloc(4ULL * 2048ULL * sizeof(half));
    size_t o_mbt = sc_alloc(1024ULL * sizeof(int32_t));
    size_t o_sgq = sc_alloc(static_cast<size_t>(n_gdn) * kMaxSpecT * 8192ULL * sizeof(half));
    size_t o_sgc = sc_alloc(static_cast<size_t>(n_gdn) * kMaxSpecT * 8192ULL * sizeof(half));
    size_t o_sga = sc_alloc(static_cast<size_t>(n_gdn) * kMaxSpecT * 32ULL * sizeof(half));
    size_t o_sgb = sc_alloc(static_cast<size_t>(n_gdn) * kMaxSpecT * 32ULL * sizeof(half));
    size_t o_spg = sc_alloc(static_cast<size_t>(kMaxSpecT) * 8192ULL * sizeof(half));
    size_t o_spn = sc_alloc(static_cast<size_t>(kMaxSpecT) * 8192ULL * sizeof(half));
    size_t o_sqt = sc_alloc(static_cast<size_t>(n_qsa) * 4ULL * 128ULL * sizeof(half));
    size_t o_sa  = sc_alloc(static_cast<size_t>(kMaxSpecT) * sizeof(int32_t));
    size_t o_mu  = sc_alloc(280ULL * sizeof(int32_t));
    size_t o_gce = sc_alloc(static_cast<size_t>(n_gdn) * sizeof(GdnCommitLayerEntry));

    scratch_slab_bytes_ = align_up(sc_off, 4096);
    if (cudaMalloc(&scratch_slab_, scratch_slab_bytes_) != cudaSuccess) {
        if (err) {
            std::ostringstream oss;
            oss << "cudaMalloc(" << (scratch_slab_bytes_ / (1024.0 * 1024.0)) << " MiB) failed for scratch_slab";
            *err = oss.str();
        }
        return false;
    }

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
    d_exl3_yh_ = reinterpret_cast<half*>(x + o_yh);
    d_exl3_w_recon_ = reinterpret_cast<half*>(x + o_wr);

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
    d_idx_scores_ = reinterpret_cast<float*>(x + o_isc);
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
    d_logits_ = reinterpret_cast<half*>(x + o_log);

    d_mtp_prev_streams_ = reinterpret_cast<float*>(x + o_mps);
    d_mtp_streams_ = reinterpret_cast<float*>(x + o_ms);
    d_mtp_hid_norm_ = reinterpret_cast<half*>(x + o_mhn);
    d_mtp_proj_h_ = reinterpret_cast<half*>(x + o_mph);
    d_mtp_proj_e_ = reinterpret_cast<half*>(x + o_mpe);
    d_mtp_bt_ = reinterpret_cast<int32_t*>(x + o_mbt);
    d_spec_gdn_qkv_ = reinterpret_cast<half*>(x + o_sgq);
    d_spec_gdn_conv_ = reinterpret_cast<half*>(x + o_sgc);
    d_spec_gdn_a_ = reinterpret_cast<half*>(x + o_sga);
    d_spec_gdn_b_ = reinterpret_cast<half*>(x + o_sgb);
    d_spec_ple_gval_ = reinterpret_cast<half*>(x + o_spg);
    d_spec_ple_nconv_ = reinterpret_cast<half*>(x + o_spn);
    d_spec_qsa_tail_bak_ = reinterpret_cast<half*>(x + o_sqt);
    d_spec_argmax_ = reinterpret_cast<int32_t*>(x + o_sa);
    d_moe_u_buf_ = reinterpret_cast<int32_t*>(x + o_mu);
    d_gdn_commit_entries_ = reinterpret_cast<void*>(x + o_gce);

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
        cudaMemcpy(d_mtp_bt_, id_bt.data(), static_cast<size_t>(np) * sizeof(int32_t), cudaMemcpyHostToDevice);
    }
    // Bind cuBLAS workspace to dedicated 2 MiB buffer (prevents hidden 32-64 MiB cuBLAS cudaMalloc & zero aliasing!)
    cublasSetWorkspace(cublas_, x + o_cws, 2ULL << 20);
    return true;
}

void Qwen4CudaRunner::reset_sequence() {
    if (!host_pages_.empty()) {
        kv_pool_.release_pages(host_pages_);
        host_pages_.clear();
    }
    seq_pos_ = 0;
    mtp_seq_pos_ = 0;
    has_mtp_prev_streams_ = false;
    ple_token_hist_[0] = cfg_.eos_token_id;
    ple_token_hist_[1] = cfg_.eos_token_id;
    if (state_slab_) {
        // Zero recurrent states while keeping ple_head_bias intact
        for (float* p : gdn_ssm_) cudaMemsetAsync(p, 0, 32ULL * 128ULL * 128ULL * sizeof(float), stream_);
        for (half* p : gdn_conv_) cudaMemsetAsync(p, 0, 8192ULL * 3ULL * sizeof(half), stream_);
        for (half* p : qsa_raw_k_tail_) cudaMemsetAsync(p, 0, 4ULL * 128ULL * sizeof(half), stream_);
        cudaMemsetAsync(ple_conv_state_, 0, 9ULL * 8192ULL * sizeof(half), stream_);
        cudaStreamSynchronize(stream_);
    }
}

bool Qwen4CudaRunner::ensure_pages_for(int target_len, std::string* err) {
    const int need_pages = (target_len + Qwen4CudaKvPool::kPageTokens - 1) / Qwen4CudaKvPool::kPageTokens;
    if (need_pages <= static_cast<int>(host_pages_.size())) return true;
    const int add = need_pages - static_cast<int>(host_pages_.size());
    const size_t prev_sz = host_pages_.size();
    if (!kv_pool_.alloc_pages(add, host_pages_)) {
        if (err) *err = "KV pool exhausted at " + std::to_string(target_len) + " tokens";
        return false;
    }
    cudaMemcpyAsync(
        d_block_table_ + prev_sz,
        host_pages_.data() + prev_sz,
        static_cast<size_t>(add) * sizeof(int32_t),
        cudaMemcpyHostToDevice,
        stream_
    );
    return true;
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
    bool fill_mtp_kv
) {
    if (T <= 0) return false;
    // Fast path: single-token decode via 2-Graph WDDM CUDA Graph + async overlapped Direct-NVMe PLE!
    if (T == 1 && !fill_mtp_kv && use_cuda_graph_ && !profile_nodes && !exl3_force_reference() &&
        (seq_pos_ + 1) <= cfg_.indexer_budget) {
        return forward_decode_m1_graph(tokens[0], out_next_token, out_last_logits_f16, err);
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

void Qwen4CudaRunner::emit_embed_and_layer0_m1() {
    launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_token_ids_, d_emb_, 1, stream_);
    launch_hc_expand_f32(d_emb_, d_streams_, 1, cfg_.hidden_size, stream_);

    const auto& lw = weights_.layers()[0];
    launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
    // Layer 0 is linear_attention (GDN)
    launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_qkv, d_mixed_, d_qkv_,
                           d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_z, d_mixed_, d_z_,
                           d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_gdn_proj_ab_m1_fast(d_mixed_,
                               reinterpret_cast<const half*>(lw.gdn.in_proj_a.ptr),
                               reinterpret_cast<const half*>(lw.gdn.in_proj_b.ptr),
                               d_gdn_a_, d_gdn_b_, stream_);
    launch_gdn_conv1d_silu_f16(d_qkv_, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)],
                               d_qkv_conv_, 1, 8192, stream_);
    launch_gdn_recurrence_verify_k_f32(d_qkv_conv_, d_gdn_a_, d_gdn_b_, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                       gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, 1, stream_);
    launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, 1, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_,
                           d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
    launch_moe_router_m1_fast(d_mixed_, reinterpret_cast<const half*>(lw.moe.router_gate.ptr),
                              d_router_logits_, d_top8_ids_, d_top8_w_, cfg_.norm_topk_prob, stream_);
    launch_moe_top8_exl3_gemv(lw.moe, d_mixed_, d_top8_ids_, d_top8_w_, d_branch_,
                              d_moe_mid_, d_exl3_xh_, d_exl3_yh_, 1, stream_);
    launch_moe_shared_m1_fast(lw.moe, d_mixed_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_shared_gate_, stream_);
    launch_hc_apply_f32(d_streams_, d_branch_, d_post_, 1, cfg_.hc_count, cfg_.hidden_size, stream_);
}

void Qwen4CudaRunner::emit_layers1_to_end_m1(bool use_devpos) {
    for (int l = 1; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = weights_.layers()[static_cast<size_t>(l)];
        if (lw.ple.present) {
            launch_ng8_ple_dequant_f16(d_ple_packed_, d_ple_uheads_, ple_head_bias_,
                                       d_ple_urows_, 16, stream_);
            launch_ple_scatter_f16(d_ple_urows_, d_ple_inv_, d_ple_emb_, 1, stream_);
            launch_dense_linear_f16(cublas_, d_ple_emb_, reinterpret_cast<const half*>(lw.ple.key_proj.ptr),
                                    d_ple_keys_, 1, 2048, 8192, stream_);
            launch_dense_linear_f16(cublas_, d_ple_emb_, reinterpret_cast<const half*>(lw.ple.value_proj.ptr),
                                    d_ple_vals_, 1, 2048, 2048, stream_);
            launch_ple_gate_norm_f16(d_ple_keys_, d_ple_vals_, d_streams_,
                                     lw.ple.norm_key.ptr, lw.ple.norm_query.ptr, lw.ple.norm_conv.ptr,
                                     d_ple_gval_, d_ple_nconv_, 1, cfg_.rms_norm_eps, stream_);
            launch_ple_dilated_conv_add_f32(d_streams_, ple_conv_state_, d_ple_gval_, d_ple_nconv_,
                                            lw.ple.conv1d.ptr, 1, stream_);
        }

        launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);

        if (lw.is_linear) {
            launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_qkv, d_mixed_, d_qkv_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
            launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_z, d_mixed_, d_z_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
            launch_gdn_proj_ab_m1_fast(d_mixed_,
                                       reinterpret_cast<const half*>(lw.gdn.in_proj_a.ptr),
                                       reinterpret_cast<const half*>(lw.gdn.in_proj_b.ptr),
                                       d_gdn_a_, d_gdn_b_, stream_);
            launch_gdn_conv1d_silu_f16(d_qkv_, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)],
                                       d_qkv_conv_, 1, 8192, stream_);
            launch_gdn_recurrence_verify_k_f32(d_qkv_conv_, d_gdn_a_, d_gdn_b_, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                               gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, 1, stream_);
            launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, 1, cfg_.rms_norm_eps, stream_);
            launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
        } else {
            launch_exl3_linear_f16(cublas_, lw.qsa.q_proj, d_mixed_, d_qkv_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.index_qk_proj, d_mixed_, d_idx_qk_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
            if (use_devpos) {
                launch_qsa_prep_and_write_k4v4_devpos(
                    d_qkv_, d_k_, d_v_, d_idx_qk_,
                    lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
                    d_q_, d_q_gate_, d_idx_q_,
                    kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                    kv_pool_.pk_layer_ptr(lw.qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(lw.qsa_idx)],
                    d_block_table_, d_seq_pos_, cfg_.rope_theta, cfg_.rms_norm_eps, stream_
                );
                launch_qsa_attn_k4v4_paged_devpos(
                    d_q_, d_q_gate_, kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                    d_block_table_, nullptr, d_z_, d_seq_pos_, cfg_.indexer_block_topk(), stream_
                );
            }
            launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_,
                                   d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
        }

        launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
        launch_moe_router_m1_fast(d_mixed_, reinterpret_cast<const half*>(lw.moe.router_gate.ptr),
                                  d_router_logits_, d_top8_ids_, d_top8_w_, cfg_.norm_topk_prob, stream_);
        launch_moe_top8_exl3_gemv(lw.moe, d_mixed_, d_top8_ids_, d_top8_w_, d_branch_,
                                  d_moe_mid_, d_exl3_xh_, d_exl3_yh_, 1, stream_);
        launch_moe_shared_m1_fast(lw.moe, d_mixed_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_shared_gate_, stream_);
        launch_hc_apply_f32(d_streams_, d_branch_, d_post_, 1, cfg_.hc_count, cfg_.hidden_size, stream_);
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
            launch_dense_linear_f16(cublas_, d_ple_emb_, reinterpret_cast<const half*>(lw.ple.key_proj.ptr),
                                    d_ple_keys_, T, 2048, 8192, stream_);
            launch_dense_linear_f16(cublas_, d_ple_emb_, reinterpret_cast<const half*>(lw.ple.value_proj.ptr),
                                    d_ple_vals_, T, 2048, 2048, stream_);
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
                if (T <= 5 && !exl3_force_reference()) {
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
                if (T <= 5 && !exl3_force_reference()) {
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
            if (T <= 5 && !exl3_force_reference()) {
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
            if (T <= 5 && !exl3_force_reference()) {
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
    const int mod_cap = kv_pool_.mtp_capacity_tokens();
    const int pos_ring = (mod_cap > 0) ? (mtp_pos % mod_cap) : mtp_pos;

    launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_tok_ptr, d_emb_, 1, stream_);
    launch_rmsnorm_gemma_f16(d_emb_, mtp.pre_fc_norm_embedding.ptr, true, d_mixed_, 1, 2048, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, mtp.fc_embedding, d_mixed_, d_mtp_proj_e_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
    launch_rmsnorm_gemma_f32_to_f16(prev_streams_f32, mtp.pre_fc_norm_hidden.ptr, d_mtp_hid_norm_, 1, 8192, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, mtp.fc_hidden, d_mtp_hid_norm_, d_mtp_proj_h_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 4, stream_);
    launch_mtp_combine_streams_f32(d_mtp_proj_h_, d_mtp_proj_e_, d_mtp_streams_, 1, stream_);

    const auto& lw = mtp.layer0;
    launch_hc_mix_f16(cublas_, lw.attn_hc, d_mtp_streams_, d_mixed_, d_post_,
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
}

void Qwen4CudaRunner::fill_mtp_kv_batch(const int32_t* d_tok_ptr, int mtp_pos_start, const float* prev_streams_f32, int n_tok) {
    if (n_tok <= 0) return;
    const int mod_cap = kv_pool_.mtp_capacity_tokens();
    const int pos_ring = (mod_cap > 0) ? (mtp_pos_start % mod_cap) : mtp_pos_start;
    if (n_tok == 1 || n_tok > 4 || (mod_cap > 0 && pos_ring + n_tok > mod_cap)) {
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
    launch_exl3_linear_f16(cublas_, lw.qsa.q_proj, d_mixed_, d_qkv_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, n_tok, stream_);
    launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, n_tok, stream_);
    launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, n_tok, stream_);
    launch_exl3_linear_f16(cublas_, lw.qsa.index_qk_proj, d_mixed_, d_idx_qk_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, n_tok, stream_);
    launch_qsa_prep_and_write_k4v4(
        d_qkv_, d_k_, d_v_, d_idx_qk_,
        lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
        d_q_, d_q_gate_, d_idx_q_,
        kv_pool_.k_layer_ptr(mtp_qsa_idx), kv_pool_.v_layer_ptr(mtp_qsa_idx),
        kv_pool_.pk_layer_ptr(mtp_qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(mtp_qsa_idx)],
        d_mtp_bt_, n_tok, pos_ring, cfg_.mtp_rope_theta, cfg_.rms_norm_eps, stream_);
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
    const int mod_cap = kv_pool_.mtp_capacity_tokens();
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
    const int mod_cap = kv_pool_.mtp_capacity_tokens();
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
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, lw.qsa.q_proj, d_mixed_, d_qkv_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
        launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
        launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
        launch_exl3_linear_f16(cublas_, lw.qsa.index_qk_proj, d_mixed_, d_idx_qk_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
        launch_qsa_prep_and_write_k4v4_devpos_ring(
            d_qkv_, d_k_, d_v_, d_idx_qk_,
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
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
        launch_moe_router_m1_fast(d_mixed_, reinterpret_cast<const half*>(lw.moe.router_gate.ptr),
                                  d_router_logits_, d_top8_ids_, d_top8_w_, cfg_.norm_topk_prob, stream_);
        launch_moe_top8_exl3_gemv(lw.moe, d_mixed_, d_top8_ids_, d_top8_w_, d_branch_,
                                  d_moe_mid_, d_exl3_xh_, d_exl3_yh_, 1, stream_);
        launch_moe_shared_m1_fast(lw.moe, d_mixed_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_shared_gate_, stream_);
        launch_hc_apply_f32(next_streams, d_branch_, d_post_, 1, cfg_.hc_count, cfg_.hidden_size, stream_);

        launch_hc_mix_f16(cublas_, mtp.final_mixer, next_streams, d_mixed_, nullptr,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, 1, cfg_.rms_norm_eps, stream_);
        launch_exl3_linear_f16(cublas_, weights_.lm_head(), d_mixed_, d_logits_,
                               d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, 1, stream_);
        launch_argmax_f16(d_logits_, d_mtp_draft_tokens_ + (k + 1), 1, cfg_.vocab_size, stream_);
        std::swap(cur_streams, next_streams);
    }
}

void Qwen4CudaRunner::emit_verify_embed_and_layer0(int T) {
    launch_exl3_embed_lookup_f16(weights_.embed_tokens(), d_token_ids_, d_emb_, T, stream_);
    launch_hc_expand_f32(d_emb_, d_streams_, T, cfg_.hidden_size, stream_);

    const auto& lw = weights_.layers()[0];
    launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                      d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_);
    const size_t g_off_qkv = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 8192ULL;
    const size_t g_off_ab  = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 32ULL;
    half* qkv_dst = d_spec_gdn_qkv_ + g_off_qkv;
    half* conv_dst = d_spec_gdn_conv_ + g_off_qkv;
    half* a_dst = d_spec_gdn_a_ + g_off_ab;
    half* b_dst = d_spec_gdn_b_ + g_off_ab;
    launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_qkv, d_mixed_, qkv_dst, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
    launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_z, d_mixed_, d_z_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
    launch_gdn_proj_ab_m_fast(d_mixed_,
                              reinterpret_cast<const half*>(lw.gdn.in_proj_a.ptr),
                              reinterpret_cast<const half*>(lw.gdn.in_proj_b.ptr),
                              a_dst, b_dst, T, stream_);
    launch_gdn_conv1d_silu_verify_k_f16(qkv_dst, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)], conv_dst, T, 8192, stream_);
    launch_gdn_recurrence_verify_k_f32(conv_dst, a_dst, b_dst, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                       gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, T, stream_);
    launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, T, cfg_.rms_norm_eps, stream_);
    launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);

    launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_);
    launch_moe_router_m_fast(d_mixed_, reinterpret_cast<const half*>(lw.moe.router_gate.ptr),
                             d_router_logits_, d_top8_ids_, d_top8_w_, T, cfg_.norm_topk_prob, stream_);
    launch_moe_top8_exl3_gemv(lw.moe, d_mixed_, d_top8_ids_, d_top8_w_, d_branch_,
                              d_moe_mid_, d_exl3_xh_, d_exl3_yh_, T, stream_, d_moe_u_buf_);
    launch_moe_shared_m_fast(lw.moe, d_mixed_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_shared_gate_, T, stream_);
    launch_hc_apply_f32(d_streams_, d_branch_, d_post_, T, cfg_.hc_count, cfg_.hidden_size, stream_);
}

void Qwen4CudaRunner::emit_verify_layers1_to_end(int T) {
    for (int l = 1; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = weights_.layers()[static_cast<size_t>(l)];
        if (lw.ple.present) {
            launch_ng8_ple_dequant_f16(d_ple_packed_, d_ple_uheads_, ple_head_bias_,
                                       d_ple_urows_, T * 16, stream_);
            launch_ple_scatter_f16(d_ple_urows_, d_ple_inv_, d_ple_emb_, T, stream_);
            launch_dense_linear_f16(cublas_, d_ple_emb_, reinterpret_cast<const half*>(lw.ple.key_proj.ptr), d_ple_keys_, T, 2048, 8192, stream_);
            launch_dense_linear_f16(cublas_, d_ple_emb_, reinterpret_cast<const half*>(lw.ple.value_proj.ptr), d_ple_vals_, T, 2048, 2048, stream_);
            launch_ple_gate_norm_f16(d_ple_keys_, d_ple_vals_, d_streams_,
                                     lw.ple.norm_key.ptr, lw.ple.norm_query.ptr, lw.ple.norm_conv.ptr,
                                     d_spec_ple_gval_, d_spec_ple_nconv_, T, cfg_.rms_norm_eps, stream_);
            launch_ple_dilated_conv_verify_k_f32(d_streams_, ple_conv_state_, d_spec_ple_gval_, d_spec_ple_nconv_, lw.ple.conv1d.ptr, T, stream_);
        }

        launch_hc_mix_f16(cublas_, lw.attn_hc, d_streams_, d_mixed_, d_post_,
                          d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_);
        if (lw.is_linear) {
            const size_t g_off_qkv = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 8192ULL;
            const size_t g_off_ab  = static_cast<size_t>(lw.gdn_idx) * kMaxSpecT * 32ULL;
            half* qkv_dst = d_spec_gdn_qkv_ + g_off_qkv;
            half* conv_dst = d_spec_gdn_conv_ + g_off_qkv;
            half* a_dst = d_spec_gdn_a_ + g_off_ab;
            half* b_dst = d_spec_gdn_b_ + g_off_ab;
            launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_qkv, d_mixed_, qkv_dst, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_exl3_linear_f16(cublas_, lw.gdn.in_proj_z, d_mixed_, d_z_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_gdn_proj_ab_m_fast(d_mixed_,
                                      reinterpret_cast<const half*>(lw.gdn.in_proj_a.ptr),
                                      reinterpret_cast<const half*>(lw.gdn.in_proj_b.ptr),
                                      a_dst, b_dst, T, stream_);
            launch_gdn_conv1d_silu_verify_k_f16(qkv_dst, lw.gdn.conv1d.ptr, gdn_conv_[static_cast<size_t>(lw.gdn_idx)], conv_dst, T, 8192, stream_);
            launch_gdn_recurrence_verify_k_f32(conv_dst, a_dst, b_dst, lw.gdn.A_log.ptr, lw.gdn.dt_bias.ptr,
                                               gdn_ssm_[static_cast<size_t>(lw.gdn_idx)], d_q_, T, stream_);
            launch_gdn_gated_rmsnorm_f16(d_q_, d_z_, lw.gdn.norm.ptr, T, cfg_.rms_norm_eps, stream_);
            launch_exl3_linear_f16(cublas_, lw.gdn.out_proj, d_q_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        } else {
            launch_exl3_linear_f16(cublas_, lw.qsa.q_proj, d_mixed_, d_qkv_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.k_proj, d_mixed_, d_k_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.v_proj, d_mixed_, d_v_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.index_qk_proj, d_mixed_, d_idx_qk_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
            launch_qsa_prep_and_write_k4v4_batch_devpos(
                d_qkv_, d_k_, d_v_, d_idx_qk_,
                lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
                d_q_, d_q_gate_, d_idx_q_,
                kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                kv_pool_.pk_layer_ptr(lw.qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(lw.qsa_idx)],
                d_block_table_, T, d_seq_pos_, cfg_.rope_theta, cfg_.rms_norm_eps, stream_);
            launch_qsa_attn_k4v4_paged_batch_devpos(
                d_q_, d_q_gate_, kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                d_block_table_, d_z_, T, d_seq_pos_, cfg_.indexer_block_topk(), stream_);
            launch_exl3_linear_f16(cublas_, lw.qsa.o_proj, d_z_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_exl3_w_recon_, T, stream_);
        }

        launch_hc_apply_and_mix_f16(cublas_, lw.mlp_hc, d_streams_, d_branch_, d_post_, d_mixed_, d_post_,
                                    d_hc_normed_, d_hc_low_, d_hc_up_, d_hc_inj_, T, cfg_.rms_norm_eps, stream_);
        launch_moe_router_m_fast(d_mixed_, reinterpret_cast<const half*>(lw.moe.router_gate.ptr),
                                 d_router_logits_, d_top8_ids_, d_top8_w_, T, cfg_.norm_topk_prob, stream_);
        launch_moe_top8_exl3_gemv(lw.moe, d_mixed_, d_top8_ids_, d_top8_w_, d_branch_,
                                  d_moe_mid_, d_exl3_xh_, d_exl3_yh_, T, stream_, d_moe_u_buf_);
        launch_moe_shared_m_fast(lw.moe, d_mixed_, d_branch_, d_exl3_xh_, d_exl3_yh_, d_shared_gate_, T, stream_);
        launch_hc_apply_f32(d_streams_, d_branch_, d_post_, T, cfg_.hc_count, cfg_.hidden_size, stream_);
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
    if (T < 1 || T > kMaxSpecT) {
        if (err) *err = "forward_verify_batch: invalid T";
        return false;
    }
    if (!ensure_pages_for(seq_pos_ + T, err)) return false;

    // Fast path: 2-Graph WDDM CUDA-Graphed Verify-K with async Direct-NVMe PLE overlap behind Layer 0!
    if (use_cuda_graph_ && !exl3_force_reference() && (seq_pos_ + T) <= cfg_.indexer_budget) {
        int32_t hist[kMaxSpecT + 2];
        hist[0] = ple_token_hist_[0];
        hist[1] = ple_token_hist_[1];
        for (int i = 0; i < T; ++i) hist[i + 2] = tokens[i];

        std::vector<uint16_t> ple_packed;
        std::vector<uint8_t> ple_uheads;
        std::vector<int32_t> ple_inv;
        std::string ple_err;
        auto ple_fut = std::async(std::launch::async, [&]() -> bool {
            std::vector<int64_t> rids;
            std::vector<uint8_t> hids;
            ple_reader_.compute_ngram_ids(hist, T + 2, T, rids, hids);
            return ple_reader_.gather_unique_rows(rids, hids, ple_packed, ple_uheads, ple_inv, 32, &ple_err);
        });

        const int32_t cur_pos = seq_pos_;
        cudaMemcpyAsync(d_token_ids_, tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_seq_pos_, &cur_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

        if (!verify_graph_a_.is_captured()) {
            cudaStreamSynchronize(stream_);
            if (!verify_graph_a_.begin_capture(stream_, err)) { ple_fut.wait(); return false; }
            emit_verify_embed_and_layer0(T);
            if (!verify_graph_a_.end_capture(stream_, 2, err)) { ple_fut.wait(); return false; }
        }
        if (!verify_graph_a_.launch(stream_, err)) { ple_fut.wait(); return false; }

        if (!ple_fut.get()) {
            if (err) *err = ple_err;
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
            launch_qsa_prep_and_write_k4v4(
                d_qkv_, d_k_, d_v_, d_idx_qk_,
                lw.qsa.q_norm.ptr, lw.qsa.k_norm.ptr, lw.qsa.index_q_norm.ptr, lw.qsa.index_k_norm.ptr,
                d_q_, d_q_gate_, d_idx_q_,
                kv_pool_.k_layer_ptr(lw.qsa_idx), kv_pool_.v_layer_ptr(lw.qsa_idx),
                kv_pool_.pk_layer_ptr(lw.qsa_idx), qsa_raw_k_tail_[static_cast<size_t>(lw.qsa_idx)],
                d_block_table_, T, seq_pos_, cfg_.rope_theta, cfg_.rms_norm_eps, stream_);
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
    out_emitted.clear();
    accepted_drafts = 0;
    if (!weights_.mtp().loaded || !has_mtp_prev_streams_ || k_draft <= 0) {
        int32_t nxt = 0;
        if (!forward_tokens(&current_token, 1, nxt, nullptr, false, err)) return false;
        out_emitted.push_back(nxt);
        return true;
    }
    const int K = std::min(k_draft, kMaxSpecT - 1);

    // 1. Draft K tokens autoregressively via 1207 MTP head (ZERO-SYNC CUDA-Graphed stream-tap chaining!)
    std::vector<int32_t> batch_tokens(static_cast<size_t>(K + 1), 0);
    batch_tokens[0] = current_token;
    auto t_ph0 = std::chrono::steady_clock::now();

    if (use_cuda_graph_ && !exl3_force_reference() && (mtp_seq_pos_ + K) <= cfg_.indexer_budget) {
        // Release plain M=1 graphs when entering MTP mode (zero simultaneous graph VRAM!)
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
    auto t_ph1 = std::chrono::steady_clock::now();

    // 2. Verify all K+1 tokens in ONE batched trunk pass!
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

    // 4. Snapshot accepted pre-mixer stream stack FIRST (before touching scratch/states!)
    cudaMemcpyAsync(d_mtp_prev_streams_,
                    d_streams_ + static_cast<size_t>(n_acc) * 8192ULL,
                    8192ULL * sizeof(float), cudaMemcpyDeviceToDevice, stream_);

    // 4b. Refresh MTP KV cache positions [mtp_seq_pos_+1 .. mtp_seq_pos_+n_acc] with TRUE trunk hidden states!
    // (Position mtp_seq_pos_+0 was already exact from draft k=0; eliminates position drift when n_acc == K!)
    if (n_acc > 0) {
        fill_mtp_kv_batch(d_token_ids_ + 1, mtp_seq_pos_ + 1, d_streams_, n_acc);
    }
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
    }

    // 6. Update PLE 2-token history & drift-free sequence positions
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
    }
    return true;
}

}  // namespace qwen4
