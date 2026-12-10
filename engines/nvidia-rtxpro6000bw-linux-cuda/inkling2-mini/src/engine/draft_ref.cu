// Reference path of the draft model: loader, derived weights, context commit, block forward, recurrent head.
// The computation and its sources: docs/DRAFT_MODEL.md.
#include "engine/draft_ref.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>

#include "cache/kv_ring.hpp"
#include "core/config.hpp"
#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "format/safetensors.hpp"
#include "spec/accept.hpp"
#include "spec/draft_math.hpp"

// The kernels of kernels/ref_kernels.cuh have external linkage and src/engine/ref_engine.cu defines them too.
// Inside an unnamed namespace this translation unit gets its own copies with internal linkage. All headers that
// the two files include are included above, so only the kernel namespaces mxk and mxd are declared here.
namespace {
#include "kernels/ref_kernels.cuh"
#include "kernels/draft_ref_kernels.cuh"
}  // namespace

namespace mx {

namespace {

using spec::Draft;
constexpr int D = Draft::kHidden;
constexpr int B = Draft::kBlock;
constexpr int R = Draft::kRank;
constexpr int V = Model::kVocab;
constexpr float kEps = Draft::kRmsEps;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

unsigned blocks_of(int64_t n, int threads) { return static_cast<unsigned>((n + threads - 1) / threads); }

struct LayerW {
    const uint16_t *dflare_norm = nullptr, *input_norm = nullptr, *post_norm = nullptr;
    const uint16_t *q_proj = nullptr, *k_proj = nullptr, *v_proj = nullptr, *o_proj = nullptr;
    const uint16_t *k_proj_ctx = nullptr, *v_proj_ctx = nullptr;
    const uint16_t *q_norm = nullptr, *k_norm = nullptr, *k_norm_ctx = nullptr;
    const uint16_t *gate_proj = nullptr, *up_proj = nullptr, *down_proj = nullptr;
};

// Context state of one stream.
struct StreamCtx {
    uint16_t* kc[Draft::kLayers] = {};   // [cap, 8, 128]; cap = max_ctx (layer 1) or 1,024 (layers 0 and 2)
    uint16_t* vc[Draft::kLayers] = {};
    uint16_t* f_rnn = nullptr;           // [D]
    int64_t len = 0;
};

}  // namespace

struct DraftRef::Impl {
    DraftOptions opt;
    std::unique_ptr<SafetensorsFile> file;   // mtp.safetensors
    std::map<std::string, void*> dev;        // device copies of the tensors of mtp.safetensors
    std::vector<void*> allocs;
    uint64_t alloc_bytes = 0, n_launch = 0;
    double fold_s = 0.0;

    LayerW L[Draft::kLayers];
    const uint16_t *final_norm = nullptr, *mask_embed = nullptr, *markov_norm = nullptr, *markov_w1 = nullptr, *rnn_bias = nullptr;
    const uint16_t *embed = nullptr, *embed_norm = nullptr, *unembed = nullptr;   // own copies of 3 tensors of the main file
    uint16_t *rnn_step_w = nullptr, *rnn_ctx_w = nullptr, *fold_w = nullptr, *fold_b = nullptr;
    float* alpha = nullptr;   // [4, 4]
    std::vector<StreamCtx> S;
    int64_t maxkeys = 0;

    // Work buffers of one block forward.
    int32_t* d_tok = nullptr;
    uint16_t *x = nullptr, *residual = nullptr, *xn = nullptr, *q = nullptr, *kb = nullptr, *vb = nullptr, *attn = nullptr, *o = nullptr;
    uint16_t *g = nullptr, *u = nullptr, *act = nullptr, *mlp = nullptr;
    float *cos_sin = nullptr, *attn_scratch = nullptr;
    // Work buffers of the recurrent head.
    uint16_t *cat = nullptr, *base = nullptr, *sp_in = nullptr, *state = nullptr, *latent = nullptr;
    float *ctx = nullptr, *raw = nullptr, *bias_sum = nullptr, *logits = nullptr;
    // Work buffers of the context commit.
    uint16_t *feat = nullptr, *cin = nullptr, *ck = nullptr, *cv = nullptr;
    unsigned long long* d_sum = nullptr;
    std::vector<float> h_cs, h_logits;

    template <class T>
    T* alloc(size_t n) {
        void* p = nullptr;
        const size_t bytes = (std::max<size_t>(n, 1) * sizeof(T) + 7) / 8 * 8;
        cu(cudaMalloc(&p, bytes), "cudaMalloc");
        allocs.push_back(p);
        alloc_bytes += bytes;
        return static_cast<T*>(p);
    }
    template <class T>
    T* upload(const T* host, size_t n) {
        T* p = alloc<T>(n);
        cu(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice), "upload");
        return p;
    }
    const uint16_t* tensor(const std::string& name, std::initializer_list<int64_t> shape) {
        const TensorInfo& t = file->info(name);
        if (t.dtype != "BF16" || t.shape != std::vector<int64_t>(shape)) throw std::runtime_error("draft model: unexpected dtype or shape of " + name);
        return static_cast<const uint16_t*>(dev.at(name));
    }
    StreamCtx& stream(int s) {
        if (s < 0 || s >= static_cast<int>(S.size())) throw std::runtime_error("draft model: stream index out of range");
        return S[static_cast<size_t>(s)];
    }
    int64_t cap_of(int layer) const { return spec::draft_layer_is_local(layer) ? Draft::kWindow : opt.max_ctx; }

    // C[r, n] = sum_k A[r, k] * W[n, k]: the reference GEMM kernel in its reference order.
    void gemm(const uint16_t* A, int64_t a_stride, const uint16_t* W, int M, int N, int K, void* C, int64_t c_stride, bool out_bf16) {
        if (K % 16 != 0) throw std::runtime_error("draft gemm: K must be a multiple of 16");
        mxk::GemmArgs p{A, a_stride, nullptr, W, M, N, K, C, c_stride, out_bf16 ? 1 : 0, 0, 1.0f};
        const int warps = 4, cols = MXK_GEMM_COLS * warps;
        dim3 grid(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>((M + 15) / 16));
        mxk::k_gemm_mma<<<grid, 32 * warps>>>(p);
        ++n_launch;
    }
    void rope_rows(int64_t pos0, int rows) {
        for (int r = 0; r < rows; ++r) spec::rope_row(pos0 + r, h_cs.data() + static_cast<size_t>(r) * Draft::kHeadDim);
        cu(cudaMemcpy(cos_sin, h_cs.data(), static_cast<size_t>(rows) * Draft::kHeadDim * 4, cudaMemcpyHostToDevice), "copy rotary table");
    }

    void load();
    void alloc_buffers();
    void commit(int stream, const uint16_t* features, int rows, bool on_device);
};

void DraftRef::Impl::load() {
    if (opt.streams < 1 || opt.max_ctx < 1 || opt.max_commit_rows < 1) throw std::runtime_error("draft model: streams, max_ctx and max_commit_rows must be positive");
    file = std::make_unique<SafetensorsFile>(opt.model_dir + "/mtp.safetensors");
    SafetensorsFile main_file(opt.model_dir + "/model-00001-of-00001.safetensors");
    const std::string P = "model.llm.";
    const TensorInfo& t_embed = main_file.info(P + "embed.weight");
    const TensorInfo& t_unembed = main_file.info(P + "unembed.weight");
    const TensorInfo& t_enorm = main_file.info(P + "embed_norm.weight");
    const std::vector<int64_t> table_shape = {Model::kVocabPadded, D};
    if (t_embed.dtype != "BF16" || t_embed.shape != table_shape || t_unembed.dtype != "BF16" || t_unembed.shape != table_shape ||
        t_enorm.dtype != "BF16" || t_enorm.shape != std::vector<int64_t>{D})
        throw std::runtime_error("draft model: unexpected embedding tensors in the main file");

    // Device memory plan.
    uint64_t need = (opt.shared_embed && opt.shared_embed_norm && opt.shared_unembed) ? 0 : t_embed.nbytes() + t_unembed.nbytes() + t_enorm.nbytes();
    for (const auto& [name, t] : file->tensors()) need += t.nbytes();
    const double per_stream = static_cast<double>(opt.max_ctx) * spec::DraftStateBytes::kGlobalPerToken + spec::DraftStateBytes::kLocalRings;
    const double work = static_cast<double>(B) * Draft::kHeads * static_cast<double>(opt.max_ctx + B) * 4.0 +
                        static_cast<double>(opt.max_commit_rows) * (Draft::kTaps + 2) * D * 2.0 + static_cast<double>(V) * (2.0 * R + 2.0 * Draft::kSteps + 10.0) +
                        64.0 * 1048576.0;
    const double plan = (static_cast<double>(need) + per_stream * opt.streams + work) / 1073741824.0;
    if (plan > opt.mem_limit_gib)
        throw std::runtime_error("draft model: device memory plan " + std::to_string(plan) + " GiB is above the limit " + std::to_string(opt.mem_limit_gib) + " GiB");
    size_t free_b = 0, total_b = 0;
    cu(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    if (plan > static_cast<double>(free_b) / 1073741824.0) throw std::runtime_error("draft model: device memory plan is above the free device memory");

    for (const auto& [name, t] : file->tensors()) {
        if (t.dtype != "BF16") throw std::runtime_error("draft model: tensor " + name + " is not BF16");
        uint8_t* p = alloc<uint8_t>(t.nbytes());
        cu(cudaMemcpy(p, file->data(t), t.nbytes(), cudaMemcpyHostToDevice), "copy draft weight");
        dev[name] = p;
    }
    for (int i = 0; i < Draft::kLayers; ++i) {
        const std::string l = "layers." + std::to_string(i) + ".";
        LayerW& w = L[i];
        w.dflare_norm = tensor(l + "dflare_norm.weight", {D});
        w.input_norm = tensor(l + "input_layernorm.weight", {D});
        w.post_norm = tensor(l + "post_attention_layernorm.weight", {D});
        w.q_proj = tensor(l + "self_attn.q_proj.weight", {Draft::kQDim, D});
        w.k_proj = tensor(l + "self_attn.k_proj.weight", {Draft::kKvDim, D});
        w.v_proj = tensor(l + "self_attn.v_proj.weight", {Draft::kKvDim, D});
        w.o_proj = tensor(l + "self_attn.o_proj.weight", {D, Draft::kQDim});
        w.k_proj_ctx = tensor(l + "self_attn.k_proj_ctx.weight", {Draft::kKvDim, D});
        w.v_proj_ctx = tensor(l + "self_attn.v_proj_ctx.weight", {Draft::kKvDim, D});
        w.q_norm = tensor(l + "self_attn.q_norm.weight", {Draft::kHeadDim});
        w.k_norm = tensor(l + "self_attn.k_norm.weight", {Draft::kHeadDim});
        w.k_norm_ctx = tensor(l + "self_attn.k_norm_ctx.weight", {Draft::kHeadDim});
        w.gate_proj = tensor(l + "mlp.gate_proj.weight", {Draft::kInter, D});
        w.up_proj = tensor(l + "mlp.up_proj.weight", {Draft::kInter, D});
        w.down_proj = tensor(l + "mlp.down_proj.weight", {D, Draft::kInter});
    }
    final_norm = tensor("norm.weight", {D});
    mask_embed = tensor("mask_embed", {D});
    markov_norm = tensor("markov_head.dflare_norm.weight", {D});
    markov_w1 = tensor("markov_head.markov_w1.weight", {Model::kVocabPadded, R});
    rnn_bias = tensor("markov_head.rnn_proj.bias", {Draft::kRnnOut});
    tensor("markov_head.rnn_proj.weight", {Draft::kRnnOut, Draft::kRnnIn});
    tensor("markov_head.hidden_out.weight", {D, R});
    tensor("markov_head.hidden_out.bias", {D});
    tensor("fuse_weight", {Draft::kFuseRows, Draft::kTaps});

    // Own device copies of the embedding, its norm weight and the unembedding (the reference engine does not
    // give its pointers; the product path will share them).
    if (opt.shared_embed && opt.shared_embed_norm && opt.shared_unembed) {
        embed = opt.shared_embed;
        unembed = opt.shared_unembed;
        embed_norm = opt.shared_embed_norm;
    } else {
    embed = upload(reinterpret_cast<const uint16_t*>(main_file.data(t_embed)), static_cast<size_t>(t_embed.numel()));
    unembed = upload(reinterpret_cast<const uint16_t*>(main_file.data(t_unembed)), static_cast<size_t>(t_unembed.numel()));
    embed_norm = upload(reinterpret_cast<const uint16_t*>(main_file.data(t_enorm)), static_cast<size_t>(D));
    }

    // Derived weights (host).
    const std::vector<float> a = spec::fuse_alpha(reinterpret_cast<const uint16_t*>(file->data(file->info("fuse_weight"))), Draft::kFuseRows, Draft::kTaps);
    alpha = upload(a.data(), a.size());
    std::vector<uint16_t> step, context;
    spec::split_rnn_proj(reinterpret_cast<const uint16_t*>(file->data(file->info("markov_head.rnn_proj.weight"))), step, context);
    rnn_step_w = upload(step.data(), step.size());
    rnn_ctx_w = upload(context.data(), context.size());
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint16_t> fw(static_cast<size_t>(V) * R), fb(static_cast<size_t>(V));
        const uint16_t* un = reinterpret_cast<const uint16_t*>(main_file.data(t_unembed));
        const uint16_t* hw = reinterpret_cast<const uint16_t*>(file->data(file->info("markov_head.hidden_out.weight")));
        const uint16_t* hb = reinterpret_cast<const uint16_t*>(file->data(file->info("markov_head.hidden_out.bias")));
        int threads = opt.fold_threads > 0 ? opt.fold_threads : static_cast<int>(std::thread::hardware_concurrency());
        threads = std::max(1, std::min(threads, 256));
        std::vector<std::thread> pool;
        for (int w = 0; w < threads; ++w) {
            const int64_t r0 = static_cast<int64_t>(V) * w / threads, r1 = static_cast<int64_t>(V) * (w + 1) / threads;
            pool.emplace_back([=, &fw, &fb] { spec::fold_head_rows(un, hw, hb, D, R, r0, r1, fw.data(), fb.data()); });
        }
        for (auto& th : pool) th.join();
        fold_w = upload(fw.data(), fw.size());
        fold_b = upload(fb.data(), fb.size());
        fold_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
}

void DraftRef::Impl::alloc_buffers() {
    maxkeys = opt.max_ctx + B;
    S.resize(static_cast<size_t>(opt.streams));
    for (StreamCtx& s : S) {
        for (int l = 0; l < Draft::kLayers; ++l) {
            s.kc[l] = alloc<uint16_t>(static_cast<size_t>(cap_of(l)) * Draft::kKvDim);
            s.vc[l] = alloc<uint16_t>(static_cast<size_t>(cap_of(l)) * Draft::kKvDim);
        }
        s.f_rnn = alloc<uint16_t>(D);
        cu(cudaMemset(s.f_rnn, 0, static_cast<size_t>(D) * 2), "clear f_rnn");
    }
    d_tok = alloc<int32_t>(1);
    x = alloc<uint16_t>(static_cast<size_t>(B) * D);
    residual = alloc<uint16_t>(static_cast<size_t>(B) * D);
    xn = alloc<uint16_t>(static_cast<size_t>(B) * D);
    q = alloc<uint16_t>(static_cast<size_t>(B) * Draft::kQDim);
    kb = alloc<uint16_t>(static_cast<size_t>(B) * Draft::kKvDim);
    vb = alloc<uint16_t>(static_cast<size_t>(B) * Draft::kKvDim);
    attn = alloc<uint16_t>(static_cast<size_t>(B) * Draft::kQDim);
    o = alloc<uint16_t>(static_cast<size_t>(B) * D);
    g = alloc<uint16_t>(static_cast<size_t>(B) * Draft::kInter);
    u = alloc<uint16_t>(static_cast<size_t>(B) * Draft::kInter);
    act = alloc<uint16_t>(static_cast<size_t>(B) * Draft::kInter);
    mlp = alloc<uint16_t>(static_cast<size_t>(B) * D);
    const int cs_rows = std::max(B, opt.max_commit_rows);
    cos_sin = alloc<float>(static_cast<size_t>(cs_rows) * Draft::kHeadDim);
    h_cs.resize(static_cast<size_t>(cs_rows) * Draft::kHeadDim);
    attn_scratch = alloc<float>(static_cast<size_t>(B) * Draft::kHeads * static_cast<size_t>(maxkeys));
    cat = alloc<uint16_t>(static_cast<size_t>(Draft::kSteps) * 2 * D);
    base = alloc<uint16_t>(static_cast<size_t>(Draft::kSteps) * V);
    sp_in = alloc<uint16_t>(2 * R);
    state = alloc<uint16_t>(R);
    latent = alloc<uint16_t>(R);
    ctx = alloc<float>(static_cast<size_t>(Draft::kSteps) * Draft::kRnnOut);
    raw = alloc<float>(Draft::kRnnOut);
    bias_sum = alloc<float>(V);
    logits = alloc<float>(V);
    h_logits.resize(static_cast<size_t>(V));
    feat = alloc<uint16_t>(static_cast<size_t>(opt.max_commit_rows) * Draft::kTaps * D);
    cin = alloc<uint16_t>(static_cast<size_t>(opt.max_commit_rows) * D);
    ck = alloc<uint16_t>(static_cast<size_t>(opt.max_commit_rows) * Draft::kKvDim);
    cv = alloc<uint16_t>(static_cast<size_t>(opt.max_commit_rows) * Draft::kKvDim);
    d_sum = alloc<unsigned long long>(1);
}

DraftRef::DraftRef(const DraftOptions& opt) : impl_(std::make_unique<Impl>()) {
    impl_->opt = opt;
    try {
        impl_->load();
        impl_->alloc_buffers();
        cu(cudaDeviceSynchronize(), "draft model init");
    } catch (...) {
        for (void* p : impl_->allocs) cudaFree(p);
        throw;
    }
}

DraftRef::~DraftRef() {
    for (void* p : impl_->allocs) cudaFree(p);
}

void DraftRef::reset(int stream) {
    StreamCtx& s = impl_->stream(stream);
    s.len = 0;
    cu(cudaMemset(s.f_rnn, 0, static_cast<size_t>(D) * 2), "reset f_rnn");
}

int64_t DraftRef::context_len(int stream) const { return impl_->stream(stream).len; }
double DraftRef::engine_alloc_gib() const { return static_cast<double>(impl_->alloc_bytes) / 1073741824.0; }
uint64_t DraftRef::launches() const { return impl_->n_launch; }
double DraftRef::fold_seconds() const { return impl_->fold_s; }

void DraftRef::commit_context(int stream, const uint16_t* features, int rows) { impl_->commit(stream, features, rows, false); }
void DraftRef::commit_context_device(int stream, const uint16_t* features, int rows) { impl_->commit(stream, features, rows, true); }
void DraftRef::Impl::commit(int stream, const uint16_t* features, int rows, bool on_device) {
    Impl& m = *this;
    StreamCtx& s = m.stream(stream);
    if (rows < 0 || s.len + rows > m.opt.max_ctx) throw std::runtime_error("draft model: context is above max_ctx");
    const size_t row_elems = static_cast<size_t>(Draft::kTaps) * D;
    for (int r0 = 0; r0 < rows; r0 += m.opt.max_commit_rows) {
        const int T = std::min(m.opt.max_commit_rows, rows - r0);
        cu(cudaMemcpy(m.feat, features + static_cast<size_t>(r0) * row_elems, static_cast<size_t>(T) * row_elems * 2,
                      on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice), "copy features");
        m.rope_rows(s.len, T);
        for (int l = 0; l < Draft::kLayers; ++l) {
            const LayerW& w = m.L[l];
            // Context input of the layer: fuse of the 4 taps with row l of fuse_alpha, then the dflare norm.
            mxd::k_fuse_norm<<<static_cast<unsigned>(T), 256>>>(m.feat, m.alpha + l * Draft::kTaps, w.dflare_norm, m.cin, Draft::kTaps, D, kEps);
            ++m.n_launch;
            m.gemm(m.cin, D, w.k_proj_ctx, T, Draft::kKvDim, D, m.ck, Draft::kKvDim, true);
            m.gemm(m.cin, D, w.v_proj_ctx, T, Draft::kKvDim, D, m.cv, Draft::kKvDim, true);
            // K: per-head RMSNorm (k_norm_ctx) and the rotary code of the position. V: as projected.
            mxd::k_head_norm_rope<<<blocks_of(static_cast<int64_t>(T) * Draft::kKvHeads, 64), 64>>>(m.ck, Draft::kKvDim, 0, Draft::kKvHeads, w.k_norm_ctx, m.cos_sin, T, kEps);
            ++m.n_launch;
            const int64_t cap = m.cap_of(l);
            const int first = static_cast<int>(first_row_to_write(T, cap));
            mxk::k_kv_write<<<blocks_of(static_cast<int64_t>(T - first) * Draft::kKvDim, 256), 256>>>(m.ck, m.cv, s.kc[l], s.vc[l], s.len, first, T, cap, Draft::kKvDim);
            ++m.n_launch;
        }
        // Recurrent context of the last committed position: row 3 of fuse_alpha, norm of the recurrent head.
        mxd::k_fuse_norm<<<1, 256>>>(m.feat + static_cast<size_t>(T - 1) * row_elems, m.alpha + Draft::kLayers * Draft::kTaps, m.markov_norm, s.f_rnn, Draft::kTaps, D, kEps);
        ++m.n_launch;
        cu(cudaDeviceSynchronize(), "draft commit");
        s.len += T;
    }
    cu(cudaGetLastError(), "draft commit kernels");
}

std::vector<int32_t> DraftRef::draft(int stream, int32_t anchor, int n_drafts, const Chooser& choose) {
    Impl& m = *impl_;
    StreamCtx& s = m.stream(stream);
    if (n_drafts < 0 || n_drafts > Draft::kSteps) throw std::runtime_error("draft model: draft count out of range");
    if (anchor < 0 || anchor >= Model::kVocabPadded) throw std::runtime_error("draft model: anchor token out of range");
    const size_t row_bytes = static_cast<size_t>(B) * D * 2;

    // Block input: the normalised target embedding of the anchor, then 7 times the mask embedding.
    cu(cudaMemcpy(m.d_tok, &anchor, 4, cudaMemcpyHostToDevice), "copy anchor");
    mxk::k_embed_norm<<<1, 256>>>(m.d_tok, m.embed, m.embed_norm, m.x, D, Model::kRmsEps);
    mxd::k_fill_rows<<<blocks_of(static_cast<int64_t>(B - 1) * D, 256), 256>>>(m.mask_embed, m.x, 1, B - 1, D);
    m.n_launch += 2;
    // The block is at the positions len..len + 7.
    m.rope_rows(s.len, B);
    const float scaling = 1.0f / std::sqrt(static_cast<float>(Draft::kHeadDim));

    for (int l = 0; l < Draft::kLayers; ++l) {
        const LayerW& w = m.L[l];
        if (l == 0) {
            cu(cudaMemcpy(m.residual, m.x, row_bytes, cudaMemcpyDeviceToDevice), "copy residual");
            mxk::k_rms_norm<<<B, 256>>>(m.x, w.input_norm, m.xn, D, kEps);
        } else {
            mxd::k_add_norm<<<B, 256>>>(m.mlp, m.residual, w.input_norm, m.xn, D, kEps);
        }
        ++m.n_launch;
        m.gemm(m.xn, D, w.q_proj, B, Draft::kQDim, D, m.q, Draft::kQDim, true);
        m.gemm(m.xn, D, w.k_proj, B, Draft::kKvDim, D, m.kb, Draft::kKvDim, true);
        m.gemm(m.xn, D, w.v_proj, B, Draft::kKvDim, D, m.vb, Draft::kKvDim, true);
        mxd::k_head_norm_rope<<<blocks_of(B * Draft::kHeads, 64), 64>>>(m.q, Draft::kQDim, 0, Draft::kHeads, w.q_norm, m.cos_sin, B, kEps);
        mxd::k_head_norm_rope<<<blocks_of(B * Draft::kKvHeads, 64), 64>>>(m.kb, Draft::kKvDim, 0, Draft::kKvHeads, w.k_norm, m.cos_sin, B, kEps);
        m.n_launch += 2;
        const spec::DraftKeyRange keys = spec::draft_context_keys(s.len, spec::draft_layer_is_local(l));
        mxd::DraftAttnArgs a{m.q, m.kb, m.vb, s.kc[l], s.vc[l], m.attn_scratch, m.attn, keys.lo, keys.hi, m.cap_of(l), m.maxkeys, B, Draft::kHeads, Draft::kKvHeads, scaling};
        mxd::k_draft_attn<<<dim3(Draft::kHeads, B), 128>>>(a);
        ++m.n_launch;
        m.gemm(m.attn, Draft::kQDim, w.o_proj, B, D, Draft::kQDim, m.o, D, true);
        mxd::k_add_norm<<<B, 256>>>(m.o, m.residual, w.post_norm, m.xn, D, kEps);
        ++m.n_launch;
        m.gemm(m.xn, D, w.gate_proj, B, Draft::kInter, D, m.g, Draft::kInter, true);
        m.gemm(m.xn, D, w.up_proj, B, Draft::kInter, D, m.u, Draft::kInter, true);
        mxd::k_silu_mul<<<blocks_of(static_cast<int64_t>(B) * Draft::kInter, 256), 256>>>(m.g, m.u, m.act, static_cast<int64_t>(B) * Draft::kInter);
        ++m.n_launch;
        m.gemm(m.act, Draft::kInter, w.down_proj, B, D, Draft::kInter, m.mlp, D, true);
    }
    mxd::k_add_norm<<<B, 256>>>(m.mlp, m.residual, m.final_norm, m.xn, D, kEps);
    ++m.n_launch;

    // Recurrent head over the 7 mask rows (rows 1..7 of the block).
    const int steps = Draft::kSteps;
    const uint16_t* hidden = m.xn + D;
    m.gemm(hidden, D, m.unembed, steps, V, D, m.base, V, true);                                    // base logits, BF16
    mxd::k_cat_hidden_frnn<<<blocks_of(static_cast<int64_t>(steps) * 2 * D, 256), 256>>>(hidden, s.f_rnn, m.cat, steps, D);
    m.gemm(m.cat, 2 * D, m.rnn_ctx_w, steps, Draft::kRnnOut, 2 * D, m.ctx, Draft::kRnnOut, false);  // FP32
    mxd::k_add_bias<<<blocks_of(static_cast<int64_t>(steps) * Draft::kRnnOut, 256), 256>>>(m.ctx, m.rnn_bias, steps, Draft::kRnnOut);
    m.n_launch += 2;
    cu(cudaMemset(m.state, 0, static_cast<size_t>(R) * 2), "clear state");

    std::vector<int32_t> out;
    int32_t prev = anchor;
    for (int i = 0; i < n_drafts; ++i) {
        mxd::k_cat_state_prev<<<blocks_of(2 * R, 256), 256>>>(m.state, m.markov_w1, prev, m.sp_in, R);
        m.gemm(m.sp_in, 2 * R, m.rnn_step_w, 1, Draft::kRnnOut, 2 * R, m.raw, Draft::kRnnOut, false);
        mxd::k_markov_gate<<<blocks_of(R, 256), 256>>>(m.ctx + static_cast<size_t>(i) * Draft::kRnnOut, m.raw, m.state, m.latent, R);
        m.gemm(m.latent, R, m.fold_w, 1, V, R, m.bias_sum, V, false);
        mxd::k_draft_logits<<<blocks_of(V, 256), 256>>>(m.base + static_cast<size_t>(i) * V, m.bias_sum, m.fold_b, m.logits, V, Draft::kLogitCap);
        m.n_launch += 3;
        cu(cudaMemcpy(m.h_logits.data(), m.logits, static_cast<size_t>(V) * 4, cudaMemcpyDeviceToHost), "copy draft logits");
        const int32_t tok = choose ? choose(i, m.h_logits.data()) : spec::argmax_token(m.h_logits.data(), V);
        if (tok < 0 || tok >= V) throw std::runtime_error("draft model: the chooser gave a token outside the vocabulary");
        out.push_back(tok);
        prev = tok;
    }
    cu(cudaDeviceSynchronize(), "draft");
    cu(cudaGetLastError(), "draft kernels");
    return out;
}

DraftView DraftRef::view() const {
    const Impl& m = *impl_;
    DraftView v{};
    for (int i = 0; i < Draft::kLayers; ++i) {
        const LayerW& w = m.L[i];
        v.layer[i] = DraftView::Layer{w.dflare_norm, w.input_norm, w.post_norm, w.q_proj, w.k_proj, w.v_proj, w.o_proj, w.k_proj_ctx, w.v_proj_ctx,
                                      w.q_norm, w.k_norm, w.k_norm_ctx, w.gate_proj, w.up_proj, w.down_proj};
    }
    v.final_norm = m.final_norm;
    v.mask_embed = m.mask_embed;
    v.markov_norm = m.markov_norm;
    v.markov_w1 = m.markov_w1;
    v.rnn_bias = m.rnn_bias;
    v.rnn_step_w = m.rnn_step_w;
    v.rnn_ctx_w = m.rnn_ctx_w;
    v.fold_w = m.fold_w;
    v.fold_b = m.fold_b;
    v.alpha = m.alpha;
    return v;
}

DraftChecksum DraftRef::checksum_all() {
    Impl& m = *impl_;
    DraftChecksum rep;
    for (const auto& [name, ptr] : m.dev) {
        const TensorInfo& t = m.file->info(name);
        const uint64_t n = t.nbytes(), words = n / 8;
        const uint64_t host = checksum_bytes(m.file->data(t), n);
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        cu(cudaMemset(m.d_sum, 0, 8), "checksum");
        if (words) {
            const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((words + 255) / 256, 65536));
            mxk::k_checksum<<<blocks, 256>>>(reinterpret_cast<const uint64_t*>(p), words, m.d_sum);
            ++m.n_launch;
        }
        unsigned long long dsum = 0;
        cu(cudaMemcpy(&dsum, m.d_sum, 8, cudaMemcpyDeviceToHost), "checksum");
        if (n % 8) {
            uint64_t w = 0;
            cu(cudaMemcpy(&w, p + words * 8, n % 8, cudaMemcpyDeviceToHost), "checksum tail");
            dsum += checksum_mix(w, words);
        }
        const bool ok = dsum == host;
        char line[512];
        snprintf(line, sizeof(line), "%s %s %llu %016llx %016llx %s", name.c_str(), t.dtype.c_str(), static_cast<unsigned long long>(n),
                 static_cast<unsigned long long>(host), dsum, ok ? "OK" : "DIFF");
        rep.lines.emplace_back(line);
        rep.tensors++;
        rep.mismatches += ok ? 0 : 1;
        rep.bytes += n;
    }
    return rep;
}

}  // namespace mx
