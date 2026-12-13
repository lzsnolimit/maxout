// Reference forward path. See ref_engine.hpp and docs/ARCHITECTURE.md.
#include "engine/ref_engine.hpp"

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
#include "engine/expert_plan.hpp"
#include "format/safetensors.hpp"
#include "kernels/ref_kernels.cuh"
#include "engine/fast_path.cuh"   // product path, stage 1: fast GEMM kernels behind switches (docs/PRODUCT_PATH.md)
#include "engine/attn_proj_stack.cuh"   // Q1 hook: the attention projections of a prefill chunk in one launch behind MX_Q1 (docs/idea-log-Q1.md)
#include "engine/fast_nodes.cuh"  // P2 hook: fast node kernels behind MX_FAST_* switches (docs/idea-log-P2.md)
#include "engine/round_fused.cuh"  // D1 hook: kernels of a decode round behind MX_FUSED* switches (docs/idea-log-D1.md)
#include "engine/round_attn_long.cuh"  // D3 hook: attention of a decode round at long context behind MX_ATTN_LONG (docs/idea-log-D3.md)
#include "engine/round_attn_spec.cuh"  // D4 hook: attention of a verify round at long context behind MX_ATTN_SPEC (docs/idea-log-D4.md)
#include "engine/round_attn_v2.cuh"    // D5 hook: attention of a round with attn_def 2 (docs/idea-log-D5.md)
#include "engine/g1_path.cuh"   // G1 hook: the row plan of the experts of a round on the device behind MX_G1 (docs/idea-log-G1.md)
#include "engine/attn_v3.cuh"          // A3v3 hook: attention with attn_def 3, chunks and rounds (docs/idea-log-A3.md)
#include "engine/native_path.cuh"   // X1 hook: native path of the expert GEMMs behind MX_NATIVE (default off; docs/NATIVE_PATH.md)

namespace mx {

const char* node_name(int node) {
    static const char* names[kNodeCount] = {"embed",        "norms_mixes",   "controllers", "attn_proj", "kv_write",
                                            "attention",    "short_conv",    "router",      "experts_gate_up",
                                            "experts_down", "final_norm",    "unembed",     "sampling"};
    return (node >= 0 && node < kNodeCount) ? names[node] : "?";
}

void Profile::clear() {
    memset(ms, 0, sizeof(ms));
    memset(launches, 0, sizeof(launches));
    host_syncs = 0;
}
double Profile::total_ms() const {
    double s = 0;
    for (int v = 0; v <= Model::kVisits; ++v)
        for (int n = 0; n < kNodeCount; ++n) s += ms[v][n];
    return s;
}
uint64_t Profile::total_launches() const {
    uint64_t s = 0;
    for (int v = 0; v <= Model::kVisits; ++v)
        for (int n = 0; n < kNodeCount; ++n) s += launches[v][n];
    return s;
}

int argmax_lowest(const float* v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (v[i] > v[best]) best = i;
    return best;
}

namespace {

constexpr int D = Model::kHidden;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct LayerW {
    bool global = false, loop = false, mxfp8 = false;
    const uint16_t *wq = nullptr, *wr = nullptr, *wgate = nullptr, *wsink = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
    const uint16_t *q_scale = nullptr, *r_scale = nullptr, *rel_proj = nullptr;
    const uint16_t *k_conv = nullptr, *v_conv = nullptr;     // local: [1024, 1, 4]; global: static_w [4, 1024]
    const uint16_t *k_dynw = nullptr, *v_dynw = nullptr;     // global: weight_proj [32, 2304]
    const uint16_t* attn_norm[3] = {nullptr, nullptr, nullptr};   // local: one weight for q, k, v; global: q, k, v
    const uint16_t *mlp_norm = nullptr, *attn_sconv = nullptr, *mlp_sconv = nullptr;
    const uint16_t* router_w = nullptr;
    const float* router_b = nullptr;
    const uint8_t *w13 = nullptr, *w13_scale = nullptr, *w2 = nullptr, *w2_scale = nullptr;
    std::vector<float> s13, s2;                              // NVFP4 outer scale of each expert: amax / denominator
    std::vector<float> s13h, s2h;                            // the same from amax and denominator rounded to BF16 (kHfLoader)
    const uint16_t *c_down[4] = {}, *c_gain[4] = {}, *c_forget[4] = {};   // loop controllers: attn, k, v, mlp
    const float* attn_query = nullptr;                       // [Q, D], scaled by D^-0.5 (layers 1..23)
    const float* mlp_query = nullptr;                        // [1, D], scaled
    const float* msg_query = nullptr;                        // [4, D], scaled (loop layers): attn, k, v, mlp
    int nq() const { return global ? 3 : 1; }
};

struct VisitState {
    uint16_t *kcache = nullptr, *vcache = nullptr;
    int64_t cap = 0;
    uint16_t *st_k = nullptr, *st_v = nullptr, *st_attn = nullptr, *st_mlp = nullptr;
};

}  // namespace

struct RefEngine::Impl {
    EngineOptions opt;
    std::unique_ptr<SafetensorsFile> file;
    std::map<std::string, void*> dev;
    std::vector<void*> allocs;
    uint64_t alloc_bytes = 0, weight_bytes = 0;
    LayerW L[Model::kLayers];
    VisitState V[Model::kVisits];
    const uint16_t *embed = nullptr, *embed_norm = nullptr, *final_norm = nullptr, *unembed = nullptr;
    const float* output_query = nullptr;
    int padded_nonzero_rows = 0;

    // Work buffers for max_chunk rows.
    uint16_t* stack[kMaxStack] = {};
    uint16_t *prelude_partial = nullptr, *bank0 = nullptr, *bank1 = nullptr;
    uint16_t* xin[3] = {};
    float* mixf[3] = {};
    float* msg[4] = {};
    float* prelude_dest = nullptr;
    uint16_t *pair = nullptr, *chid = nullptr;
    float *cgain = nullptr, *cforget = nullptr;
    uint16_t *b_q = nullptr, *b_r = nullptr, *b_gate = nullptr, *b_sink = nullptr, *b_k = nullptr, *b_v = nullptr;
    uint16_t *b_dynk = nullptr, *b_dynv = nullptr, *b_qc = nullptr, *b_rc = nullptr, *b_rel = nullptr;
    uint16_t *b_yk = nullptr, *b_yv = nullptr, *b_kc = nullptr, *b_vc = nullptr, *b_ao = nullptr;
    uint16_t *attn_partial = nullptr, *attn_out = nullptr, *mlp_in = nullptr, *moe_out = nullptr, *final_hidden = nullptr;
    float *b_rlog = nullptr, *d_gamma = nullptr, *d_tau = nullptr, *attn_scratch = nullptr, *d_logits = nullptr;
    // S1 guard (MX_S1_GUARD=1): see the allocation of attn_scratch.
    static constexpr size_t kS1GuardFloats = 262144;   // 1 MiB on each side; keeps the 16-byte alignment of the scratch
    static constexpr int kS1GuardByte = 0xA5;
    float* s1_guard_base = nullptr;
    size_t s1_guard_n = 0;
    void s1_guard_report() const {
        if (!s1_guard_base) return;
        std::vector<unsigned char> h(2 * kS1GuardFloats * sizeof(float));
        const size_t gb = kS1GuardFloats * sizeof(float);
        size_t bad = 0;
        if (cudaMemcpy(h.data(), s1_guard_base, gb, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h.data() + gb, s1_guard_base + kS1GuardFloats + s1_guard_n, gb, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "{\"mx_s1_guard\": 1, \"read_error\": 1}\n");
            return;
        }
        for (unsigned char c : h) bad += c != kS1GuardByte;
        std::fprintf(stderr, "{\"mx_s1_guard\": 1, \"guard_bytes\": %zu, \"changed_bytes\": %zu, \"scratch_floats\": %zu}\n", h.size(), bad, s1_guard_n);
    }
    int32_t *d_tok = nullptr, *d_ids = nullptr, *d_rowtok = nullptr, *d_rowflat = nullptr, *d_src2dst = nullptr, *d_slot_expert = nullptr;
    GemmTile* d_tiles = nullptr;
    int wslots = 0;
    std::vector<GemmTile> h_tiles;
    std::vector<int32_t> h_slot_expert;
    std::vector<float> h_slot_scale;
    float* d_slot_scale = nullptr;
    ExpertRows h_rows;
    uint16_t *b_gu = nullptr, *b_act = nullptr, *b_down = nullptr, *wscratch = nullptr;
    // X1 hook: native path of the expert GEMMs (src/engine/native_path_hooks.cuh). MX_NATIVE: 0 off (default),
    // 1 on (the output changes), 2 compare (both paths for each layer application; the BF16 result is kept).
    struct X1 {
        int mode = std::getenv("MX_NATIVE") ? std::atoi(std::getenv("MX_NATIVE")) : 0;
        int app = 0;
        bool rule_read = false;
        mxn::NativePath np;
        std::vector<uint16_t> h_gu, h_down, g_gu, g_down;
    } x1;
    bool x1_native(const LayerW& lw, bool w13, const uint16_t* A, int64_t a_stride, const int32_t* rowidx, int N, int K, uint16_t* C, int64_t c_stride);
    void x1_compare(const LayerW& lw, const uint16_t* x, int T);
    // X1 hook end
    unsigned int* d_inexact = nullptr;
    unsigned long long* d_sum = nullptr;
    int64_t maxkeys = 0;

    std::vector<int32_t> h_ids;
    std::vector<float> h_tau, host_logits;
    std::vector<uint16_t> h_row;
    std::vector<float>* hidden_sink = nullptr;
    std::vector<float>* sub_sink = nullptr;

    Profile prof;
    FastPath fast;   // switches MX_REF and MX_FAST_*; counters of the fast and the reference launches
    FastNodes nodes;   // P2 hook: switches and counters of the fast node kernels (attention, convolutions, ...)
    RoundFused d1;     // D1 hook: switches and counters of the kernels of node D1 for a decode round
    bool d1_blend3(const LayerW& lw, const float* const* dests, int T);   // D1 hook (src/engine/round_fused_hooks.cuh)
    RoundAttnLong d3;  // D3 hook: switches and counters of the long-context attention kernels of a decode round
    RoundAttnSpec d4;  // D4 hook: switches and counters of the long-context attention kernels of a verify round
    RoundAttnV2 d5;    // D5 hook: buffers and counters of the round attention kernels of attn_def 2 (no device memory with attn_def 1)
    AttnV3 a3v3;       // A3v3 hook: switch MX_A3, buffers and counters of attn_def 3 (no device memory with attn_def 1 or 2)
    int cur_visit = Model::kVisits;
    int cur_node = -1;
    int64_t pos = 0;
    // N1 hook: batch mode (src/engine/batch_engine.cuh). All values are zero in the single-stream engine.
    struct N1 {
        bool batch = false;             // the caches and the convolution state come from stream slots
        uint16_t *pair3 = nullptr, *chid3 = nullptr;   // round: buffers of the 3 attention-input controllers, [3][rows][..]
        float *cgain3 = nullptr, *cforget3 = nullptr;
        int64_t rows3 = 0;              // rows of each of these buffers
        bool fuse = false;              // round: fused launches (K/V, combine + convolution, controller norms)
        bool mgemm = false;             // round: the attention projections of a layer application in one launch
        int attn_kind = 0;              // round attention kernel: 0 reference structure, 1 one CTA per (row, key group), 2 the same with staged blocks
        int64_t max_pos = 0;            // round: largest position of a row
        // Round: variant of the version 2 GEMM kernel per class (-1: the rule of src/engine/fast_plan.hpp).
        // Dense classes: 0 unembedding, 1 N >= 2304, 2 N >= 1024, 3 smaller N. Expert: 0 NVFP4, 1 MXFP8.
        int dense2[4] = {-1, -1, -1, -1};
        int expert2[2] = {-1, -1};
        static int dense_class(int N) { return N >= 100000 ? 0 : (N >= 2304 ? 1 : (N >= 1024 ? 2 : 3)); }
        uint64_t moe_calls = 0, moe_experts = 0;   // round: layer applications and distinct experts (sum)
        int32_t *pin_ids = nullptr, *pin_plan = nullptr;   // round: page-locked host buffers [rows x 8] and [3, rows x 8] (nullptr: not used)
        // Round: launch graphs (src/engine/batch_engine.cuh, idea L1). recording: forward() records its launches
        // in segments between the host steps; n1_cap() ends and starts a segment.
        bool recording = false, in_segment = false;
        void* rec_out = nullptr;        // std::vector<cudaGraphExec_t>* of the round that is recorded
        void* play = nullptr;           // the same of the round that n1_replay() runs
        bool one_wslot = false;         // the weight scratch of the reference expert path has one slot only
        int64_t scratch_rows = 0;       // rows of the attention key scratch (0: max_chunk)
        int round_rows = 0;             // > 0: forward() runs a decode round of this number of rows
        bool skip_host_logits = false;  // round: no copy of the logits to the host
        const int64_t* h_pos = nullptr; // round: position of each row
        const int64_t *d_pos = nullptr, *d_slab_off = nullptr, *d_glob_off = nullptr;   // round: per row, on the device
        int32_t* d_greedy = nullptr;    // round: greedy token of each row (nullptr: not computed)
        int32_t* h_greedy = nullptr;
        // D2 hook: speculative verify round (src/engine/batch_engine.cuh). spec: the rows of a stream are a run of
        // successive positions and no kernel writes to the stream state.
        bool spec = false;
        const int32_t* d_rowj = nullptr;   // index of each row in its run
        uint16_t *sv_conv = nullptr, *sv_kv = nullptr;   // round save buffers (kernels/decode_round.cuh, "Commit")
        int64_t sv_rows = 0;               // most rows of a round in the save buffers
        uint16_t* taps = nullptr;          // [rows, 4, D]: the hidden states that the draft model reads (nullptr: off)
        // Verify round: rows of a run per CTA of the attention kernel: 0 = one CTA per (row, key group)
        // (k_spec_attn_blk), 8, 4 or 2 = k_spec_attn_run (ideas F5b, F5c). spec_attn: local layers and global layers
        // while spec_g_run is true (short context); spec_attn_long: global layers at long context. -1: the rule of
        // n1_attn (by the number of runs). The parts of the runs on the device: [t0.., j0.., len..] with a stride.
        int spec_attn = -1, spec_attn_long = -1;
        bool spec_g_run = true;
        const int32_t *d_sub8 = nullptr, *d_sub4 = nullptr, *d_sub2 = nullptr;
        int n_sub8 = 0, n_sub4 = 0, n_sub2 = 0, sub_stride = 0;
        bool par = false;                  // recorded launch graphs: independent launches get no edge between them (idea L2)
        std::vector<cudaGraphNode_t> par_base, par_tails;
        bool spec_fuse = false;            // verify round: fused K/V and combine + convolution launches (idea F4)
        int mg_rows_ctrl = 16;             // the same limit for the fused controller launches (idea F3a)
        int mg_rows = 16;                  // most rows of a round for the fused projection and controller launches (idea F3: above 16)
    } n1;
    void n1_tap(const uint16_t* src, int T, int tap);   // D2 hook
    void n1_par(int what);                              // D2 hook: 0 group start, 1 next branch, 2 group end
    void n1_sconv(const mxk::ConvArgs& a, uint16_t* state);
    void n1_attn(const mxk::AttnArgs& a, int T, bool global);
    void n1_kv_write(VisitState& vs, int T, bool global);
    void n1_greedy(int rows);
    void n1_route_plan(int T);
    void n1_kv(VisitState& vs, const LayerW& lw, int T);
    void n1_blend3(const LayerW& lw, const float* const* dests, int T);
    void n1_attn_proj(const LayerW& lw, const uint16_t* xq, const uint16_t* xk, const uint16_t* xv, int T);
    AttnProjStack q1;   // Q1 hook: switch and counters of the stacked projection launch of a prefill chunk
    bool q1_attn_proj(const LayerW& lw, const uint16_t* xq, const uint16_t* xk, const uint16_t* xv, int T);   // Q1 hook (src/engine/attn_proj_stack_hooks.cuh)
    void n1_cap(bool begin);
    // G1 hook: the row plan of the experts of a round on the device (src/engine/g1_hooks.cuh).
    G1Path g1;
    void g1_init(int max_round_rows);
    int g1_round_begin(int T);
    void g1_route(const LayerW& lw, int T, bool count_only);
    bool g1_expert(const LayerW& lw, bool w13, const uint16_t* A, int64_t a_stride, const int32_t* rowidx, int N, int K, uint16_t* C, int64_t c_stride,
                   bool count_only);
    void g1_count_round(int T);
    // G1 hook end
    void n1_replay(const int32_t* tokens, int T);

    template <class T>
    T* alloc(size_t n) {
        void* p = nullptr;
        const size_t bytes = std::max<size_t>(n, 1) * sizeof(T);
        cu(cudaMalloc(&p, bytes), "cudaMalloc");
        allocs.push_back(p);
        alloc_bytes += bytes;
        return static_cast<T*>(p);
    }
    template <class T>
    T* alloc_zero(size_t n) {
        T* p = alloc<T>(n);
        cu(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)), "cudaMemset");
        return p;
    }

    struct Scope {
        Impl* m;
        int node;
        std::chrono::steady_clock::time_point t0;
        Scope(Impl* m_, int node_) : m(m_), node(node_) {
            m->cur_node = node;
            if (m->prof.enabled) {
                cudaDeviceSynchronize();
                t0 = std::chrono::steady_clock::now();
            }
        }
        ~Scope() {
            if (m->prof.enabled) {
                cudaDeviceSynchronize();
                m->prof.ms[m->cur_visit][node] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            m->cur_node = -1;
        }
    };
    void count() {
        if (cur_node >= 0) prof.launches[cur_visit][cur_node]++;
    }

    template <class T>
    const T* tensor(const std::string& name, const char* dtype, std::initializer_list<int64_t> shape) {
        const TensorInfo& t = file->info(name);
        if (t.dtype != dtype || t.shape != std::vector<int64_t>(shape))
            throw std::runtime_error("unexpected dtype or shape of " + name);
        return static_cast<const T*>(dev.at(name));
    }
    // Device FP32 copy of a host FP32 tensor times `scale` (the pseudo-queries are scaled by D^-0.5 at load).
    const float* scaled_copy(const float* src, size_t n, float scale) {
        std::vector<float> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = src[i] * scale;
        float* d = alloc<float>(n);
        cu(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice), "copy");
        return d;
    }
    const float* host_f32(const std::string& name, std::initializer_list<int64_t> shape) {
        const TensorInfo& t = file->info(name);
        if (t.dtype != "F32" || t.shape != std::vector<int64_t>(shape)) throw std::runtime_error("unexpected dtype or shape of " + name);
        return reinterpret_cast<const float*>(file->data(t));
    }

    void load();
    void alloc_buffers();
    void gemm(const uint16_t* A, int64_t a_stride, const int32_t* rowidx, const uint16_t* W, int M, int N, int K, void* C, int64_t c_stride,
              bool out_bf16, bool use_scale = false, float scale = 1.0f);
    void mix(const std::vector<const uint16_t*>& srcs, const uint16_t* addend, const float* query, int Q, const uint16_t* const* normw,
             void* const* outs, int T);
    void blend(const LayerW& lw, int stream, const float* dest, const float* m, const uint16_t* normw, uint16_t* out, int T);
    void sconv(const uint16_t* x, uint16_t* state, const uint16_t* taps, const uint16_t* dyn, const uint16_t* addend,
               const uint16_t* residual, uint16_t* out, int T, int C);
    void attention(int v, const LayerW& lw, const uint16_t* xq, const uint16_t* xk, const uint16_t* xv, int T, uint16_t* out);
    int plan_tiles(const LayerW& lw, bool w13);
    void dequant(const LayerW& lw, int slots, bool w13);
    void gemm_group(const uint16_t* A, int64_t a_stride, const int32_t* rowidx, int tiles, int N, int K, void* C, int64_t c_stride,
                    bool use_scale);
    bool fast_expert(const LayerW& lw, bool w13, const uint16_t* A, int64_t a_stride, const int32_t* rowidx, int N, int K, uint16_t* C,
                     int64_t c_stride);
    void moe(const LayerW& lw, const uint16_t* x, int T, uint16_t* out);
    void moe_route_host(int T);
    void moe_experts(const LayerW& lw, const uint16_t* x, int T);
    void dump_row(const uint16_t* buf, int T);
    void dump_sub(const uint16_t* buf, int T);
    const float* forward(const int32_t* tokens, int T, LogitsMode mode);
};

void RefEngine::Impl::load() {
    file = std::make_unique<SafetensorsFile>(opt.model_dir + "/model-00001-of-00001.safetensors");
    uint64_t need = 0;
    for (const auto& [name, t] : file->tensors())
        if (name.rfind("model.visual.", 0) != 0) need += t.nbytes();
    // KV caches and work buffers (estimate; alloc_buffers gives the exact value).
    const double kv_gib = (8.0 * opt.max_ctx * 4096.0 + 40.0 * 1024 * 4096.0) / 1073741824.0;
    const double work_gib = (static_cast<double>(opt.max_chunk) * (Model::kVocabPadded * 4.0 + 24.0 * std::max<int64_t>(1024, opt.max_ctx) * 4.0 + 400000.0)) / 1073741824.0;
    const double plan = need / 1073741824.0 + kv_gib + work_gib + 0.1 - nodes.logit_saved_gib(opt.max_chunk);   // P2 hook: MX_LOGIT_ROWS (default: 0 saved)
    if (plan > opt.mem_limit_gib)
        throw std::runtime_error("device memory plan " + std::to_string(plan) + " GiB is above the limit " + std::to_string(opt.mem_limit_gib) + " GiB");
    size_t free_b = 0, total_b = 0;
    cu(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    if (plan > static_cast<double>(free_b) / 1073741824.0)
        throw std::runtime_error("device memory plan " + std::to_string(plan) + " GiB is above the free device memory " +
                                 std::to_string(static_cast<double>(free_b) / 1073741824.0) + " GiB");
    for (const auto& [name, t] : file->tensors()) {
        if (name.rfind("model.visual.", 0) == 0) continue;
        const uint64_t n = t.nbytes();
        void* p = nullptr;
        cu(cudaMalloc(&p, std::max<uint64_t>((n + 7) / 8 * 8, 8)), "cudaMalloc weight");
        allocs.push_back(p);
        cu(cudaMemcpy(p, file->data(t), n, cudaMemcpyHostToDevice), "copy weight");
        dev[name] = p;
        weight_bytes += n;
        alloc_bytes += (n + 7) / 8 * 8;
    }
    const float qscale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    const std::string P = "model.llm.";
    embed = tensor<uint16_t>(P + "embed.weight", "BF16", {Model::kVocabPadded, D});
    unembed = tensor<uint16_t>(P + "unembed.weight", "BF16", {Model::kVocabPadded, D});
    embed_norm = tensor<uint16_t>(P + "embed_norm.weight", "BF16", {D});
    final_norm = tensor<uint16_t>(P + "norm.weight", "BF16", {D});
    output_query = scaled_copy(host_f32(P + "attn_res.output_query", {D}), D, qscale);
    {
        // Rows of the unembedding above the real vocabulary: report whether they are all zero.
        const TensorInfo& t = file->info(P + "unembed.weight");
        const uint16_t* u = reinterpret_cast<const uint16_t*>(file->data(t));
        for (int r = Model::kVocab; r < Model::kVocabPadded; ++r) {
            bool nz = false;
            for (int d = 0; d < D && !nz; ++d) nz = (u[static_cast<int64_t>(r) * D + d] & 0x7fffu) != 0;
            padded_nonzero_rows += nz ? 1 : 0;
        }
    }
    const float* cross = host_f32(P + "middle_cycle_cross_pass_queries", {24, D});
    const float* cross_kv = host_f32(P + "middle_cycle_cross_pass_kv_queries", {24, D});
    static const char* streams[4] = {"attn", "k", "v", "mlp"};
    for (int i = 0; i < Model::kLayers; ++i) {
        LayerW& w = L[i];
        w.global = layer_is_global(i);
        w.loop = layer_is_loop(i);
        w.mxfp8 = layer_is_mxfp8(i);
        const std::string lp = P + "layers." + std::to_string(i) + ".";
        w.wq = tensor<uint16_t>(lp + "attn.wq_du.weight", "BF16", {Model::kQDim, D});
        w.wr = tensor<uint16_t>(lp + "attn.wr_du.weight", "BF16", {Model::kHeads * Model::kDRel, D});
        w.wgate = tensor<uint16_t>(lp + "attn.gate_attn.weight", "BF16", {Model::kQDim, D});
        w.wsink = tensor<uint16_t>(lp + "attn.attn_sink_proj.weight", "BF16", {Model::kHeads, D});
        w.wk = tensor<uint16_t>(lp + "attn.wk_dv.weight", "BF16", {Model::kKvDim, D});
        w.wv = tensor<uint16_t>(lp + "attn.wv_dv.weight", "BF16", {Model::kKvDim, D});
        w.wo = tensor<uint16_t>(lp + "attn.wo_ud.weight", "BF16", {D, Model::kQDim});
        w.q_scale = tensor<uint16_t>(lp + "attn.q_l2_clip.scale", "BF16", {Model::kHeads, Model::kHeadDim});
        w.r_scale = tensor<uint16_t>(lp + "attn.rel_l2_clip.scale", "BF16", {Model::kHeads, Model::kDRel});
        w.rel_proj = tensor<uint16_t>(lp + "attn.rel_logits_proj.proj", "BF16", {Model::kDRel, Model::kRelExtent});
        if (w.global) {
            w.k_conv = tensor<uint16_t>(lp + "attn.k_sconv.static_w", "BF16", {4, Model::kKvDim});
            w.v_conv = tensor<uint16_t>(lp + "attn.v_sconv.static_w", "BF16", {4, Model::kKvDim});
            w.k_dynw = tensor<uint16_t>(lp + "attn.k_sconv.weight_proj", "BF16", {Model::kKvHeads * 4, D});
            w.v_dynw = tensor<uint16_t>(lp + "attn.v_sconv.weight_proj", "BF16", {Model::kKvHeads * 4, D});
            w.attn_norm[0] = tensor<uint16_t>(lp + "q_input_norm.weight", "BF16", {D});
            w.attn_norm[1] = tensor<uint16_t>(lp + "k_input_norm.weight", "BF16", {D});
            w.attn_norm[2] = tensor<uint16_t>(lp + "v_input_norm.weight", "BF16", {D});
        } else {
            w.k_conv = tensor<uint16_t>(lp + "attn.k_sconv.weight", "BF16", {Model::kKvDim, 1, 4});
            w.v_conv = tensor<uint16_t>(lp + "attn.v_sconv.weight", "BF16", {Model::kKvDim, 1, 4});
            w.attn_norm[0] = w.attn_norm[1] = w.attn_norm[2] = tensor<uint16_t>(lp + "attn_norm.weight", "BF16", {D});
        }
        w.mlp_norm = tensor<uint16_t>(lp + "mlp_norm.weight", "BF16", {D});
        w.attn_sconv = tensor<uint16_t>(lp + "attn_sconv.weight", "BF16", {D, 1, 4});
        w.mlp_sconv = tensor<uint16_t>(lp + "mlp_sconv.weight", "BF16", {D, 1, 4});
        w.router_w = tensor<uint16_t>(lp + "mlp.gate.weight", "BF16", {Model::kExperts, D});
        w.router_b = tensor<float>(lp + "mlp.gate.bias", "F32", {Model::kExperts});
        const std::string ep = lp + "mlp.experts.";
        if (w.mxfp8) {
            w.w13 = tensor<uint8_t>(ep + "w13_weight", "F8_E4M3", {Model::kExperts, 2 * Model::kInter, D});
            w.w13_scale = tensor<uint8_t>(ep + "w13_weight_scale", "U8", {Model::kExperts, 2 * Model::kInter, D / 32});
            w.w2 = tensor<uint8_t>(ep + "w2_weight", "F8_E4M3", {Model::kExperts, D, Model::kInter});
            w.w2_scale = tensor<uint8_t>(ep + "w2_weight_scale", "U8", {Model::kExperts, D, Model::kInter / 32});
        } else {
            w.w13 = tensor<uint8_t>(ep + "w13_weight", "U8", {Model::kExperts, 2 * Model::kInter, D / 2});
            w.w13_scale = tensor<uint8_t>(ep + "w13_weight_scale", "F8_E4M3", {Model::kExperts, 2 * Model::kInter, D / 16});
            w.w2 = tensor<uint8_t>(ep + "w2_weight", "U8", {Model::kExperts, D, Model::kInter / 2});
            w.w2_scale = tensor<uint8_t>(ep + "w2_weight_scale", "F8_E4M3", {Model::kExperts, D, Model::kInter / 16});
            const float* a13 = host_f32(ep + "w13_weight_amax", {Model::kExperts});
            const float* a2 = host_f32(ep + "w2_weight_amax", {Model::kExperts});
            const float d13 = *host_f32(ep + "w13_weight_outer_scale_denominator", {1});
            const float d2 = *host_f32(ep + "w2_weight_outer_scale_denominator", {1});
            w.s13.resize(Model::kExperts);
            w.s2.resize(Model::kExperts);
            w.s13h.resize(Model::kExperts);
            w.s2h.resize(Model::kExperts);
            const auto r = [](float x) { return bf16_to_f32(f32_to_bf16(x)); };
            for (int e = 0; e < Model::kExperts; ++e) {
                w.s13[e] = a13[e] / d13;
                w.s2[e] = a2[e] / d2;
                w.s13h[e] = r(a13[e]) / r(d13);
                w.s2h[e] = r(a2[e]) / r(d2);
            }
        }
        if (w.loop) {
            for (int s = 0; s < 4; ++s) {
                const std::string cp = lp + "controllers." + streams[s] + ".";
                w.c_down[s] = tensor<uint16_t>(cp + "down_weight", "BF16", {Model::kGateRank, 2 * D});
                w.c_gain[s] = tensor<uint16_t>(cp + "gain_weight", "BF16", {D, Model::kGateRank});
                w.c_forget[s] = tensor<uint16_t>(cp + "forget_weight", "BF16", {D, Model::kGateRank});
            }
            // Message queries of loop layer l: attn = cross[2l], k = cross_kv[2l], v = cross_kv[2l + 1], mlp = cross[2l + 1].
            const int l = i - Model::kLoopStart;
            std::vector<float> q(4 * static_cast<size_t>(D));
            memcpy(&q[0], cross + static_cast<size_t>(2 * l) * D, D * 4);
            memcpy(&q[D], cross_kv + static_cast<size_t>(2 * l) * D, D * 4);
            memcpy(&q[2 * static_cast<size_t>(D)], cross_kv + static_cast<size_t>(2 * l + 1) * D, D * 4);
            memcpy(&q[3 * static_cast<size_t>(D)], cross + static_cast<size_t>(2 * l + 1) * D, D * 4);
            w.msg_query = scaled_copy(q.data(), q.size(), qscale);
        }
        if (i > 0) {
            const std::string qn = P + "attn_res.attn_queries." + std::to_string(i - 1);
            const float* q = w.global ? host_f32(qn, {3, D}) : host_f32(qn, {D});
            w.attn_query = scaled_copy(q, static_cast<size_t>(w.nq()) * D, qscale);
        }
        w.mlp_query = scaled_copy(host_f32(P + "attn_res.mlp_queries." + std::to_string(i), {D}), D, qscale);
    }
}

void RefEngine::Impl::alloc_buffers() {
    const size_t Tm = static_cast<size_t>(opt.max_chunk);
    for (auto& s : stack) s = alloc<uint16_t>(Tm * D);
    prelude_partial = alloc<uint16_t>(Tm * D);
    bank0 = alloc<uint16_t>(Tm * D);
    bank1 = alloc<uint16_t>(Tm * D);
    for (auto& x : xin) x = alloc<uint16_t>(Tm * D);
    for (auto& x : mixf) x = alloc<float>(Tm * D);
    for (auto& x : msg) x = alloc<float>(Tm * D);
    prelude_dest = alloc<float>(Tm * D);
    pair = alloc<uint16_t>(Tm * 2 * D);
    chid = alloc<uint16_t>(Tm * Model::kGateRank);
    cgain = alloc<float>(Tm * D);
    cforget = alloc<float>(Tm * D);
    b_q = alloc<uint16_t>(Tm * Model::kQDim);
    b_qc = alloc<uint16_t>(Tm * Model::kQDim);
    b_gate = alloc<uint16_t>(Tm * Model::kQDim);
    b_ao = alloc<uint16_t>(Tm * Model::kQDim);
    b_r = alloc<uint16_t>(Tm * Model::kHeads * Model::kDRel);
    b_rc = alloc<uint16_t>(Tm * Model::kHeads * Model::kDRel);
    b_sink = alloc<uint16_t>(Tm * Model::kHeads);
    b_rel = alloc<uint16_t>(Tm * Model::kHeads * Model::kRelExtent);
    b_k = alloc<uint16_t>(Tm * Model::kKvDim);
    b_v = alloc<uint16_t>(Tm * Model::kKvDim);
    b_yk = alloc<uint16_t>(Tm * Model::kKvDim);
    b_yv = alloc<uint16_t>(Tm * Model::kKvDim);
    b_kc = alloc<uint16_t>(Tm * Model::kKvDim);
    b_vc = alloc<uint16_t>(Tm * Model::kKvDim);
    b_dynk = alloc<uint16_t>(Tm * Model::kKvHeads * 4);
    b_dynv = alloc<uint16_t>(Tm * Model::kKvHeads * 4);
    attn_partial = alloc<uint16_t>(Tm * D);
    attn_out = alloc<uint16_t>(Tm * D);
    mlp_in = alloc<uint16_t>(Tm * D);
    moe_out = alloc<uint16_t>(Tm * D);
    final_hidden = alloc<uint16_t>(Tm * D);
    b_rlog = alloc<float>(Tm * Model::kExperts);
    d_gamma = alloc<float>(Tm * 8);
    d_tau = alloc<float>(Tm);
    d_tok = alloc<int32_t>(Tm);
    d_ids = alloc<int32_t>(Tm * 8);
    d_rowtok = alloc<int32_t>(Tm * 8);
    d_rowflat = alloc<int32_t>(Tm * 8);
    d_src2dst = alloc<int32_t>(Tm * 8);
    b_gu = alloc<uint16_t>(Tm * 8 * 2 * Model::kInter);
    b_act = alloc<uint16_t>(Tm * 8 * Model::kInter);
    b_down = alloc<uint16_t>(Tm * 8 * D);
    // Dequantised experts of one layer application: one slot per expert that has rows.
    wslots = static_cast<int>(std::min<size_t>(Model::kExperts, Tm * 8));
    if (n1.batch && n1.one_wslot) wslots = 1;   // N1 hook: the fast expert kernels need no dequantised weights (plan_tiles checks the slots)
    wscratch = alloc<uint16_t>(static_cast<size_t>(wslots) * 2 * Model::kInter * D);
    d_slot_expert = alloc<int32_t>(Model::kExperts);
    d_slot_scale = alloc<float>(Model::kExperts);
    h_slot_scale.resize(Model::kExperts);
    d_tiles = alloc<GemmTile>(Tm * 8);
    h_tiles.reserve(Tm * 8);
    d_inexact = alloc_zero<unsigned int>(1);
    d_sum = alloc_zero<unsigned long long>(1);
    maxkeys = std::max<int64_t>(Model::kWindow, opt.max_ctx);
    {   // N1 hook; S1 guard: with MX_S1_GUARD=1 a small key scratch gets a region of kS1GuardFloats floats with a fixed
        // byte pattern before and after it; s1_guard_report() counts the changed bytes (a test aid: a write beyond
        // the small scratch must not stay silent).
        const size_t n_scr = (n1.scratch_rows > 0 ? static_cast<size_t>(n1.scratch_rows) : Tm) * Model::kHeads * static_cast<size_t>(maxkeys);
        const char* g = std::getenv("MX_S1_GUARD");
        if (n1.scratch_rows > 0 && g && g[0] == '1' && g[1] == 0) {
            s1_guard_base = alloc<float>(n_scr + 2 * kS1GuardFloats);
            s1_guard_n = n_scr;
            if (cudaMemset(s1_guard_base, kS1GuardByte, kS1GuardFloats * sizeof(float)) != cudaSuccess ||
                cudaMemset(s1_guard_base + kS1GuardFloats + n_scr, kS1GuardByte, kS1GuardFloats * sizeof(float)) != cudaSuccess)
                throw std::runtime_error("S1 guard: cudaMemset");
            attn_scratch = s1_guard_base + kS1GuardFloats;
        } else {
            attn_scratch = alloc<float>(n_scr);
        }
    }
    d_logits = alloc<float>(nodes.logit_rows(opt.max_chunk) * Model::kVocabPadded);   // P2 hook: MX_LOGIT_ROWS (default: Tm rows)
    for (int v = 0; v < Model::kVisits; ++v) {
        if (n1.batch) break;   // N1 hook: the stream slots hold the caches and the convolution state
        VisitState& s = V[v];
        s.cap = layer_is_global(kVisits[v].layer) ? opt.max_ctx : Model::kWindow;
        s.kcache = alloc<uint16_t>(static_cast<size_t>(s.cap) * Model::kKvDim);
        s.vcache = alloc<uint16_t>(static_cast<size_t>(s.cap) * Model::kKvDim);
        s.st_k = alloc_zero<uint16_t>(3 * Model::kKvDim);
        s.st_v = alloc_zero<uint16_t>(3 * Model::kKvDim);
        s.st_attn = alloc_zero<uint16_t>(3 * static_cast<size_t>(D));
        s.st_mlp = alloc_zero<uint16_t>(3 * static_cast<size_t>(D));
    }
    fast.init(static_cast<int64_t>(Tm) * 8, Model::kExperts);
    nodes.init(static_cast<int64_t>(Tm));   // P2 hook
    h_ids.resize(Tm * 8);
    h_tau.resize(Tm);
    h_row.resize(D);
}

void RefEngine::Impl::gemm(const uint16_t* A, int64_t a_stride, const int32_t* rowidx, const uint16_t* W, int M, int N, int K, void* C,
                           int64_t c_stride, bool out_bf16, bool use_scale, float scale) {
    if (K % 16 != 0) throw std::runtime_error("gemm: K must be a multiple of 16");
    mxk::GemmArgs p{A, a_stride, rowidx, W, M, N, K, C, c_stride, out_bf16 ? 1 : 0, use_scale ? 1 : 0, scale};
    fast.force_dense2 = n1.round_rows ? n1.dense2[N1::dense_class(N)] : -1;   // N1 hook: kernel variant of a round
    if (n1.round_rows && !opt.scalar_gemm && d1.dense(p) > 0) {   // D1 hook: a round GEMM with one small tile per CTA; 0 = the present kernels run
        count();
        return;
    }   // D1 hook end
    if (!opt.scalar_gemm && fast.dense(p) > 0) {   // fast dense kernel; 0: not used, the reference kernel runs
        count();
        return;
    }
    if (opt.scalar_gemm) {
        const int64_t total = static_cast<int64_t>(M) * N;
        mxk::k_gemm_scalar<<<static_cast<unsigned>((total + 255) / 256), 256>>>(p);
    } else {
        const int warps = 4, cols = MXK_GEMM_COLS * warps;
        dim3 grid(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>((M + 15) / 16));
        mxk::k_gemm_mma<<<grid, 32 * warps>>>(p);
    }
    count();
}

void RefEngine::Impl::mix(const std::vector<const uint16_t*>& srcs, const uint16_t* addend, const float* query, int Q,
                          const uint16_t* const* normw, void* const* outs, int T) {
    mxk::MixArgs a{};
    if (srcs.size() > 6 || Q > 4) throw std::runtime_error("mix: too many sources or queries");
    a.n = static_cast<int>(srcs.size());
    for (int n = 0; n < a.n; ++n) a.src[n] = srcs[n];
    a.addend = addend;
    a.query = query;
    for (int q = 0; q < Q; ++q) {
        a.normw[q] = normw ? normw[q] : nullptr;
        a.out[q] = outs[q];
    }
    a.D = D;
    a.eps = 1e-6f;
    a.norm_eps = Model::kRmsEps;
    if (nodes.mix(a, T, Q) > 0) {   // P2 hook: fast block mix (1 launch); 0 = the reference kernel runs
        count();
        return;
    }
    mxk::k_mix<<<dim3(T, Q), 256>>>(a);
    count();
}

void RefEngine::Impl::blend(const LayerW& lw, int stream, const float* dest, const float* m, const uint16_t* normw, uint16_t* out, int T) {
    if (nodes.pair(dest, m, pair, D, 1e-6f, T) > 0) {   // P2 hook: fast pair norm; 0 = the reference kernel runs
        count();
    } else {
    mxk::k_pair_rms<<<T, 256>>>(dest, m, pair, D, 1e-6f);
    count();
    }   // P2 hook end
    gemm(pair, 2 * D, nullptr, lw.c_down[stream], T, Model::kGateRank, 2 * D, chid, Model::kGateRank, true);
    n1_par(0);   // D2 hook (idea L2)
    gemm(chid, Model::kGateRank, nullptr, lw.c_gain[stream], T, D, Model::kGateRank, cgain, D, false);
    n1_par(1);
    gemm(chid, Model::kGateRank, nullptr, lw.c_forget[stream], T, D, Model::kGateRank, cforget, D, false);
    n1_par(2);
    if (nodes.blend(dest, m, cgain, cforget, normw, out, D, Model::kRmsEps, T) > 0) {   // P2 hook: fast blend and norm; 0 = the reference kernel runs
        count();
    } else {
    mxk::k_blend_norm<<<T, 256>>>(dest, m, cgain, cforget, normw, out, D, Model::kRmsEps);
    count();
    }   // P2 hook end
}

void RefEngine::Impl::sconv(const uint16_t* x, uint16_t* state, const uint16_t* taps, const uint16_t* dyn, const uint16_t* addend,
                            const uint16_t* residual, uint16_t* out, int T, int C) {
    mxk::ConvArgs a{x, state, taps, dyn, Model::kHeadDim, addend, residual, out, T, C};
    if (n1.round_rows) return n1_sconv(a, state);   // N1 hook: each row has the state of its stream
    if (nodes.conv(a, state) > 0) {   // P2 hook: fast short convolution with the state update (1 launch); 0 = reference
        count();
        return;
    }
    const int64_t total = static_cast<int64_t>(T) * C;
    mxk::k_sconv<<<static_cast<unsigned>((total + 255) / 256), 256>>>(a);
    count();
    mxk::k_state_update<<<(C + 255) / 256, 256>>>(x, state, T, C);
    count();
}

void RefEngine::Impl::attention(int v, const LayerW& lw, const uint16_t* xq, const uint16_t* xk, const uint16_t* xv, int T, uint16_t* out) {
    VisitState& vs = V[v];
    const int H = Model::kHeads, KH = Model::kKvHeads, HD = Model::kHeadDim, DR = Model::kDRel, E = Model::kRelExtent;
    {
        Scope s(this, kNodeAttnProj);
        if (n1.round_rows && n1.mgemm && T <= n1.mg_rows && !opt.scalar_gemm) n1_attn_proj(lw, xq, xk, xv, T);   // N1 hook: the projections in one launch
        else if (!n1.round_rows && !opt.scalar_gemm && q1_attn_proj(lw, xq, xk, xv, T)) {}   // Q1 hook: the projections of a prefill chunk in one launch; false = the present launches below run
        else {
        // D2 hook (idea L2): n1_par marks launches with no data dependency between them; in a recorded launch graph
        // they get no edge between them and can run at the same time. No effect outside a recording.
        n1_par(0);
        gemm(xq, D, nullptr, lw.wq, T, Model::kQDim, D, b_q, Model::kQDim, true);
        n1_par(1);
        gemm(xq, D, nullptr, lw.wr, T, H * DR, D, b_r, H * DR, true);
        n1_par(1);
        gemm(xq, D, nullptr, lw.wgate, T, Model::kQDim, D, b_gate, Model::kQDim, true);
        n1_par(1);
        gemm(xq, D, nullptr, lw.wsink, T, H, D, b_sink, H, true);
        n1_par(1);
        gemm(xk, D, nullptr, lw.wk, T, Model::kKvDim, D, b_k, Model::kKvDim, true);
        n1_par(1);
        gemm(xv, D, nullptr, lw.wv, T, Model::kKvDim, D, b_v, Model::kKvDim, true);
        if (lw.global) {
            n1_par(1);
            gemm(xk, D, nullptr, lw.k_dynw, T, KH * 4, D, b_dynk, KH * 4, true);
            n1_par(1);
            gemm(xv, D, nullptr, lw.v_dynw, T, KH * 4, D, b_dynv, KH * 4, true);
        }
        n1_par(2);
        }   // N1 hook end
        const float* tau = lw.global ? d_tau : nullptr;
        const int64_t rows = static_cast<int64_t>(T) * H;
        n1_par(0);   // D2 hook (idea L2): the q and r part is independent of the K and V part below
        if (n1.round_rows && d1.qr(b_q, lw.q_scale, b_r, lw.r_scale, tau, b_qc, b_rc, lw.rel_proj, b_rel, T, H, HD, DR, E, Model::kQkClip, Model::kRelClip,
                                   Model::kRmsEps) > 0) {   // D1 hook: q clip, r clip and relative logits of a round in one launch
            count();
        } else   // D1 hook end
        if (const int nl = nodes.qr(b_q, lw.q_scale, b_r, lw.r_scale, tau, b_qc, b_rc, lw.rel_proj, b_rel, T, H, HD, DR, E, Model::kQkClip,
                                    Model::kRelClip, Model::kRmsEps); nl > 0) {   // P2 hook: fast q and r clip and relative logits
            for (int i = 0; i < nl; ++i) count();
        } else {
        mxk::k_l2_clip<<<static_cast<unsigned>((rows + 127) / 128), 128>>>(b_q, lw.q_scale, tau, b_qc, T, H, HD, Model::kQkClip, Model::kRmsEps);
        count();
        mxk::k_l2_clip<<<static_cast<unsigned>((rows + 127) / 128), 128>>>(b_r, lw.r_scale, tau, b_rc, T, H, DR, Model::kRelClip, Model::kRmsEps);
        count();
        mxk::k_rel_logits<<<static_cast<unsigned>((rows * E + 255) / 256), 256>>>(b_rc, lw.rel_proj, b_rel, rows, DR, E);
        count();
        }   // P2 hook end
    }
    {
        Scope s(this, kNodeKvWrite);
        n1_par(1);   // D2 hook (idea L2)
        if (n1.round_rows && n1.fuse && (!n1.spec || n1.spec_fuse)) n1_kv(vs, lw, T);   // N1 hook (D2 hook: a verify round takes the separate launches): K and V convolution, finish and cache write in one launch
        else {
        sconv(b_k, vs.st_k, lw.k_conv, lw.global ? b_dynk : nullptr, nullptr, nullptr, b_yk, T, Model::kKvDim);
        sconv(b_v, vs.st_v, lw.v_conv, lw.global ? b_dynv : nullptr, nullptr, nullptr, b_yv, T, Model::kKvDim);
        const int64_t n = 2 * static_cast<int64_t>(T) * KH;
        if (nodes.kvfin(b_yk, b_yv, b_kc, b_vc, T, KH, HD, Model::kQkClip, Model::kRmsEps) > 0) {   // P2 hook: fast K/V finish; 0 = the reference kernel runs
            count();
        } else {
        mxk::k_kv_finish<<<static_cast<unsigned>((n + 127) / 128), 128>>>(b_yk, b_yv, b_kc, b_vc, T, KH, HD, Model::kQkClip, Model::kRmsEps);
        count();
        }   // P2 hook end
        }   // N1 hook end
        n1_par(2);   // D2 hook (idea L2)
    }
    {
        Scope s(this, kNodeAttn);
        mxk::AttnArgs a{};
        a.q = b_qc;
        a.rel = b_rel;
        a.gate = b_gate;
        a.sink = b_sink;
        a.kc = b_kc;
        a.vc = b_vc;
        a.kcache = vs.kcache;
        a.vcache = vs.vcache;
        a.scratch = attn_scratch;
        a.out = b_ao;
        a.pos0 = pos;
        a.cap = vs.cap;
        a.maxkeys = maxkeys;
        a.window = lw.global ? 0 : Model::kWindow;
        a.extent = E;
        a.H = H;
        a.KH = KH;
        a.scaling = 1.0f / std::sqrt(static_cast<float>(HD));
        if (opt.attn_def != 3 &&   // A3v3 hook: definition 3 has no key scratch
            n1.scratch_rows > 0 && !n1.round_rows && T > n1.scratch_rows &&
            !(nodes.sw.on[kNkAttn] && T >= kAttnMinRows && key_runs_ok(pos, T, a.window, vs.cap)))
            throw std::runtime_error("attention: the reference kernel needs a key scratch of more rows");   // N1 hook
        if (opt.attn_def == 3) {   // A3v3 hook: definition 3 of the attention numerics (kernels/attn_v3.cuh; rounds run its reference kernel, also with MX_REF=1)
            const int nl = n1.round_rows ? a3v3.round(a, T, n1.d_pos, lw.global ? n1.d_glob_off : n1.d_slab_off, n1.spec ? n1.d_rowj : nullptr)
                                         : a3v3.chunk(a, T, nodes.sw.on[kNkAttn]);
            for (int i = 0; i < nl; ++i) count();
        } else   // A3v3 hook end
        if (opt.attn_def == 2 && n1.round_rows) {   // D5 hook: version 2 of the attention numerics in a decode round or a verify round (kernels/decode_attn_v2.cuh: the bits of k_attn_v2; also with MX_REF=1)
            if (n1.scratch_rows > 0 && T > n1.scratch_rows) throw std::runtime_error("decode round: more rows than the key scratch holds");
            const int nl = d5.attn(a, T, lw.global, lw.global && (n1.spec ? !n1.spec_g_run : d5.long_ctx), n1.max_pos, n1.d_pos, lw.global ? n1.d_glob_off : n1.d_slab_off,
                                   n1.spec ? n1.d_sub8 : nullptr, n1.spec ? n1.d_sub8 + 2 * n1.sub_stride : nullptr, n1.spec ? n1.n_sub8 : T);
            for (int i = 0; i < nl; ++i) count();
        } else   // D5 hook end
        if (opt.attn_def == 2) {   // N4 hook: version 2 of the attention numerics (kernels/ref_kernels.cuh, k_attn_v2)
            if (n1.round_rows) throw std::runtime_error("attention definition 2: the decode round has no kernel for it");
            if (const int nl = nodes.attn_v2(a, T); nl > 0) {   // fast kernels of version 2; 0 = the reference kernel runs
                for (int i = 0; i < nl; ++i) count();
            } else {
                if (n1.scratch_rows > 0 && T > n1.scratch_rows) throw std::runtime_error("attention: the reference kernel needs a key scratch of more rows");   // S1 hook: the scratch can have the rows of a round (src/engine/s1_prefill.hpp)
                mxk::k_attn_v2<<<dim3(H, T), 128>>>(a);
                count();
            }
        } else   // N4 hook end
        if (n1.round_rows) n1_attn(a, T, lw.global);   // N1 hook: each row reads the cache of its stream
        else
        if (const int nl = nodes.attn(a, T); nl > 0) {   // P2 hook: fast attention kernels; 0 = the reference kernel runs
            for (int i = 0; i < nl; ++i) count();
        } else {
        mxk::k_attn<<<dim3(H, T), 128>>>(a);
        count();
        }   // P2 hook end
    }
    {
        Scope s(this, kNodeKvWrite);
        if (n1.round_rows) {   // N1 hook: each row goes to the cache of its stream (n1_kv did it already when the launches are fused)
            if (!n1.fuse || (n1.spec && !n1.spec_fuse)) n1_kv_write(vs, T, lw.global);   // D2 hook: a verify round keeps K and V in the round buffer
        } else {
        const int first = static_cast<int>(first_row_to_write(T, vs.cap));
        const int64_t n = static_cast<int64_t>(T - first) * Model::kKvDim;
        mxk::k_kv_write<<<static_cast<unsigned>((n + 255) / 256), 256>>>(b_kc, b_vc, vs.kcache, vs.vcache, pos, first, T, vs.cap, Model::kKvDim);
        count();
        }   // N1 hook end
    }
    {
        Scope s(this, kNodeAttnProj);
        gemm(b_ao, Model::kQDim, nullptr, lw.wo, T, D, Model::kQDim, out, D, true);
    }
}

// Makes the row tiles of the expert GEMM and the list of experts that have rows (from h_rows), and copies them
// to the device. Returns the number of weight slots.
int RefEngine::Impl::plan_tiles(const LayerW& lw, bool w13) {
    const float* scale = lw.mxfp8 ? nullptr : (w13 ? lw.s13.data() : lw.s2.data());
    const int slots = make_tiles(h_rows.offs, scale, h_tiles, h_slot_expert);
    if (slots > wslots) throw std::runtime_error("plan_tiles: more experts than weight slots");
    cu(cudaMemcpy(d_slot_expert, h_slot_expert.data(), static_cast<size_t>(slots) * 4, cudaMemcpyHostToDevice), "copy slots");
    if (scale && opt.expert_weights != ExpertWeightDef::kExact) {
        // The outer scale goes into the stored weight (dequant), which is then rounded to BF16.
        const float* in_weight = opt.expert_weights == ExpertWeightDef::kBf16 ? scale : (w13 ? lw.s13h.data() : lw.s2h.data());
        for (int s = 0; s < slots; ++s) h_slot_scale[s] = in_weight[h_slot_expert[s]];
        cu(cudaMemcpy(d_slot_scale, h_slot_scale.data(), static_cast<size_t>(slots) * 4, cudaMemcpyHostToDevice), "copy slot scales");
    }
    cu(cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(GemmTile), cudaMemcpyHostToDevice), "copy tiles");
    return slots;
}

// Dequantises the experts of the slot list into wscratch ([slots, N, K] BF16), without the NVFP4 outer scale.
void RefEngine::Impl::dequant(const LayerW& lw, int slots, bool w13) {
    const int N = w13 ? 2 * Model::kInter : D;
    const int K = w13 ? D : Model::kInter;
    const uint8_t* w = w13 ? lw.w13 : lw.w2;
    const uint8_t* sc = w13 ? lw.w13_scale : lw.w2_scale;
    if (lw.mxfp8) {
        const int64_t per = static_cast<int64_t>(N) * K;
        mxk::k_dequant_mxfp8<<<dim3(static_cast<unsigned>((per + 255) / 256), slots), 256>>>(w, sc, d_slot_expert, wscratch, N, K, d_inexact);
    } else {
        const int64_t per = static_cast<int64_t>(N) * (K / 2);
        const dim3 grid(static_cast<unsigned>((per + 255) / 256), slots);
        if (opt.expert_weights == ExpertWeightDef::kExact) mxk::k_dequant_nvfp4<<<grid, 256>>>(w, sc, d_slot_expert, wscratch, N, K);
        else mxk::k_dequant_nvfp4_scaled<<<grid, 256>>>(w, sc, d_slot_expert, d_slot_scale, wscratch, N, K);
    }
    count();
}

void RefEngine::Impl::gemm_group(const uint16_t* A, int64_t a_stride, const int32_t* rowidx, int tiles, int N, int K, void* C,
                                 int64_t c_stride, bool use_scale) {
    if (opt.scalar_gemm) {
        // Check path: one scalar GEMM per tile.
        for (int i = 0; i < tiles; ++i) {
            const GemmTile& t = h_tiles[i];
            gemm(rowidx ? A : A + static_cast<int64_t>(t.row0) * a_stride, a_stride, rowidx ? rowidx + t.row0 : nullptr,
                 wscratch + static_cast<int64_t>(t.slot) * N * K, t.rows, N, K, static_cast<uint16_t*>(C) + static_cast<int64_t>(t.row0) * c_stride,
                 c_stride, true, use_scale, t.scale);
        }
        return;
    }
    mxk::GemmArgs p{A, a_stride, rowidx, wscratch, 0, N, K, C, c_stride, 1, use_scale ? 1 : 0, 1.0f};
    const int warps = 4, cols = MXK_GEMM_COLS * warps;
    dim3 grid(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>(tiles));
    mxk::k_gemm_group<<<grid, 32 * warps>>>(p, d_tiles);
    count();
}

// Product path: the grouped expert GEMM with the fast kernel, which decodes the stored weights (no weight
// scratch). Uses the sorted rows in h_rows. Returns false when the fast kernel did not run (switch off or a
// condition not met); then the caller runs the reference kernels.
bool RefEngine::Impl::fast_expert(const LayerW& lw, bool w13, const uint16_t* A, int64_t a_stride, const int32_t* rowidx, int N, int K,
                                  uint16_t* C, int64_t c_stride) {
    if (g1.round) {   // G1 hook: the tile list of the device plan and a fixed grid; false = the kernel did not start
        if (g1_expert(lw, w13, A, a_stride, rowidx, N, K, C, c_stride, false)) return true;
        if (n1.recording) throw std::runtime_error("node G1: an expert kernel did not start inside a recording");
        g1.round = false;   // direct launches: the present path does this call and the rest of the round
        g1.broken = true;
        g1.cnt.skip[kG1SkipLaunch]++;
        moe_route_host(n1.round_rows);
    }   // G1 hook end
    if (opt.scalar_gemm) return false;
    if (x1.mode == 1) return x1_native(lw, w13, A, a_stride, rowidx, N, K, C, c_stride);   // X1 hook: native path (default off)
    // N3 hook. NVFP4 weight definition: kExact: the kernel applies the FP32 outer scale to the sum. kHfLoader, kBf16:
    // the outer scale of the definition is inside the weight (per-expert value tables of the version 2 kernel); the
    // scale array is the one that plan_tiles gives to k_dequant_nvfp4_scaled.
    const bool in_weight = !lw.mxfp8 && opt.expert_weights != ExpertWeightDef::kExact;
    const float* scale = lw.mxfp8 ? nullptr
                         : (opt.expert_weights == ExpertWeightDef::kHfLoader ? (w13 ? lw.s13h.data() : lw.s2h.data()) : (w13 ? lw.s13.data() : lw.s2.data()));
    fast.force_expert2 = n1.round_rows ? n1.expert2[lw.mxfp8 ? 1 : 0] : -1;   // N1 hook: kernel variant of a round
    fast.e2.chunk = n1.round_rows == 0;   // E2 hook: a call of a prefill chunk (node E2 does not change the rounds)
    const int launches = fast.expert(lw.mxfp8, A, a_stride, rowidx, w13 ? lw.w13 : lw.w2, w13 ? lw.w13_scale : lw.w2_scale, h_rows.offs, scale,
                                     N, K, C, c_stride, in_weight);   // N3 hook: in_weight
    for (int i = 0; i < launches; ++i) count();
    return launches > 0;
}

// Host part of the routing: the expert ids of the rows come to the host, the rows are sorted by expert, and the
// row maps go to the device.
void RefEngine::Impl::moe_route_host(int T) {
    const int E = Model::kExperts;
    const int R = T * 8;
        if (n1.round_rows && n1.pin_ids) n1_route_plan(T);   // N1 hook: page-locked host buffers, one copy of the plan
        else {
        cu(cudaMemcpy(h_ids.data(), d_ids, static_cast<size_t>(R) * 4, cudaMemcpyDeviceToHost), "copy ids");
        prof.host_syncs++;
        sort_rows_by_expert(h_ids.data(), T, 8, E, h_rows);
        }   // N1 hook end
        if (n1.round_rows) {   // N1 hook: count the distinct experts of the round
            n1.moe_calls++;
            for (int e = 0; e < E; ++e) n1.moe_experts += h_rows.offs[static_cast<size_t>(e) + 1] > h_rows.offs[static_cast<size_t>(e)] ? 1 : 0;
        }
        if (!(n1.round_rows && n1.pin_ids)) {   // N1 hook
        cu(cudaMemcpy(d_rowtok, h_rows.rowtok.data(), static_cast<size_t>(R) * 4, cudaMemcpyHostToDevice), "copy rowtok");
        cu(cudaMemcpy(d_rowflat, h_rows.rowflat.data(), static_cast<size_t>(R) * 4, cudaMemcpyHostToDevice), "copy rowflat");
        cu(cudaMemcpy(d_src2dst, h_rows.src2dst.data(), static_cast<size_t>(R) * 4, cudaMemcpyHostToDevice), "copy src2dst");
        }   // N1 hook end
}

// The two grouped expert GEMMs with the SwiGLU between them (b_gu, b_act, b_down).
void RefEngine::Impl::moe_experts(const LayerW& lw, const uint16_t* x, int T) {
    if (x1.mode == 2) {   // X1 hook: compare the native path with the BF16 path (default off)
        x1_compare(lw, x, T);
        return;
    }
    const int J = Model::kInter;
    const int R = T * 8;
    {
        Scope s(this, kNodeExpGateUp);
        if (!fast_expert(lw, true, x, D, d_rowtok, 2 * J, D, b_gu, 2 * J)) {
            const int slots = plan_tiles(lw, true);
            dequant(lw, slots, true);
            // Row r of the sorted order reads the token row rowtok[r].
            gemm_group(x, D, d_rowtok, static_cast<int>(h_tiles.size()), 2 * J, D, b_gu, 2 * J, !lw.mxfp8 && opt.expert_weights == ExpertWeightDef::kExact);
        }
        const int64_t total = static_cast<int64_t>(R) * J;
        if (nodes.swiglu(b_gu, d_gamma, d_rowflat, b_act, R, J, Model::kGateCap, Model::kUpCap) > 0) {   // P2 hook: fast SwiGLU
            count();
        } else {
        mxk::k_swiglu<<<static_cast<unsigned>((total + 255) / 256), 256>>>(b_gu, d_gamma, d_rowflat, b_act, R, J, Model::kGateCap, Model::kUpCap);
        count();
        }   // P2 hook end
    }
    {
        Scope s(this, kNodeExpDown);
        if (!fast_expert(lw, false, b_act, J, nullptr, D, J, b_down, D)) {
            const int slots = plan_tiles(lw, false);
            dequant(lw, slots, false);
            gemm_group(b_act, J, nullptr, static_cast<int>(h_tiles.size()), D, J, b_down, D, !lw.mxfp8 && opt.expert_weights == ExpertWeightDef::kExact);
        }
    }
}

void RefEngine::Impl::moe(const LayerW& lw, const uint16_t* x, int T, uint16_t* out) {
    const int E = Model::kExperts;
    {
        Scope s(this, kNodeRouter);
        gemm(x, D, nullptr, lw.router_w, T, E, D, b_rlog, E, false);
        if (n1.round_rows && d1.route(b_rlog, lw.router_b, d_ids, d_gamma, T, E, Model::kRouteScale) > 0) {   // D1 hook: top-8 with one thread per expert
        } else   // D1 hook end
        mxk::k_route<<<(T + 63) / 64, 64>>>(b_rlog, lw.router_b, d_ids, d_gamma, T, E, Model::kRouteScale);
        count();
        if (g1.round) g1_route(lw, T, false);   // G1 hook: the row plan on the device; no host step and no end of the recording
        else {
        n1_cap(false);   // N1 hook: a recorded launch segment of a round ends before the host reads the ids
        moe_route_host(T);
        }   // G1 hook end
    }
    moe_experts(lw, x, T);
    {
        Scope s(this, kNodeExpDown);
        if (!g1.round) n1_cap(true);   // N1 hook: the next recorded segment starts (G1 hook: one recording for the round)
        const int64_t total = static_cast<int64_t>(T) * D;
        if (!(n1.round_rows && n1.fuse)) {   // N1 hook: the convolution launch of a round makes the sum too (n1_sconv)
        mxk::k_combine<<<static_cast<unsigned>((total + 255) / 256), 256>>>(b_down, d_src2dst, out, T, D);
        count();
        }   // N1 hook end
    }
}

void RefEngine::Impl::dump_row(const uint16_t* buf, int T) {
    if (!hidden_sink) return;
    cu(cudaMemcpy(h_row.data(), buf + static_cast<int64_t>(T - 1) * D, static_cast<size_t>(D) * 2, cudaMemcpyDeviceToHost), "copy hidden");
    for (int d = 0; d < D; ++d) hidden_sink->push_back(bf16_to_f32(h_row[d]));
}

void RefEngine::Impl::dump_sub(const uint16_t* buf, int T) {
    if (!sub_sink) return;
    cu(cudaMemcpy(h_row.data(), buf + static_cast<int64_t>(T - 1) * D, static_cast<size_t>(D) * 2, cudaMemcpyDeviceToHost), "copy sublayer state");
    for (int d = 0; d < D; ++d) sub_sink->push_back(bf16_to_f32(h_row[d]));
}

const float* RefEngine::Impl::forward(const int32_t* tokens, int T, LogitsMode mode) {
    if (T < 1 || T > opt.max_chunk) throw std::runtime_error("forward: rows out of range");
    if (!n1.round_rows && pos + T > opt.max_ctx) throw std::runtime_error("forward: context is above max_ctx");   // N1 hook: a round has a position per row
    for (int t = 0; t < T; ++t)
        if (tokens[t] < 0 || tokens[t] >= Model::kVocabPadded) throw std::runtime_error("forward: token id out of range");
    const size_t row_bytes = static_cast<size_t>(T) * D * 2;
    cur_visit = Model::kVisits;
    {
        Scope s(this, kNodeEmbed);
        cu(cudaMemcpy(d_tok, tokens, static_cast<size_t>(T) * 4, cudaMemcpyHostToDevice), "copy tokens");
        for (int t = 0; t < T; ++t) h_tau[t] = log_scale_tau(n1.round_rows ? n1.h_pos[t] : pos + t);   // N1 hook
        cu(cudaMemcpy(d_tau, h_tau.data(), static_cast<size_t>(T) * 4, cudaMemcpyHostToDevice), "copy tau");
        n1_cap(true);   // N1 hook: the first recorded launch segment of a round starts
        mxk::k_embed_norm<<<T, 256>>>(d_tok, embed, embed_norm, stack[0], D, Model::kRmsEps);
        count();
    }
    dump_row(stack[0], T);

    int num_blocks = 0, prelude_blocks = 0;
    bool have_prelude_dest = false;
    // State of the attention inputs of the next layer application.
    enum { kNone, kBf16, kF32 } in_kind = kNone;
    bool par_open = false;   // D2 hook (idea L2): a group of independent launches is open across two layer applications
    const float* dests[3] = {nullptr, nullptr, nullptr};

    for (int v = 0; v < Model::kVisits; ++v) {
        cur_visit = v;
        const int i = kVisits[v].layer;
        const bool looped = kVisits[v].pass > 0;
        const LayerW& lw = L[i];
        if (i == Model::kLoopStart && !looped) {
            Scope s(this, kNodeNorms);
            prelude_blocks = num_blocks;
            cu(cudaMemcpyAsync(prelude_partial, stack[num_blocks], row_bytes, cudaMemcpyDeviceToDevice), "copy prelude");
        } else if (i == Model::kLoopStart) {
            // A new pass starts from the state before the loop. The last two blocks of the pass before are the
            // source of the messages.
            Scope s(this, kNodeNorms);
            if (num_blocks != prelude_blocks + 2) throw std::runtime_error("forward: unexpected block count at a pass start");
            cu(cudaMemcpyAsync(bank0, stack[prelude_blocks + 1], row_bytes, cudaMemcpyDeviceToDevice), "copy bank");
            cu(cudaMemcpyAsync(bank1, stack[num_blocks], row_bytes, cudaMemcpyDeviceToDevice), "copy bank");
            num_blocks = prelude_blocks;
            cu(cudaMemcpyAsync(stack[num_blocks], prelude_partial, row_bytes, cudaMemcpyDeviceToDevice), "copy prelude");
            if (!have_prelude_dest) {
                std::vector<const uint16_t*> src(stack, stack + num_blocks);
                src.push_back(prelude_partial);
                void* outs[1] = {prelude_dest};
                mix(src, nullptr, lw.attn_query, 1, nullptr, outs, T);
                have_prelude_dest = true;
            }
            dests[0] = prelude_dest;
            in_kind = kF32;
        }
        uint16_t* partial = stack[num_blocks];

        // Attention inputs.
        const uint16_t *xq, *xk, *xv;
        if (looped) {
            Scope s(this, kNodeCtrl);
            if (in_kind != kF32) throw std::runtime_error("forward: a looped layer needs FP32 mixes");
            void* outs[4] = {msg[0], msg[1], msg[2], msg[3]};
            mix({bank0, bank1}, nullptr, lw.msg_query, 4, nullptr, outs, T);
            if (par_open) n1_par(2);   // D2 hook (idea L2): end of the group that the layer application before opened
            par_open = false;
            if (n1.round_rows && n1.mgemm && n1.fuse && d1_blend3(lw, dests, T)) {   // D1 hook: the controller GEMMs with one small tile per CTA
            } else   // D1 hook end
            if (n1.round_rows && n1.mgemm && T <= n1.mg_rows_ctrl && !opt.scalar_gemm) n1_blend3(lw, dests, T);   // N1 hook: the 3 controllers with 2 GEMM launches
            else
            for (int st = 0; st < 3; ++st) blend(lw, st, dests[lw.global ? st : 0], msg[st], lw.attn_norm[st], xin[st], T);
            xq = xin[0];
            xk = xin[1];
            xv = xin[2];
        } else if (in_kind == kNone) {
            Scope s(this, kNodeNorms);
            mxk::k_rms_norm<<<T, 256>>>(partial, lw.attn_norm[0], xin[0], D, Model::kRmsEps);
            count();
            xq = xk = xv = xin[0];
        } else {
            if (in_kind != kBf16) throw std::runtime_error("forward: a plain layer needs normalised inputs");
            xq = xin[0];
            xk = lw.global ? xin[1] : xin[0];
            xv = lw.global ? xin[2] : xin[0];
        }

        dump_sub(xq, T);
        attention(v, lw, xq, xk, xv, T, attn_partial);
        dump_sub(attn_partial, T);
        const VisitState& vs = V[v];
        {
            Scope s(this, kNodeSconv);
            sconv(attn_partial, vs.st_attn, lw.attn_sconv, nullptr, nullptr, nullptr, attn_out, T, D);
        }
        dump_sub(attn_out, T);

        // Input of the experts: mix of the blocks with (running block +) attention output.
        const bool first = layer_is_block_start(i);
        {
            Scope s(this, looped ? kNodeCtrl : kNodeNorms);
            std::vector<const uint16_t*> src(stack, stack + num_blocks + (first ? 1 : 0));
            const uint16_t* addend = nullptr;
            if (first) {
                src.push_back(attn_out);
            } else {
                src.push_back(partial);
                addend = attn_out;
            }
            if (looped) {
                void* outs[1] = {mixf[0]};
                mix(src, addend, lw.mlp_query, 1, nullptr, outs, T);
                blend(lw, 3, mixf[0], msg[3], lw.mlp_norm, mlp_in, T);
            } else {
                void* outs[1] = {mlp_in};
                const uint16_t* nw[1] = {lw.mlp_norm};
                mix(src, addend, lw.mlp_query, 1, nw, outs, T);
            }
        }
        const uint16_t* residual = first ? nullptr : partial;
        if (first) num_blocks += 1;
        if (num_blocks >= kMaxStack) throw std::runtime_error("forward: block stack overflow");

        dump_sub(mlp_in, T);
        moe(lw, mlp_in, T, moe_out);
        dump_sub(moe_out, T);
        {
            // The short convolution after the experts also adds the attention output and the running block.
            Scope s(this, kNodeSconv);
            sconv(moe_out, vs.st_mlp, lw.mlp_sconv, nullptr, attn_out, residual, stack[num_blocks], T, D);
        }
        dump_row(stack[num_blocks], T);
        if (n1.taps && (v == 4 || v == 22 || v == 40)) n1_tap(stack[num_blocks], T, v == 4 ? 0 : (v == 22 ? 1 : 2));   // D2 hook: taps 5, 23, 41

        // Mix for the next layer application (or for the final norm).
        const bool last = v + 1 == Model::kVisits;
        std::vector<const uint16_t*> src(stack, stack + num_blocks + 1);
        if (last) {
            Scope s(this, kNodeFinalNorm);
            cur_visit = Model::kVisits;
            void* outs[1] = {final_hidden};
            const uint16_t* nw[1] = {final_norm};
            mix(src, nullptr, output_query, 1, nw, outs, T);
        } else {
            const int ni = kVisits[v + 1].layer;
            const bool nloop = kVisits[v + 1].pass > 0;
            const LayerW& nl = L[ni];
            if (nloop && ni == Model::kLoopStart) {
                in_kind = kNone;   // the next pass starts again from the state before the loop
            } else if (nloop) {
                Scope s(this, kNodeNorms);
                void* outs[3] = {mixf[0], mixf[1], mixf[2]};
                n1_par(0);   // D2 hook (idea L2): this mix and the message mix of the next layer application are independent
                mix(src, nullptr, nl.attn_query, nl.nq(), nullptr, outs, T);
                n1_par(1);
                par_open = true;
                for (int q = 0; q < 3; ++q) dests[q] = mixf[q];
                in_kind = kF32;
            } else {
                Scope s(this, kNodeNorms);
                void* outs[3] = {xin[0], xin[1], xin[2]};
                mix(src, nullptr, nl.attn_query, nl.nq(), nl.attn_norm, outs, T);
                in_kind = kBf16;
            }
        }
    }
    cur_visit = Model::kVisits;
    dump_row(final_hidden, T);
    if (n1.taps) n1_tap(final_hidden, T, 3);   // D2 hook: tap 48

    const float* result = nullptr;
    if (mode != kNoLogits) {
        const int rows = mode == kAllRows ? T : 1;
        if (static_cast<size_t>(rows) > nodes.logit_rows(opt.max_chunk)) throw std::runtime_error("forward: more logit rows than MX_LOGIT_ROWS");   // P2 hook
        {
            Scope s(this, kNodeUnembed);
            const uint16_t* A = final_hidden + (mode == kAllRows ? 0 : static_cast<int64_t>(T - 1) * D);
            gemm(A, D, nullptr, unembed, rows, Model::kVocabPadded, D, d_logits, Model::kVocabPadded, false);
        }
        {
            Scope s(this, kNodeSampling);
            const int64_t total = static_cast<int64_t>(rows) * Model::kVocab;
            mxk::k_softcap<<<static_cast<unsigned>((total + 255) / 256), 256>>>(d_logits, rows, Model::kVocabPadded, Model::kVocab, Model::kLogitCap);
            count();
            if (n1.round_rows && n1.d_greedy) n1_greedy(rows);   // N1 hook: greedy tokens on the device
            if (!n1.skip_host_logits) {                          // N1 hook
            host_logits.resize(static_cast<size_t>(rows) * Model::kVocab);
            for (int r = 0; r < rows; ++r)
                cu(cudaMemcpy(host_logits.data() + static_cast<size_t>(r) * Model::kVocab, d_logits + static_cast<size_t>(r) * Model::kVocabPadded,
                              static_cast<size_t>(Model::kVocab) * 4, cudaMemcpyDeviceToHost),
                   "copy logits");
            prof.host_syncs++;
            }   // N1 hook end
        }
        result = host_logits.data();
    }
    cu(cudaDeviceSynchronize(), "forward");
    cu(cudaGetLastError(), "forward kernels");
    pos += T;
    return result;
}

RefEngine::RefEngine(const EngineOptions& opt) : impl_(std::make_unique<Impl>()) {
    impl_->opt = opt;
    if (opt.max_chunk < 1 || opt.max_ctx < 1) throw std::runtime_error("max_chunk and max_ctx must be positive");
    impl_->load();
    impl_->alloc_buffers();
    cu(cudaDeviceSynchronize(), "init");
}

RefEngine::~RefEngine() {
    impl_->s1_guard_report();   // S1 guard: one line on stderr when MX_S1_GUARD=1
    for (void* p : impl_->allocs) cudaFree(p);
}

void RefEngine::reset() {
    Impl& m = *impl_;
    m.pos = 0;
    for (auto& s : m.V) {
        cu(cudaMemset(s.st_k, 0, 3 * Model::kKvDim * 2), "reset");
        cu(cudaMemset(s.st_v, 0, 3 * Model::kKvDim * 2), "reset");
        cu(cudaMemset(s.st_attn, 0, 3 * static_cast<size_t>(D) * 2), "reset");
        cu(cudaMemset(s.st_mlp, 0, 3 * static_cast<size_t>(D) * 2), "reset");
    }
    cu(cudaDeviceSynchronize(), "reset");
}

int64_t RefEngine::position() const { return impl_->pos; }
const float* RefEngine::forward(const int32_t* tokens, int rows, LogitsMode mode) { return impl_->forward(tokens, rows, mode); }
void RefEngine::set_hidden_dump(std::vector<float>* sink) { impl_->hidden_sink = sink; }
void RefEngine::set_sub_dump(std::vector<float>* sink) { impl_->sub_sink = sink; }
Profile& RefEngine::profile() { return impl_->prof; }
uint64_t RefEngine::weight_bytes() const { return impl_->weight_bytes; }
int RefEngine::padded_vocab_nonzero_rows() const { return impl_->padded_nonzero_rows; }

double RefEngine::card_mem_used_gib() const {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    return static_cast<double>(total_b - free_b) / 1073741824.0;
}
double RefEngine::engine_alloc_gib() const { return static_cast<double>(impl_->alloc_bytes) / 1073741824.0; }

uint64_t RefEngine::mxfp8_inexact() const {
    unsigned int v = 0;
    cudaMemcpy(&v, impl_->d_inexact, 4, cudaMemcpyDeviceToHost);
    return v;
}

ChecksumReport RefEngine::checksum_all(int threads) {
    Impl& m = *impl_;
    ChecksumReport rep;
    std::vector<std::string> names;
    for (const auto& kv : m.dev) names.push_back(kv.first);
    std::vector<uint64_t> host(names.size());
    std::vector<std::thread> pool;
    threads = std::max(1, threads);
    for (int w = 0; w < threads; ++w) {
        pool.emplace_back([&, w] {
            for (size_t i = static_cast<size_t>(w); i < names.size(); i += static_cast<size_t>(threads)) {
                const TensorInfo& t = m.file->info(names[i]);
                host[i] = checksum_bytes(m.file->data(t), t.nbytes());
            }
        });
    }
    for (auto& th : pool) th.join();
    for (size_t i = 0; i < names.size(); ++i) {
        const TensorInfo& t = m.file->info(names[i]);
        const uint64_t n = t.nbytes(), words = n / 8;
        const uint8_t* p = static_cast<const uint8_t*>(m.dev.at(names[i]));
        cu(cudaMemset(m.d_sum, 0, 8), "checksum");
        if (words) {
            const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>((words + 255) / 256, 65536));
            mxk::k_checksum<<<blocks, 256>>>(reinterpret_cast<const uint64_t*>(p), words, m.d_sum);
        }
        unsigned long long dsum = 0;
        cu(cudaMemcpy(&dsum, m.d_sum, 8, cudaMemcpyDeviceToHost), "checksum");
        if (n % 8) {
            uint64_t w = 0;
            cu(cudaMemcpy(&w, p + words * 8, n % 8, cudaMemcpyDeviceToHost), "checksum tail");
            dsum += checksum_mix(w, words);
        }
        const bool ok = dsum == host[i];
        char line[512];
        snprintf(line, sizeof(line), "%s %s %llu %016llx %016llx %s", names[i].c_str(), t.dtype.c_str(), static_cast<unsigned long long>(n),
                 static_cast<unsigned long long>(host[i]), dsum, ok ? "OK" : "DIFF");
        rep.lines.emplace_back(line);
        rep.tensors++;
        rep.mismatches += ok ? 0 : 1;
        rep.bytes += n;
    }
    return rep;
}

GemmSelfTest RefEngine::gemm_self_test() {
    Impl& m = *impl_;
    GemmSelfTest r;
    const int M = 37, N = 200, K = 2304;
    std::vector<uint16_t> ha(static_cast<size_t>(M) * K), hw(static_cast<size_t>(N) * K);
    uint64_t seed = 0x1234567ull;
    auto rnd = [&seed]() {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<float>(static_cast<int64_t>(seed >> 40) - (1 << 23)) / static_cast<float>(1 << 23);
    };
    for (auto& x : ha) x = f32_to_bf16(rnd());
    for (auto& x : hw) x = f32_to_bf16(rnd() * 0.05f);
    uint16_t* a = m.alloc<uint16_t>(ha.size());
    uint16_t* w = m.alloc<uint16_t>(hw.size());
    float* c1 = m.alloc<float>(static_cast<size_t>(M) * N);
    float* c2 = m.alloc<float>(static_cast<size_t>(M) * N);
    int32_t* idx = m.alloc<int32_t>(M);
    cu(cudaMemcpy(a, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "selftest");
    cu(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "selftest");
    const bool saved = m.opt.scalar_gemm;
    std::vector<float> h1(static_cast<size_t>(M) * N), h2(h1.size());
    auto run = [&](bool scalar, const int32_t* rowidx, const uint16_t* W, int rows, int cols, float* out) {
        m.opt.scalar_gemm = scalar;
        m.gemm(a, K, rowidx, W, rows, cols, K, out, cols, false);
        cu(cudaDeviceSynchronize(), "selftest");
    };
    run(false, nullptr, w, M, N, c1);
    run(true, nullptr, w, M, N, c2);
    cu(cudaMemcpy(h1.data(), c1, h1.size() * 4, cudaMemcpyDeviceToHost), "selftest");
    cu(cudaMemcpy(h2.data(), c2, h2.size() * 4, cudaMemcpyDeviceToHost), "selftest");
    double scale = 0;
    for (float x : h2) scale = std::max(scale, static_cast<double>(std::fabs(x)));
    for (size_t i = 0; i < h1.size(); ++i) r.max_rel_diff_vs_scalar = std::max(r.max_rel_diff_vs_scalar, std::fabs(h1[i] - h2[i]) / scale);
    r.values = static_cast<int64_t>(h1.size());
    // Row position: the rows in reverse order must give the same bits.
    std::vector<int32_t> hidx(M);
    for (int i = 0; i < M; ++i) hidx[i] = M - 1 - i;
    cu(cudaMemcpy(idx, hidx.data(), static_cast<size_t>(M) * 4, cudaMemcpyHostToDevice), "selftest");
    run(false, idx, w, M, N, c2);
    cu(cudaMemcpy(h2.data(), c2, h2.size() * 4, cudaMemcpyDeviceToHost), "selftest");
    for (int i = 0; i < M; ++i)
        for (int n = 0; n < N; ++n)
            r.row_position_diffs += memcmp(&h1[static_cast<size_t>(i) * N + n], &h2[static_cast<size_t>(M - 1 - i) * N + n], 4) != 0;
    // Column position: start the weight matrix 3 rows later; column n of the new result is column n + 3 of the old one.
    const int shift = 3;
    run(false, nullptr, w + static_cast<size_t>(shift) * K, M, N - shift, c2);
    cu(cudaMemcpy(h2.data(), c2, static_cast<size_t>(M) * (N - shift) * 4, cudaMemcpyDeviceToHost), "selftest");
    for (int i = 0; i < M; ++i)
        for (int n = 0; n < N - shift; ++n)
            r.col_position_diffs += memcmp(&h1[static_cast<size_t>(i) * N + n + shift], &h2[static_cast<size_t>(i) * (N - shift) + n], 4) != 0;
    m.opt.scalar_gemm = saved;
    return r;
}

}  // namespace mx

#include "engine/batch_engine.cuh"   // N1 hook: the multi-stream engine core (BatchEngine) on this forward code
#include "engine/attn_proj_stack_hooks.cuh"   // Q1 hook: the stacked projection launch with the buffers of the engine
#include "engine/round_fused_hooks.cuh"   // D1 hook: the kernels of node D1 that use the buffers of the engine
#include "engine/g1_hooks.cuh"   // G1 hook: the device row plan of a round inside the engine
#include "engine/native_path_hooks.cuh"   // X1 hook: the native path of the expert GEMMs inside the engine
