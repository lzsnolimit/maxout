#include "engine/vision.hpp"
#include "kernels/ink4060_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ink4060 {

namespace {

inline size_t align_up_256(size_t n) { return (n + 255ULL) & ~255ULL; }

inline bool check_cuda_v(cudaError_t ce, const char* what, std::string* err) {
    if (ce == cudaSuccess) return true;
    if (err) *err = std::string(what) + ": " + cudaGetErrorString(ce);
    return false;
}

}  // namespace

bool VisionEncoder::init(const Ik4060ModelWeights& weights,
                         std::shared_ptr<CudaMemoryBackend> cuda_backend,
                         std::string* err) {
    weights_ = &weights;
    cuda_backend_ = std::move(cuda_backend);
    vcfg_ = weights.config().vision;
    loaded_ = false;
    host_slab_.clear();
    tensors_.clear();
    if (!vcfg_.enabled) {
        if (err) *err = "Model config does not have vision_config enabled";
        return false;
    }
    return true;
}

bool VisionEncoder::ensure_weights_loaded(std::string* err) {
    if (loaded_) return true;
    if (!weights_ || !weights_->has_vision()) {
        if (err) *err = "Model .ik4060 file does not contain model.visual.* vision weights";
        return false;
    }
    if (!weights_->load_vision_host_slab(host_slab_, tensors_, err)) {
        return false;
    }
    loaded_ = true;
    return true;
}

const LoadedTensor* VisionEncoder::req_tensor(const std::string& name, std::string* err) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        if (err) *err = "VisionEncoder missing tensor: " + name;
        return nullptr;
    }
    return &it->second;
}

bool VisionEncoder::decode_base64(const std::string& b64, std::vector<uint8_t>& out, std::string* err) {
    return vision_decode_base64(b64, out, err);
}

bool VisionEncoder::decode_image_bytes(const uint8_t* data, size_t len, RgbImage& out, std::string* err) {
    return vision_decode_image_bytes(data, len, out, err);
}

bool VisionEncoder::decode_image_file(const std::string& path, RgbImage& out, std::string* err) {
    return vision_decode_image_file(path, out, err);
}

bool VisionEncoder::decode_image_url_or_path(const std::string& url_or_path,
                                             RgbImage& out,
                                             std::string* err,
                                             bool allow_local_files) {
    return vision_decode_image_url_or_path(url_or_path, out, err, allow_local_files);
}

int VisionEncoder::max_tokens_for_scratch(size_t borrow_scratch_bytes, int max_cap) {
    return vision_max_tokens_for_scratch(borrow_scratch_bytes, max_cap);
}

void VisionEncoder::compute_image_grid(int width, int height,
                                       const VisionConfig& vc,
                                       int max_image_tokens,
                                       int& out_gh_merged,
                                       int& out_gw_merged,
                                       int* out_resized_w,
                                       int* out_resized_h) {
    vision_compute_image_grid(width, height, vc, max_image_tokens, out_gh_merged, out_gw_merged,
                              out_resized_w, out_resized_h);
}

void VisionEncoder::preprocess_image(const RgbImage& img,
                                     const VisionConfig& vc,
                                     int max_image_tokens,
                                     std::vector<uint16_t>& out_patches_bf16,
                                     std::vector<int32_t>& out_meta_rc,
                                     int& out_gh_merged,
                                     int& out_gw_merged) {
    vision_preprocess_image(img, vc, max_image_tokens, out_patches_bf16, out_meta_rc,
                            out_gh_merged, out_gw_merged);
}

bool VisionEncoder::encode_image(const RgbImage& img,
                                 EncodedImage& out,
                                 void* borrow_scratch_vram,
                                 size_t borrow_scratch_bytes,
                                 int max_image_tokens,
                                 std::string* err) {
    const auto t0 = std::chrono::steady_clock::now();
    out = EncodedImage{};
    if (!cuda_backend_) {
        if (err) *err = "VisionEncoder not initialized";
        return false;
    }
    if (!ensure_weights_loaded(err)) return false;

    const int D = vcfg_.hidden_size;             // 1024
    const int H = vcfg_.num_attention_heads;     // 16
    const int HD = vcfg_.head_dim();             // 64
    const int MLP = vcfg_.mlp_dim();             // 4096
    const int G = vcfg_.posemb_grid_size;        // 32
    const int P = vcfg_.native_patch_size;       // 20
    const int M = vcfg_.adapter_merge_size;      // 2
    const int PATCH_DIM = P * P * 3;             // 1200
    const int PROJ_H = vcfg_.projection_hidden_dim;  // 4096
    const int TEXT_D = vcfg_.text_hidden_size;   // 2304
    const float EPS = vcfg_.layer_norm_eps;      // 1e-5

    // Clamp max_image_tokens identically to max_tokens_for_scratch() so peak scratch stays <= borrow_scratch_bytes
    int eff_max_tokens = (max_image_tokens > 0) ? max_image_tokens : 1024;
    if (borrow_scratch_vram && borrow_scratch_bytes > 0) {
        eff_max_tokens = max_tokens_for_scratch(borrow_scratch_bytes, eff_max_tokens);
    }

    std::vector<uint16_t> h_patches;
    std::vector<int32_t> h_meta_rc;
    int gh_m = 0, gw_m = 0;
    preprocess_image(img, vcfg_, eff_max_tokens, h_patches, h_meta_rc, gh_m, gw_m);

    const int n_merged = gh_m * gw_m;
    const int gh = gh_m * M;
    const int gw = gw_m * M;
    const int n_patches = gh * gw;
    const int T = 1 + n_patches;

    // Plan aliased GPU workspace (ZERO permanent VRAM!)
    //   x [T, D]
    //   h [T, D]
    //   work_a [max(T*4*D, n_patches*PATCH_DIM, n_merged*PROJ_H)] (holds Q,K,V,attn_out OR mlp_mid OR raw patches OR proj_mid+proj_out!)
    //   meta_rc [T, 2] int32
    //   w_stage [34 MiB] (holds largest single weight tensor: proj_in = 32 MiB, or single ViT layer weights <= 25 MiB!)
    const size_t x_bytes = align_up_256(static_cast<size_t>(T) * D * sizeof(__nv_bfloat16));
    const size_t h_bytes = align_up_256(static_cast<size_t>(T) * D * sizeof(__nv_bfloat16));
    const size_t qkv_out_bytes = align_up_256(static_cast<size_t>(T) * D * sizeof(__nv_bfloat16)) * 4ULL;
    const size_t mlp_mid_bytes = align_up_256(static_cast<size_t>(T) * MLP * sizeof(__nv_bfloat16));
    const size_t raw_patch_bytes = align_up_256(static_cast<size_t>(n_patches) * PATCH_DIM * sizeof(__nv_bfloat16));
    const size_t proj_buf_bytes = align_up_256(static_cast<size_t>(n_merged) * PROJ_H * sizeof(__nv_bfloat16)) +
                                  align_up_256(static_cast<size_t>(n_merged) * TEXT_D * sizeof(__nv_bfloat16));
    const size_t work_bytes = std::max({qkv_out_bytes, mlp_mid_bytes, raw_patch_bytes, proj_buf_bytes});
    const size_t meta_bytes = align_up_256(static_cast<size_t>(T) * 2ULL * sizeof(int32_t));
    // Largest weight staged at once: proj_in [4096, 4096] BF16 = 32 MiB (+ 2 MiB margin for vectors/biases)
    const size_t w_stage_bytes = align_up_256(34ULL * 1024 * 1024);
    const size_t total_needed = x_bytes + h_bytes + work_bytes + meta_bytes + w_stage_bytes;

    uint8_t* slab = nullptr;
    bool owned_slab = false;
    if (borrow_scratch_vram && borrow_scratch_bytes >= total_needed) {
        slab = static_cast<uint8_t*>(borrow_scratch_vram);
    } else {
        slab = static_cast<uint8_t*>(cuda_backend_->alloc_vram(total_needed));
        if (!slab) {
            if (err) *err = "VisionEncoder failed allocating transient GPU scratch (" +
                            std::to_string(total_needed / (1024 * 1024)) + " MiB)";
            return false;
        }
        owned_slab = true;
    }

    auto cleanup_slab = [&]() {
        if (owned_slab && slab) {
            cuda_backend_->free_vram(slab);
            slab = nullptr;
        }
    };

    size_t off = 0;
    auto* d_x = reinterpret_cast<__nv_bfloat16*>(slab + off); off += x_bytes;
    auto* d_h = reinterpret_cast<__nv_bfloat16*>(slab + off); off += h_bytes;
    uint8_t* d_work = slab + off; off += work_bytes;
    auto* d_meta = reinterpret_cast<int32_t*>(slab + off); off += meta_bytes;
    uint8_t* d_wstage = slab + off;

    const size_t q_stride_b = align_up_256(static_cast<size_t>(T) * D * sizeof(__nv_bfloat16));
    auto* d_q = reinterpret_cast<__nv_bfloat16*>(d_work);
    auto* d_k = reinterpret_cast<__nv_bfloat16*>(d_work + q_stride_b);
    auto* d_v = reinterpret_cast<__nv_bfloat16*>(d_work + 2 * q_stride_b);
    auto* d_attn = reinterpret_cast<__nv_bfloat16*>(d_work + 3 * q_stride_b);
    auto* d_mlp_mid = reinterpret_cast<__nv_bfloat16*>(d_work);

    cudaStream_t stream = cuda_backend_->stream();

    // Helper: stage one or more host vision tensors into d_wstage (cursor reset per stage)
    size_t w_cursor = 0;
    auto reset_w = [&]() { w_cursor = 0; };
    auto stage_w = [&](const std::string& name) -> const __nv_bfloat16* {
        const LoadedTensor* lt = req_tensor(name, err);
        if (!lt) return nullptr;
        const size_t nb = static_cast<size_t>(lt->meta.data_bytes);
        if (w_cursor + align_up_256(nb) > w_stage_bytes) {
            if (err) *err = "VisionEncoder weight stage overflow on " + name;
            return nullptr;
        }
        uint8_t* dst = d_wstage + w_cursor;
        w_cursor += align_up_256(nb);
        cudaMemcpyAsync(dst, lt->ptr, nb, cudaMemcpyHostToDevice, stream);
        return reinterpret_cast<const __nv_bfloat16*>(dst);
    };

    // 1. Upload patch pixels & meta_rc, compute patch_embedding + CLS + interpolated 2D posemb + ln_pre
    if (!check_cuda_v(cudaMemcpyAsync(d_work, h_patches.data(), h_patches.size() * sizeof(uint16_t),
                                      cudaMemcpyHostToDevice, stream), "vision copy patches", err) ||
        !check_cuda_v(cudaMemcpyAsync(d_meta, h_meta_rc.data(), h_meta_rc.size() * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream), "vision copy meta", err)) {
        cleanup_slab();
        return false;
    }

    reset_w();
    const auto* w_patch = stage_w("model.visual.backbone.embeddings.patch_embedding.weight");
    const auto* w_cls = stage_w("model.visual.backbone.embeddings.class_embedding");
    const auto* w_cls_pos = stage_w("model.visual.backbone.embeddings.cls_position_embedding");
    const auto* w_pos = stage_w("model.visual.backbone.embeddings.position_embedding");
    const auto* w_ln_pre = stage_w("model.visual.backbone.ln_pre.weight");
    const auto* b_ln_pre = stage_w("model.visual.backbone.ln_pre.bias");
    if (!w_patch || !w_cls || !w_cls_pos || !w_pos || !w_ln_pre || !b_ln_pre) {
        cleanup_slab();
        return false;
    }

    // d_h[0..n_patches-1, D] = patches @ w_patch^T
    launch_gemm_bf16_prefill(reinterpret_cast<const __nv_bfloat16*>(d_work), w_patch,
                             d_h, nullptr, n_patches, D, PATCH_DIM, stream);
    // d_x[0..T-1, D] = [CLS + cls_pos ; patch_emb + bilinear_interp(pos_grid)]
    launch_vision_add_posemb_and_cls(d_h, w_cls, w_cls_pos, w_pos, d_meta, d_x, T, D, G, gh, gw, stream);
    // d_x = ln_pre(d_x)  (use d_h as temp then swap copy or write into d_h -> copy back, or run directly to d_x via d_h)
    launch_vision_layernorm_bf16(d_x, w_ln_pre, b_ln_pre, d_h, T, D, EPS, stream);
    cudaMemcpyAsync(d_x, d_h, static_cast<size_t>(T) * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);

    // 2. 23 ViT Transformer Layers (streamed layer-by-layer: ~24.1 MiB/layer!)
    for (int l = 0; l < vcfg_.num_hidden_layers; ++l) {
        const std::string lp = "model.visual.backbone.layers." + std::to_string(l) + ".";
        reset_w();
        const auto* w_ln1 = stage_w(lp + "ln_1.weight");
        const auto* b_ln1 = stage_w(lp + "ln_1.bias");
        const auto* w_q = stage_w(lp + "self_attn.q_proj.weight");
        const auto* b_q = stage_w(lp + "self_attn.q_proj.bias");
        const auto* w_k = stage_w(lp + "self_attn.k_proj.weight");
        const auto* b_k = stage_w(lp + "self_attn.k_proj.bias");
        const auto* w_v = stage_w(lp + "self_attn.v_proj.weight");
        const auto* b_v = stage_w(lp + "self_attn.v_proj.bias");
        const auto* w_o = stage_w(lp + "self_attn.out_proj.weight");
        const auto* b_o = stage_w(lp + "self_attn.out_proj.bias");
        const auto* g_ls1 = stage_w(lp + "ls_1.gamma");
        const auto* w_ln2 = stage_w(lp + "ln_2.weight");
        const auto* b_ln2 = stage_w(lp + "ln_2.bias");
        const auto* w_fc = stage_w(lp + "mlp.c_fc.weight");
        const auto* b_fc = stage_w(lp + "mlp.c_fc.bias");
        const auto* w_cp = stage_w(lp + "mlp.c_proj.weight");
        const auto* b_cp = stage_w(lp + "mlp.c_proj.bias");
        const auto* g_ls2 = stage_w(lp + "ls_2.gamma");
        if (!w_ln1 || !b_ln1 || !w_q || !b_q || !w_k || !b_k || !w_v || !b_v || !w_o || !b_o ||
            !g_ls1 || !w_ln2 || !b_ln2 || !w_fc || !b_fc || !w_cp || !b_cp || !g_ls2) {
            cleanup_slab();
            return false;
        }

        // Attention sub-block
        launch_vision_layernorm_bf16(d_x, w_ln1, b_ln1, d_h, T, D, EPS, stream);
        launch_gemm_bf16_prefill(d_h, w_q, d_q, nullptr, T, D, D, stream);
        launch_vision_add_bias_bf16(d_q, b_q, T, D, stream);
        launch_gemm_bf16_prefill(d_h, w_k, d_k, nullptr, T, D, D, stream);
        launch_vision_add_bias_bf16(d_k, b_k, T, D, stream);
        launch_gemm_bf16_prefill(d_h, w_v, d_v, nullptr, T, D, D, stream);
        launch_vision_add_bias_bf16(d_v, b_v, T, D, stream);

        // Interleaved 2D RoPE on Q and K (theta = 10000.0)
        launch_vision_rope2d_inplace(d_q, d_k, d_meta, T, H, HD, 10000.0f, stream);

        // Bidirectional self-attention
        launch_vision_bidir_attn_bf16(d_q, d_k, d_v, d_attn, T, H, HD, stream);

        // Output projection + LayerScale 1 residual
        launch_gemm_bf16_prefill(d_attn, w_o, d_h, nullptr, T, D, D, stream);
        launch_vision_add_bias_bf16(d_h, b_o, T, D, stream);
        launch_vision_layerscale_residual_bf16(d_x, d_h, g_ls1, T, D, stream);

        // MLP sub-block (d_mlp_mid aliases d_q..d_attn)
        launch_vision_layernorm_bf16(d_x, w_ln2, b_ln2, d_h, T, D, EPS, stream);
        launch_gemm_bf16_prefill(d_h, w_fc, d_mlp_mid, nullptr, T, MLP, D, stream);
        launch_vision_add_bias_bf16(d_mlp_mid, b_fc, T, MLP, stream);
        launch_vision_gelu_bf16(d_mlp_mid, static_cast<int64_t>(T) * MLP, stream);
        launch_gemm_bf16_prefill(d_mlp_mid, w_cp, d_h, nullptr, T, D, MLP, stream);
        launch_vision_add_bias_bf16(d_h, b_cp, T, D, stream);
        launch_vision_layerscale_residual_bf16(d_x, d_h, g_ls2, T, D, stream);

        // Sync before reusing d_wstage for next layer (keeps H2D safe on pageable host_slab_)
        if (!check_cuda_v(cudaStreamSynchronize(stream), "vision layer sync", err)) {
            cleanup_slab();
            return false;
        }
    }

    // 3. Spatial 2x2 Merge & MLP Projector (proj_in [4096, 4096] -> GELU -> proj_out [2304, 4096])
    // Because patches are already in (my, mx, dy, dx) block-major order right after CLS at d_x + D,
    // d_x + D is ALREADY [n_merged, 4 * 1024] = [n_merged, 4096] with zero copy!
    const __nv_bfloat16* d_merged = d_x + D;
    const size_t proj_mid_b = align_up_256(static_cast<size_t>(n_merged) * PROJ_H * sizeof(__nv_bfloat16));
    auto* d_proj_mid = reinterpret_cast<__nv_bfloat16*>(d_work);
    auto* d_proj_out = reinterpret_cast<__nv_bfloat16*>(d_work + proj_mid_b);

    reset_w();
    const auto* w_pin = stage_w("model.visual.proj_in.weight");
    if (!w_pin) { cleanup_slab(); return false; }
    launch_gemm_bf16_prefill(d_merged, w_pin, d_proj_mid, nullptr, n_merged, PROJ_H, M * M * D, stream);
    launch_vision_gelu_bf16(d_proj_mid, static_cast<int64_t>(n_merged) * PROJ_H, stream);
    if (!check_cuda_v(cudaStreamSynchronize(stream), "vision proj_in sync", err)) {
        cleanup_slab();
        return false;
    }

    reset_w();
    const auto* w_pout = stage_w("model.visual.proj_out.weight");
    if (!w_pout) { cleanup_slab(); return false; }
    launch_gemm_bf16_prefill(d_proj_mid, w_pout, d_proj_out, nullptr, n_merged, TEXT_D, PROJ_H, stream);

    out.grid_h_merged = gh_m;
    out.grid_w_merged = gw_m;
    out.num_tokens = n_merged;
    out.content_hash = img.content_hash;
    out.bf16_embeds.resize(static_cast<size_t>(n_merged) * static_cast<size_t>(TEXT_D));
    if (!check_cuda_v(cudaMemcpyAsync(out.bf16_embeds.data(), d_proj_out,
                                      out.bf16_embeds.size() * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost, stream), "vision copy out", err) ||
        !check_cuda_v(cudaStreamSynchronize(stream), "vision final sync", err)) {
        cleanup_slab();
        return false;
    }

    cleanup_slab();
    out.encode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace ink4060
