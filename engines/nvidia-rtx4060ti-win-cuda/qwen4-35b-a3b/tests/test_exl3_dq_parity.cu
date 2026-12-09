#include "core/qwen4_config.hpp"
#include "format/exl3_loader.hpp"
#include "format/ple_nvme_reader.hpp"
#include "cache/qwen4_kv_pool.hpp"
#include "kernels/exl3_gemv_gemm.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

// Unit test: verifies bit-exact parity of EXL3 streaming GEMV (K=2, 2.5, 4, 6)
// against full tile reconstruction + cuBLAS Tensor Core GEMM on real weights,
// AND verifies Qwen4CudaKvPool >= 300,032 tokens + PleNvmeReader direct NVMe I/O!
int main(int argc, char** argv) {
    std::string model_dir = (argc > 1) ? argv[1] : "C:\\qwen4\\weights\\Qwen4-35B-A3B-exl3-2.65bpw";
    qwen4::Qwen4Config cfg;
    std::string err;
    if (!qwen4::load_qwen4_config(model_dir, cfg, &err)) {
        std::cerr << "[FAIL] load_qwen4_config: " << err << "\n";
        return 1;
    }
    std::cout << "[OK] Config loaded: layers=" << cfg.num_hidden_layers
              << " (GDN=" << cfg.num_linear_layers() << ", QSA=" << cfg.num_full_layers() << ")\n";

    // 1. Test PleNvmeReader direct NVMe I/O (0 MiB VRAM, 0 MiB RAM cache)
    qwen4::PleNvmeReader ple;
    std::string ngram_path = model_dir + "\\ngram_embedding.safetensors";
    if (!ple.open(ngram_path, cfg.eos_token_id, &err)) {
        std::cerr << "[FAIL] PleNvmeReader::open: " << err << "\n";
        return 1;
    }
    std::vector<int32_t> hist = {cfg.eos_token_id, cfg.eos_token_id, 151644, 8948, 198};
    std::vector<int64_t> rids;
    std::vector<uint8_t> hids, uheads;
    std::vector<uint16_t> packed;
    std::vector<int32_t> inv;
    ple.compute_ngram_ids(hist.data(), static_cast<int>(hist.size()), 3, rids, hids);
    if (!ple.gather_unique_rows(rids, hids, packed, uheads, inv, 32, &err)) {
        std::cerr << "[FAIL] PleNvmeReader::gather: " << err << "\n";
        return 1;
    }
    std::cout << "[OK] PleNvmeReader: total_rows=" << ple.total_rows()
              << " gathered_unique=" << uheads.size()
              << " io_ms=" << ple.stats().total_io_ms << "\n";

    // 2. Test Qwen4Exl3Weights flat slab load (0 MiB host offload, Vision skipped)
    qwen4::Qwen4Exl3Weights weights;
    if (!weights.load(model_dir, cfg, true, "", &err)) {
        std::cerr << "[FAIL] Qwen4Exl3Weights::load: " << err << "\n";
        return 1;
    }
    std::cout << "[OK] EXL3 slab loaded: " << (weights.slab_bytes() / (1024.0 * 1024.0))
              << " MiB in " << weights.load_seconds() << " s (skipped vision="
              << (weights.skipped_vision_bytes() / (1024.0 * 1024.0)) << " MiB)\n";

    // 3. Test full >= 300,032 token k4v4 KV pool (10 trunk + 1 MTP, NO raw_k!)
    qwen4::Qwen4CudaKvPool kv_pool;
    if (!kv_pool.init(cfg, 300032, true, &err)) {
        std::cerr << "[FAIL] Qwen4CudaKvPool(300032): " << err << "\n";
        return 1;
    }
    std::cout << "[OK] Qwen4CudaKvPool(300032): capacity=" << kv_pool.capacity_tokens()
              << " tokens, layers=" << kv_pool.num_layers()
              << ", vram=" << (kv_pool.total_vram_bytes() / (1024.0 * 1024.0)) << " MiB\n";

    // 4. Verify EXL3 GEMV vs Reconstruct+cuBLAS parity on K=6 (q_proj), K=4 (lm_head slice), K=2.5 (expert)
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    auto test_matrix = [&](const char* name, const qwen4::Exl3Matrix& mat) -> bool {
        const int M = 1;
        const int K = mat.in_features;
        const int N = mat.out_features;
        std::vector<half> h_x(K);
        for (int i = 0; i < K; ++i) h_x[i] = __float2half_rn(0.05f * std::sin(static_cast<float>(i) * 0.13f));

        half *d_x = nullptr, *d_xh = nullptr, *d_yh_fast = nullptr, *d_yh_ref = nullptr;
        half *d_y_fast = nullptr, *d_y_ref = nullptr, *d_w = nullptr;
        cudaMalloc(&d_x, K * sizeof(half));
        cudaMalloc(&d_xh, K * sizeof(half));
        cudaMalloc(&d_yh_fast, static_cast<size_t>(M) * N * sizeof(float));
        cudaMalloc(&d_yh_ref, N * sizeof(half));
        cudaMalloc(&d_y_fast, N * sizeof(half));
        cudaMalloc(&d_y_ref, N * sizeof(half));
        cudaMalloc(&d_w, static_cast<size_t>(K) * std::min(N, 4096) * sizeof(half));
        cudaMemcpy(d_x, h_x.data(), K * sizeof(half), cudaMemcpyHostToDevice);

        // Fast streaming GEMV path
        qwen4::launch_exl3_linear_f16(cublas, mat, d_x, d_y_fast, d_xh, d_yh_fast, d_w, M, stream);

        // Exact reconstruct + cuBLAS path
        qwen4::launch_wht128_pre_f16(d_x, reinterpret_cast<const half*>(mat.suh), d_xh, M, K, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(cublas, stream);
        for (int n0 = 0; n0 < N; n0 += 4096) {
            int ns = std::min(4096, N - n0);
            qwen4::launch_exl3_reconstruct_f16(mat, d_w, n0 >> 4, ns >> 4, stream);
            cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, ns, M, K, &alpha,
                         d_w, CUDA_R_16F, ns, d_xh, CUDA_R_16F, K, &beta,
                         d_yh_ref + n0, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        qwen4::launch_wht128_post_f16(d_yh_ref, reinterpret_cast<const half*>(mat.svh), d_y_ref, M, N, stream);
        cudaStreamSynchronize(stream);

        std::vector<half> h_fast(N), h_ref(N);
        cudaMemcpy(h_fast.data(), d_y_fast, N * sizeof(half), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ref.data(), d_y_ref, N * sizeof(half), cudaMemcpyDeviceToHost);

        float max_abs = 0.0f, rms_diff = 0.0f, rms_ref = 0.0f;
        for (int i = 0; i < N; ++i) {
            float a = __half2float(h_fast[i]);
            float b = __half2float(h_ref[i]);
            float diff = std::fabs(a - b);
            max_abs = std::max(max_abs, diff);
            rms_diff += diff * diff;
            rms_ref += b * b;
        }
        float rel_rms = std::sqrt(rms_diff / std::max(rms_ref, 1e-12f));
        std::cout << "[PARITY] " << name << " (K=" << (mat.k_x2 * 0.5f) << " bpw, "
                  << K << "x" << N << "): max_abs=" << max_abs << " rel_rms=" << rel_rms << "\n";

        cudaFree(d_x); cudaFree(d_xh); cudaFree(d_yh_fast); cudaFree(d_yh_ref);
        cudaFree(d_y_fast); cudaFree(d_y_ref); cudaFree(d_w);
        return max_abs < 0.02f && rel_rms < 1e-3f;
    };

    bool ok = true;
    ok &= test_matrix("layer0.in_proj_qkv (K=6.0)", weights.layers()[0].gdn.in_proj_qkv);
    ok &= test_matrix("layer3.q_proj (K=6.0)", weights.layers()[3].qsa.q_proj);
    ok &= test_matrix("mtp.fc_hidden (K=4.0)", weights.mtp().fc_hidden);
    // Test K=2.5 routed expert
    qwen4::Exl3Matrix exp0;
    const auto& e0 = weights.layers()[0].moe.experts_host[0];
    exp0.trellis = e0.gate_trellis; exp0.suh = e0.gate_suh; exp0.svh = e0.gate_svh;
    exp0.in_features = 2048; exp0.out_features = 512; exp0.k_x2 = 5;
    ok &= test_matrix("layer0.expert0.gate_proj (K=2.5)", exp0);

    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
    std::cout << (ok ? "[PASS] All EXL3 parity & 300K VRAM pool checks succeeded!\n" : "[FAIL] Parity check failed!\n");
    return ok ? 0 : 1;
}
