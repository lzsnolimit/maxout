// lib_cublaslt.cu - library-level second method for the narrow types: cuBLASLt matmul.
//   lt_bf16_m<M>_k<K> : BF16 x BF16 -> BF16                       (always)
//   lt_fp8_m<M>_k<K>  : E4M3 x E4M3 -> BF16, tensor-wide scale 1  (always; needs the "TN" form)
//   lt_fp4_m<M>_k<K>  : E2M1 x E2M1 -> BF16, block scale UE4M3 per 16 values = NVFP4
//                       (only with -DCUBLASLT_FP4: the types exist in newer cuBLAS only)
// D[M, N] = transpose(A[K, M]) * B[K, N], N = K, column-major.
// Formula (README "cublaslt"): FLOP = 2 * M * N * K per call; TFLOPS = FLOP / seconds / 1e12.
// A case that the library refuses prints result "unsupported_<case>" with the status code; the
// other cases still run. M = 1 and M = 8 are not run: the narrow-type kernels need dimensions
// that keep 16-byte alignment (cuBLAS manual, "Narrow Precision Data Types Usage").
// Source of the API names: cuBLAS manual read 2026-12-09. Not compiled on the author's machine.
#define PROBE_NAME "cublaslt"
#include "probe_common.h"

#include <cublasLt.h>

struct Case {
    const char* name;
    cudaDataType_t in_type;
    int elem_bits;   // bits of one A or B element
    int block_scale; // 0 = none / tensor-wide default, 1 = UE4M3 per 16 values (FP4)
};

static bool lt_ok(cublasStatus_t s, const char* what, const std::string& label) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    J j("unsupported_" + label);
    j.t("step", what).i("cublas_status", static_cast<long long>(s));
    j.emit();
    return false;
}

static void run_case(Ctx& c, cublasLtHandle_t lt, const Case& cs, int M, int K, void* ws, size_t ws_bytes,
                     int reps, double* best) {
    const int N = K;
    char label[96];
    std::snprintf(label, sizeof label, "%s_m%d_k%d", cs.name, M, K);
    const size_t a_bytes = static_cast<size_t>(K) * M * cs.elem_bits / 8;
    const size_t b_bytes = static_cast<size_t>(K) * N * cs.elem_bits / 8;
    const size_t d_bytes = static_cast<size_t>(M) * N * 2;  // BF16 output
    // scale tiles: 128 (M or N) x 64 (K) values of the matrix share one 512-byte tile; full tiles
    const size_t sa_bytes = (static_cast<size_t>(M + 127) / 128) * (static_cast<size_t>(K + 63) / 64) * 512;
    const size_t sb_bytes = (static_cast<size_t>(N + 127) / 128) * (static_cast<size_t>(K + 63) / 64) * 512;
    unsigned char *dA = nullptr, *dB = nullptr, *dD = nullptr, *dSA = nullptr, *dSB = nullptr;
    dmalloc(&dA, a_bytes);
    dmalloc(&dB, b_bytes);
    dmalloc(&dD, d_bytes);
    dmalloc(&dSA, sa_bytes);
    dmalloc(&dSB, sb_bytes);
    // operand bytes: BF16 0x3C3C (about 0.0115), E4M3 0x2A (about 0.31), E2M1 nibbles 0x2 / 0xA (1.0 / -1.0)
    CK(cudaMemset(dA, cs.elem_bits == 16 ? 0x3C : (cs.elem_bits == 8 ? 0x2A : 0xA2), a_bytes));
    CK(cudaMemset(dB, cs.elem_bits == 16 ? 0x3C : (cs.elem_bits == 8 ? 0x2A : 0x12), b_bytes));
    CK(cudaMemset(dSA, 0x38, sa_bytes));  // UE4M3 1.0
    CK(cudaMemset(dSB, 0x38, sb_bytes));

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, ld = nullptr;
    bool ok = lt_ok(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc_create", label);
    const cublasOperation_t ta = CUBLAS_OP_T;
    ok = ok && lt_ok(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta), "transa", label);
    ok = ok && lt_ok(cublasLtMatrixLayoutCreate(&la, cs.in_type, K, M, K), "layout_a", label);
    ok = ok && lt_ok(cublasLtMatrixLayoutCreate(&lb, cs.in_type, K, N, K), "layout_b", label);
    ok = ok && lt_ok(cublasLtMatrixLayoutCreate(&ld, CUDA_R_16BF, M, N, M), "layout_d", label);
#ifdef CUBLASLT_FP4
    if (ok && cs.block_scale) {
        const cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        const void* pa = dSA;
        const void* pb = dSB;
        ok = ok && lt_ok(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof mode), "a_scale_mode", label);
        ok = ok && lt_ok(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof mode), "b_scale_mode", label);
        ok = ok && lt_ok(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa, sizeof pa), "a_scale_ptr", label);
        ok = ok && lt_ok(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb, sizeof pb), "b_scale_ptr", label);
    }
#endif
    const float alpha = 1.0f, beta = 0.0f;
    auto call = [&]() -> cublasStatus_t {
        return cublasLtMatmul(lt, op, &alpha, dA, la, dB, lb, &beta, dD, ld, dD, ld, nullptr, ws, ws_bytes, c.stream);
    };
    ok = ok && lt_ok(call(), "matmul", label);
    if (ok) {
        CK(cudaStreamSynchronize(c.stream));
        // "inner" calls in one timed repeat, so that a repeat is about 20 ms
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0, c.stream));
        call();
        CK(cudaEventRecord(e1, c.stream));
        CK(cudaEventSynchronize(e1));
        float one_ms = 0.f;
        CK(cudaEventElapsedTime(&one_ms, e0, e1));
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
        const int inner = static_cast<int>(std::max(1.0, std::min(20000.0, 20.0 / std::max(1e-4, static_cast<double>(one_ms)))));
        Meas m = measure(c, reps, [&] { for (int i = 0; i < inner; ++i) call(); });
        const double flop = 2.0 * M * static_cast<double>(N) * K * inner;
        const Stat tf = rate_stat(m, flop, 1e-12);
        J j(label);
        j.i("m", M).i("n", N).i("k", K).i("inner", inner).n("flop_per_rep", flop)
            .n("ms_per_call", m.t.med / inner).stat(tf, "TFLOPS");
        add_meas(j, m);
        j.emit();
        if (tf.med > *best) *best = tf.med;
    }
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (ld) cublasLtMatrixLayoutDestroy(ld);
    if (op) cublasLtMatmulDescDestroy(op);
    CK(cudaFree(dA));
    CK(cudaFree(dB));
    CK(cudaFree(dD));
    CK(cudaFree(dSA));
    CK(cudaFree(dSB));
}

int main() {
    Ctx c = ctx_init();
    const int reps = static_cast<int>(env_i("PROBE_REPS", 7));
    cublasLtHandle_t lt = nullptr;
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
        J("error").t("msg", "cublasLtCreate failed").emit();
        return 2;
    }
    const size_t ws_bytes = 256ULL << 20;
    void* ws = nullptr;
    dmalloc(&ws, ws_bytes);
    const Case cases[] = {
        {"lt_bf16", CUDA_R_16BF, 16, 0},
        {"lt_fp8", CUDA_R_8F_E4M3, 8, 0},
#ifdef CUBLASLT_FP4
        {"lt_fp4", CUDA_R_4F_E2M1, 4, 1},
#endif
    };
    const int ms[] = {16, 64, 128, 1024, 8192};
    const int ks[] = {2048, 4096, 8192};
    for (const Case& cs : cases) {
        double best = 0.0;
        for (int K : ks) {
            for (int M : ms) run_case(c, lt, cs, M, K, ws, ws_bytes, reps, &best);
        }
        J j(std::string("peak_") + cs.name);
        j.n("tflops_median_best", best).t("unit", "TFLOPS");
        j.emit();
    }
#ifndef CUBLASLT_FP4
    J("lt_fp4_not_built").t("msg", "built without -DCUBLASLT_FP4: this cuBLAS has no FP4 types, or the FP4 build failed").emit();
#endif
    CK(cudaFree(ws));
    cublasLtDestroy(lt);
    return 0;
}
