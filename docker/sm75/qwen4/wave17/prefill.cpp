// SPDX-License-Identifier: Apache-2.0
// vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
#include <cublas_v2.h>
#include <cuda_fp16.h>
extern "C" int prefill_mm(cublasHandle_t handle, const __half* x,
                          const __half* w, __half* y, int m, int n, int k) {
    const __half one = __float2half(1.0f);
    const __half zero = __float2half(0.0f);
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one,
                        w, CUDA_R_16F, k, x, CUDA_R_16F, k, &zero,
                        y, CUDA_R_16F, n, CUBLAS_COMPUTE_16F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
