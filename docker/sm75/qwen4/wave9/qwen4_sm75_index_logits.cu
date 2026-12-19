// SPDX-License-Identifier: Apache-2.0
// SM75 QSA prefill for vLLM 2080 Ti Definitive Edition (github.com/weicj).
// Based on upstream vLLM's Qwen4 NVIDIA indexer.
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>

namespace {
// Q and K are packed FP16 matrices with 128 columns. Each consecutive group
// of four Q rows belongs to one token. Output row stride ld includes padding.
__device__ __forceinline__ void frag4(const uint4* ptr, unsigned (&x)[4]) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(addr));
}

__device__ __forceinline__ void fma4(float (&c)[4], unsigned a, unsigned b, unsigned d) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a), "r"(b), "r"(d));
}
__device__ __forceinline__ float half_relu(float x) {
    float y;
    asm ("{.reg .f16 h; cvt.rn.f16.f32 h,%1; cvt.f32.f16 %0,h;}" : "=f"(y) : "f"(x));
    return y<0.f ? 0.f : y;
}

__global__ __launch_bounds__(256, 2) void qsa_mma(
    const uint4* __restrict__ query,
    const uint4* __restrict__ keys,
    float* __restrict__ logits,
    int rows, int n, int ld
) {
    // Each CTA computes 128 keys by 128 query heads (32 rows). Stage 16
    // FP16 features at a time, alternating two shared memory buffers.
    __shared__ uint4 sm[2][2][256];
    int t = threadIdx.x;
    int x = t >> 1;
    int d = t & 1;
    int q0 = 128*blockIdx.x;
    int k0 = 128*blockIdx.y;
    int gq = q0 + x;
    int gk = k0 + x;
    int iq = gq * 16 + d;
    int ik = gk * 16 + d;
    uint4 zero = {0u,0u,0u,0u};
    uint4 q = (gq < 4*rows) ? query[iq] : zero;
    uint4 k = (gk < n) ? keys[ik] : zero;
    // XOR one 16-byte sector every four rows to avoid ldmatrix bank conflicts.
    int dst = t ^ ((t >> 3)&1);
    int lane = t & 31;
    int warp = t >> 5;
    int kb = 32*(warp & 3);
    int qb = 64*(warp >> 2);
    int src = 2*(lane % 16) + ((lane>>4)^((lane>>2)&1));
    float acc[2][8][4] = {};
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        sm[step&1][0][dst] = k;
        sm[step&1][1][dst] = q;
        if (step < 7) {
            q = gq < 4*rows ? query[iq + 2*(step+1)] : zero;
            k = gk < n ? keys[ik + 2*(step+1)] : zero;
        }
        __syncthreads();
        unsigned a[2][4], b[4][4];
        #pragma unroll
        for (int i=0; i<2; ++i)
            frag4(&sm[step&1][0][2*kb + 32*i + src], a[i]);
        #pragma unroll
        for (int j=0; j<4; ++j)
            frag4(&sm[step&1][1][2*qb + 32*j + src], b[j]);
        #pragma unroll
        for (int u=0; u<2; ++u) {
            #pragma unroll
            for (int j=0; j<8; ++j) {
                #pragma unroll
                for (int i=0; i<2; ++i) {
                    fma4(acc[i][j],a[i][2*u],a[i][2*u+1],b[j/2][2*u+j%2]);
                }
            }
        }
    }
    #pragma unroll
    for (int j=0; j<8; ++j) {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            // Round to half before ReLU. Adjacent lanes hold two heads each.
            // Accumulate all four in FP32 in physical head order.
            float v0 = half_relu(acc[i/2][j][2*(i%2)]);
            float v1 = half_relu(acc[i/2][j][2*(i%2)+1]);
            float v2 = __shfl_xor_sync(0xffffffffu, v0, 1);
            float v3 = __shfl_xor_sync(0xffffffffu, v1, 1);
            int col = k0 + kb + (lane>>2) + i*8;
            int row = (q0 + qb)/4 + ((lane>>1)&1) + j*2;
            if ((lane & 1)==0 && row < rows && col < n)
                logits[row*ld + col] = ((v0 + v1) + v2) + v3;
        }
    }
}

void index_logits(at::Tensor q, at::Tensor k, at::Tensor out) {
    const int64_t rows = q.size(0);
    const int64_t n = k.size(0);
    const int64_t ld = out.size(1);
    TORCH_CHECK(rows > 0 && rows <= 960 && n > 0 && n <= ld && ld <= 262144);
    TORCH_CHECK(q.sizes() == at::IntArrayRef({rows, 4, 128}) &&
                k.sizes() == at::IntArrayRef({n, 128}) &&
                out.sizes() == at::IntArrayRef({rows, ld}));
    for (const auto& t : {q, k}) {
        TORCH_CHECK(t.is_cuda() && t.device() == q.device() &&
                    t.scalar_type() == at::kHalf && t.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0);
    }
    TORCH_CHECK(out.device() == q.device() && out.scalar_type() == at::kFloat &&
                out.is_contiguous());
    const c10::cuda::CUDAGuard guard(q.device());
    const auto stream = c10::cuda::getCurrentCUDAStream();
    qsa_mma<<<dim3((rows + 31) / 32, (n + 127) / 128), 256, 0, stream>>>(
        static_cast<const uint4*>(q.data_ptr()), static_cast<const uint4*>(k.data_ptr()),
        out.data_ptr<float>(), rows, n, ld);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("index_logits", &index_logits); }
