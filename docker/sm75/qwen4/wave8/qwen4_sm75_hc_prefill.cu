// SPDX-License-Identifier: Apache-2.0
// SM75 HC prefill for vLLM 2080 Ti Definitive Edition (github.com/weicj).
// Reproduces the gated mean in upstream vLLM's Qwen4 NVIDIA ops/hc.py.
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_fp16.h>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/kernel/default_gemm.h>

namespace {
using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using cutlass::gemm::GemmShape;

// Match Triton's tl.sigmoid(fp32), including the division rounding mode.
__device__ __forceinline__ float hc_sigmoid(float x) {
  float e, result;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * x));
  asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(1.f), "f"(1.f + e));
  return result;
}

// One 128 x 128 CTA, four 64 x 64 warps. A warp holds all four gates
// for 16 adjacent hidden features and never writes its projection to HBM.
using Mma = cutlass::gemm::threadblock::DefaultMma<
    H, Row, 8, H, Col, 8, float, Row, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75, GemmShape<128, 128, 32>, GemmShape<64, 64, 32>,
    GemmShape<16, 8, 8>, 2, cutlass::arch::OpMultiplyAdd>::ThreadblockMma;

__global__ void hc_prefill(H* lr, H* packed_w, const half* xn, half* out,
                           int rows) {
  __shared__ Mma::SharedStorage shared;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int row_base = blockIdx.x * 128, col_base = blockIdx.y * 128;
  Mma::IteratorA::Params pa(Row(256));
  Mma::IteratorB::Params pb(Col(256));
  Mma::IteratorA a(pa, lr, {rows, 256}, threadIdx.x, {row_base, 0});
  Mma::IteratorB b(pb, packed_w, {256, 8192}, threadIdx.x, {0, col_base});
  Mma mma(shared, threadIdx.x, warp, lane);
  Mma::FragmentC d;
  d.clear();
  mma(256 / 32, d, a, b, d);

  // SM75 m16n8k8 maps each lane to two adjacent columns and two rows
  // eight apart. Paired N tiles hold consecutive half2s after packing.
  const int row = row_base + (warp % 2) * 64 + lane / 4;
  const int col = col_base / 4 + (warp / 2) * 16 + (lane % 4) * 4;
#pragma unroll
  for (int tile = 0; tile < 4; ++tile) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = row + tile * 16 + h * 8;
      if (r >= rows) continue;
      float values[4] = {};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint2 x = *reinterpret_cast<const uint2*>(xn + r * 8192 + s * 2048 + col);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int k = (tile + (s * 2 + j / 2) * 4) * 4 + 2 * h + j % 2;
          // F.linear rounds its output to FP16 before hc_gate_mix.
          const float gate = float(H(d[k]));
          const float input = __half2float(reinterpret_cast<const half*>(&x)[j]);
          values[j] = fmaf(hc_sigmoid(gate), input, values[j]);
        }
      }
      uint2 v;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        reinterpret_cast<half*>(&v)[j] = __float2half_rn(values[j] * .25f);
      }
      *reinterpret_cast<uint2*>(out + r * 2048 + col) = v;
    }
  }
}

at::Tensor up_gate_mix(at::Tensor lr, at::Tensor xn, at::Tensor packed_w) {
  const int64_t m = lr.size(0);
  TORCH_CHECK((m == 4032 || m == 2016) && lr.sizes() == at::IntArrayRef({m, 256}) &&
              xn.sizes() == at::IntArrayRef({m, 8192}) &&
              packed_w.sizes() == at::IntArrayRef({8192, 256}));
  for (const auto& t : {lr, xn, packed_w}) {
    TORCH_CHECK(t.is_cuda() && t.device() == lr.device() &&
                t.scalar_type() == at::kHalf && t.is_contiguous() &&
                reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0);
  }
  const c10::cuda::CUDAGuard guard(lr.device());
  auto out = lr.new_empty({m, 2048});
  const auto stream = c10::cuda::getCurrentCUDAStream();
  hc_prefill<<<dim3((m + 127) / 128, 8192 / 128), 128, 0, stream>>>(
      static_cast<H*>(lr.data_ptr()), static_cast<H*>(packed_w.data_ptr()),
      static_cast<const half*>(xn.data_ptr()), static_cast<half*>(out.data_ptr()), m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("up_gate_mix", &up_gate_mix); }
