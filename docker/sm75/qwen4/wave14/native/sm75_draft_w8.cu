// SPDX-License-Identifier: Apache-2.0
// Adapted from HHD-Qixuan/H-vLLM 1738137340acbbde22f33fd0d8250018a37c8781,
// docker/sm75/qwen4/sm75_draft_quant.cu (W8 GEMM + inline Top16).
// For vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
// Specialized for seven FP16 draft states, TP2 and 73,728 local rows per card.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cstdint>

namespace {
constexpr int M = 7, K = 2048, N = 73728;
__device__ __forceinline__ void mma_fp16_1688(
    float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void dequant_w8_u32_to_2h2(
    uint32_t q4, uint32_t& h0_out, uint32_t& h1_out) {
  const __half2 c1152 = __halves2half2(__ushort_as_half(0x6480u), __ushort_as_half(0x6480u));
  const uint32_t raw0 = __byte_perm(q4, 0x00006464u, 0x5140u);
  const uint32_t raw1 = __byte_perm(q4, 0x00006464u, 0x5342u);
  const __half2 d0 = __hsub2(*reinterpret_cast<const __half2*>(&raw0), c1152);
  const __half2 d1 = __hsub2(*reinterpret_cast<const __half2*>(&raw1), c1152);
  h0_out = *reinterpret_cast<const uint32_t*>(&d0);
  h1_out = *reinterpret_cast<const uint32_t*>(&d1);
}

__device__ __forceinline__ bool val_pos_better(float va, int32_t pa, float vb, int32_t pb) {
  if (va != vb) return va > vb;
  return pa < pb;
}

// Warp-parallel insert of up to 16 new candidates (in lanes 0..15) into a 16-entry top-k
// held in lanes 0..15 (`top_v`, `top_i`, sorted descending with `top_v` at lane 15 = min).
__device__ __forceinline__ void warp_merge_top16(
    float& top_v, int32_t& top_i, float cand_v, int32_t cand_i, int lane) {
  const float thresh = __shfl_sync(0xffffffffu, top_v, 15);
  const uint32_t hit_mask = __ballot_sync(0xffffffffu, (lane < 16) && (cand_v >= thresh));
  if (hit_mask == 0u) return;

  // Combine lanes 0..15 (current top-16) and lanes 16..31 (new 16 candidates) -> 32-lane bitonic sort!
  const float mv = __shfl_sync(0xffffffffu, cand_v, lane & 15);
  const int32_t mi = __shfl_sync(0xffffffffu, cand_i, lane & 15);
  float v = (lane < 16) ? top_v : mv;
  int32_t p = (lane < 16) ? top_i : mi;

  #pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool dir_asc = ((lane & size) != 0);
    #pragma unroll
    for (int stride = size >> 1; stride >= 1; stride >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, stride);
      const int32_t op = __shfl_xor_sync(0xffffffffu, p, stride);
      const bool is_hi = ((lane & stride) != 0);
      const bool ob = val_pos_better(ov, op, v, p);
      const bool want_better = (is_hi == dir_asc);
      if (want_better ? ob : !ob) {
        v = ov;
        p = op;
      }
    }
  }
  if (lane < 16) {
    top_v = v;
    top_i = p;
  }
}

// Keep scores in registers until each CTA has reduced its rows to 16 per token.
__global__ void __launch_bounds__(128) local_top16(
    const __half* __restrict__ x, const uint4* __restrict__ packed,
    const float* __restrict__ scales, float* __restrict__ cta_vals,
    int32_t* __restrict__ cta_pos) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  __shared__ float batch[4][8][16];
  float best[2] = {-FLT_MAX, -FLT_MAX};
  int32_t ids[2] = {INT32_MAX, INT32_MAX};

  // All four warps contribute scores for the same seven tokens. Pad one
  // column of the 16x8 MMA by reusing the final hidden state.
  const __half* xp = x + min(g, M - 1) * K + 2 * t;
  static_assert(N % 64 == 0);
  for (int base = blockIdx.x * 64; base < N; base += gridDim.x * 64) {
    const int row = base + warp * 16;
    const uint4* tile = packed + (row / 16) * K + lane;
    uint4 cur = __ldcs(tile);
    float acc[4]{};
    for (int k = 0; k < K; k += 32) {
      uint4 next{};
      if (k + 32 < K) next = __ldcs(tile + k + 32);
      uint32_t a[4], b[4];
      dequant_w8_u32_to_2h2(cur.x, a[0], a[1]);
      dequant_w8_u32_to_2h2(cur.y, a[2], a[3]);
      dequant_w8_u32_to_2h2(cur.z, b[0], b[1]);
      dequant_w8_u32_to_2h2(cur.w, b[2], b[3]);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const auto* h = reinterpret_cast<const uint32_t*>(xp + k + i * 8);
        mma_fp16_1688(acc, a[i], b[i], __ldg(h));
      }
      cur = next;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      batch[warp][2 * t + i][g] = acc[i] * scales[row + g];
      batch[warp][2 * t + i][g + 8] = acc[i + 2] * scales[row + g + 8];
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int token = warp + 4 * s;
      if (token < M) {
        #pragma unroll
        for (int src = 0; src < 4; ++src) {
          const float v = lane < 16 ? batch[src][token][lane] : -FLT_MAX;
          warp_merge_top16(best[s], ids[s], v, base + src * 16 + lane, lane);
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int token = warp + 4 * s;
    if (token < M && lane < 16) {
      const int idx = (blockIdx.x * M + token) * 16 + lane;
      cta_vals[idx] = best[s];
      cta_pos[idx] = ids[s];
    }
  }
}

__global__ void __launch_bounds__(128) merge_top16(
    const float* __restrict__ cta_vals, const int32_t* __restrict__ cta_pos,
    const int64_t* __restrict__ vocab, float* __restrict__ values,
    int64_t* __restrict__ ids, int blocks) {
  const int token = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float best = -FLT_MAX;
  int32_t id = INT32_MAX;
  for (int cta = warp; cta < blocks; cta += 4) {
    const int off = (cta * M + token) * 16 + lane;
    warp_merge_top16(best, id, lane < 16 ? cta_vals[off] : -FLT_MAX,
                     lane < 16 ? cta_pos[off] : INT32_MAX, lane);
  }
  __shared__ float v[4][16];
  __shared__ int32_t p[4][16];
  if (lane < 16) {
    v[warp][lane] = best;
    p[warp][lane] = id;
  }
  __syncthreads();
  if (warp == 0) {
    for (int i = 1; i < 4; ++i) {
      warp_merge_top16(best, id, lane < 16 ? v[i][lane] : -FLT_MAX,
                       lane < 16 ? p[i][lane] : INT32_MAX, lane);
    }
    if (lane < 16) {
      values[token * 16 + lane] = best;
      ids[token * 16 + lane] = vocab[id == INT32_MAX ? 0 : id];
    }
  }
}

std::tuple<torch::Tensor, torch::Tensor> top16(
    torch::Tensor x, torch::Tensor packed, torch::Tensor scales,
    torch::Tensor vocab, torch::Tensor ws_v, torch::Tensor ws_i) {
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = c10::cuda::getCurrentCUDAStream().stream();
  for (const auto& t : {x, packed, scales, vocab, ws_v, ws_i}) {
    TORCH_CHECK(t.device() == x.device() && t.is_contiguous());
  }
  TORCH_CHECK(x.dim() == 2 && x.size(0) == M && x.size(1) == K);
  TORCH_CHECK(packed.numel() == N * K && scales.numel() == N && vocab.numel() == N);
  const int blocks = ws_v.size(0);
  TORCH_CHECK(blocks >= 4 && blocks <= N / 64 && ws_v.numel() == blocks * M * 16);
  TORCH_CHECK(ws_i.numel() == ws_v.numel());
  auto values = torch::empty({M, 16}, x.options().dtype(torch::kFloat32));
  auto ids = torch::empty({M, 16}, x.options().dtype(torch::kInt64));
  local_top16<<<blocks, 128, 0, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const uint4*>(packed.data_ptr<uint8_t>()),
      scales.data_ptr<float>(), ws_v.data_ptr<float>(), ws_i.data_ptr<int32_t>());
  merge_top16<<<M, 128, 0, stream>>>(
      ws_v.data_ptr<float>(), ws_i.data_ptr<int32_t>(), vocab.data_ptr<int64_t>(),
      values.data_ptr<float>(), ids.data_ptr<int64_t>(), blocks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {values, ids};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("top16", &top16);
}
