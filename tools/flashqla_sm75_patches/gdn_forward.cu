#include <torch/extension.h>

#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_cuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " +
                             cudaGetErrorString(status));
  }
}

__device__ __forceinline__ float subgroup_sum_lane0(float value,
                                                    int width) {
  constexpr unsigned mask = 0xffffffffU;
  for (int offset = width / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(mask, value, offset, width);
  }
  return value;
}

__device__ __forceinline__ float subgroup_broadcast_lane0(float value,
                                                          int width) {
  return __shfl_sync(0xffffffffU, value, 0, width);
}

template <typename scalar_t, typename gate_t, typename state_t, int D, int COLS, int WIDTH>
__global__ void gdn_forward_kernel(const scalar_t* __restrict__ q,
                                   const scalar_t* __restrict__ k,
                                   const scalar_t* __restrict__ v,
                                   const gate_t* __restrict__ gate,
                                   const gate_t* __restrict__ beta,
                                   const state_t* __restrict__ initial_state,
                                   scalar_t* __restrict__ output,
                                   state_t* __restrict__ final_state,
                                   int batch,
                                   int tokens,
                                   int q_heads,
                                   int v_heads,
                                   int64_t q_stride_b,
                                   int64_t q_stride_t,
                                   int64_t q_stride_h,
                                   int64_t q_stride_d,
                                   int64_t k_stride_b,
                                   int64_t k_stride_t,
                                   int64_t k_stride_h,
                                   int64_t k_stride_d,
                                   int64_t v_stride_b,
                                   int64_t v_stride_t,
                                   int64_t v_stride_h,
                                   int64_t v_stride_d,
                                   int64_t gate_stride_b,
                                   int64_t gate_stride_t,
                                   int64_t gate_stride_h,
                                   int64_t beta_stride_b,
                                   int64_t beta_stride_t,
                                   int64_t beta_stride_h,
                                   int64_t state_stride_b,
                                   int64_t state_stride_h,
                                   int64_t state_stride_row,
                                   int64_t state_stride_col,
                                   float scale,
                                   const int32_t* cu_seqlens,
                                   int input_batch) {
  static_assert(D % (COLS * (32 / WIDTH)) == 0);
  constexpr int subgroups_per_warp = 32 / WIDTH;
  constexpr int rows_per_lane = (D + WIDTH - 1) / WIDTH;

  const int hv = blockIdx.x;
  const int b = blockIdx.y;
  const int seq_start = cu_seqlens == nullptr ? 0 : cu_seqlens[b];
  const int seq_end = cu_seqlens == nullptr ? tokens : cu_seqlens[b + 1];
  const int seq_tokens = seq_end - seq_start;
  const int subgroup = threadIdx.x / WIDTH;
  const int lane = threadIdx.x % WIDTH;
  const int group_base =
      (blockIdx.z * blockDim.y + threadIdx.y) * subgroups_per_warp + subgroup;
  const int col_base = group_base * COLS;
  const int hq = hv / (v_heads / q_heads);

  float state_shard[COLS][rows_per_lane];

#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    const int col = col_base + c;
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
      const int row = r * WIDTH + lane;
      float value = 0.0F;
      if (row < D) {
        const auto state_index =
            static_cast<int64_t>(b) * state_stride_b +
            static_cast<int64_t>(hv) * state_stride_h +
            static_cast<int64_t>(col) * state_stride_row +
            static_cast<int64_t>(row) * state_stride_col;
        value = initial_state == nullptr
                    ? 0.0F
                    : static_cast<float>(initial_state[state_index]);
      }
      state_shard[c][r] = value;
    }
  }

  for (int t = 0; t < seq_tokens; ++t) {
    const auto gate_index =
        static_cast<int64_t>(input_batch == 1 ? 0 : b) * gate_stride_b +
        static_cast<int64_t>(seq_start + t) * gate_stride_t +
        static_cast<int64_t>(hv) * gate_stride_h;
    const auto beta_index =
        static_cast<int64_t>(input_batch == 1 ? 0 : b) * beta_stride_b +
        static_cast<int64_t>(seq_start + t) * beta_stride_t +
        static_cast<int64_t>(hv) * beta_stride_h;
    float gate_value = 0.0F;
    float beta_value = 0.0F;
    if (threadIdx.x == 0) {
      gate_value = __expf(static_cast<float>(gate[gate_index]));
      beta_value = static_cast<float>(beta[beta_index]);
    }
    gate_value = __shfl_sync(0xffffffffU, gate_value, 0);
    beta_value = __shfl_sync(0xffffffffU, beta_value, 0);

    float k_reg[rows_per_lane];
    float q_reg[rows_per_lane];
    float kv_partial[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      kv_partial[c] = 0.0F;
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
      const int row = r * WIDTH + lane;
      float q_value = 0.0F;
      float k_value = 0.0F;
      if (row < D) {
        const auto qk_index =
            static_cast<int64_t>(input_batch == 1 ? 0 : b) * q_stride_b +
            static_cast<int64_t>(seq_start + t) * q_stride_t +
            static_cast<int64_t>(hq) * q_stride_h +
            static_cast<int64_t>(row) * q_stride_d;
        const auto kk_index =
            static_cast<int64_t>(input_batch == 1 ? 0 : b) * k_stride_b +
            static_cast<int64_t>(seq_start + t) * k_stride_t +
            static_cast<int64_t>(hq) * k_stride_h +
            static_cast<int64_t>(row) * k_stride_d;
        q_value = static_cast<float>(q[qk_index]);
        k_value = static_cast<float>(k[kk_index]);
      }
      q_reg[r] = q_value;
      k_reg[r] = k_value;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        kv_partial[c] += state_shard[c][r] * k_value;
      }
    }

    float delta[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const float kv_col = subgroup_sum_lane0(kv_partial[c], WIDTH);
      float delta_value = 0.0F;
      if (lane == 0) {
        const auto v_index =
            static_cast<int64_t>(input_batch == 1 ? 0 : b) * v_stride_b +
            static_cast<int64_t>(seq_start + t) * v_stride_t +
            static_cast<int64_t>(hv) * v_stride_h +
            static_cast<int64_t>(col_base + c) * v_stride_d;
        delta_value =
            (static_cast<float>(v[v_index]) - gate_value * kv_col) *
            beta_value;
      }
      delta[c] = subgroup_broadcast_lane0(delta_value, WIDTH);
    }

    float attn_partial[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      attn_partial[c] = 0.0F;
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        const float new_state =
            fmaf(k_reg[r], delta[c], gate_value * state_shard[c][r]);
        state_shard[c][r] = new_state;
        attn_partial[c] += new_state * q_reg[r];
      }
    }

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      attn_partial[c] = subgroup_sum_lane0(attn_partial[c], WIDTH);
    }

    if (lane == 0) {
      const auto out_base =
          (((static_cast<int64_t>(input_batch == 1 ? seq_start : b * tokens) +
             t) * v_heads + hv) * D);
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        output[out_base + col_base + c] =
            static_cast<scalar_t>(attn_partial[c] * scale);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    const int col = col_base + c;
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
      const int row = r * WIDTH + lane;
      if (row < D) {
        const auto state_index =
            static_cast<int64_t>(b) * state_stride_b +
            static_cast<int64_t>(hv) * state_stride_h +
            static_cast<int64_t>(col) * state_stride_row +
            static_cast<int64_t>(row) * state_stride_col;
        final_state[state_index] = static_cast<state_t>(state_shard[c][r]);
      }
    }
  }
}

// Fast SM75 specialized D=128 FP16 GDN prefill kernel:
// - Contiguous 8-half-per-lane layout (row = lane*8 + r) -> single LDG.128 (uint4) for q and k!
// - Full 68-SM occupancy via finer z-grid (COLS=2 or 4, WARPS_PER_BLOCK=2 or 4 -> 128-256 CTAs)
// - Pointer stepping inside loop (zero 64-bit multiplies per token)
// - Vectorized output store and fast __expf
template <int COLS, int WARPS_PER_BLOCK>
__global__ void gdn_forward_kernel_d128_fp16_fast(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    const float* __restrict__ initial_state,
    half* __restrict__ output,
    float* __restrict__ final_state,
    int batch,
    int tokens,
    int q_heads,
    int v_heads,
    int64_t q_stride_b,
    int64_t q_stride_t,
    int64_t q_stride_h,
    int64_t k_stride_b,
    int64_t k_stride_t,
    int64_t k_stride_h,
    int64_t v_stride_b,
    int64_t v_stride_t,
    int64_t v_stride_h,
    int64_t gate_stride_b,
    int64_t gate_stride_t,
    int64_t gate_stride_h,
    int64_t beta_stride_b,
    int64_t beta_stride_t,
    int64_t beta_stride_h,
    int64_t state_stride_b,
    int64_t state_stride_h,
    int64_t state_stride_row,
    int64_t state_stride_col,
    float scale,
    const int32_t* cu_seqlens,
    int input_batch) {
  constexpr int D = 128;
  constexpr int WIDTH = 16;
  constexpr int subgroups_per_warp = 2;
  constexpr int rows_per_lane = 8;

  const int hv = blockIdx.x;
  const int b = blockIdx.y;
  const int seq_start = cu_seqlens == nullptr ? 0 : cu_seqlens[b];
  const int seq_end = cu_seqlens == nullptr ? tokens : cu_seqlens[b + 1];
  const int seq_tokens = seq_end - seq_start;
  const int subgroup = threadIdx.x >> 4;   // 0 or 1
  const int lane = threadIdx.x & 15;       // 0..15
  const int group_base =
      (blockIdx.z * WARPS_PER_BLOCK + threadIdx.y) * subgroups_per_warp + subgroup;
  const int col_base = group_base * COLS;
  const int hq = hv / (v_heads / q_heads);
  const int row_base = lane * rows_per_lane;  // contiguous 8 elements!

  float state_shard[COLS][rows_per_lane];
  const int64_t st_base =
      static_cast<int64_t>(b) * state_stride_b +
      static_cast<int64_t>(hv) * state_stride_h;

  if (initial_state != nullptr) {
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const float* st_row_ptr =
          initial_state + st_base + static_cast<int64_t>(col_base + c) * state_stride_row;
      if (state_stride_col == 1) {
        const float4 s0 = *reinterpret_cast<const float4*>(st_row_ptr + row_base);
        const float4 s1 = *reinterpret_cast<const float4*>(st_row_ptr + row_base + 4);
        state_shard[c][0] = s0.x; state_shard[c][1] = s0.y;
        state_shard[c][2] = s0.z; state_shard[c][3] = s0.w;
        state_shard[c][4] = s1.x; state_shard[c][5] = s1.y;
        state_shard[c][6] = s1.z; state_shard[c][7] = s1.w;
      } else {
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
          state_shard[c][r] = st_row_ptr[static_cast<int64_t>(row_base + r) * state_stride_col];
        }
      }
    }
  } else {
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
#pragma unroll
      for (int r = 0; r < rows_per_lane; ++r) {
        state_shard[c][r] = 0.0F;
      }
    }
  }

  const int in_b = (input_batch == 1 ? 0 : b);
  const half* q_ptr = q + static_cast<int64_t>(in_b) * q_stride_b +
                      static_cast<int64_t>(seq_start) * q_stride_t +
                      static_cast<int64_t>(hq) * q_stride_h + row_base;
  const half* k_ptr = k + static_cast<int64_t>(in_b) * k_stride_b +
                      static_cast<int64_t>(seq_start) * k_stride_t +
                      static_cast<int64_t>(hq) * k_stride_h + row_base;
  const half* v_ptr = v + static_cast<int64_t>(in_b) * v_stride_b +
                      static_cast<int64_t>(seq_start) * v_stride_t +
                      static_cast<int64_t>(hv) * v_stride_h + col_base;
  const float* gate_ptr = gate + static_cast<int64_t>(in_b) * gate_stride_b +
                          static_cast<int64_t>(seq_start) * gate_stride_t +
                          static_cast<int64_t>(hv) * gate_stride_h;
  const float* beta_ptr = beta + static_cast<int64_t>(in_b) * beta_stride_b +
                          static_cast<int64_t>(seq_start) * beta_stride_t +
                          static_cast<int64_t>(hv) * beta_stride_h;
  const int64_t out_t_stride = static_cast<int64_t>(v_heads) * D;
  half* out_ptr = output +
                  (static_cast<int64_t>(input_batch == 1 ? seq_start : b * tokens) * v_heads + hv) * D +
                  col_base;

  // TP2 Qwen4 on SM75: keep the next token in registers while updating
  // the current state. Lanes reading the same scalar use the warp broadcast
  // of the global load. Neither dot-product nor reduction order changes.
  constexpr bool prefetch = COLS == 2 && WARPS_PER_BLOCK == 2;
  uint4 q_next{}, k_next{};
  float gate_next = 0.0F, beta_next = 0.0F;
  half v_next[COLS];
  auto stage = [&](int offset) {
    q_next = *reinterpret_cast<const uint4*>(q_ptr + offset * q_stride_t);
    k_next = *reinterpret_cast<const uint4*>(k_ptr + offset * k_stride_t);
    gate_next = gate_ptr[offset * gate_stride_t];
    beta_next = beta_ptr[offset * beta_stride_t];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      v_next[c] = v_ptr[offset * v_stride_t + c];
    }
  };
  if (prefetch && seq_tokens > 0) stage(0);

  for (int t = 0; t < seq_tokens; ++t) {
    float gate_value = 0.0F;
    float beta_value = 0.0F;
    float v_vals[COLS];
    uint4 q_raw, k_raw;
    if constexpr (prefetch) {
      q_raw = q_next;
      k_raw = k_next;
      gate_value = __expf(gate_next);
      beta_value = beta_next;
#pragma unroll
      for (int c = 0; c < COLS; ++c) v_vals[c] = __half2float(v_next[c]);
      if (t + 1 < seq_tokens) stage(1);
    } else {
      if (threadIdx.x == 0) {
        gate_value = __expf(*gate_ptr);
        beta_value = *beta_ptr;
      }
      gate_value = __shfl_sync(0xffffffffU, gate_value, 0);
      beta_value = __shfl_sync(0xffffffffU, beta_value, 0);
      q_raw = *reinterpret_cast<const uint4*>(q_ptr);
      k_raw = *reinterpret_cast<const uint4*>(k_ptr);
    }
    const half2* q_h2 = reinterpret_cast<const half2*>(&q_raw);
    const half2* k_h2 = reinterpret_cast<const half2*>(&k_raw);

    float q_reg[8];
    float k_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 qf = __half22float2(q_h2[i]);
      const float2 kf = __half22float2(k_h2[i]);
      q_reg[2 * i] = qf.x;
      q_reg[2 * i + 1] = qf.y;
      k_reg[2 * i] = kf.x;
      k_reg[2 * i + 1] = kf.y;
    }

    float kv_partial[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      float acc = state_shard[c][0] * k_reg[0];
      acc = fmaf(state_shard[c][1], k_reg[1], acc);
      acc = fmaf(state_shard[c][2], k_reg[2], acc);
      acc = fmaf(state_shard[c][3], k_reg[3], acc);
      acc = fmaf(state_shard[c][4], k_reg[4], acc);
      acc = fmaf(state_shard[c][5], k_reg[5], acc);
      acc = fmaf(state_shard[c][6], k_reg[6], acc);
      acc = fmaf(state_shard[c][7], k_reg[7], acc);
      kv_partial[c] = acc;
    }

    if (!prefetch && lane == 0) {
      if constexpr (COLS == 4) {
        const uint2 v_raw = *reinterpret_cast<const uint2*>(v_ptr);
        const half2* vh2 = reinterpret_cast<const half2*>(&v_raw);
        float2 vf0 = __half22float2(vh2[0]);
        float2 vf1 = __half22float2(vh2[1]);
        v_vals[0] = vf0.x; v_vals[1] = vf0.y;
        v_vals[2] = vf1.x; v_vals[3] = vf1.y;
      } else if constexpr (COLS == 2) {
        const half2 vh2 = *reinterpret_cast<const half2*>(v_ptr);
        float2 vf = __half22float2(vh2);
        v_vals[0] = vf.x; v_vals[1] = vf.y;
      } else {
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
          v_vals[c] = __half2float(v_ptr[c]);
        }
      }
    }

    float delta[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const float kv_col = subgroup_sum_lane0(kv_partial[c], WIDTH);
      float dv = (lane == 0) ? ((v_vals[c] - gate_value * kv_col) * beta_value) : 0.0F;
      delta[c] = subgroup_broadcast_lane0(dv, WIDTH);
    }

    float attn_partial[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      float dc = delta[c];
      float s0 = fmaf(k_reg[0], dc, gate_value * state_shard[c][0]);
      float s1 = fmaf(k_reg[1], dc, gate_value * state_shard[c][1]);
      float s2 = fmaf(k_reg[2], dc, gate_value * state_shard[c][2]);
      float s3 = fmaf(k_reg[3], dc, gate_value * state_shard[c][3]);
      float s4 = fmaf(k_reg[4], dc, gate_value * state_shard[c][4]);
      float s5 = fmaf(k_reg[5], dc, gate_value * state_shard[c][5]);
      float s6 = fmaf(k_reg[6], dc, gate_value * state_shard[c][6]);
      float s7 = fmaf(k_reg[7], dc, gate_value * state_shard[c][7]);
      state_shard[c][0] = s0; state_shard[c][1] = s1;
      state_shard[c][2] = s2; state_shard[c][3] = s3;
      state_shard[c][4] = s4; state_shard[c][5] = s5;
      state_shard[c][6] = s6; state_shard[c][7] = s7;
      float o = s0 * q_reg[0];
      o = fmaf(s1, q_reg[1], o);
      o = fmaf(s2, q_reg[2], o);
      o = fmaf(s3, q_reg[3], o);
      o = fmaf(s4, q_reg[4], o);
      o = fmaf(s5, q_reg[5], o);
      o = fmaf(s6, q_reg[6], o);
      o = fmaf(s7, q_reg[7], o);
      attn_partial[c] = subgroup_sum_lane0(o, WIDTH);
    }

    if (lane == 0) {
      if constexpr (COLS == 4) {
        half2 o0 = __float22half2_rn(make_float2(attn_partial[0] * scale, attn_partial[1] * scale));
        half2 o1 = __float22half2_rn(make_float2(attn_partial[2] * scale, attn_partial[3] * scale));
        uint2 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&o0);
        packed.y = *reinterpret_cast<uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(out_ptr) = packed;
      } else if constexpr (COLS == 2) {
        half2 o0 = __float22half2_rn(make_float2(attn_partial[0] * scale, attn_partial[1] * scale));
        *reinterpret_cast<half2*>(out_ptr) = o0;
      } else {
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
          out_ptr[c] = __float2half(attn_partial[c] * scale);
        }
      }
    }

    q_ptr += q_stride_t;
    k_ptr += k_stride_t;
    v_ptr += v_stride_t;
    gate_ptr += gate_stride_t;
    beta_ptr += beta_stride_t;
    out_ptr += out_t_stride;
  }

#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    float* st_row_ptr =
        final_state + st_base + static_cast<int64_t>(col_base + c) * state_stride_row;
    if (state_stride_col == 1) {
      *reinterpret_cast<float4*>(st_row_ptr + row_base) =
          make_float4(state_shard[c][0], state_shard[c][1], state_shard[c][2], state_shard[c][3]);
      *reinterpret_cast<float4*>(st_row_ptr + row_base + 4) =
          make_float4(state_shard[c][4], state_shard[c][5], state_shard[c][6], state_shard[c][7]);
    } else {
#pragma unroll
      for (int r = 0; r < rows_per_lane; ++r) {
        st_row_ptr[static_cast<int64_t>(row_base + r) * state_stride_col] = state_shard[c][r];
      }
    }
  }
}


template <typename scalar_t, typename gate_t, typename state_t, int D>
void launch_gdn_forward(const scalar_t* q,
                        const scalar_t* k,
                        const scalar_t* v,
                        const gate_t* gate,
                        const gate_t* beta,
                        const state_t* initial_state,
                        scalar_t* output,
                        state_t* final_state,
                        int batch,
                        int tokens,
                        int q_heads,
                        int v_heads,
                        const torch::Tensor& q_tensor,
                        const torch::Tensor& k_tensor,
                        const torch::Tensor& v_tensor,
                        const torch::Tensor& gate_tensor,
                        const torch::Tensor& beta_tensor,
                        const torch::Tensor& final_state_tensor,
                        float scale,
                        cudaStream_t stream,
                        const int32_t* cu_seqlens = nullptr,
                        int input_batch = -1) {
  if constexpr (D == 128 &&
                std::is_same_v<scalar_t, at::Half> &&
                std::is_same_v<gate_t, float> &&
                std::is_same_v<state_t, float>) {
    const bool aligned_16b =
        q_tensor.stride(3) == 1 && k_tensor.stride(3) == 1 && v_tensor.stride(3) == 1 &&
        ((reinterpret_cast<uintptr_t>(q) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(k) & 15) == 0) &&
        ((q_tensor.stride(1) & 7) == 0) && ((q_tensor.stride(2) & 7) == 0) &&
        ((k_tensor.stride(1) & 7) == 0) && ((k_tensor.stride(2) & 7) == 0);
    if (aligned_16b) {
#ifdef SM75_GDN_PREFETCH
      int major, minor;
      const int device = q_tensor.get_device();
      check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device),
                 "GDN device capability major");
      check_cuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device),
                 "GDN device capability minor");
      const bool prefetch = major == 7 && minor == 5 &&
          q_heads == 8 && v_heads == 16 &&
          q_tensor.is_contiguous() && k_tensor.is_contiguous() &&
          v_tensor.is_contiguous() && ((reinterpret_cast<uintptr_t>(v) & 3) == 0);
#else
      constexpr bool prefetch = false;
#endif
      // Two subgroups per warp. Both layouts cover eight columns per CTA.
      const dim3 fast_block(32, prefetch ? 2 : 4);
      const dim3 fast_grid(v_heads, batch, D / 8);
      const auto kernel = prefetch ? gdn_forward_kernel_d128_fp16_fast<2, 2>
                                   : gdn_forward_kernel_d128_fp16_fast<1, 4>;
      kernel<<<fast_grid, fast_block, 0, stream>>>(
              reinterpret_cast<const half*>(q),
              reinterpret_cast<const half*>(k),
              reinterpret_cast<const half*>(v),
              gate,
              beta,
              initial_state,
              reinterpret_cast<half*>(output),
              final_state,
              batch,
              tokens,
              q_heads,
              v_heads,
              q_tensor.stride(0),
              q_tensor.stride(1),
              q_tensor.stride(2),
              k_tensor.stride(0),
              k_tensor.stride(1),
              k_tensor.stride(2),
              v_tensor.stride(0),
              v_tensor.stride(1),
              v_tensor.stride(2),
              gate_tensor.stride(0),
              gate_tensor.stride(1),
              gate_tensor.stride(2),
              beta_tensor.stride(0),
              beta_tensor.stride(1),
              beta_tensor.stride(2),
              final_state_tensor.stride(0),
              final_state_tensor.stride(1),
              final_state_tensor.stride(2),
              final_state_tensor.stride(3),
              scale,
              cu_seqlens,
              input_batch < 0 ? batch : input_batch);
      return;
    }
  }
  constexpr int cols = D == 128 ? 4 : 1;
  constexpr int width = D == 128 ? 16 : 32;
  constexpr int groups_per_warp = 32 / width;
  constexpr int column_groups_per_block = 8;
  const dim3 block(32, column_groups_per_block);
  const int groups = D / cols;
  const int z = (groups + column_groups_per_block * groups_per_warp - 1) /
                (column_groups_per_block * groups_per_warp);
  const dim3 grid(v_heads, batch, z);
  gdn_forward_kernel<scalar_t, gate_t, state_t, D, cols, width>
      <<<grid, block, 0, stream>>>(q,
                                   k,
                                   v,
                                   gate,
                                   beta,
                                   initial_state,
                                   output,
                                   final_state,
                                   batch,
                                   tokens,
                                   q_heads,
                                   v_heads,
                                   q_tensor.stride(0),
                                   q_tensor.stride(1),
                                   q_tensor.stride(2),
                                   q_tensor.stride(3),
                                   k_tensor.stride(0),
                                   k_tensor.stride(1),
                                   k_tensor.stride(2),
                                   k_tensor.stride(3),
                                   v_tensor.stride(0),
                                   v_tensor.stride(1),
                                   v_tensor.stride(2),
                                   v_tensor.stride(3),
                                   gate_tensor.stride(0),
                                   gate_tensor.stride(1),
                                   gate_tensor.stride(2),
                                   beta_tensor.stride(0),
                                   beta_tensor.stride(1),
                                   beta_tensor.stride(2),
                                   final_state_tensor.stride(0),
                                   final_state_tensor.stride(1),
                                   final_state_tensor.stride(2),
                                   final_state_tensor.stride(3),
                                   scale,
                                   cu_seqlens,
                                   input_batch < 0 ? batch : input_batch);
}

void validate_tensor(const torch::Tensor& tensor,
                     const char* name,
                     int64_t dims) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kFloat32 ||
                  tensor.scalar_type() == torch::kFloat16,
              name,
              " must be float16 or float32");
  TORCH_CHECK(tensor.dim() == dims, name, " has wrong rank");
}

}  // namespace

std::vector<torch::Tensor> gdn_forward_impl(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor gate,
    torch::Tensor beta,
    c10::optional<torch::Tensor> initial_state,
    double scale,
    c10::optional<torch::Tensor> cu_seqlens) {
  validate_tensor(q, "q", 4);
  validate_tensor(k, "k", 4);
  validate_tensor(v, "v", 4);
  validate_tensor(gate, "gate", 3);
  validate_tensor(beta, "beta", 3);
  TORCH_CHECK(k.scalar_type() == q.scalar_type() &&
                  v.scalar_type() == q.scalar_type(),
              "q, k, and v must have the same dtype");
  TORCH_CHECK(beta.scalar_type() == gate.scalar_type(),
              "gate and beta must have the same dtype");

  TORCH_CHECK(q.sizes() == k.sizes(), "q and k must have the same shape");
  const int input_batch = static_cast<int>(q.size(0));
  const int tokens = static_cast<int>(q.size(1));
  const int q_heads = static_cast<int>(q.size(2));
  const int dim = static_cast<int>(q.size(3));
  const int v_heads = static_cast<int>(v.size(2));
  torch::Tensor offsets;
  const bool ragged = cu_seqlens.has_value() && cu_seqlens.value().defined();
  if (ragged) {
    offsets = cu_seqlens.value();
    TORCH_CHECK(offsets.is_cuda(), "cu_seqlens must be a CUDA tensor");
    TORCH_CHECK(offsets.scalar_type() == torch::kInt32,
                "cu_seqlens must be int32");
    TORCH_CHECK(offsets.dim() == 1 && offsets.size(0) >= 2,
                "cu_seqlens must have shape [batch + 1]");
    TORCH_CHECK(input_batch == 1,
                "packed varlen inputs must have batch dimension 1");
  }
  const int batch = ragged ? static_cast<int>(offsets.size(0) - 1)
                           : input_batch;
  TORCH_CHECK(v.size(0) == input_batch && v.size(1) == tokens &&
                  v.size(3) == dim,
              "v must have shape [B, T, Hv, D] matching q/k");
  TORCH_CHECK(gate.size(0) == input_batch && gate.size(1) == tokens &&
                  gate.size(2) == v_heads,
              "gate must have shape [B, T, Hv]");
  TORCH_CHECK(beta.sizes() == gate.sizes(),
              "beta must have the same shape as gate");
  TORCH_CHECK(v_heads % q_heads == 0, "Hv must be divisible by Hq");
  TORCH_CHECK(dim == 16 || dim == 32 || dim == 64 || dim == 128,
              "D must be one of 16, 32, 64, or 128");

  torch::Tensor h0;
  if (initial_state.has_value() && initial_state.value().defined()) {
    h0 = initial_state.value();
    validate_tensor(h0, "initial_state", 4);
    TORCH_CHECK(h0.size(0) == batch && h0.size(1) == v_heads &&
                    h0.size(2) == dim && h0.size(3) == dim,
                "initial_state must have shape [B, Hv, D, D]");
  }

  auto output = torch::empty({input_batch, tokens, v_heads, dim}, q.options());
  auto final_state = h0.defined()
                         ? h0
                         : torch::empty({batch, v_heads, dim, dim}, q.options());

  const auto stream = c10::cuda::getCurrentCUDAStream(q.device().index()).stream();
  const int32_t* offsets_ptr = ragged ? offsets.data_ptr<int32_t>() : nullptr;
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(q.scalar_type(), "gdn_forward_data", [&] {
    using data_t = scalar_t;
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(gate.scalar_type(), "gdn_forward_gate", [&] {
      using gate_scalar_t = scalar_t;
      const auto state_type = h0.defined() ? h0.scalar_type() : q.scalar_type();
      AT_DISPATCH_FLOATING_TYPES_AND_HALF(state_type, "gdn_forward_state", [&] {
        using state_scalar_t = scalar_t;
        const state_scalar_t* initial_ptr =
            h0.defined() ? h0.data_ptr<state_scalar_t>() : nullptr;
        switch (dim) {
          case 16:
            launch_gdn_forward<data_t, gate_scalar_t, state_scalar_t, 16>(
                q.data_ptr<data_t>(),
                k.data_ptr<data_t>(),
                v.data_ptr<data_t>(),
                gate.data_ptr<gate_scalar_t>(),
                beta.data_ptr<gate_scalar_t>(),
                initial_ptr,
                output.data_ptr<data_t>(),
                final_state.data_ptr<state_scalar_t>(),
                batch,
                tokens,
                q_heads,
                v_heads,
                q,
                k,
                v,
                gate,
                beta,
                final_state,
                static_cast<float>(scale),
                stream,
                offsets_ptr,
                input_batch);
            break;
          case 32:
            launch_gdn_forward<data_t, gate_scalar_t, state_scalar_t, 32>(
                q.data_ptr<data_t>(),
                k.data_ptr<data_t>(),
                v.data_ptr<data_t>(),
                gate.data_ptr<gate_scalar_t>(),
                beta.data_ptr<gate_scalar_t>(),
                initial_ptr,
                output.data_ptr<data_t>(),
                final_state.data_ptr<state_scalar_t>(),
                batch,
                tokens,
                q_heads,
                v_heads,
                q,
                k,
                v,
                gate,
                beta,
                final_state,
                static_cast<float>(scale),
                stream,
                offsets_ptr,
                input_batch);
            break;
          case 64:
            launch_gdn_forward<data_t, gate_scalar_t, state_scalar_t, 64>(
                q.data_ptr<data_t>(),
                k.data_ptr<data_t>(),
                v.data_ptr<data_t>(),
                gate.data_ptr<gate_scalar_t>(),
                beta.data_ptr<gate_scalar_t>(),
                initial_ptr,
                output.data_ptr<data_t>(),
                final_state.data_ptr<state_scalar_t>(),
                batch,
                tokens,
                q_heads,
                v_heads,
                q,
                k,
                v,
                gate,
                beta,
                final_state,
                static_cast<float>(scale),
                stream,
                offsets_ptr,
                input_batch);
            break;
          case 128:
            launch_gdn_forward<data_t, gate_scalar_t, state_scalar_t, 128>(
                q.data_ptr<data_t>(),
                k.data_ptr<data_t>(),
                v.data_ptr<data_t>(),
                gate.data_ptr<gate_scalar_t>(),
                beta.data_ptr<gate_scalar_t>(),
                initial_ptr,
                output.data_ptr<data_t>(),
                final_state.data_ptr<state_scalar_t>(),
                batch,
                tokens,
                q_heads,
                v_heads,
                q,
                k,
                v,
                gate,
                beta,
                final_state,
                static_cast<float>(scale),
                stream,
                offsets_ptr,
                input_batch);
            break;
        }
      });
    });
  });
  check_cuda(cudaGetLastError(), "gdn_forward launch");
  return {output, final_state};
}

std::vector<torch::Tensor> gdn_forward(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor gate,
    torch::Tensor beta,
    c10::optional<torch::Tensor> initial_state,
    double scale) {
  return gdn_forward_impl(
      q, k, v, gate, beta, initial_state, scale, c10::nullopt);
}

std::vector<torch::Tensor> gdn_forward_varlen(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor gate,
    torch::Tensor beta,
    c10::optional<torch::Tensor> initial_state,
    double scale,
    torch::Tensor cu_seqlens) {
  return gdn_forward_impl(
      q, k, v, gate, beta, initial_state, scale, cu_seqlens);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdn_forward", &gdn_forward, "SM70/SM75 legacy GDN forward");
  m.def("gdn_forward_varlen",
        &gdn_forward_varlen,
        "SM70/SM75 legacy packed-varlen GDN forward");
}
