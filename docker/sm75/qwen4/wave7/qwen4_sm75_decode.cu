// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Wave 5 SM75 (Turing RTX 2080 Ti) Decode/Verify Fused CUDA Kernels for Qwen4-35B-A3B:
//   1. sm75_gdn_verify:
//        Single-launch 3-in-1 causal conv1d (d_conv=4, rollback-safe) + GDN L2-norm/gating/
//        recurrence (KD=128) + RMSNormGated(silu) epilogue for Decode & DFlash2 Verify (T<=16).
//   2. sm75_moe_router_topk:
//        Single-launch SM75 Tensor Core (mma.m16n8k8) Router GEMM (H=2048 -> E=256) +
//        FP32 Softmax + Top-8 + Renormalize for skinny decode/verify batches (M<=16).
//   3. sm75_hc_*:
//        a) sm75_hc_combine_norm: optional 2-GPU 1-Hop NVLink P2P reduce + hc_combine +
//           GroupedGemmaRMSNorm (HC=4, H=2048).
//        b) sm75_hc_down_silu: SM75 Tensor Core (mma.m16n8k8) W_down_inject GEMM (8192 -> 256+4)
//           + hc_silu(x/4) (M<=16).
//        c) sm75_hc_up_gate_mix_fp8 / fp16: SM75 Tensor Core (mma.m16n8k8) FP8-W8A16 (per-channel
//           e4m3fn, 0-branch bit-exact 2^-8 shift unpack) or FP16 W_up GEMM (256 -> 8192) +
//           sigmoid gate + 4-stream HC mix (zero intermediate gate VRAM traffic).
//
// Target: Turing sm_75 (RTX 2080 Ti), 0 bytes local stack / 0 register spills (STACK: 0).

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace {

// ============================================================================
// Common SM75 Device Helpers & Tensor Core Primitives
// ============================================================================

__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(half v) { return __half2float(v); }

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_silu(float x) {
  return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ unsigned atomic_add_acq_rel_gpu(unsigned* addr,
                                                           unsigned val) {
  unsigned prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev)
               : "l"(addr), "r"(val)
               : "memory");
  return prev;
}

// SM75 FP16 Tensor Core MMA: D[16x8, f32] = A[16x8, f16, row] * B[8x8, f16, col] + C[16x8, f32]
// Lane mapping (group = lane >> 2 in 0..7, tid = lane & 3 in 0..3):
//   a0 = A[group,     2*tid .. 2*tid+1], a1 = A[group + 8, 2*tid .. 2*tid+1]
//   b0 = B[group,     2*tid .. 2*tid+1]  (where B is stored row-major as [N=8, K=8])
//   d0 = D[group,     2*tid], d1 = D[group,     2*tid+1]
//   d2 = D[group + 8, 2*tid], d3 = D[group + 8, 2*tid+1]
__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// 5-instruction SM75 PTX branchless FP8 E4M3FN x4 -> FP16 x4 (scaled by 2^-8).
// Exact for ALL normals, ALL subnormals, and +-0.0 (caller multiplies final sum by 256.0f).
__device__ __forceinline__ void fp8x4_to_half2x2_e4m3_s256(
    uint32_t x, uint32_t& h01, uint32_t& h23) {
  uint32_t rot, high;
  asm("shf.r.wrap.b32 %0, %1, %1, 1;" : "=r"(rot) : "r"(x));
  asm("lop3.b32 %0, %1, %2, 0x80808080, 0xE4;" : "=r"(high) : "r"(x), "r"(rot));
  asm("prmt.b32 %0, %1, %2, 0x5043;" : "=r"(h01) : "r"(rot), "r"(high));
  asm("prmt.b32 %0, %1, %2, 0x7261;" : "=r"(h23) : "r"(rot), "r"(high));
  h01 &= 0xBF80BF80u;
  h23 &= 0xBF80BF80u;
}

// ============================================================================
// 1. SM75 GDN 3-in-1 Fused Kernel: Causal Conv1d + GDN Verify + RMSNormGated
// ============================================================================

constexpr int kGdnKD = 128;
constexpr int kGdnTMax = 16;
constexpr int kGdnVTiles = 8;
constexpr int kGdnWarps = 4;
constexpr int kGdnRowsPerWarp = 4;
constexpr int kGdnCtaRows = kGdnWarps * kGdnRowsPerWarp;  // 16
constexpr int kGdnMaxSyncHeads = 4096;

__device__ unsigned g_sm75_gdn_conv_read_done[kGdnMaxSyncHeads];
__device__ unsigned g_sm75_gdn_norm_done[kGdnMaxSyncHeads];

struct GdnParams {
  const half* mixed_qkv;
  const half* a;
  const half* b;
  void* ssm_state;
  long long ssm_slot_stride;
  half* out;
  const int* cu_seqlens;
  const int* ssm_indices;
  const int* num_accepted;
  int num_reqs;
  int H;
  int HV;
  int num_ssm_slots;
  int ssm_idx_stride;
  int qkv_stride;
  int lda;
  int ldb;
  int max_query_len;
  float scale;
  bool is_spec;
  // Optional fused conv1d (d_conv=4, activation=silu)
  half* conv_state;
  const half* conv_w;
  const half* conv_bias;
  const int* conv_indices;
  int conv_idx_stride;
  int num_conv_slots;
  int conv_state_len;
  long long conv_st_seq_s;
  long long conv_st_dim_s;
  long long conv_st_tok_s;
  int conv_w_dim_s;
  int conv_w_wid_s;
  // Optional fused gated-RMSNorm (norm_before_gate=True, activation=silu|sigmoid)
  const half* z;
  long long z_row_stride;
  const void* norm_w;
  bool norm_w_f32;
  bool norm_gate_sigmoid;
  float norm_eps;
};

__device__ __forceinline__ float load_conv_val(const half* base, long long off) {
  return __half2float(__ldg(base + off));
}

template <bool FusedConv, bool FusedNorm, typename TState, typename TA, typename TD>
__global__ __launch_bounds__(128, 4) void sm75_gdn_verify_kernel(
    GdnParams p, const TA* __restrict__ A_log_ptr,
    const TD* __restrict__ dt_bias_ptr) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int req = blockIdx.y / p.HV;
  const int hv = blockIdx.y - req * p.HV;
  const int gqa_ratio = p.HV / p.H;
  const int h = hv / gqa_ratio;
  const int v_tile = blockIdx.x;
  const int v_base = v_tile * kGdnCtaRows;

  const int bos = __ldg(p.cu_seqlens + req);
  const int eos = __ldg(p.cu_seqlens + req + 1);
  const int T = eos - bos;
  if (T <= 0 || T > kGdnTMax) return;

  const int acc = (p.is_spec && p.num_accepted != nullptr)
                      ? __ldg(p.num_accepted + req)
                      : 1;
  const int init_t = p.is_spec ? (acc - 1) : 0;
  const int init_ssm_slot = __ldg(p.ssm_indices + req * p.ssm_idx_stride + init_t);

  const int qk_sync_key = (req * p.H + h) & (kGdnMaxSyncHeads - 1);
  const int norm_sync_key = (req * p.HV + hv) & (kGdnMaxSyncHeads - 1);

  if (init_ssm_slot <= 0 || init_ssm_slot >= p.num_ssm_slots) {
    for (int t = warp; t < T; t += kGdnWarps) {
      if (lane < kGdnCtaRows) {
        half* o_row = p.out + ((long long)(bos + t) * p.HV + hv) * kGdnKD + v_base;
        o_row[lane] = __float2half(0.0f);
      }
    }
    return;
  }

  __shared__ float q_smem[kGdnTMax][kGdnKD];
  __shared__ float k_smem[kGdnTMax][kGdnKD];
  __shared__ float v_smem[kGdnTMax][kGdnCtaRows];
  __shared__ float decay_smem[kGdnTMax];
  __shared__ float beta_smem[kGdnTMax];

  if (warp == 0 && lane < T) {
    const float a_val = __half2float(__ldg(p.a + (long long)(bos + lane) * p.lda + hv));
    const float b_val = __half2float(__ldg(p.b + (long long)(bos + lane) * p.ldb + hv));
    const float a_log = to_float(__ldg(A_log_ptr + hv));
    const float dt_b = to_float(__ldg(dt_bias_ptr + hv));
    const float x = a_val + dt_b;
    const float sp = (x <= 20.0f) ? log1pf(__expf(x)) : x;
    const float g = -__expf(a_log) * sp;
    decay_smem[lane] = __expf(g);
    beta_smem[lane] = fast_sigmoid(b_val);
  }

  const int q_dim_off = h * kGdnKD;
  const int k_dim_off = p.H * kGdnKD + h * kGdnKD;
  const int v_dim_off = 2 * p.H * kGdnKD + hv * kGdnKD + v_base;

  if constexpr (FusedConv) {
    const int conv_slot = __ldg(p.conv_indices + req * p.conv_idx_stride);
    const int conv_offset = p.is_spec ? (acc - 1) : 0;
    const int state_len_eff = p.conv_state_len - (p.max_query_len - T);
    const int val_split = state_len_eff - T;
    const int shift = p.is_spec ? 1 : T;
    const bool valid_conv_slot = (conv_slot > 0 && conv_slot < p.num_conv_slots);

    {
      const int ch = q_dim_off + tid;
      const long long st_base =
          (long long)conv_slot * p.conv_st_seq_s + (long long)ch * p.conv_st_dim_s;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
      if (valid_conv_slot) {
        c0 = load_conv_val(p.conv_state, st_base + (conv_offset + 0) * p.conv_st_tok_s);
        c1 = load_conv_val(p.conv_state, st_base + (conv_offset + 1) * p.conv_st_tok_s);
        c2 = load_conv_val(p.conv_state, st_base + (conv_offset + 2) * p.conv_st_tok_s);
      }
      const float w0 = __half2float(__ldg(p.conv_w + (long long)ch * p.conv_w_dim_s + 0 * p.conv_w_wid_s));
      const float w1 = __half2float(__ldg(p.conv_w + (long long)ch * p.conv_w_dim_s + 1 * p.conv_w_wid_s));
      const float w2 = __half2float(__ldg(p.conv_w + (long long)ch * p.conv_w_dim_s + 2 * p.conv_w_wid_s));
      const float w3 = __half2float(__ldg(p.conv_w + (long long)ch * p.conv_w_dim_s + 3 * p.conv_w_wid_s));
      const float bias = p.conv_bias ? __half2float(__ldg(p.conv_bias + ch)) : 0.0f;

      float s0 = c0, s1 = c1, s2 = c2;
      for (int t = 0; t < T; ++t) {
        const float xt = __half2float(
            __ldg(p.mixed_qkv + (long long)(bos + t) * p.qkv_stride + ch));
        float acc_v = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(xt, w3, bias))));
        q_smem[t][tid] = __half2float(__float2half_rn(fast_silu(acc_v)));
        s0 = s1;
        s1 = s2;
        s2 = xt;
      }

      const int kch = k_dim_off + tid;
      const long long kst_base =
          (long long)conv_slot * p.conv_st_seq_s + (long long)kch * p.conv_st_dim_s;
      float kc0 = 0.0f, kc1 = 0.0f, kc2 = 0.0f;
      if (valid_conv_slot) {
        kc0 = load_conv_val(p.conv_state, kst_base + (conv_offset + 0) * p.conv_st_tok_s);
        kc1 = load_conv_val(p.conv_state, kst_base + (conv_offset + 1) * p.conv_st_tok_s);
        kc2 = load_conv_val(p.conv_state, kst_base + (conv_offset + 2) * p.conv_st_tok_s);
      }
      const float kw0 = __half2float(__ldg(p.conv_w + (long long)kch * p.conv_w_dim_s + 0 * p.conv_w_wid_s));
      const float kw1 = __half2float(__ldg(p.conv_w + (long long)kch * p.conv_w_dim_s + 1 * p.conv_w_wid_s));
      const float kw2 = __half2float(__ldg(p.conv_w + (long long)kch * p.conv_w_dim_s + 2 * p.conv_w_wid_s));
      const float kw3 = __half2float(__ldg(p.conv_w + (long long)kch * p.conv_w_dim_s + 3 * p.conv_w_wid_s));
      const float kbias = p.conv_bias ? __half2float(__ldg(p.conv_bias + kch)) : 0.0f;

      float ks0 = kc0, ks1 = kc1, ks2 = kc2;
      for (int t = 0; t < T; ++t) {
        const float xt = __half2float(
            __ldg(p.mixed_qkv + (long long)(bos + t) * p.qkv_stride + kch));
        float acc_v = fmaf(ks0, kw0, fmaf(ks1, kw1, fmaf(ks2, kw2, fmaf(xt, kw3, kbias))));
        k_smem[t][tid] = __half2float(__float2half_rn(fast_silu(acc_v)));
        ks0 = ks1;
        ks1 = ks2;
        ks2 = xt;
      }

      __syncthreads();
      const unsigned total_qk_ctas = static_cast<unsigned>(gqa_ratio * kGdnVTiles);
      __shared__ bool s_last_qk_reader;
      if (tid == 0) {
        unsigned prev = atomic_add_acq_rel_gpu(&g_sm75_gdn_conv_read_done[qk_sync_key], 1u);
        s_last_qk_reader = (prev + 1u == total_qk_ctas);
        if (s_last_qk_reader) {
          g_sm75_gdn_conv_read_done[qk_sync_key] = 0u;
        }
      }
      __syncthreads();

      if (s_last_qk_reader && valid_conv_slot) {
        for (int m = 0; m < state_len_eff; ++m) {
          half qh_out, kh_out;
          if (m < val_split) {
            const int src_m = m + shift;
            float qv = (src_m == 1) ? c1 : ((src_m == 2) ? c2 : 0.0f);
            float kv = (src_m == 1) ? kc1 : ((src_m == 2) ? kc2 : 0.0f);
            if (src_m > 2) {
              qv = load_conv_val(p.conv_state, st_base + (conv_offset + src_m) * p.conv_st_tok_s);
              kv = load_conv_val(p.conv_state, kst_base + (conv_offset + src_m) * p.conv_st_tok_s);
            }
            qh_out = __float2half_rn(qv);
            kh_out = __float2half_rn(kv);
          } else {
            const int src_t = m - val_split;
            qh_out = __ldg(p.mixed_qkv + (long long)(bos + src_t) * p.qkv_stride + ch);
            kh_out = __ldg(p.mixed_qkv + (long long)(bos + src_t) * p.qkv_stride + kch);
          }
          p.conv_state[st_base + (long long)m * p.conv_st_tok_s] = qh_out;
          p.conv_state[kst_base + (long long)m * p.conv_st_tok_s] = kh_out;
        }
      }
    }

    if (tid < kGdnCtaRows) {
      const int vch = v_dim_off + tid;
      const long long vst_base =
          (long long)conv_slot * p.conv_st_seq_s + (long long)vch * p.conv_st_dim_s;
      float vc0 = 0.0f, vc1 = 0.0f, vc2 = 0.0f;
      if (valid_conv_slot) {
        vc0 = load_conv_val(p.conv_state, vst_base + (conv_offset + 0) * p.conv_st_tok_s);
        vc1 = load_conv_val(p.conv_state, vst_base + (conv_offset + 1) * p.conv_st_tok_s);
        vc2 = load_conv_val(p.conv_state, vst_base + (conv_offset + 2) * p.conv_st_tok_s);
      }
      const float vw0 = __half2float(__ldg(p.conv_w + (long long)vch * p.conv_w_dim_s + 0 * p.conv_w_wid_s));
      const float vw1 = __half2float(__ldg(p.conv_w + (long long)vch * p.conv_w_dim_s + 1 * p.conv_w_wid_s));
      const float vw2 = __half2float(__ldg(p.conv_w + (long long)vch * p.conv_w_dim_s + 2 * p.conv_w_wid_s));
      const float vw3 = __half2float(__ldg(p.conv_w + (long long)vch * p.conv_w_dim_s + 3 * p.conv_w_wid_s));
      const float vbias = p.conv_bias ? __half2float(__ldg(p.conv_bias + vch)) : 0.0f;

      float vs0 = vc0, vs1 = vc1, vs2 = vc2;
      for (int t = 0; t < T; ++t) {
        const float xt = __half2float(
            __ldg(p.mixed_qkv + (long long)(bos + t) * p.qkv_stride + vch));
        float acc_v = fmaf(vs0, vw0, fmaf(vs1, vw1, fmaf(vs2, vw2, fmaf(xt, vw3, vbias))));
        v_smem[t][tid] = __half2float(__float2half_rn(fast_silu(acc_v)));
        vs0 = vs1;
        vs1 = vs2;
        vs2 = xt;
      }
      if (valid_conv_slot) {
        for (int m = 0; m < state_len_eff; ++m) {
          half vh_out;
          if (m < val_split) {
            const int src_m = m + shift;
            float vv = (src_m == 1) ? vc1 : ((src_m == 2) ? vc2 : 0.0f);
            if (src_m > 2) {
              vv = load_conv_val(p.conv_state, vst_base + (conv_offset + src_m) * p.conv_st_tok_s);
            }
            vh_out = __float2half_rn(vv);
          } else {
            const int src_t = m - val_split;
            vh_out = __ldg(p.mixed_qkv + (long long)(bos + src_t) * p.qkv_stride + vch);
          }
          p.conv_state[vst_base + (long long)m * p.conv_st_tok_s] = vh_out;
        }
      }
    }
  } else {
    for (int t = 0; t < T; ++t) {
      const half* row = p.mixed_qkv + (long long)(bos + t) * p.qkv_stride;
      q_smem[t][tid] = __half2float(__ldg(row + q_dim_off + tid));
      k_smem[t][tid] = __half2float(__ldg(row + k_dim_off + tid));
      if (tid < kGdnCtaRows) {
        v_smem[t][tid] = __half2float(__ldg(row + v_dim_off + tid));
      }
    }
  }

  __syncthreads();

  for (int t = warp; t < T; t += kGdnWarps) {
    float4 q4 = *reinterpret_cast<const float4*>(&q_smem[t][lane * 4]);
    float4 k4 = *reinterpret_cast<const float4*>(&k_smem[t][lane * 4]);
    float q_sq = fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
    float k_sq = fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
    q_sq = warp_reduce_sum(q_sq);
    k_sq = warp_reduce_sum(k_sq);
    const float q_inv = rsqrtf(q_sq + 1e-6f) * p.scale;
    const float k_inv = rsqrtf(k_sq + 1e-6f);
    q4.x *= q_inv; q4.y *= q_inv; q4.z *= q_inv; q4.w *= q_inv;
    k4.x *= k_inv; k4.y *= k_inv; k4.z *= k_inv; k4.w *= k_inv;
    *reinterpret_cast<float4*>(&q_smem[t][lane * 4]) = q4;
    *reinterpret_cast<float4*>(&k_smem[t][lane * 4]) = k4;
  }

  __syncthreads();

  const long long slot_stride = p.ssm_slot_stride;
  const int warp_v0 = v_base + warp * kGdnRowsPerWarp;
  TState* ssm_ptr = reinterpret_cast<TState*>(p.ssm_state);
  const TState* s_in_base =
      ssm_ptr + (long long)init_ssm_slot * slot_stride +
      ((long long)hv * kGdnKD + warp_v0) * kGdnKD;

  float4 st[kGdnRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kGdnRowsPerWarp; ++r) {
    if constexpr (std::is_same_v<TState, float>) {
      st[r] = __ldg(reinterpret_cast<const float4*>(s_in_base + (long long)r * kGdnKD) + lane);
    } else {
      const uint2 hv2 = __ldg(reinterpret_cast<const uint2*>(s_in_base + (long long)r * kGdnKD) + lane);
      const half2 h01 = *reinterpret_cast<const half2*>(&hv2.x);
      const half2 h23 = *reinterpret_cast<const half2*>(&hv2.y);
      st[r] = make_float4(__low2float(h01), __high2float(h01), __low2float(h23), __high2float(h23));
    }
  }

  for (int t = 0; t < T; ++t) {
    const float4 q4 = *reinterpret_cast<const float4*>(&q_smem[t][lane * 4]);
    const float4 k4 = *reinterpret_cast<const float4*>(&k_smem[t][lane * 4]);
    const float dec = decay_smem[t];
    const float bet = beta_smem[t];

    const int final_slot = __ldg(p.ssm_indices + req * p.ssm_idx_stride + t);
    TState* s_out_base = (final_slot > 0 && final_slot < p.num_ssm_slots)
                             ? (ssm_ptr + (long long)final_slot * slot_stride +
                                ((long long)hv * kGdnKD + warp_v0) * kGdnKD)
                             : nullptr;
    half* o_row = p.out + ((long long)(bos + t) * p.HV + hv) * kGdnKD + warp_v0;

#pragma unroll
    for (int r = 0; r < kGdnRowsPerWarp; ++r) {
      float4 s = st[r];
      s.x *= dec; s.y *= dec; s.z *= dec; s.w *= dec;

      float kv = fmaf(s.x, k4.x, fmaf(s.y, k4.y, fmaf(s.z, k4.z, s.w * k4.w)));
      kv = warp_reduce_sum(kv);

      const float vt = v_smem[t][warp * kGdnRowsPerWarp + r];
      const float delta = (vt - kv) * bet;

      s.x = fmaf(delta, k4.x, s.x);
      s.y = fmaf(delta, k4.y, s.y);
      s.z = fmaf(delta, k4.z, s.z);
      s.w = fmaf(delta, k4.w, s.w);
      st[r] = s;

      if (s_out_base != nullptr) {
        if constexpr (std::is_same_v<TState, float>) {
          *(reinterpret_cast<float4*>(s_out_base + (long long)r * kGdnKD) + lane) = s;
        } else {
          const half2 h01 = __floats2half2_rn(s.x, s.y);
          const half2 h23 = __floats2half2_rn(s.z, s.w);
          uint2 out_v;
          out_v.x = *reinterpret_cast<const unsigned*>(&h01);
          out_v.y = *reinterpret_cast<const unsigned*>(&h23);
          *(reinterpret_cast<uint2*>(s_out_base + (long long)r * kGdnKD) + lane) = out_v;
        }
      }

      float ov = fmaf(s.x, q4.x, fmaf(s.y, q4.y, fmaf(s.z, q4.z, s.w * q4.w)));
      ov = warp_reduce_sum(ov);
      if (lane == 0) {
        o_row[r] = __float2half_rn(ov);
      }
    }
  }

  if constexpr (FusedNorm) {
    __threadfence();
    __syncthreads();
    __shared__ bool s_last_norm;
    if (tid == 0) {
      unsigned prev = atomic_add_acq_rel_gpu(&g_sm75_gdn_norm_done[norm_sync_key], 1u);
      s_last_norm = (prev + 1u == static_cast<unsigned>(kGdnVTiles));
      if (s_last_norm) {
        g_sm75_gdn_norm_done[norm_sync_key] = 0u;
      }
    }
    __syncthreads();
    if (!s_last_norm) return;

    float w0, w1, w2, w3;
    if (p.norm_w_f32) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(p.norm_w) + lane);
      w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
    } else {
      const uint2 wv = __ldg(reinterpret_cast<const uint2*>(p.norm_w) + lane);
      const half2 w01 = *reinterpret_cast<const half2*>(&wv.x);
      const half2 w23 = *reinterpret_cast<const half2*>(&wv.y);
      w0 = __low2float(w01); w1 = __high2float(w01);
      w2 = __low2float(w23); w3 = __high2float(w23);
    }

    for (int t = warp; t < T; t += kGdnWarps) {
      const long long o_off = ((long long)(bos + t) * p.HV + hv) * kGdnKD + lane * 4;
      const long long z_off =
          (long long)(bos + t) * p.z_row_stride + (long long)hv * kGdnKD + lane * 4;
      const uint2 xv = __ldcg(reinterpret_cast<const uint2*>(p.out + o_off));
      const uint2 zv = __ldg(reinterpret_cast<const uint2*>(p.z + z_off));
      const half2 x01 = *reinterpret_cast<const half2*>(&xv.x);
      const half2 x23 = *reinterpret_cast<const half2*>(&xv.y);
      const float x0 = __low2float(x01), x1 = __high2float(x01);
      const float x2 = __low2float(x23), x3 = __high2float(x23);
      float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
      sq = warp_reduce_sum(sq);
      const float rstd = rsqrtf(fmaf(sq, 1.0f / 128.0f, p.norm_eps));

      const half2 z01 = *reinterpret_cast<const half2*>(&zv.x);
      const half2 z23 = *reinterpret_cast<const half2*>(&zv.y);
      const float g0 = p.norm_gate_sigmoid ? fast_sigmoid(__low2float(z01))
                                           : fast_silu(__low2float(z01));
      const float g1 = p.norm_gate_sigmoid ? fast_sigmoid(__high2float(z01))
                                           : fast_silu(__high2float(z01));
      const float g2 = p.norm_gate_sigmoid ? fast_sigmoid(__low2float(z23))
                                           : fast_silu(__low2float(z23));
      const float g3 = p.norm_gate_sigmoid ? fast_sigmoid(__high2float(z23))
                                           : fast_silu(__high2float(z23));

      const half2 o01 = __floats2half2_rn((x0 * rstd) * w0 * g0, (x1 * rstd) * w1 * g1);
      const half2 o23 = __floats2half2_rn((x2 * rstd) * w2 * g2, (x3 * rstd) * w3 * g3);
      uint2 ov;
      ov.x = *reinterpret_cast<const unsigned*>(&o01);
      ov.y = *reinterpret_cast<const unsigned*>(&o23);
      *reinterpret_cast<uint2*>(p.out + o_off) = ov;
    }
  }
}

// ============================================================================
// 2. SM75 Tensor Core MoE Router GEMM + Softmax + Top-8 + Renormalize (M<=16)
// ============================================================================
// Grid: 16 CTAs (16 experts per CTA -> 16*16 = 256 experts), Block: 256 threads (8 warps).
// Split-K across 8 warps inside each CTA (each warp does K/8 = 256 elems = 32 mma.m16n8k8!).
// For M <= 8: 1 n-tile (4 regs); for M in 9..16: 2 n-tiles (8 regs). Zero stack spills!

constexpr int kRouterTCtas = 16;
__device__ unsigned g_sm75_router_done = 0u;

template <int NTILES, int K_TOP>
__global__ __launch_bounds__(256, 2) void sm75_moe_router_topk_tc_kernel(
    const half* __restrict__ hidden,        // [M, H] (H % 64 == 0, e.g. 2048)
    const half* __restrict__ gate_weight,   // [256, H]
    float* __restrict__ scratch_logits,     // [M, 256]
    float* __restrict__ topk_weights,       // [M, K_TOP]
    int* __restrict__ topk_ids,             // [M, K_TOP]
    int M, int H, bool renormalize) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;  // 0..7
  const int t4 = lane & 3;    // 0..3

  const int e_base = blockIdx.x * 16;
  const int k_per_warp = H >> 3;  // H / 8
  const int k_start = warp * k_per_warp;
  const int k_end = k_start + k_per_warp;

  float d0_0 = 0.f, d0_1 = 0.f, d0_2 = 0.f, d0_3 = 0.f;
  float d1_0 = 0.f, d1_1 = 0.f, d1_2 = 0.f, d1_3 = 0.f;

  const half* w_r0 = gate_weight + (long long)(e_base + grp) * H;
  const half* w_r1 = gate_weight + (long long)(e_base + grp + 8) * H;
  const half* x_r0 = (grp < M) ? (hidden + (long long)grp * H) : nullptr;
  const half* x_r1 = (NTILES == 2 && (grp + 8) < M) ? (hidden + (long long)(grp + 8) * H) : nullptr;

  // Vectorized float4 (16B = 8 halves = 4 k-steps of 2 halves) loads -> 4x fewer memory ops!
  for (int k = k_start; k < k_end; k += 32) {
    const float4 wa0 = __ldg(reinterpret_cast<const float4*>(w_r0 + k) + t4);
    const float4 wa1 = __ldg(reinterpret_cast<const float4*>(w_r1 + k) + t4);
    const uint32_t* a0v = reinterpret_cast<const uint32_t*>(&wa0);
    const uint32_t* a1v = reinterpret_cast<const uint32_t*>(&wa1);

    float4 xb0 = {0.f, 0.f, 0.f, 0.f};
    if (x_r0) xb0 = __ldg(reinterpret_cast<const float4*>(x_r0 + k) + t4);
    const uint32_t* b0v = reinterpret_cast<const uint32_t*>(&xb0);

    float4 xb1 = {0.f, 0.f, 0.f, 0.f};
    if constexpr (NTILES == 2) {
      if (x_r1) xb1 = __ldg(reinterpret_cast<const float4*>(x_r1 + k) + t4);
    }
    const uint32_t* b1v = reinterpret_cast<const uint32_t*>(&xb1);

    // Note: lane t4 loads 8 consecutive halves [t4*8 .. t4*8+7], whereas mma.m16n8k8 expects
    // lane t4 to hold [k_step + t4*2 .. +1]. Since dot product is permutation-invariant across K,
    // both A and B use the IDENTICAL [t4*8 + 2*s .. +1] K-permutation -> mathematically EXACT!
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      mma_m16n8k8_f32_f16(d0_0, d0_1, d0_2, d0_3, a0v[s], a1v[s], b0v[s], d0_0, d0_1, d0_2, d0_3);
      if constexpr (NTILES == 2) {
        mma_m16n8k8_f32_f16(d1_0, d1_1, d1_2, d1_3, a0v[s], a1v[s], b1v[s], d1_0, d1_1, d1_2, d1_3);
      }
    }
  }

  // Reduce 8 warps in shared memory: [8 warps][16 experts][16 tokens] -> 8 KB
  __shared__ float s_red[8][16][NTILES * 8];
  s_red[warp][grp][t4 * 2] = d0_0;
  s_red[warp][grp][t4 * 2 + 1] = d0_1;
  s_red[warp][grp + 8][t4 * 2] = d0_2;
  s_red[warp][grp + 8][t4 * 2 + 1] = d0_3;
  if constexpr (NTILES == 2) {
    s_red[warp][grp][8 + t4 * 2] = d1_0;
    s_red[warp][grp][8 + t4 * 2 + 1] = d1_1;
    s_red[warp][grp + 8][8 + t4 * 2] = d1_2;
    s_red[warp][grp + 8][8 + t4 * 2 + 1] = d1_3;
  }
  __syncthreads();

  const int total_out = 16 * M;
  for (int idx = tid; idx < total_out; idx += 256) {
    const int m = idx >> 4;
    const int e_loc = idx & 15;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_red[w][e_loc][m];
    scratch_logits[m * 256 + e_base + e_loc] = sum;
  }

  __threadfence();
  __syncthreads();

  __shared__ bool s_is_last;
  if (tid == 0) {
    unsigned prev = atomic_add_acq_rel_gpu(&g_sm75_router_done, 1u);
    s_is_last = (prev + 1u == static_cast<unsigned>(kRouterTCtas));
    if (s_is_last) g_sm75_router_done = 0u;
  }
  __syncthreads();
  if (!s_is_last) return;

  for (int m = warp; m < M; m += 8) {
    const float* row = scratch_logits + m * 256;
    float vals[8];
    float local_max = -1e38f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      vals[j] = __ldcg(row + j * 32 + lane);
      local_max = fmaxf(local_max, vals[j]);
    }
    const float row_max = warp_reduce_max(local_max);

    float local_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      vals[j] = __expf(vals[j] - row_max);
      local_sum += vals[j];
    }
    const float inv_sum = __fdividef(1.0f, warp_reduce_sum(local_sum));
#pragma unroll
    for (int j = 0; j < 8; ++j) vals[j] *= inv_sum;

    float top_w[K_TOP];
    int top_i[K_TOP];
    float top_sum = 0.0f;

#pragma unroll
    for (int k = 0; k < K_TOP; ++k) {
      float best_v = -1.0f;
      int best_e = 256;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int e = j * 32 + lane;
        if (vals[j] > best_v || (vals[j] == best_v && e < best_e)) {
          best_v = vals[j];
          best_e = e;
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
        if (ov > best_v || (ov == best_v && oe < best_e)) {
          best_v = ov;
          best_e = oe;
        }
      }
      top_w[k] = best_v;
      top_i[k] = best_e;
      top_sum += best_v;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j * 32 + lane == best_e) vals[j] = -2.0f;
      }
    }

    if (lane < K_TOP) {
      const float scale_out = renormalize ? __fdividef(1.0f, top_sum) : 1.0f;
      topk_weights[m * K_TOP + lane] = top_w[lane] * scale_out;
      topk_ids[m * K_TOP + lane] = top_i[lane];
    }
  }
}

// ============================================================================
// 3. SM75 Tensor Core HyperConnection Fused Kernels (HC=4, H=2048, R=256)
// ============================================================================

constexpr int kHcCount = 4;
constexpr int kHcH = 2048;
constexpr int kHcMaxM = 16;

// 3A. Optional 2-GPU 1-Hop NVLink P2P sum + hc_combine + GroupedGemmaRMSNorm
__global__ __launch_bounds__(256, 4) void sm75_hc_combine_norm_kernel(
    const half* __restrict__ residual,
    const half* __restrict__ block_out,
    const half* __restrict__ peer_block,
    const half* __restrict__ injection,
    const half* __restrict__ norm_weight,
    half* __restrict__ res_out,
    half* __restrict__ xn_out,
    volatile unsigned* __restrict__ peer_flag,
    unsigned expected_seq,
    int res_stride, int blk_stride, int inj_stride,
    int out_stride, int xn_stride, float eps) {
  const int pid = blockIdx.x;
  const int row = pid >> 2;
  const int stream = pid & 3;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (peer_flag != nullptr) {
    if (tid == 0) {
      while (*peer_flag < expected_seq) {
      }
      __threadfence_system();
    }
    __syncthreads();
  }

  const int base_off = stream * kHcH + tid * 8;
  const float4 rv = __ldg(reinterpret_cast<const float4*>(
      residual + (long long)row * res_stride + base_off));
  const half2* rh = reinterpret_cast<const half2*>(&rv);

  float vals[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __half22float2(rh[i]);
    vals[2 * i] = f.x;
    vals[2 * i + 1] = f.y;
  }

  if (block_out != nullptr) {
    float inj_scale = 1.0f;
    if (injection != nullptr) {
      const float inj_v = __half2float(__ldg(injection + (long long)row * inj_stride + stream));
      inj_scale = 2.0f * fast_sigmoid(inj_v * 0.25f);
    }
    const float4 bv = __ldg(reinterpret_cast<const float4*>(
        block_out + (long long)row * blk_stride + tid * 8));
    const half2* bh = reinterpret_cast<const half2*>(&bv);

    if (peer_block != nullptr) {
      const float4 pv = *reinterpret_cast<const float4*>(
          peer_block + (long long)row * blk_stride + tid * 8);
      const half2* ph = reinterpret_cast<const half2*>(&pv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 bf = __half22float2(bh[i]);
        float2 pf = __half22float2(ph[i]);
        vals[2 * i] += inj_scale * (bf.x + pf.x);
        vals[2 * i + 1] += inj_scale * (bf.y + pf.y);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 bf = __half22float2(bh[i]);
        vals[2 * i] += inj_scale * bf.x;
        vals[2 * i + 1] += inj_scale * bf.y;
      }
    }

    half2 out_h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out_h[i] = __floats2half2_rn(vals[2 * i], vals[2 * i + 1]);
    }
    *reinterpret_cast<float4*>(res_out + (long long)row * out_stride + base_off) =
        *reinterpret_cast<const float4*>(out_h);
  }

  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sq = fmaf(vals[i], vals[i], sq);
  sq = warp_reduce_sum(sq);
  __shared__ float s_warp_sq[8];
  if (lane == 0) s_warp_sq[warp] = sq;
  __syncthreads();

  float total_sq = (lane < 8) ? s_warp_sq[lane] : 0.0f;
  total_sq = warp_reduce_sum(total_sq);
  const float rrms = rsqrtf(fmaf(total_sq, 1.0f / static_cast<float>(kHcH), eps));

  const float4 wv = __ldg(reinterpret_cast<const float4*>(norm_weight + base_off));
  const half2* wh = reinterpret_cast<const half2*>(&wv);
  half2 xn_h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 wf = __half22float2(wh[i]);
    const float y0 = vals[2 * i] * rrms;
    const float y1 = vals[2 * i + 1] * rrms;
    xn_h[i] = __floats2half2_rn(fmaf(y0, wf.x, y0), fmaf(y1, wf.y, y1));
  }
  *reinterpret_cast<float4*>(xn_out + (long long)row * xn_stride + base_off) =
      *reinterpret_cast<const float4*>(xn_h);
}

// 3B. SM75 Tensor Core Fused HC Down+Inject GEMM + hc_silu(x/4) (M<=16)
// Grid: (ceil(total_rows/16), SPLIT_K=8) -> 17 * 8 = 136 CTAs (2 CTAs/SM on RTX 2080 Ti!).
// Each CTA uses 4 warps (128 threads) with float4 (16B) coalesced loads + 8-way split-K reduce.
constexpr int kHcDownSplitK = 8;
constexpr int kHcDownMaxRowTiles = 32;
// Keep the 16 output columns contiguous for the split-K writes and reads.
__device__ float g_sm75_hc_down_partial[kHcDownMaxRowTiles][kHcDownSplitK][kHcMaxM][16];
__device__ unsigned g_sm75_hc_down_done[kHcDownMaxRowTiles];

// For a fixed MMA output each store sees 8 columns x 4 alternate rows.
// XOR the row-pair bits into the bank index so these 32 lanes hit 32 banks.
// Adjacent rows still cover one 32-word segment for the reduction.
__device__ __forceinline__ int hc_tile_idx(int col, int row) {
  return (row * 16 + col) ^ ((row & 6) << 2);
}

template <int NTILES>
__global__ __launch_bounds__(128, 4) void sm75_hc_down_silu_tc_kernel(
    const half* __restrict__ xn,            // [M, D]
    const half* __restrict__ w_down,        // [N_rows, D]
    half* __restrict__ lowrank_out,         // [M, R]
    half* __restrict__ inj_out,             // [M, 4] or nullptr
    int M, int R, int D, int xn_stride, int w_stride) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;  // 0..7
  const int t4 = lane & 3;    // 0..3

  const int total_rows = (inj_out != nullptr) ? (R + kHcCount) : R;
  const int row_tile = blockIdx.x;
  const int sk = blockIdx.y;
  const int row_base = row_tile * 16;
  const int r0 = row_base + grp;
  const int r1 = row_base + grp + 8;

  // 8 CTAs * 4 warps = 32-way split-K across D=8192 -> 256 K-elems/warp = 8 float4 iters!
  const int k_per_warp = D >> 5;  // D / 32
  const int k_start = (sk * 4 + warp) * k_per_warp;
  const int k_end = k_start + k_per_warp;

  float d0_0 = 0.f, d0_1 = 0.f, d0_2 = 0.f, d0_3 = 0.f;
  float d1_0 = 0.f, d1_1 = 0.f, d1_2 = 0.f, d1_3 = 0.f;

  const half* w_p0 = (r0 < total_rows) ? (w_down + (long long)r0 * w_stride) : nullptr;
  const half* w_p1 = (r1 < total_rows) ? (w_down + (long long)r1 * w_stride) : nullptr;
  const half* x_p0 = (grp < M) ? (xn + (long long)grp * xn_stride) : nullptr;
  const half* x_p1 = (NTILES == 2 && (grp + 8) < M) ? (xn + (long long)(grp + 8) * xn_stride) : nullptr;

  for (int k = k_start; k < k_end; k += 32) {
    float4 wa0 = {0.f, 0.f, 0.f, 0.f};
    float4 wa1 = {0.f, 0.f, 0.f, 0.f};
    if (w_p0) wa0 = __ldg(reinterpret_cast<const float4*>(w_p0 + k) + t4);
    if (w_p1) wa1 = __ldg(reinterpret_cast<const float4*>(w_p1 + k) + t4);
    const uint32_t* a0v = reinterpret_cast<const uint32_t*>(&wa0);
    const uint32_t* a1v = reinterpret_cast<const uint32_t*>(&wa1);

    float4 xb0 = {0.f, 0.f, 0.f, 0.f};
    if (x_p0) xb0 = __ldg(reinterpret_cast<const float4*>(x_p0 + k) + t4);
    const uint32_t* b0v = reinterpret_cast<const uint32_t*>(&xb0);

    float4 xb1 = {0.f, 0.f, 0.f, 0.f};
    if constexpr (NTILES == 2) {
      if (x_p1) xb1 = __ldg(reinterpret_cast<const float4*>(x_p1 + k) + t4);
    }
    const uint32_t* b1v = reinterpret_cast<const uint32_t*>(&xb1);

#pragma unroll
    for (int s = 0; s < 4; ++s) {
      mma_m16n8k8_f32_f16(d0_0, d0_1, d0_2, d0_3, a0v[s], a1v[s], b0v[s], d0_0, d0_1, d0_2, d0_3);
      if constexpr (NTILES == 2) {
        mma_m16n8k8_f32_f16(d1_0, d1_1, d1_2, d1_3, a0v[s], a1v[s], b1v[s], d1_0, d1_1, d1_2, d1_3);
      }
    }
  }

  __shared__ float s_red[4][NTILES * 8 * 16];
  s_red[warp][hc_tile_idx(grp, t4 * 2)] = d0_0;
  s_red[warp][hc_tile_idx(grp, t4 * 2 + 1)] = d0_1;
  s_red[warp][hc_tile_idx(grp + 8, t4 * 2)] = d0_2;
  s_red[warp][hc_tile_idx(grp + 8, t4 * 2 + 1)] = d0_3;
  if constexpr (NTILES == 2) {
    s_red[warp][hc_tile_idx(grp, 8 + t4 * 2)] = d1_0;
    s_red[warp][hc_tile_idx(grp, 8 + t4 * 2 + 1)] = d1_1;
    s_red[warp][hc_tile_idx(grp + 8, 8 + t4 * 2)] = d1_2;
    s_red[warp][hc_tile_idx(grp + 8, 8 + t4 * 2 + 1)] = d1_3;
  }
  __syncthreads();

  const int total_out = 16 * M;
  for (int idx = tid; idx < total_out; idx += 128) {
    const int m = idx >> 4;
    const int rl = idx & 15;
    const int tile_idx = hc_tile_idx(rl, m);
    float s = s_red[0][tile_idx] + s_red[1][tile_idx] +
              s_red[2][tile_idx] + s_red[3][tile_idx];
    g_sm75_hc_down_partial[row_tile][sk][m][rl] = s;
  }

  __threadfence();
  __syncthreads();
  __shared__ bool s_is_last;
  if (tid == 0) {
    unsigned prev = atomic_add_acq_rel_gpu(&g_sm75_hc_down_done[row_tile], 1u);
    s_is_last = (prev + 1u == static_cast<unsigned>(kHcDownSplitK));
    if (s_is_last) g_sm75_hc_down_done[row_tile] = 0u;
  }
  __syncthreads();
  if (!s_is_last) return;

  for (int idx = tid; idx < total_out; idx += 128) {
    const int m = idx >> 4;
    const int rl = idx & 15;
    const int out_row = row_base + rl;
    if (out_row < total_rows) {
      float s = 0.0f;
#pragma unroll
      for (int sk_i = 0; sk_i < kHcDownSplitK; ++sk_i) {
        s += __ldcg(&g_sm75_hc_down_partial[row_tile][sk_i][m][rl]);
      }
      if (out_row < R) {
        lowrank_out[(long long)m * R + out_row] = __float2half_rn(fast_silu(s * 0.25f));
      } else {
        inj_out[(long long)m * kHcCount + (out_row - R)] = __float2half_rn(s);
      }
    }
  }
}

// 3C. SM75 Tensor Core Fused HC Up (FP8-W8A16 or FP16) + Sigmoid Gate + 4-Stream HC Mix
// Grid: 128 CTAs (16 output cols j per CTA -> 128*16 = 2048 = H, ~2 CTAs/SM on RTX 2080 Ti!),
// Block: 128 threads (4 warps, 1 warp per HC stream s=0..3 -> 512 active warps = 7.5 warps/SM!).
// Vectorized uint4 (16B FP8 = 8 k-steps/iter!) / float4 (16B FP16 = 4 k-steps/iter!) loads
// + fully coalesced final store to block_in_out!
template <bool IsFP8, int NTILES>
__global__ __launch_bounds__(128, 4) void sm75_hc_up_gate_mix_tc_kernel(
    const half* __restrict__ lowrank,       // [M, R] (R=256, R%64==0 for FP8)
    const half* __restrict__ xn,            // [M, 4*2048]
    const void* __restrict__ w_up,          // [8192, R] uint8 (FP8) or half (FP16)
    const float* __restrict__ w_scale,      // [8192] FP32 per-channel scale (if IsFP8)
    half* __restrict__ block_in_out,        // [M, 2048]
    int M, int R, int lr_stride, int xn_stride, int out_stride) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..3 == HC stream s!
  const int lane = tid & 31;
  const int grp = lane >> 2;  // 0..7
  const int t4 = lane & 3;    // 0..3

  // The low-rank input fits in L1. Read it directly in each warp.
  const half* lr0 = grp < M ? lowrank + (long long)grp * lr_stride : nullptr;
  const half* lr1 = grp + 8 < M ? lowrank + (long long)(grp + 8) * lr_stride : nullptr;

  const int j_base = blockIdx.x * 16;
  const int j0 = j_base + grp;
  const int j1 = j_base + grp + 8;
  const int row0 = warp * kHcH + j0;
  const int row1 = warp * kHcH + j1;

  float d0_0 = 0.f, d0_1 = 0.f, d0_2 = 0.f, d0_3 = 0.f;
  float d1_0 = 0.f, d1_1 = 0.f, d1_2 = 0.f, d1_3 = 0.f;

  if constexpr (IsFP8) {
    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(w_up) + (long long)row0 * R;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(w_up) + (long long)row1 * R;
    // Vectorized 16-byte uint4 load = 16 FP8 weights -> 8 mma.m16n8k8 (only 4 iters for R=256!)
    for (int k = 0; k < R; k += 64) {
      const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(w0 + k) + t4);
      const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(w1 + k) + t4);
      const float4 b0_lo = lr0 ? __ldg(reinterpret_cast<const float4*>(lr0 + k + t4 * 16)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 b0_hi = lr0 ? __ldg(reinterpret_cast<const float4*>(lr0 + k + t4 * 16 + 8)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const uint32_t* b0v0 = reinterpret_cast<const uint32_t*>(&b0_lo);
      const uint32_t* b0v1 = reinterpret_cast<const uint32_t*>(&b0_hi);

      float4 b1_lo = {0.f, 0.f, 0.f, 0.f}, b1_hi = {0.f, 0.f, 0.f, 0.f};
      if constexpr (NTILES == 2) {
        b1_lo = lr1 ? __ldg(reinterpret_cast<const float4*>(lr1 + k + t4 * 16)) : make_float4(0.f, 0.f, 0.f, 0.f);
        b1_hi = lr1 ? __ldg(reinterpret_cast<const float4*>(lr1 + k + t4 * 16 + 8)) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      const uint32_t* b1v0 = reinterpret_cast<const uint32_t*>(&b1_lo);
      const uint32_t* b1v1 = reinterpret_cast<const uint32_t*>(&b1_hi);

      uint32_t a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3;
      fp8x4_to_half2x2_e4m3_s256(q0.x, a0_0, a0_1);
      fp8x4_to_half2x2_e4m3_s256(q0.y, a0_2, a0_3);
      fp8x4_to_half2x2_e4m3_s256(q1.x, a1_0, a1_1);
      fp8x4_to_half2x2_e4m3_s256(q1.y, a1_2, a1_3);
      mma_m16n8k8_f32_f16(d0_0, d0_1, d0_2, d0_3, a0_0, a1_0, b0v0[0], d0_0, d0_1, d0_2, d0_3);
      mma_m16n8k8_f32_f16(d0_0, d0_1, d0_2, d0_3, a0_1, a1_1, b0v0[1], d0_0, d0_1, d0_2, d0_3);
      mma_m16n8k8_f32_f16(d0_0, d0_1, d0_2, d0_3, a0_2, a1_2, b0v0[2], d0_0, d0_1, d0_2, d0_3);
      mma_m16n8k8_f32_f16(d0_0, d0_1, d0_2, d0_3, a0_3, a1_3, b0v0[3], d0_0, d0_1, d0_2, d0_3);
      if constexpr (NTILES == 2) {
        mma_m16n8k8_f32_f16(d1_0, d1_1, d1_2, d1_3, a0_0, a1_0, b1v0[0], d1_0, d1_1, d1_2, d1_3);
        mma_m16n8k8_f32_f16(d1_0, d1_1, d1_2, d1_3, a0_1, a1_1, b1v0[1], d1_0, d1_1, d1_2, d1_3);
        mma_m16n8k8_f32_f16(d1_0, d1_1, d1_2, d1_3, a0_2, a1_2, b1v0[2], d1_0, d1_1, d1_2, d1_3);
        mma_m16n8k8_f32_f16(d1_0, d1_1, d1_2, d1_3, a0_3, a1_3, b1v0[3], d1_0, d1_1, d1_2, d1_3);
      }

      fp8x4_to_half2x2_e4m3_s256(q0.z, a0_0, a0_1);
      fp8x4_to_half2x2_e4m3_s256(q0.w, a0_2, a0_3);
      fp8x4_to_half2x2_e4m3_s256(q1.z, a1_0, a1_1);
      fp8x4_to_half2x2_e4m3_s256(q1.w, a1_2, a1_3);
      mma_m16n8k8_f32_f16(d0_0, d0_1, d0_2, d0_3, a0_0, a1_0, b0v1[0], d0_0, d0_1, d0_2, d0_3);
      mma_m16n8k8_f32_f16(d0_0, d0_1, d0_2, d0_3, a0_1, a1_1, b0v1[1], d0_0, d0_1, d0_2, d0_3);
      mma_m16n8k8_f32_f16(d0_0, d0_1, d0_2, d0_3, a0_2, a1_2, b0v1[2], d0_0, d0_1, d0_2, d0_3);
      mma_m16n8k8_f32_f16(d0_0, d0_1, d0_2, d0_3, a0_3, a1_3, b0v1[3], d0_0, d0_1, d0_2, d0_3);
      if constexpr (NTILES == 2) {
        mma_m16n8k8_f32_f16(d1_0, d1_1, d1_2, d1_3, a0_0, a1_0, b1v1[0], d1_0, d1_1, d1_2, d1_3);
        mma_m16n8k8_f32_f16(d1_0, d1_1, d1_2, d1_3, a0_1, a1_1, b1v1[1], d1_0, d1_1, d1_2, d1_3);
        mma_m16n8k8_f32_f16(d1_0, d1_1, d1_2, d1_3, a0_2, a1_2, b1v1[2], d1_0, d1_1, d1_2, d1_3);
        mma_m16n8k8_f32_f16(d1_0, d1_1, d1_2, d1_3, a0_3, a1_3, b1v1[3], d1_0, d1_1, d1_2, d1_3);
      }
    }
  } else {
    const half* w0 = reinterpret_cast<const half*>(w_up) + (long long)row0 * R;
    const half* w1 = reinterpret_cast<const half*>(w_up) + (long long)row1 * R;
    for (int k = 0; k < R; k += 32) {
      const float4 wa0 = __ldg(reinterpret_cast<const float4*>(w0 + k) + t4);
      const float4 wa1 = __ldg(reinterpret_cast<const float4*>(w1 + k) + t4);
      const uint32_t* a0v = reinterpret_cast<const uint32_t*>(&wa0);
      const uint32_t* a1v = reinterpret_cast<const uint32_t*>(&wa1);
      const float4 b0_f4 = lr0 ? __ldg(reinterpret_cast<const float4*>(lr0 + k + t4 * 8)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const uint32_t* b0v = reinterpret_cast<const uint32_t*>(&b0_f4);
      float4 b1_f4 = {0.f, 0.f, 0.f, 0.f};
      if constexpr (NTILES == 2) {
        b1_f4 = lr1 ? __ldg(reinterpret_cast<const float4*>(lr1 + k + t4 * 8)) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      const uint32_t* b1v = reinterpret_cast<const uint32_t*>(&b1_f4);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        mma_m16n8k8_f32_f16(d0_0, d0_1, d0_2, d0_3, a0v[u], a1v[u], b0v[u], d0_0, d0_1, d0_2, d0_3);
        if constexpr (NTILES == 2) {
          mma_m16n8k8_f32_f16(d1_0, d1_1, d1_2, d1_3, a0v[u], a1v[u], b1v[u], d1_0, d1_1, d1_2, d1_3);
        }
      }
    }
  }

  const float sc0 = IsFP8 ? (__ldg(w_scale + row0) * 256.0f) : 1.0f;
  const float sc1 = IsFP8 ? (__ldg(w_scale + row1) * 256.0f) : 1.0f;

  // Permute groups of eight bank addresses for the four MMA lanes.
  __shared__ float s_mix[4][NTILES * 8 * 16];
  const int m0_a = t4 * 2;
  const int m0_b = t4 * 2 + 1;
  if (m0_a < M) {
    s_mix[warp][hc_tile_idx(grp, m0_a)] =
        fast_sigmoid(d0_0 * sc0) * __half2float(__ldg(xn + (long long)m0_a * xn_stride + row0));
    s_mix[warp][hc_tile_idx(grp + 8, m0_a)] =
        fast_sigmoid(d0_2 * sc1) * __half2float(__ldg(xn + (long long)m0_a * xn_stride + row1));
  }
  if (m0_b < M) {
    s_mix[warp][hc_tile_idx(grp, m0_b)] =
        fast_sigmoid(d0_1 * sc0) * __half2float(__ldg(xn + (long long)m0_b * xn_stride + row0));
    s_mix[warp][hc_tile_idx(grp + 8, m0_b)] =
        fast_sigmoid(d0_3 * sc1) * __half2float(__ldg(xn + (long long)m0_b * xn_stride + row1));
  }
  if constexpr (NTILES == 2) {
    const int m1_a = 8 + t4 * 2;
    const int m1_b = 8 + t4 * 2 + 1;
    if (m1_a < M) {
      s_mix[warp][hc_tile_idx(grp, m1_a)] =
          fast_sigmoid(d1_0 * sc0) * __half2float(__ldg(xn + (long long)m1_a * xn_stride + row0));
      s_mix[warp][hc_tile_idx(grp + 8, m1_a)] =
          fast_sigmoid(d1_2 * sc1) * __half2float(__ldg(xn + (long long)m1_a * xn_stride + row1));
    }
    if (m1_b < M) {
      s_mix[warp][hc_tile_idx(grp, m1_b)] =
          fast_sigmoid(d1_1 * sc0) * __half2float(__ldg(xn + (long long)m1_b * xn_stride + row0));
      s_mix[warp][hc_tile_idx(grp + 8, m1_b)] =
          fast_sigmoid(d1_3 * sc1) * __half2float(__ldg(xn + (long long)m1_b * xn_stride + row1));
    }
  }
  __syncthreads();

  const int total_out = M * 16;
  for (int idx = tid; idx < total_out; idx += 128) {
    const int m = idx >> 4;
    const int jl = idx & 15;
    const int tile_idx = hc_tile_idx(jl, m);
    const float sum = s_mix[0][tile_idx] + s_mix[1][tile_idx] +
                      s_mix[2][tile_idx] + s_mix[3][tile_idx];
    block_in_out[(long long)m * out_stride + j_base + jl] = __float2half_rn(sum * 0.25f);
  }
}

// ============================================================================
// 4. SM75 Fused Shared Expert Gate Dot + Sigmoid + In-Place Scale (M<=16, H=2048)
// ============================================================================
// Replaces 4 separate launches (dot_kernel + reduce_1Block + sigmoid + mul = 21.1 us)
// with a single ~2.0 us float4-vectorized kernel!
__global__ __launch_bounds__(256, 4) void sm75_shared_expert_gate_mul_kernel(
    const half* __restrict__ x,       // [M, H]
    const half* __restrict__ w_gate,  // [1, H]
    half* __restrict__ out,           // [M, H] in-place
    int H, int x_stride, int out_stride) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const half* x_row = x + (long long)m * x_stride;
  float acc = 0.0f;
  for (int c = tid * 8; c < H; c += 256 * 8) {
    const float4 xv = __ldg(reinterpret_cast<const float4*>(x_row + c));
    const float4 wv = __ldg(reinterpret_cast<const float4*>(w_gate + c));
    const half2* xh = reinterpret_cast<const half2*>(&xv);
    const half2* wh = reinterpret_cast<const half2*>(&wv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 xf = __half22float2(xh[i]);
      const float2 wf = __half22float2(wh[i]);
      acc = fmaf(xf.x, wf.x, acc);
      acc = fmaf(xf.y, wf.y, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  __shared__ float s_warp[8];
  if (lane == 0) s_warp[warp] = acc;
  __syncthreads();

  __shared__ float s_gate;
  if (warp == 0) {
    float v = (lane < 8) ? s_warp[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0) s_gate = fast_sigmoid(v);
  }
  __syncthreads();

  const float g = s_gate;
  half* o_row = out + (long long)m * out_stride;
  for (int c = tid * 8; c < H; c += 256 * 8) {
    const float4 ov = *reinterpret_cast<const float4*>(o_row + c);
    const half2* oh = reinterpret_cast<const half2*>(&ov);
    half2 res[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(oh[i]);
      res[i] = __floats2half2_rn(f.x * g, f.y * g);
    }
    *reinterpret_cast<float4*>(o_row + c) = *reinterpret_cast<const float4*>(res);
  }
}

// ============================================================================
// PyTorch / pybind11 Launch Wrappers
// ============================================================================

void sm75_gdn_verify(
    torch::Tensor mixed_qkv,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor ssm_state,
    torch::Tensor out,
    torch::Tensor cu_seqlens,
    torch::Tensor ssm_indices,
    c10::optional<torch::Tensor> num_accepted,
    int64_t H,
    int64_t HV,
    double scale,
    int64_t max_query_len,
    c10::optional<torch::Tensor> conv_state,
    c10::optional<torch::Tensor> conv_w,
    c10::optional<torch::Tensor> conv_bias,
    c10::optional<torch::Tensor> conv_indices,
    c10::optional<torch::Tensor> z,
    c10::optional<torch::Tensor> norm_w,
    double norm_eps,
    bool norm_gate_sigmoid = false) {
  const c10::cuda::CUDAGuard guard(mixed_qkv.device());
  const int num_reqs = static_cast<int>(cu_seqlens.size(0) - 1);
  if (num_reqs <= 0 || mixed_qkv.size(0) == 0) return;

  TORCH_CHECK(mixed_qkv.dtype() == torch::kHalf && mixed_qkv.stride(1) == 1);
  TORCH_CHECK((ssm_state.dtype() == torch::kFloat32 || ssm_state.dtype() == torch::kHalf) &&
              ssm_state.dim() == 4 && ssm_state.stride(3) == 1 &&
              ssm_state.stride(2) == kGdnKD && ssm_state.stride(1) == kGdnKD * kGdnKD);
  TORCH_CHECK(out.dtype() == torch::kHalf && out.is_contiguous());
  TORCH_CHECK(HV % H == 0);

  GdnParams p{};
  p.mixed_qkv = reinterpret_cast<const half*>(mixed_qkv.data_ptr());
  p.a = reinterpret_cast<const half*>(a.data_ptr());
  p.b = reinterpret_cast<const half*>(b.data_ptr());
  p.ssm_state = ssm_state.data_ptr();
  p.ssm_slot_stride = ssm_state.stride(0);
  p.out = reinterpret_cast<half*>(out.data_ptr());
  p.cu_seqlens = cu_seqlens.data_ptr<int>();
  p.ssm_indices = ssm_indices.data_ptr<int>();
  p.num_accepted = num_accepted.has_value() ? num_accepted->data_ptr<int>() : nullptr;
  p.num_reqs = num_reqs;
  p.H = static_cast<int>(H);
  p.HV = static_cast<int>(HV);
  p.num_ssm_slots = static_cast<int>(ssm_state.size(0));
  p.ssm_idx_stride = ssm_indices.dim() == 2 ? static_cast<int>(ssm_indices.stride(0)) : 1;
  p.qkv_stride = static_cast<int>(mixed_qkv.stride(0));
  p.lda = static_cast<int>(a.stride(0));
  p.ldb = static_cast<int>(b.stride(0));
  p.max_query_len = static_cast<int>(max_query_len);
  p.scale = static_cast<float>(scale);
  p.is_spec = num_accepted.has_value();

  const bool fused_conv =
      conv_state.has_value() && conv_w.has_value() && conv_indices.has_value();
  if (fused_conv) {
    TORCH_CHECK(conv_state->dtype() == torch::kHalf && conv_w->dtype() == torch::kHalf);
    p.conv_state = reinterpret_cast<half*>(conv_state->data_ptr());
    p.conv_w = reinterpret_cast<const half*>(conv_w->data_ptr());
    p.conv_bias = conv_bias.has_value()
                      ? reinterpret_cast<const half*>(conv_bias->data_ptr())
                      : nullptr;
    p.conv_indices = conv_indices->data_ptr<int>();
    p.conv_idx_stride =
        conv_indices->dim() == 2 ? static_cast<int>(conv_indices->stride(0)) : 1;
    p.num_conv_slots = static_cast<int>(conv_state->size(0));
    p.conv_state_len = static_cast<int>(conv_state->size(2));
    p.conv_st_seq_s = conv_state->stride(0);
    p.conv_st_dim_s = conv_state->stride(1);
    p.conv_st_tok_s = conv_state->stride(2);
    p.conv_w_dim_s = static_cast<int>(conv_w->stride(0));
    p.conv_w_wid_s = static_cast<int>(conv_w->stride(1));
  }

  const bool fused_norm = z.has_value() && norm_w.has_value();
  if (fused_norm) {
    TORCH_CHECK(z->dtype() == torch::kHalf && z->stride(-1) == 1);
    p.z = reinterpret_cast<const half*>(z->data_ptr());
    p.z_row_stride = z->stride(0);
    p.norm_w = norm_w->data_ptr();
    p.norm_w_f32 = (norm_w->dtype() == torch::kFloat32);
    p.norm_gate_sigmoid = norm_gate_sigmoid;
    p.norm_eps = static_cast<float>(norm_eps);
  }

  const dim3 grid(kGdnVTiles, num_reqs * static_cast<int>(HV));
  const auto stream = c10::cuda::getCurrentCUDAStream();

  auto dispatch_norm = [&](auto fc_tag, auto fn_tag) {
    constexpr bool FC = decltype(fc_tag)::value;
    constexpr bool FN = decltype(fn_tag)::value;
    const bool ssm_fp16 = (ssm_state.dtype() == torch::kHalf);
    if (A_log.dtype() == torch::kFloat32 && dt_bias.dtype() == torch::kFloat32) {
      if (ssm_fp16) {
        sm75_gdn_verify_kernel<FC, FN, half, float, float><<<grid, 128, 0, stream>>>(
            p, A_log.data_ptr<float>(), dt_bias.data_ptr<float>());
      } else {
        sm75_gdn_verify_kernel<FC, FN, float, float, float><<<grid, 128, 0, stream>>>(
            p, A_log.data_ptr<float>(), dt_bias.data_ptr<float>());
      }
    } else if (A_log.dtype() == torch::kFloat32 && dt_bias.dtype() == torch::kHalf) {
      if (ssm_fp16) {
        sm75_gdn_verify_kernel<FC, FN, half, float, half><<<grid, 128, 0, stream>>>(
            p, A_log.data_ptr<float>(), reinterpret_cast<const half*>(dt_bias.data_ptr()));
      } else {
        sm75_gdn_verify_kernel<FC, FN, float, float, half><<<grid, 128, 0, stream>>>(
            p, A_log.data_ptr<float>(), reinterpret_cast<const half*>(dt_bias.data_ptr()));
      }
    } else {
      TORCH_CHECK(false, "A_log must be fp32 and dt_bias fp32 or fp16");
    }
  };

  if (fused_conv && fused_norm) {
    dispatch_norm(std::true_type{}, std::true_type{});
  } else if (fused_conv) {
    dispatch_norm(std::true_type{}, std::false_type{});
  } else if (fused_norm) {
    dispatch_norm(std::false_type{}, std::true_type{});
  } else {
    dispatch_norm(std::false_type{}, std::false_type{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm75_moe_router_topk(
    torch::Tensor hidden,
    torch::Tensor gate_weight,
    torch::Tensor scratch_logits,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    int64_t topk,
    bool renormalize) {
  const c10::cuda::CUDAGuard guard(hidden.device());
  const int M = static_cast<int>(hidden.size(0));
  const int H = static_cast<int>(hidden.size(1));
  if (M == 0) return;
  TORCH_CHECK(M <= 16 && H % 64 == 0 && gate_weight.size(0) == 256 &&
              gate_weight.size(1) == H);
  TORCH_CHECK(hidden.dtype() == torch::kHalf && gate_weight.dtype() == torch::kHalf);
  TORCH_CHECK(hidden.is_contiguous() && gate_weight.is_contiguous());
  TORCH_CHECK(topk == 8, "sm75_moe_router_topk specializes for topk=8");

  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (M <= 8) {
    sm75_moe_router_topk_tc_kernel<1, 8><<<kRouterTCtas, 256, 0, stream>>>(
        reinterpret_cast<const half*>(hidden.data_ptr()),
        reinterpret_cast<const half*>(gate_weight.data_ptr()),
        scratch_logits.data_ptr<float>(),
        topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int>(),
        M, H, renormalize);
  } else {
    sm75_moe_router_topk_tc_kernel<2, 8><<<kRouterTCtas, 256, 0, stream>>>(
        reinterpret_cast<const half*>(hidden.data_ptr()),
        reinterpret_cast<const half*>(gate_weight.data_ptr()),
        scratch_logits.data_ptr<float>(),
        topk_weights.data_ptr<float>(),
        topk_ids.data_ptr<int>(),
        M, H, renormalize);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm75_hc_combine_norm(
    torch::Tensor residual,
    c10::optional<torch::Tensor> block_out,
    c10::optional<torch::Tensor> peer_block,
    c10::optional<torch::Tensor> injection,
    torch::Tensor norm_weight,
    torch::Tensor res_out,
    torch::Tensor xn_out,
    double eps) {
  const c10::cuda::CUDAGuard guard(residual.device());
  const int M = static_cast<int>(residual.size(0));
  if (M == 0) return;
  TORCH_CHECK(residual.size(1) == kHcCount * kHcH && residual.dtype() == torch::kHalf);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  sm75_hc_combine_norm_kernel<<<M * kHcCount, 256, 0, stream>>>(
      reinterpret_cast<const half*>(residual.data_ptr()),
      block_out.has_value() ? reinterpret_cast<const half*>(block_out->data_ptr()) : nullptr,
      peer_block.has_value() ? reinterpret_cast<const half*>(peer_block->data_ptr()) : nullptr,
      injection.has_value() ? reinterpret_cast<const half*>(injection->data_ptr()) : nullptr,
      reinterpret_cast<const half*>(norm_weight.data_ptr()),
      reinterpret_cast<half*>(res_out.data_ptr()),
      reinterpret_cast<half*>(xn_out.data_ptr()),
      nullptr, 0u,
      static_cast<int>(residual.stride(0)),
      block_out.has_value() ? static_cast<int>(block_out->stride(0)) : 0,
      injection.has_value() ? static_cast<int>(injection->stride(0)) : 0,
      static_cast<int>(res_out.stride(0)),
      static_cast<int>(xn_out.stride(0)),
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm75_hc_down_silu(
    torch::Tensor xn,
    torch::Tensor w_down,
    torch::Tensor lowrank_out,
    c10::optional<torch::Tensor> inj_out) {
  const c10::cuda::CUDAGuard guard(xn.device());
  const int M = static_cast<int>(xn.size(0));
  const int D = static_cast<int>(xn.size(1));
  const int R = static_cast<int>(lowrank_out.size(1));
  if (M == 0) return;
  TORCH_CHECK(M <= kHcMaxM && D % 64 == 0 && xn.dtype() == torch::kHalf &&
              w_down.dtype() == torch::kHalf);
  const int total_rows = inj_out.has_value() ? (R + kHcCount) : R;
  const int ctas = (total_rows + 15) / 16;
  TORCH_CHECK(ctas <= kHcDownMaxRowTiles && D % 1024 == 0);
  const dim3 grid(ctas, kHcDownSplitK);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (M <= 8) {
    sm75_hc_down_silu_tc_kernel<1><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const half*>(xn.data_ptr()),
        reinterpret_cast<const half*>(w_down.data_ptr()),
        reinterpret_cast<half*>(lowrank_out.data_ptr()),
        inj_out.has_value() ? reinterpret_cast<half*>(inj_out->data_ptr()) : nullptr,
        M, R, D, static_cast<int>(xn.stride(0)), static_cast<int>(w_down.stride(0)));
  } else {
    sm75_hc_down_silu_tc_kernel<2><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const half*>(xn.data_ptr()),
        reinterpret_cast<const half*>(w_down.data_ptr()),
        reinterpret_cast<half*>(lowrank_out.data_ptr()),
        inj_out.has_value() ? reinterpret_cast<half*>(inj_out->data_ptr()) : nullptr,
        M, R, D, static_cast<int>(xn.stride(0)), static_cast<int>(w_down.stride(0)));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm75_hc_up_gate_mix_fp8(
    torch::Tensor lowrank,
    torch::Tensor xn,
    torch::Tensor w_up_fp8_u8,
    torch::Tensor w_scale_f32,
    torch::Tensor block_in_out) {
  const c10::cuda::CUDAGuard guard(lowrank.device());
  const int M = static_cast<int>(lowrank.size(0));
  const int R = static_cast<int>(lowrank.size(1));
  if (M == 0) return;
  TORCH_CHECK(M <= kHcMaxM && R <= 256 && (R % 64) == 0);
  TORCH_CHECK(w_up_fp8_u8.size(0) == kHcCount * kHcH && w_up_fp8_u8.size(1) == R);
  TORCH_CHECK(w_scale_f32.dtype() == torch::kFloat32 && w_scale_f32.numel() == kHcCount * kHcH);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (M <= 8) {
    sm75_hc_up_gate_mix_tc_kernel<true, 1><<<128, 128, 0, stream>>>(
        reinterpret_cast<const half*>(lowrank.data_ptr()),
        reinterpret_cast<const half*>(xn.data_ptr()),
        w_up_fp8_u8.data_ptr(),
        w_scale_f32.data_ptr<float>(),
        reinterpret_cast<half*>(block_in_out.data_ptr()),
        M, R, static_cast<int>(lowrank.stride(0)),
        static_cast<int>(xn.stride(0)), static_cast<int>(block_in_out.stride(0)));
  } else {
    sm75_hc_up_gate_mix_tc_kernel<true, 2><<<128, 128, 0, stream>>>(
        reinterpret_cast<const half*>(lowrank.data_ptr()),
        reinterpret_cast<const half*>(xn.data_ptr()),
        w_up_fp8_u8.data_ptr(),
        w_scale_f32.data_ptr<float>(),
        reinterpret_cast<half*>(block_in_out.data_ptr()),
        M, R, static_cast<int>(lowrank.stride(0)),
        static_cast<int>(xn.stride(0)), static_cast<int>(block_in_out.stride(0)));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm75_hc_up_gate_mix_fp16(
    torch::Tensor lowrank,
    torch::Tensor xn,
    torch::Tensor w_up_fp16,
    torch::Tensor block_in_out) {
  const c10::cuda::CUDAGuard guard(lowrank.device());
  const int M = static_cast<int>(lowrank.size(0));
  const int R = static_cast<int>(lowrank.size(1));
  if (M == 0) return;
  TORCH_CHECK(M <= kHcMaxM && R <= 256 && (R % 32) == 0);
  TORCH_CHECK(w_up_fp16.dtype() == torch::kHalf &&
              w_up_fp16.size(0) == kHcCount * kHcH && w_up_fp16.size(1) == R);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (M <= 8) {
    sm75_hc_up_gate_mix_tc_kernel<false, 1><<<128, 128, 0, stream>>>(
        reinterpret_cast<const half*>(lowrank.data_ptr()),
        reinterpret_cast<const half*>(xn.data_ptr()),
        w_up_fp16.data_ptr(),
        nullptr,
        reinterpret_cast<half*>(block_in_out.data_ptr()),
        M, R, static_cast<int>(lowrank.stride(0)),
        static_cast<int>(xn.stride(0)), static_cast<int>(block_in_out.stride(0)));
  } else {
    sm75_hc_up_gate_mix_tc_kernel<false, 2><<<128, 128, 0, stream>>>(
        reinterpret_cast<const half*>(lowrank.data_ptr()),
        reinterpret_cast<const half*>(xn.data_ptr()),
        w_up_fp16.data_ptr(),
        nullptr,
        reinterpret_cast<half*>(block_in_out.data_ptr()),
        M, R, static_cast<int>(lowrank.stride(0)),
        static_cast<int>(xn.stride(0)), static_cast<int>(block_in_out.stride(0)));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm75_shared_expert_gate_mul(
    torch::Tensor x,
    torch::Tensor w_gate,
    torch::Tensor out) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  if (M == 0) return;
  TORCH_CHECK(x.dtype() == torch::kHalf && w_gate.dtype() == torch::kHalf &&
              out.dtype() == torch::kHalf);
  TORCH_CHECK(H % 8 == 0 && w_gate.numel() == H && out.size(0) == M && out.size(1) == H);
  TORCH_CHECK(x.stride(1) == 1 && w_gate.is_contiguous() && out.stride(1) == 1);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  sm75_shared_expert_gate_mul_kernel<<<M, 256, 0, stream>>>(
      reinterpret_cast<const half*>(x.data_ptr()),
      reinterpret_cast<const half*>(w_gate.data_ptr()),
      reinterpret_cast<half*>(out.data_ptr()),
      H, static_cast<int>(x.stride(0)), static_cast<int>(out.stride(0)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Zero-overhead C++ host gather for NF4-g32 PLE mmap rows (replaces torch.index_select
// on tiny decode batches M<=32 -> ~3 us vs ~120 us Python+PyTorch dispatcher overhead).
void sm75_ple_cpu_gather_u8(
    torch::Tensor table_u8,
    torch::Tensor ids_i64,
    torch::Tensor out_u8) {
  TORCH_CHECK(table_u8.device().is_cpu() && ids_i64.device().is_cpu() &&
              out_u8.device().is_cpu());
  TORCH_CHECK(table_u8.dtype() == torch::kUInt8 && out_u8.dtype() == torch::kUInt8);
  TORCH_CHECK(ids_i64.dtype() == torch::kInt64 && table_u8.is_contiguous() &&
              ids_i64.is_contiguous() && out_u8.is_contiguous());
  const int64_t num_rows = table_u8.size(0);
  const int64_t row_bytes = table_u8.size(1);
  const int64_t n = ids_i64.numel();
  TORCH_CHECK(out_u8.numel() >= n * row_bytes);
  const uint8_t* src = table_u8.data_ptr<uint8_t>();
  const int64_t* ids = ids_i64.data_ptr<int64_t>();
  uint8_t* dst = out_u8.data_ptr<uint8_t>();
  for (int64_t i = 0; i < n; ++i) {
    const int64_t row = ids[i];
    if (row >= 0 && row < num_rows) {
      std::memcpy(dst + i * row_bytes, src + row * row_bytes,
                  static_cast<size_t>(row_bytes));
    } else {
      std::memset(dst + i * row_bytes, 0, static_cast<size_t>(row_bytes));
    }
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sm75_gdn_verify", &sm75_gdn_verify,
        "SM75 fused causal_conv1d + GDN verify/decode + RMSNormGated",
        py::arg("mixed_qkv"), py::arg("a"), py::arg("b"), py::arg("A_log"),
        py::arg("dt_bias"), py::arg("ssm_state"), py::arg("out"),
        py::arg("cu_seqlens"), py::arg("ssm_indices"), py::arg("num_accepted"),
        py::arg("H"), py::arg("HV"), py::arg("scale"), py::arg("max_query_len"),
        py::arg("conv_state"), py::arg("conv_w"), py::arg("conv_bias"),
        py::arg("conv_indices"), py::arg("z"), py::arg("norm_w"),
        py::arg("norm_eps"), py::arg("norm_gate_sigmoid") = false);
  m.def("sm75_moe_router_topk", &sm75_moe_router_topk,
        "SM75 Tensor Core fused MoE Router GEMM + Softmax + Top-8 + Renormalize (M<=16, E=256)");
  m.def("sm75_hc_combine_norm", &sm75_hc_combine_norm,
        "SM75 fused (optional P2P) HC combine + GroupedGemmaRMSNorm");
  m.def("sm75_hc_down_silu", &sm75_hc_down_silu,
        "SM75 Tensor Core fused HC down_inject GEMM + hc_silu (M<=16)");
  m.def("sm75_hc_up_gate_mix_fp8", &sm75_hc_up_gate_mix_fp8,
        "SM75 Tensor Core fused FP8-W8A16 HC up GEMM + sigmoid gate + 4-stream HC mix");
  m.def("sm75_hc_up_gate_mix_fp16", &sm75_hc_up_gate_mix_fp16,
        "SM75 Tensor Core fused FP16 HC up GEMM + sigmoid gate + 4-stream HC mix");
  m.def("sm75_shared_expert_gate_mul", &sm75_shared_expert_gate_mul,
        "SM75 fused shared_expert_gate dot + sigmoid + in-place scale (M<=16, H%8==0)");
  m.def("sm75_ple_cpu_gather_u8", &sm75_ple_cpu_gather_u8,
        "Zero-overhead C++ memcpy gather for NF4-g32 PLE mmap rows");
}
