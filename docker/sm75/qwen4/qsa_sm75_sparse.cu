#include <torch/extension.h>
#include <type_traits>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

namespace {

__device__ __forceinline__ void decode_fp8x4_to_half2x2(
    uint32_t x,
    uint32_t& h01,
    uint32_t& h23
) {
    uint32_t rot, high;
    asm("shf.r.wrap.b32 %0, %1, %1, 1;" : "=r"(rot) : "r"(x));
    asm("lop3.b32 %0, %1, %2, 0x80808080, 0xE4;" : "=r"(high) : "r"(x), "r"(rot));
    asm("prmt.b32 %0, %1, %2, 0x5043;" : "=r"(h01) : "r"(rot), "r"(high));
    asm("prmt.b32 %0, %1, %2, 0x7261;" : "=r"(h23) : "r"(rot), "r"(high));
    h01 &= 0xBF80BF80u;
    h23 &= 0xBF80BF80u;
}

__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1,
    uint32_t b0,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ uint32_t pack_half2_u32(half a, half b) {
    uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

__device__ __forceinline__ void load_decode_kv_tile(
    const uint8_t* __restrict__ cache_ptr,
    const int64_t* __restrict__ s_off,
    const uint8_t* __restrict__ s_valid,
    half s_kv[16][264],
    int tid
) {
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int idx = tid + k * 128;
        int j = idx >> 4;
        int d = (idx & 15) << 4;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&s_kv[j][d]);
        if (s_valid[j] != 0) {
            uint4 raw = *reinterpret_cast<const uint4*>(cache_ptr + s_off[j] + d);
            uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
            decode_fp8x4_to_half2x2(raw.x, h0, h1);
            decode_fp8x4_to_half2x2(raw.y, h2, h3);
            decode_fp8x4_to_half2x2(raw.z, h4, h5);
            decode_fp8x4_to_half2x2(raw.w, h6, h7);
            *reinterpret_cast<uint4*>(dst) = make_uint4(h0, h1, h2, h3);
            *reinterpret_cast<uint4*>(dst + 4) = make_uint4(h4, h5, h6, h7);
        } else {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst) = z;
            *reinterpret_cast<uint4*>(dst + 4) = z;
        }
    }
}

// ============================================================================
// 1. Single-pass PTX m16n8k8 QSA Sparse Attention (Prefill & large-N batches)
// ============================================================================
__global__ __launch_bounds__(128, 4) void qsa_sparse_paged_sm75_mma_kernel(
    const half* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_cache_ptr,
    const uint8_t* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ indices_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    const half* __restrict__ output_gate_ptr,
    half* __restrict__ out_ptr,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_k_block,
    int64_t stride_k_token,
    int64_t stride_v_block,
    int64_t stride_v_token,
    int64_t stride_idx_row,
    int64_t stride_table_req,
    int64_t stride_gate_row,
    int64_t stride_gate_head,
    int64_t stride_out_row,
    int64_t stride_out_head,
    int num_cache_blocks,
    int num_requests,
    int page_size,
    int page_table_width,
    int topk,
    float eff_qk_scale_log2e,
    float eff_v_scale
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    const int raw_vc = indices_ptr[static_cast<int64_t>(row) * stride_idx_row + topk];
    const int valid_count = raw_vc < topk ? raw_vc : topk;
    if (valid_count <= 0) {
        const half zero_h = __float2half(0.0f);
        #pragma unroll
        for (int i = tid; i < 8 * 256; i += 128) {
            int h = i >> 8;
            int d = i & 255;
            out_ptr[static_cast<int64_t>(row) * stride_out_row + static_cast<int64_t>(h) * stride_out_head + d] = zero_h;
        }
        return;
    }

    __shared__ __align__(16) half s_kv[16][264];
    __shared__ __align__(16) float s_qk[4][16][8];
    __shared__ __align__(16) half s_p[8][16];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_alpha[8];
    __shared__ int64_t s_k_off[16];
    __shared__ int64_t s_v_off[16];
    __shared__ uint8_t s_valid[16];

    const int d_warp = warp_id * 64;
    const half* q_head_ptr = q_ptr + static_cast<int64_t>(row) * stride_q_row
                                   + static_cast<int64_t>(group_id) * stride_q_head
                                   + d_warp;
    uint32_t q_frag[8];
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        q_frag[kk] = *reinterpret_cast<const uint32_t*>(q_head_ptr + kk * 8 + tid_in_g * 2);
    }

    float acc[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        acc[c][0] = 0.0f;
        acc[c][1] = 0.0f;
        acc[c][2] = 0.0f;
        acc[c][3] = 0.0f;
    }

    if (tid < 8) {
        s_m[tid] = -1.0e20f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }

    const int req_id = token_to_req_ptr[row];
    const bool req_valid = (req_id >= 0) && (req_id < num_requests);
    const int64_t table_row_base = static_cast<int64_t>(req_valid ? req_id : 0) * stride_table_req;
    const int64_t idx_row_base = static_cast<int64_t>(row) * stride_idx_row;

    const int h0 = tid_in_g * 2;
    const int h1 = h0 + 1;

    __syncthreads();

    for (int t = 0; t < valid_count; t += 16) {
        if (tid < 16) {
            int idx_pos = t + tid;
            uint8_t v = 0;
            int64_t k_off = 0;
            int64_t v_off = 0;
            if (req_valid && idx_pos < valid_count) {
                int tok = indices_ptr[idx_row_base + idx_pos];
                if (tok >= 0) {
                    int logical_page = tok / page_size;
                    int page_off = tok - logical_page * page_size;
                    if (logical_page < page_table_width) {
                        int phys_page = block_table_ptr[table_row_base + logical_page];
                        if (phys_page >= 0 && phys_page < num_cache_blocks) {
                            v = 1;
                            k_off = static_cast<int64_t>(phys_page) * stride_k_block +
                                    static_cast<int64_t>(page_off) * stride_k_token;
                            v_off = static_cast<int64_t>(phys_page) * stride_v_block +
                                    static_cast<int64_t>(page_off) * stride_v_token;
                        }
                    }
                }
            }
            s_valid[tid] = v;
            s_k_off[tid] = k_off;
            s_v_off[tid] = v_off;
        }
        __syncthreads();

        load_decode_kv_tile(k_cache_ptr, s_k_off, s_valid, s_kv, tid);
        __syncthreads();

        {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int d_col = d_warp + kk * 8 + tid_in_g * 2;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][d_col]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id + 8][d_col]);
                mma_m16n8k8_f32_f16(c0, c1, c2, c3, a0, a1, q_frag[kk], c0, c1, c2, c3);
            }
            s_qk[warp_id][group_id][h0] = c0;
            s_qk[warp_id][group_id][h1] = c1;
            s_qk[warp_id][group_id + 8][h0] = c2;
            s_qk[warp_id][group_id + 8][h1] = c3;
        }
        __syncthreads();

        {
            const int h = tid >> 4;
            const int j = tid & 15;
            const bool valid = (s_valid[j] != 0);
            float score = -1.0e20f;
            if (valid) {
                score = (s_qk[0][j][h] + s_qk[1][j][h] + s_qk[2][j][h] + s_qk[3][j][h]) * eff_qk_scale_log2e;
            }
            float tmax = score;
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1, 16));

            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, tmax);
            const float alpha = exp2f(m_old - m_new);
            const float p = valid ? exp2f(score - m_new) : 0.0f;

            float psum = p;
            psum += __shfl_xor_sync(0xffffffffu, psum, 8, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1, 16);

            if (j == 0) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * alpha + psum;
                s_alpha[h] = alpha;
            }
            s_p[h][j] = __float2half(p);
        }

        load_decode_kv_tile(v_cache_ptr, s_v_off, s_valid, s_kv, tid);
        __syncthreads();

        {
            const float a0_scale = s_alpha[h0];
            const float a1_scale = s_alpha[h1];
            const uint32_t p_frag0 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][tid_in_g * 2]);
            const uint32_t p_frag1 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][8 + tid_in_g * 2]);
            const int k0 = tid_in_g * 2;
            const int k1 = k0 + 1;
            const int k2 = 8 + k0;
            const int k3 = k2 + 1;

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[c][0] *= a0_scale;
                acc[c][1] *= a1_scale;
                acc[c][2] *= a0_scale;
                acc[c][3] *= a1_scale;

                const int d0 = d_warp + c * 16 + group_id;
                const int d1 = d0 + 8;

                uint32_t v0_a0 = pack_half2_u32(s_kv[k0][d0], s_kv[k1][d0]);
                uint32_t v0_a1 = pack_half2_u32(s_kv[k0][d1], s_kv[k1][d1]);
                mma_m16n8k8_f32_f16(
                    acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                    v0_a0, v0_a1, p_frag0,
                    acc[c][0], acc[c][1], acc[c][2], acc[c][3]
                );

                uint32_t v1_a0 = pack_half2_u32(s_kv[k2][d0], s_kv[k3][d0]);
                uint32_t v1_a1 = pack_half2_u32(s_kv[k2][d1], s_kv[k3][d1]);
                mma_m16n8k8_f32_f16(
                    acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                    v1_a0, v1_a1, p_frag1,
                    acc[c][0], acc[c][1], acc[c][2], acc[c][3]
                );
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (s_l[h0] > 0.0f) ? (eff_v_scale / s_l[h0]) : 0.0f;
    const float inv_l1 = (s_l[h1] > 0.0f) ? (eff_v_scale / s_l[h1]) : 0.0f;
    const int64_t gate_row_base = static_cast<int64_t>(row) * stride_gate_row;
    const int64_t out_row_base = static_cast<int64_t>(row) * stride_out_row;
    const half* gate_h0 = output_gate_ptr + gate_row_base + static_cast<int64_t>(h0) * stride_gate_head;
    const half* gate_h1 = output_gate_ptr + gate_row_base + static_cast<int64_t>(h1) * stride_gate_head;
    half* out_h0 = out_ptr + out_row_base + static_cast<int64_t>(h0) * stride_out_head;
    half* out_h1 = out_ptr + out_row_base + static_cast<int64_t>(h1) * stride_out_head;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int d0 = d_warp + c * 16 + group_id;
        const int d1 = d0 + 8;

        float g00 = __half2float(gate_h0[d0]);
        float g01 = __half2float(gate_h1[d0]);
        float g10 = __half2float(gate_h0[d1]);
        float g11 = __half2float(gate_h1[d1]);

        out_h0[d0] = __float2half((acc[c][0] * inv_l0) / (1.0f + __expf(-g00)));
        out_h1[d0] = __float2half((acc[c][1] * inv_l1) / (1.0f + __expf(-g01)));
        out_h0[d1] = __float2half((acc[c][2] * inv_l0) / (1.0f + __expf(-g10)));
        out_h1[d1] = __float2half((acc[c][3] * inv_l1) / (1.0f + __expf(-g11)));
    }
}

// ============================================================================
// 2. Split-K PTX m16n8k8 QSA Sparse Attention for Decode (CUDA-Graph safe)
// ============================================================================
__global__ __launch_bounds__(128, 4) void qsa_sparse_paged_sm75_decode_splitk_kernel(
    const half* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_cache_ptr,
    const uint8_t* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ indices_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_k_block,
    int64_t stride_k_token,
    int64_t stride_v_block,
    int64_t stride_v_token,
    int64_t stride_idx_row,
    int64_t stride_table_req,
    int num_cache_blocks,
    int num_requests,
    int page_size,
    int page_table_width,
    int topk,
    int num_splits,
    float eff_qk_scale_log2e
) {
    const int row = blockIdx.x;
    const int split_id = blockIdx.y;
    const int tid = threadIdx.x;

    const int raw_vc = indices_ptr[static_cast<int64_t>(row) * stride_idx_row + topk];
    const int valid_count = raw_vc < topk ? raw_vc : topk;

    const int64_t split_base = static_cast<int64_t>(row) * num_splits + split_id;
    if (valid_count <= 0) {
        if (tid < 8) {
            partial_m_ptr[split_base * 8 + tid] = -1.0e20f;
            partial_l_ptr[split_base * 8 + tid] = 0.0f;
        }
        return;
    }

    const int num_tiles = (valid_count + 15) >> 4;
    const int tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
    const int t_start = split_id * tiles_per_split * 16;
    if (t_start >= valid_count) {
        if (tid < 8) {
            partial_m_ptr[split_base * 8 + tid] = -1.0e20f;
            partial_l_ptr[split_base * 8 + tid] = 0.0f;
        }
        return;
    }
    const int t_end_raw = (split_id + 1) * tiles_per_split * 16;
    const int t_end = t_end_raw < valid_count ? t_end_raw : valid_count;

    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    __shared__ __align__(16) half s_kv[16][264];
    __shared__ __align__(16) float s_qk[4][16][8];
    __shared__ __align__(16) half s_p[8][16];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_alpha[8];
    __shared__ int64_t s_k_off[16];
    __shared__ int64_t s_v_off[16];
    __shared__ uint8_t s_valid[16];

    const int d_warp = warp_id * 64;
    const half* q_head_ptr = q_ptr + static_cast<int64_t>(row) * stride_q_row
                                   + static_cast<int64_t>(group_id) * stride_q_head
                                   + d_warp;
    uint32_t q_frag[8];
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        q_frag[kk] = *reinterpret_cast<const uint32_t*>(q_head_ptr + kk * 8 + tid_in_g * 2);
    }

    float acc[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        acc[c][0] = 0.0f;
        acc[c][1] = 0.0f;
        acc[c][2] = 0.0f;
        acc[c][3] = 0.0f;
    }

    if (tid < 8) {
        s_m[tid] = -1.0e20f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }

    const int req_id = token_to_req_ptr[row];
    const bool req_valid = (req_id >= 0) && (req_id < num_requests);
    const int64_t table_row_base = static_cast<int64_t>(req_valid ? req_id : 0) * stride_table_req;
    const int64_t idx_row_base = static_cast<int64_t>(row) * stride_idx_row;

    const int h0 = tid_in_g * 2;
    const int h1 = h0 + 1;

    __syncthreads();

    for (int t = t_start; t < t_end; t += 16) {
        if (tid < 16) {
            int idx_pos = t + tid;
            uint8_t v = 0;
            int64_t k_off = 0;
            int64_t v_off = 0;
            if (req_valid && idx_pos < t_end) {
                int tok = indices_ptr[idx_row_base + idx_pos];
                if (tok >= 0) {
                    int logical_page = tok / page_size;
                    int page_off = tok - logical_page * page_size;
                    if (logical_page < page_table_width) {
                        int phys_page = block_table_ptr[table_row_base + logical_page];
                        if (phys_page >= 0 && phys_page < num_cache_blocks) {
                            v = 1;
                            k_off = static_cast<int64_t>(phys_page) * stride_k_block +
                                    static_cast<int64_t>(page_off) * stride_k_token;
                            v_off = static_cast<int64_t>(phys_page) * stride_v_block +
                                    static_cast<int64_t>(page_off) * stride_v_token;
                        }
                    }
                }
            }
            s_valid[tid] = v;
            s_k_off[tid] = k_off;
            s_v_off[tid] = v_off;
        }
        __syncthreads();

        load_decode_kv_tile(k_cache_ptr, s_k_off, s_valid, s_kv, tid);
        __syncthreads();

        {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int d_col = d_warp + kk * 8 + tid_in_g * 2;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][d_col]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id + 8][d_col]);
                mma_m16n8k8_f32_f16(c0, c1, c2, c3, a0, a1, q_frag[kk], c0, c1, c2, c3);
            }
            s_qk[warp_id][group_id][h0] = c0;
            s_qk[warp_id][group_id][h1] = c1;
            s_qk[warp_id][group_id + 8][h0] = c2;
            s_qk[warp_id][group_id + 8][h1] = c3;
        }
        __syncthreads();

        {
            const int h = tid >> 4;
            const int j = tid & 15;
            const bool valid = (s_valid[j] != 0);
            float score = -1.0e20f;
            if (valid) {
                score = (s_qk[0][j][h] + s_qk[1][j][h] + s_qk[2][j][h] + s_qk[3][j][h]) * eff_qk_scale_log2e;
            }
            float tmax = score;
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1, 16));

            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, tmax);
            const float alpha = exp2f(m_old - m_new);
            const float p = valid ? exp2f(score - m_new) : 0.0f;

            float psum = p;
            psum += __shfl_xor_sync(0xffffffffu, psum, 8, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1, 16);

            if (j == 0) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * alpha + psum;
                s_alpha[h] = alpha;
            }
            s_p[h][j] = __float2half(p);
        }

        load_decode_kv_tile(v_cache_ptr, s_v_off, s_valid, s_kv, tid);
        __syncthreads();

        {
            const float a0_scale = s_alpha[h0];
            const float a1_scale = s_alpha[h1];
            const uint32_t p_frag0 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][tid_in_g * 2]);
            const uint32_t p_frag1 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][8 + tid_in_g * 2]);
            const int k0 = tid_in_g * 2;
            const int k1 = k0 + 1;
            const int k2 = 8 + k0;
            const int k3 = k2 + 1;

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[c][0] *= a0_scale;
                acc[c][1] *= a1_scale;
                acc[c][2] *= a0_scale;
                acc[c][3] *= a1_scale;

                const int d0 = d_warp + c * 16 + group_id;
                const int d1 = d0 + 8;

                uint32_t v0_a0 = pack_half2_u32(s_kv[k0][d0], s_kv[k1][d0]);
                uint32_t v0_a1 = pack_half2_u32(s_kv[k0][d1], s_kv[k1][d1]);
                mma_m16n8k8_f32_f16(
                    acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                    v0_a0, v0_a1, p_frag0,
                    acc[c][0], acc[c][1], acc[c][2], acc[c][3]
                );

                uint32_t v1_a0 = pack_half2_u32(s_kv[k2][d0], s_kv[k3][d0]);
                uint32_t v1_a1 = pack_half2_u32(s_kv[k2][d1], s_kv[k3][d1]);
                mma_m16n8k8_f32_f16(
                    acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                    v1_a0, v1_a1, p_frag1,
                    acc[c][0], acc[c][1], acc[c][2], acc[c][3]
                );
            }
        }
        __syncthreads();
    }

    if (tid < 8) {
        partial_m_ptr[split_base * 8 + tid] = s_m[tid];
        partial_l_ptr[split_base * 8 + tid] = s_l[tid];
    }

    float* po_h0 = partial_o_ptr + (split_base * 8 + h0) * 256;
    float* po_h1 = partial_o_ptr + (split_base * 8 + h1) * 256;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int d0 = d_warp + c * 16 + group_id;
        const int d1 = d0 + 8;
        po_h0[d0] = acc[c][0];
        po_h1[d0] = acc[c][1];
        po_h0[d1] = acc[c][2];
        po_h1[d1] = acc[c][3];
    }
}

__global__ __launch_bounds__(256) void qsa_sparse_paged_sm75_decode_merge_kernel(
    const float* __restrict__ partial_o_ptr,
    const float* __restrict__ partial_m_ptr,
    const float* __restrict__ partial_l_ptr,
    const half* __restrict__ output_gate_ptr,
    half* __restrict__ out_ptr,
    int64_t stride_gate_row,
    int64_t stride_gate_head,
    int64_t stride_out_row,
    int64_t stride_out_head,
    int num_splits,
    float eff_v_scale
) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;

    __shared__ float s_w[16];
    __shared__ float s_inv_l;

    if (d == 0) {
        float m_max = -1.0e20f;
        float ms[16];
        float ls[16];
        for (int s = 0; s < num_splits; ++s) {
            int64_t off = (static_cast<int64_t>(row) * num_splits + s) * 8 + h;
            float l = partial_l_ptr[off];
            float m = partial_m_ptr[off];
            ls[s] = l;
            ms[s] = m;
            if (l > 0.0f && m > m_max) {
                m_max = m;
            }
        }
        float l_tot = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            if (ls[s] > 0.0f) {
                float w = exp2f(ms[s] - m_max);
                s_w[s] = w;
                l_tot += w * ls[s];
            } else {
                s_w[s] = 0.0f;
            }
        }
        s_inv_l = (l_tot > 0.0f) ? (eff_v_scale / l_tot) : 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
    const int64_t row_base = static_cast<int64_t>(row) * num_splits;
    for (int s = 0; s < num_splits; ++s) {
        float w = s_w[s];
        if (w > 0.0f) {
            sum += w * partial_o_ptr[((row_base + s) * 8 + h) * 256 + d];
        }
    }

    const float val = sum * s_inv_l;
    const float g = __half2float(
        output_gate_ptr[static_cast<int64_t>(row) * stride_gate_row + static_cast<int64_t>(h) * stride_gate_head + d]
    );
    out_ptr[static_cast<int64_t>(row) * stride_out_row + static_cast<int64_t>(h) * stride_out_head + d] =
        __float2half(val / (1.0f + __expf(-g)));
}

// ============================================================================
// 3. PTX m16n8k8 Persistent QSA Indexer Decode Kernel (D=128, H=4, DQL<=8)
// ============================================================================
__global__ __launch_bounds__(128, 4) void qsa_indexer_decode_sm75_mma_kernel(
    const half* __restrict__ q_ptr,
    const half* __restrict__ k_cache_ptr,
    const int32_t* __restrict__ page_table_ptr,
    const int32_t* __restrict__ visible_ptr,
    float* __restrict__ logits_ptr,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_k_block,
    int64_t stride_k_token,
    int64_t stride_table_req,
    int64_t stride_logits_row,
    int num_cache_blocks,
    int page_size,
    int page_table_width,
    int columns,
    int decode_query_len
) {
    const int req = blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ int s_vis[8];
    if (tid < 8) {
        s_vis[tid] = (tid < decode_query_len) ? visible_ptr[req * decode_query_len + tid] : 0;
    }
    __syncthreads();

    int max_vis = s_vis[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        if (s_vis[i] > max_vis) max_vis = s_vis[i];
    }
    if (max_vis > columns) max_vis = columns;
    const int num_tiles = (max_vis + 15) >> 4;
    if (blockIdx.x >= num_tiles) {
        return;
    }

    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    const int q_local = warp_id * 2 + (group_id >> 2);
    const int q_head = group_id & 3;
    uint32_t q_frag[16];
    if (q_local < decode_query_len) {
        const half* qp = q_ptr
            + static_cast<int64_t>(req * decode_query_len + q_local) * stride_q_row
            + static_cast<int64_t>(q_head) * stride_q_head;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            q_frag[kk] = *reinterpret_cast<const uint32_t*>(qp + kk * 8 + tid_in_g * 2);
        }
    } else {
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            q_frag[kk] = 0u;
        }
    }

    __shared__ __align__(16) half s_k[16][136];
    __shared__ __align__(16) float s_scores[8][16];
    __shared__ int64_t s_k_off[16];
    __shared__ uint8_t s_k_valid[16];

    const int64_t pt_base = static_cast<int64_t>(req) * stride_table_req;
    const int64_t logits_req_base = static_cast<int64_t>(req * decode_query_len) * stride_logits_row;

    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int col_base = tile << 4;
        if (tid < 16) {
            int col = col_base + tid;
            uint8_t valid = 0;
            int64_t off = 0;
            if (col < max_vis) {
                int lp = col / page_size;
                int po = col - lp * page_size;
                if (lp < page_table_width) {
                    int pp = page_table_ptr[pt_base + lp];
                    if (pp >= 0 && pp < num_cache_blocks) {
                        valid = 1;
                        off = static_cast<int64_t>(pp) * stride_k_block + static_cast<int64_t>(po) * stride_k_token;
                    }
                }
            }
            s_k_valid[tid] = valid;
            s_k_off[tid] = off;
        }
        __syncthreads();

        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = tid + iter * 128;
            int j = idx >> 4;
            int d = (idx & 15) << 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (s_k_valid[j]) {
                v = *reinterpret_cast<const uint4*>(k_cache_ptr + s_k_off[j] + d);
            }
            *reinterpret_cast<uint4*>(&s_k[j][d]) = v;
        }
        __syncthreads();

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const int d_col = kk * 8 + tid_in_g * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[group_id][d_col]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[group_id + 8][d_col]);
            mma_m16n8k8_f32_f16(c0, c1, c2, c3, a0, a1, q_frag[kk], c0, c1, c2, c3);
        }

        float s0 = fmaxf(c0, 0.0f) + fmaxf(c1, 0.0f);
        float s1 = fmaxf(c2, 0.0f) + fmaxf(c3, 0.0f);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);

        if ((tid_in_g & 1) == 0) {
            int qr = warp_id * 2 + (tid_in_g >> 1);
            s_scores[qr][group_id] = s0;
            s_scores[qr][group_id + 8] = s1;
        }
        __syncthreads();

        const int qr = tid >> 4;
        const int j = tid & 15;
        const int col = col_base + j;
        if (qr < decode_query_len && col < s_vis[qr]) {
            logits_ptr[logits_req_base + static_cast<int64_t>(qr) * stride_logits_row + col] = s_scores[qr][j];
        }
        __syncthreads();
    }
}


__device__ __forceinline__ uint8_t encode_f32_to_fp8_e4m3(float v) {
    // IEEE-like FP8 E4M3fn (1 sign, 4 exp bias=7, 3 mant, max finite = 448.0, no inf)
    uint32_t bits = __float_as_uint(v);
    uint32_t sign = (bits >> 24) & 0x80u;
    float av = fabsf(v);
    if (isnan(v)) return static_cast<uint8_t>(sign | 0x7Fu);
    if (av >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (av < 0.0009765625f) return static_cast<uint8_t>(sign);  // < 2^-10 (half of min subnormal 2^-9)
    // Scale by 2^-120 so FP32 exponent bias 127 maps to E4M3 bias 7, then round-to-nearest-even
    uint32_t abits = bits & 0x7FFFFFFFu;
    int exp = static_cast<int>(abits >> 23) - 127;
    if (exp < -6) {
        // Subnormal E4M3: value = mant * 2^-9, mant in 0..7
        int mant = __float2int_rn(av * 512.0f);
        if (mant >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint32_t>(mant));
    }
    // Normal E4M3: biased exp in 1..15, 3 mantissa bits from top of FP32 23-bit mantissa
    uint32_t mant23 = abits & 0x7FFFFFu;
    uint32_t round_bit = 1u << 19;
    uint32_t sticky = mant23 & ((1u << 19) - 1u);
    uint32_t lsb = (mant23 >> 20) & 1u;
    uint32_t m3 = mant23 >> 20;
    if ((mant23 & round_bit) && (sticky || lsb)) {
        m3 += 1u;
        if (m3 == 8u) {
            m3 = 0u;
            exp += 1;
        }
    }
    int bexp = exp + 7;
    if (bexp >= 15 && m3 >= 7u) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(bexp) << 3) | m3);
}


// ============================================================================
// Wave 4 Q4-BMS Constants & Clean-Room RHT128 + NF4 Helpers
// ============================================================================
// Paged Q4-BMS Sub-block Layout (16 tokens = 2,304 bytes = 144 bytes/token per K or V):
//   [0    .. 2047] : 16 tokens x 128 B packed 4-bit NF4 codes (byte b holds dims 2*b (lo) & 2*b+1 (hi))
//   [2048 .. 2175] : 128 B 4-bit offset-binary BMS mean u[256] (byte b holds dims 2*b (lo) & 2*b+1 (hi), val = (u-8)*m)
//   [2176 .. 2239] : 64 B per-token FP16 scales a[16][2] (half0 scale, half1 scale)
//   [2240 .. 2243] : 4 B per-subblock FP16 BMS mean scales m[2] (m_half0, m_half1; 0.0 => unsealed mu=0)
//   [2244 .. 2303] : 60 B zero padding (16-byte aligned sub-block = 144 * 16 = 2304 B)
constexpr int Q4BMS_KV_TOK_BYTES = 288;  // 144 B K + 144 B V per token in combined kv_cache [B, P, 1, 288]
constexpr int Q4BMS_SUB_HALF_BYTES = 2304;  // 16 * 144 B (K half at +0, V half at +2304)
constexpr int Q4BMS_OFF_MEAN  = 2048;
constexpr int Q4BMS_OFF_TSCL  = 2176;
constexpr int Q4BMS_OFF_MSCL  = 2240;

// Deterministic balanced +/-1 sign mask for 128-dim Random Hadamard Transform (64 ones, 64 zeros)
// Generated independently via SplitMix64 shuffle (seed=0x2080754B) for clean-room RHT128.
constexpr uint64_t Q4BMS_SIGN_LO = 0x96A5C33C5A693CC3ULL;  // popcount = 32
constexpr uint64_t Q4BMS_SIGN_HI = 0x695A3CC3A596C33CULL;  // popcount = 32

__device__ __forceinline__ float q4bms_sign(int d128) {
    uint64_t w = (d128 < 64) ? Q4BMS_SIGN_LO : Q4BMS_SIGN_HI;
    int bit = (w >> (d128 & 63)) & 1ULL;
    return bit ? -0.08838834764831845f : 0.08838834764831845f;  // +/- 1/sqrt(128)
}

// Optimal 16-level Gaussian N(0,1) Lloyd-Max reconstruction levels (Max 1960), rounded to exact FP16
__device__ __constant__ uint16_t k_nf4_lut_f16[16] = {
    0xC177u, // -2.732421875
    0xC023u, // -2.068359375
    0xBE78u, // -1.6171875
    0xBD07u, // -1.2568359375
    0xBB8Au, // -0.9423828125
    0xB941u, // -0.65673828125
    0xB636u, // -0.38818359375
    0xB01Cu, // -0.12841796875
    0x301Cu, // +0.12841796875
    0x3636u, // +0.38818359375
    0x3941u, // +0.65673828125
    0x3B8Au, // +0.9423828125
    0x3D07u, // +1.2568359375
    0x3E78u, // +1.6171875
    0x4023u, // +2.068359375
    0x4177u, // +2.732421875
};

// 15 decision thresholds (midpoints of symmetric N(0,1) Lloyd-Max levels):
// Positive thresholds for |z| -> magnitude index 0..7 (then map to 8+idx if >=0, 7-idx if <0)
__device__ __forceinline__ uint32_t quantize_nf4_scalar(float z) {
    float az = fabsf(z);
    uint32_t mag;
    if (az < 0.8000f) {
        if (az < 0.2583f)      mag = 0u;
        else if (az < 0.5225f) mag = 1u;
        else                   mag = 2u;
    } else if (az < 1.8435f) {
        if (az < 1.0993f)      mag = 3u;
        else if (az < 1.4371f) mag = 4u;
        else                   mag = 5u;
    } else {
        mag = (az < 2.4008f) ? 6u : 7u;
    }
    return (z >= 0.0f) ? (8u + mag) : (7u - mag);
}

// In-warp 128-point Fast Walsh-Hadamard Transform on 4 floats per lane (dims lane*4 + 0..3)
__device__ __forceinline__ void fwht128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    // Stage 0 (stride 1): pairs (0,1) and (2,3)
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    // Stage 1 (stride 2): pairs (0,2) and (1,3)
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    // Stages 2..6 across warp lanes (masks 1, 2, 4, 8, 16)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
}

__device__ __forceinline__ void rht128_fwd_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    int d0 = lane * 4;
    v0 *= q4bms_sign(d0 + 0);
    v1 *= q4bms_sign(d0 + 1);
    v2 *= q4bms_sign(d0 + 2);
    v3 *= q4bms_sign(d0 + 3);
    fwht128_warp(v0, v1, v2, v3, lane);
}

__device__ __forceinline__ void rht128_inv_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    fwht128_warp(v0, v1, v2, v3, lane);
    int d0 = lane * 4;
    v0 *= q4bms_sign(d0 + 0);
    v1 *= q4bms_sign(d0 + 1);
    v2 *= q4bms_sign(d0 + 2);
    v3 *= q4bms_sign(d0 + 3);
}

// Fill 2 KiB bank-conflict-free SMEM NF4 LUT: s_lut[16][32] of uint32_t holding FP16 bits in low 16b
// Lane bank = tid & 31 accesses s_lut[nib][bank] with ZERO bank conflicts!
__device__ __forceinline__ void fill_nf4_smem_lut(uint32_t s_lut[16][32], int tid) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 128;
        int nib = idx >> 5;
        int bank = idx & 31;
        s_lut[nib][bank] = static_cast<uint32_t>(k_nf4_lut_f16[nib]);
    }
}

// ============================================================================
// Wave 4 Kernel A: Fused Q4-BMS Paged KV Cache Encoder (Prefill + Decode)
// ============================================================================
// Mode 1: Prefill / Chunked Prefill (handles both full 16-tok BMS16 sub-blocks
//         and partial/non-contiguous boundary tokens in ONE kernel launch).
// Grid: dim3(cdiv(num_tokens, 16), 2) -> blockIdx.y = 0 for K, 1 for V
// Block: 128 threads = 4 warps; warps 0..1 process half 0, warps 2..3 process half 1
// Wait: even simpler & faster — 2 warps (64 threads): warp 0 = half 0 (dims 0..127),
//       warp 1 = half 1 (dims 128..255)! Each warp handles all 16 tokens in its 128-dim half!
__global__ __launch_bounds__(64, 8) void qsa_q4bms_encode_prefill_kernel(
    const half* __restrict__ k_ptr,      // [N, 1, 256]
    const half* __restrict__ v_ptr,      // [N, 1, 256]
    uint8_t* __restrict__ kv_cache_ptr,  // [B, P, 1, 288]
    const int64_t* __restrict__ slot_mapping_ptr,
    int64_t stride_in_tok,
    int64_t stride_cache_block,
    int64_t stride_cache_tok,            // 288
    int num_tokens,
    int page_size
) {
    const int grp = blockIdx.x;
    const int is_v = blockIdx.y;
    const int tid = threadIdx.x;
    const int half_id = tid >> 5;  // 0 or 1
    const int lane = tid & 31;
    const int tok_base = grp * 16;

    const half* src_base = is_v ? v_ptr : k_ptr;
    const int64_t kv_half_off = is_v ? Q4BMS_SUB_HALF_BYTES : 0;

    // Load 16 slot mappings into registers across lanes 0..15 of each warp
    int64_t my_slot = -1;
    if (lane < 16 && (tok_base + lane) < num_tokens) {
        my_slot = slot_mapping_ptr[tok_base + lane];
    }
    int64_t s0 = __shfl_sync(0xffffffffu, my_slot, 0);
    int p0 = (s0 >= 0) ? static_cast<int>(s0 / page_size) : -1;
    int off0 = (s0 >= 0) ? static_cast<int>(s0 - static_cast<int64_t>(p0) * page_size) : -1;

    // Check if all 16 tokens form one aligned, contiguous 16-token sub-block
    bool lane_ok = true;
    if (lane < 16) {
        lane_ok = (s0 >= 0) && ((off0 & 15) == 0) && (my_slot == s0 + lane) && (off0 + 15 < page_size);
    }
    bool is_full_bms = __all_sync(0xffffffffu, lane_ok);

    // Store rotated 16 tokens x 4 dims/lane in registers! (Only 64 floats = 64 regs? No, 16x4=64 regs!)
    // Actually 64 floats in regs + ~24 aux = ~88 regs -> 2 warps = 64 threads -> 5,632 regs/CTA -> fits 8 CTAs/SM easily!
    if (is_full_bms) {
        float r0[16], r1[16], r2[16], r3[16];
        const int d_off = half_id * 128 + lane * 4;

        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const half* tp = src_base + static_cast<int64_t>(tok_base + t) * stride_in_tok + d_off;
            uint2 raw = *reinterpret_cast<const uint2*>(tp);
            half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
            half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
            float v0 = __low2float(h01), v1 = __high2float(h01);
            float v2 = __low2float(h23), v3 = __high2float(h23);
            rht128_fwd_warp(v0, v1, v2, v3, lane);
            r0[t] = v0; r1[t] = v1; r2[t] = v2; r3[t] = v3;
        }

        // Pairwise FP32 mean across 16 tokens (bitwise deterministic binary tree)
        auto pair_mean = [](const float arr[16]) -> float {
            float s01 = (arr[0] + arr[1]) + (arr[2] + arr[3]);
            float s23 = (arr[4] + arr[5]) + (arr[6] + arr[7]);
            float s45 = (arr[8] + arr[9]) + (arr[10] + arr[11]);
            float s67 = (arr[12] + arr[13]) + (arr[14] + arr[15]);
            return ((s01 + s23) + (s45 + s67)) * 0.0625f;
        };
        float m0 = pair_mean(r0);
        float m1 = pair_mean(r1);
        float m2 = pair_mean(r2);
        float m3 = pair_mean(r3);

        // Quantize BMS mean to 4-bit offset-binary [-8..7] with 1 FP16 scale per 128-dim half
        float amax = fmaxf(fmaxf(fabsf(m0), fabsf(m1)), fmaxf(fabsf(m2), fabsf(m3)));
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        }
        half ms_h = __float2half(amax * (1.0f / 7.0f));
        float ms = __half2float(ms_h);
        float inv_ms = (ms > 0.0f) ? (1.0f / ms) : 0.0f;

        auto q_mean = [&](float mv) -> int {
            if (ms <= 0.0f) return 0;
            int q = __float2int_rn(mv * inv_ms);
            return max(-8, min(7, q));
        };
        int u0 = q_mean(m0), u1 = q_mean(m1), u2 = q_mean(m2), u3 = q_mean(m3);
        float mh0 = u0 * ms, mh1 = u1 * ms, mh2 = u2 * ms, mh3 = u3 * ms;

        // Sub-block base pointer in combined paged kv_cache: phys_page * stride_block + off0 * 288 + (is_v ? 2304 : 0)
        uint8_t* sb_ptr = kv_cache_ptr + static_cast<int64_t>(p0) * stride_cache_block
                                       + static_cast<int64_t>(off0) * stride_cache_tok
                                       + kv_half_off;

        // Write 4-bit offset-binary mean: 2 bytes per lane (4 nibbles) into [2048 + half_id*64 + lane*2]
        uint8_t b0 = static_cast<uint8_t>((u0 + 8) | ((u1 + 8) << 4));
        uint8_t b1 = static_cast<uint8_t>((u2 + 8) | ((u3 + 8) << 4));
        uint16_t mb = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
        *reinterpret_cast<uint16_t*>(sb_ptr + Q4BMS_OFF_MEAN + half_id * 64 + lane * 2) = mb;

        if (lane == 0) {
            *reinterpret_cast<half*>(sb_ptr + Q4BMS_OFF_MSCL + half_id * 2) = ms_h;
        }

        // Quantize each token's residual via NF4-g128 (RMS scale)
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            float e0 = r0[t] - mh0;
            float e1 = r1[t] - mh1;
            float e2 = r2[t] - mh2;
            float e3 = r3[t] - mh3;
            float sq = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, mask);
            }
            float rms = sqrtf(fmaxf(sq * (1.0f / 128.0f), 1.0e-12f));
            half sc_h = __float2half(rms);
            float sc = fmaxf(__half2float(sc_h), 1.0e-7f);
            float inv_sc = 1.0f / sc;

            uint32_t q0 = quantize_nf4_scalar(e0 * inv_sc);
            uint32_t q1 = quantize_nf4_scalar(e1 * inv_sc);
            uint32_t q2 = quantize_nf4_scalar(e2 * inv_sc);
            uint32_t q3 = quantize_nf4_scalar(e3 * inv_sc);
            uint16_t pack = static_cast<uint16_t>((q0 | (q1 << 4)) | ((q2 | (q3 << 4)) << 8));
            *reinterpret_cast<uint16_t*>(sb_ptr + t * 128 + half_id * 64 + lane * 2) = pack;
            if (lane == 0) {
                *reinterpret_cast<half*>(sb_ptr + Q4BMS_OFF_TSCL + t * 4 + half_id * 2) = sc_h;
            }
        }
        return;
    }

    // Fallback: partial / non-contiguous tokens -> per-token RHT128 + NF4-g128 with m = 0
    const int d_off = half_id * 128 + lane * 4;
    for (int t = 0; t < 16; ++t) {
        int tok_idx = tok_base + t;
        if (tok_idx >= num_tokens) break;
        int64_t slot = __shfl_sync(0xffffffffu, my_slot, t);
        if (slot < 0) continue;

        int pp = static_cast<int>(slot / page_size);
        int po = static_cast<int>(slot - static_cast<int64_t>(pp) * page_size);
        int sb_po = po & ~15;
        int sub_t = po & 15;
        uint8_t* sb_ptr = kv_cache_ptr + static_cast<int64_t>(pp) * stride_cache_block
                                       + static_cast<int64_t>(sb_po) * stride_cache_tok
                                       + kv_half_off;

        const half* tp = src_base + static_cast<int64_t>(tok_idx) * stride_in_tok + d_off;
        uint2 raw = *reinterpret_cast<const uint2*>(tp);
        half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
        half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
        float v0 = __low2float(h01), v1 = __high2float(h01);
        float v2 = __low2float(h23), v3 = __high2float(h23);
        rht128_fwd_warp(v0, v1, v2, v3, lane);

        // Preserve an already-sealed BMS16 sub-block's shared mean on partial
        // overwrite so untouched earlier tokens keep their exact reconstruction.
        // Only reset to m=0 when sub_t == 0 of this sub-block is being written
        // in this launch (fresh sub-block or recycled page with stale ms_h).
        const int64_t sb_slot0 = slot - sub_t;
        const int scan_idx = tok_idx - 16 + lane;
        const bool lane_resets_sb =
            (scan_idx >= 0 && scan_idx < num_tokens) &&
            (slot_mapping_ptr[scan_idx] == sb_slot0);
        const bool batch_resets_sb = (sub_t == 0) || __any_sync(0xffffffffu, lane_resets_sb);
        if (!batch_resets_sb) {
            half ms_h = *reinterpret_cast<const half*>(sb_ptr + Q4BMS_OFF_MSCL + half_id * 2);
            float ms = __half2float(ms_h);
            if (ms > 0.0f) {
                uint16_t mb = *reinterpret_cast<const uint16_t*>(
                    sb_ptr + Q4BMS_OFF_MEAN + half_id * 64 + lane * 2);
                v0 -= static_cast<float>(static_cast<int>(mb & 0xFu) - 8) * ms;
                v1 -= static_cast<float>(static_cast<int>((mb >> 4) & 0xFu) - 8) * ms;
                v2 -= static_cast<float>(static_cast<int>((mb >> 8) & 0xFu) - 8) * ms;
                v3 -= static_cast<float>(static_cast<int>((mb >> 12) & 0xFu) - 8) * ms;
            }
        }

        float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, mask);
        }
        float rms = sqrtf(fmaxf(sq * (1.0f / 128.0f), 1.0e-12f));
        half sc_h = __float2half(rms);
        float sc = fmaxf(__half2float(sc_h), 1.0e-7f);
        float inv_sc = 1.0f / sc;

        uint32_t q0 = quantize_nf4_scalar(v0 * inv_sc);
        uint32_t q1 = quantize_nf4_scalar(v1 * inv_sc);
        uint32_t q2 = quantize_nf4_scalar(v2 * inv_sc);
        uint32_t q3 = quantize_nf4_scalar(v3 * inv_sc);
        uint16_t pack = static_cast<uint16_t>((q0 | (q1 << 4)) | ((q2 | (q3 << 4)) << 8));
        *reinterpret_cast<uint16_t*>(sb_ptr + sub_t * 128 + half_id * 64 + lane * 2) = pack;
        if (lane == 0) {
            *reinterpret_cast<half*>(sb_ptr + Q4BMS_OFF_TSCL + sub_t * 4 + half_id * 2) = sc_h;
            // Only sub_t == 0 clears ms_h (deterministic single writer on fresh/recycled
            // sub-block; never clobbers shared mean of an already-sealed sub-block).
            if (sub_t == 0) {
                *reinterpret_cast<half*>(sb_ptr + Q4BMS_OFF_MSCL + half_id * 2) = __float2half(0.0f);
            }
        }
    }
}

// Mode 2: Ultra-fast CUDA-Graph-safe decode token encoder (N <= 32, grid = N, block = 128 = 4 warps)
// Warp 0: K half0, Warp 1: K half1, Warp 2: V half0, Warp 3: V half1
__global__ __launch_bounds__(128, 4) void qsa_q4bms_encode_decode_kernel(
    const half* __restrict__ k_ptr,
    const half* __restrict__ v_ptr,
    uint8_t* __restrict__ kv_cache_ptr,
    const int64_t* __restrict__ slot_mapping_ptr,
    int64_t stride_in_tok,
    int64_t stride_cache_block,
    int64_t stride_cache_tok,
    int num_tokens,
    int page_size
) {
    const int tok_idx = blockIdx.x;
    const int64_t slot = slot_mapping_ptr[tok_idx];
    if (slot < 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int is_v = warp_id >> 1;
    const int half_id = warp_id & 1;

    const int pp = static_cast<int>(slot / page_size);
    const int po = static_cast<int>(slot - static_cast<int64_t>(pp) * page_size);
    const int sb_po = po & ~15;
    const int sub_t = po & 15;

    const half* src = (is_v ? v_ptr : k_ptr) + static_cast<int64_t>(tok_idx) * stride_in_tok
                                             + half_id * 128 + lane * 4;
    uint8_t* sb_ptr = kv_cache_ptr
                      + static_cast<int64_t>(pp) * stride_cache_block
                      + static_cast<int64_t>(sb_po) * stride_cache_tok
                      + (is_v ? Q4BMS_SUB_HALF_BYTES : 0);

    uint2 raw = *reinterpret_cast<const uint2*>(src);
    half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
    half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
    float v0 = __low2float(h01), v1 = __high2float(h01);
    float v2 = __low2float(h23), v3 = __high2float(h23);
    rht128_fwd_warp(v0, v1, v2, v3, lane);

    // Since N <= 32, a single 32-lane warp scan checks every token in this launch.
    // If any CTA writes sub_t == 0 of this sub-block (fresh/recycled page), all
    // CTAs in this sub-block encode with m=0 and only sub_t == 0 zeroes ms_h.
    // Otherwise (partial overwrite of an existing sub-block), preserve any
    // non-zero sealed BMS16 mean and encode the residual (v - mh).
    const int64_t sb_slot0 = slot - sub_t;
    const bool lane_resets_sb = (lane < num_tokens) && (slot_mapping_ptr[lane] == sb_slot0);
    const bool batch_resets_sb = (sub_t == 0) || __any_sync(0xffffffffu, lane_resets_sb);
    if (!batch_resets_sb) {
        half ms_h = *reinterpret_cast<const half*>(sb_ptr + Q4BMS_OFF_MSCL + half_id * 2);
        float ms = __half2float(ms_h);
        if (ms > 0.0f) {
            uint16_t mb = *reinterpret_cast<const uint16_t*>(
                sb_ptr + Q4BMS_OFF_MEAN + half_id * 64 + lane * 2);
            v0 -= static_cast<float>(static_cast<int>(mb & 0xFu) - 8) * ms;
            v1 -= static_cast<float>(static_cast<int>((mb >> 4) & 0xFu) - 8) * ms;
            v2 -= static_cast<float>(static_cast<int>((mb >> 8) & 0xFu) - 8) * ms;
            v3 -= static_cast<float>(static_cast<int>((mb >> 12) & 0xFu) - 8) * ms;
        }
    }

    float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    }
    float rms = sqrtf(fmaxf(sq * (1.0f / 128.0f), 1.0e-12f));
    half sc_h = __float2half(rms);
    float sc = fmaxf(__half2float(sc_h), 1.0e-7f);
    float inv_sc = 1.0f / sc;

    uint32_t q0 = quantize_nf4_scalar(v0 * inv_sc);
    uint32_t q1 = quantize_nf4_scalar(v1 * inv_sc);
    uint32_t q2 = quantize_nf4_scalar(v2 * inv_sc);
    uint32_t q3 = quantize_nf4_scalar(v3 * inv_sc);
    uint16_t pack = static_cast<uint16_t>((q0 | (q1 << 4)) | ((q2 | (q3 << 4)) << 8));
    *reinterpret_cast<uint16_t*>(sb_ptr + sub_t * 128 + half_id * 64 + lane * 2) = pack;
    if (lane == 0) {
        *reinterpret_cast<half*>(sb_ptr + Q4BMS_OFF_TSCL + sub_t * 4 + half_id * 2) = sc_h;
        if (sub_t == 0) {
            *reinterpret_cast<half*>(sb_ptr + Q4BMS_OFF_MSCL + half_id * 2) = __float2half(0.0f);
        }
    }
}

// ============================================================================
// Wave 4 Helper: Load & Dequantize 16 Selected Q4-BMS Tokens into s_kv[16][264]
// ============================================================================
// 128 threads = 16 tokens x 8 threads/token (each thread decodes 32 consecutive dims = 16 bytes!).
// Wait: 8 threads/token -> thread g = tid & 7 handles dims [g*32 .. g*32+31] (16 packed bytes = 1 uint4!).
// Notice g in 0..3 => half_id = 0, g in 4..7 => half_id = 1!
// Total HBM loads per tile: 128 threads x 1 uint4 (payload) + 1 uint4 (mean, only when m_scale != 0)!
__device__ __forceinline__ void decode_q4bms_to_lane(
    const uint8_t* __restrict__ sb_ptr,
    int sub_t, bool valid,
    const uint32_t s_lut[16][32],
    half* row, int tid
) {
    const int g = tid & 7;           // 32-dim chunk 0..7
    const int half_id = g >> 2;      // 0 or 1
    const int bank = tid & 31;       // lane within warp -> zero bank conflicts in s_lut[nib][bank]
    const int d_out = g * 32;
    uint32_t* dst = reinterpret_cast<uint32_t*>(row + d_out);

    if (!valid) {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst + 0) = z;
        *reinterpret_cast<uint4*>(dst + 4) = z;
        *reinterpret_cast<uint4*>(dst + 8) = z;
        *reinterpret_cast<uint4*>(dst + 12) = z;
        return;
    }

    // 1x LDG.128 for 32 4-bit NF4 codes
    uint4 qraw = *reinterpret_cast<const uint4*>(sb_ptr + sub_t * 128 + g * 16);
    half ts_h = *reinterpret_cast<const half*>(sb_ptr + Q4BMS_OFF_TSCL + sub_t * 4 + half_id * 2);
    half ms_h = *reinterpret_cast<const half*>(sb_ptr + Q4BMS_OFF_MSCL + half_id * 2);
    const half2 ts_h2 = __half2half2(ts_h);
    const float ms_f = __half2float(ms_h);

    if (ms_f != 0.0f) {
        uint4 mraw = *reinterpret_cast<const uint4*>(sb_ptr + Q4BMS_OFF_MEAN + g * 16);
        const half2 ms_h2 = __half2half2(ms_h);
        // IEEE FP16 exact trick: (0x6400 | u) = exact (1024.0 + u); subtracting 1032.0 gives exact (u - 8) in FP16!
        const half2 neg1032_h2 = __float2half2_rn(-1032.0f);

        auto decode_u32_bms = [&](uint32_t qw, uint32_t mw, uint32_t* out4) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t qb = (qw >> (p * 8)) & 0xFFu;
                uint32_t mb = (mw >> (p * 8)) & 0xFFu;
                uint32_t l0 = s_lut[qb & 0xFu][bank];
                uint32_t l1 = s_lut[qb >> 4][bank];
                uint32_t qh_bits = l0 | (l1 << 16);
                uint32_t mh_bits = 0x64006400u | (mb & 0xFu) | ((mb & 0xF0u) << 12);
                half2 u_signed = __hadd2(*reinterpret_cast<const half2*>(&mh_bits), neg1032_h2);
                half2 res = __hmul2(*reinterpret_cast<const half2*>(&qh_bits), ts_h2);
                half2 v   = __hfma2(u_signed, ms_h2, res);
                out4[p] = *reinterpret_cast<const uint32_t*>(&v);
            }
        };

        uint32_t o0[4], o1[4], o2[4], o3[4];
        decode_u32_bms(qraw.x, mraw.x, o0);
        decode_u32_bms(qraw.y, mraw.y, o1);
        decode_u32_bms(qraw.z, mraw.z, o2);
        decode_u32_bms(qraw.w, mraw.w, o3);
        *reinterpret_cast<uint4*>(dst + 0)  = make_uint4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<uint4*>(dst + 4)  = make_uint4(o1[0], o1[1], o1[2], o1[3]);
        *reinterpret_cast<uint4*>(dst + 8)  = make_uint4(o2[0], o2[1], o2[2], o2[3]);
        *reinterpret_cast<uint4*>(dst + 12) = make_uint4(o3[0], o3[1], o3[2], o3[3]);
    } else {
        auto decode_u32_nobms = [&](uint32_t qw, uint32_t* out4) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t qb = (qw >> (p * 8)) & 0xFFu;
                uint32_t l0 = s_lut[qb & 0xFu][bank];
                uint32_t l1 = s_lut[qb >> 4][bank];
                uint32_t qh_bits = l0 | (l1 << 16);
                half2 v = __hmul2(*reinterpret_cast<const half2*>(&qh_bits), ts_h2);
                out4[p] = *reinterpret_cast<const uint32_t*>(&v);
            }
        };

        uint32_t o0[4], o1[4], o2[4], o3[4];
        decode_u32_nobms(qraw.x, o0);
        decode_u32_nobms(qraw.y, o1);
        decode_u32_nobms(qraw.z, o2);
        decode_u32_nobms(qraw.w, o3);
        *reinterpret_cast<uint4*>(dst + 0)  = make_uint4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<uint4*>(dst + 4)  = make_uint4(o1[0], o1[1], o1[2], o1[3]);
        *reinterpret_cast<uint4*>(dst + 8)  = make_uint4(o2[0], o2[1], o2[2], o2[3]);
        *reinterpret_cast<uint4*>(dst + 12) = make_uint4(o3[0], o3[1], o3[2], o3[3]);
    }
}

__device__ __forceinline__ void load_decode_q4bms_tile(
    const uint8_t* __restrict__ cache_ptr,
    const int64_t* __restrict__ s_sb_off,   // byte offset of sub-block start (sb_po * stride_tok)
    const uint8_t* __restrict__ s_sub_t,    // token index within sub-block (0..15)
    const uint8_t* __restrict__ s_valid,
    const uint32_t s_lut[16][32],
    half s_kv[16][264],
    int tid
) {
    const int j = tid >> 3;
    decode_q4bms_to_lane(cache_ptr + s_sb_off[j], s_sub_t[j], s_valid[j] != 0,
                         s_lut, s_kv[j], tid);
}

// Materialize one request's visible prefix once per layer and prefill chunk.
// Keep the exact half2 dequantization and the RHT domain of the sparse path.
__global__ void qsa_stage_q4bms_rotated_kernel(
    const uint8_t* __restrict__ cache, const int32_t* __restrict__ table,
    int64_t block_stride, int64_t token_stride, int page_size,
    int n_blocks, int seq_len, half* __restrict__ staged,
    uint8_t* __restrict__ valid
) {
    __shared__ __align__(16) uint32_t lut[16][32];
    const int tid = threadIdx.x;
    fill_nf4_smem_lut(lut, tid);
    __syncthreads();
    const int tok = blockIdx.x * 16 + (tid >> 3);
    if (tok >= seq_len) return;
    const int page = tok / page_size;
    const int off = tok - page * page_size;
    const int phys = table[page];
    const bool present = phys >= 0 && phys < n_blocks;
    if (blockIdx.y == 0 && (tid & 7) == 0) valid[tok] = present;
    const int64_t offset = present ? phys * block_stride + (off & ~15) * token_stride : 0;
    decode_q4bms_to_lane(cache + offset + blockIdx.y * Q4BMS_SUB_HALF_BYTES,
                         off & 15, present, lut,
                         staged + static_cast<int64_t>(tok) * 512 + blockIdx.y * 256, tid);
}

// Helper: rotate Q [8, 256] into s_q_rot[8][264] in-place via 4 warps (each warp rotates 4 half-vectors of 128 dims!)
__device__ __forceinline__ void rotate_q_row_to_smem(
    const half* __restrict__ q_row_ptr,
    int64_t stride_q_head,
    half s_q_rot[8][264],
    int warp_id,
    int lane_id
) {
    // 16 total (head, half_id) pairs -> 4 warps x 4 pairs each
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int pair = warp_id * 4 + p;
        int h = pair >> 1;
        int half_id = pair & 1;
        const half* qp = q_row_ptr + static_cast<int64_t>(h) * stride_q_head + half_id * 128 + lane_id * 4;
        uint2 raw = *reinterpret_cast<const uint2*>(qp);
        half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
        half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
        float v0 = __low2float(h01), v1 = __high2float(h01);
        float v2 = __low2float(h23), v3 = __high2float(h23);
        rht128_fwd_warp(v0, v1, v2, v3, lane_id);
        half2 o01 = __floats2half2_rn(v0, v1);
        half2 o23 = __floats2half2_rn(v2, v3);
        uint2 out_w = make_uint2(*reinterpret_cast<const uint32_t*>(&o01),
                                 *reinterpret_cast<const uint32_t*>(&o23));
        *reinterpret_cast<uint2*>(&s_q_rot[h][half_id * 128 + lane_id * 4]) = out_w;
    }
}

// ============================================================================
// Wave 4 Kernel B: Single-pass PTX m16n8k8 QSA Sparse Attention (Q4-BMS Prefill)
// ============================================================================
template <bool Staged>
__global__ __launch_bounds__(128, 4) void qsa_sparse_paged_q4bms_sm75_mma_kernel(
    const half* __restrict__ q_ptr,
    const uint8_t* __restrict__ kv_cache_ptr,
    const int32_t* __restrict__ indices_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    const half* __restrict__ output_gate_ptr,
    half* __restrict__ out_ptr,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_kv_block,
    int64_t stride_kv_token,
    int64_t stride_idx_row,
    int64_t stride_table_req,
    int64_t stride_gate_row,
    int64_t stride_gate_head,
    int64_t stride_out_row,
    int64_t stride_out_head,
    int num_cache_blocks,
    int num_requests,
    int page_size,
    int page_table_width,
    int topk,
    float attn_scale_log2e,
    int staged_req, int seq_len,
    const half* __restrict__ staged,
    const uint8_t* __restrict__ stage_valid
) {
    const int row = blockIdx.x;
    const int req_id = token_to_req_ptr[row];
    // A staged launch covers one request. For a mixed batch, the paged
    // launch handles only rows outside that request.
    if (staged_req >= 0 && ((req_id == staged_req) != Staged)) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    const int raw_vc = indices_ptr[static_cast<int64_t>(row) * stride_idx_row + topk];
    const int valid_count = raw_vc < topk ? raw_vc : topk;
    if (valid_count <= 0) {
        const half zero_h = __float2half(0.0f);
        #pragma unroll
        for (int i = tid; i < 8 * 256; i += 128) {
            int h = i >> 8;
            int d = i & 255;
            out_ptr[static_cast<int64_t>(row) * stride_out_row + static_cast<int64_t>(h) * stride_out_head + d] = zero_h;
        }
        return;
    }

    // Total SMEM: 8,448 (s_kv) + 2,048 (s_qk) + 2,048 (s_lut) + 256 (s_p) + ~400 (meta) = 13.2 KiB (fits 4 CTAs/SM!)
    // Reuse s_kv[0..7] temporarily at start for rotated Q, and at end for FP32 output unrotation!
    __shared__ __align__(16) half s_kv[16][264];
    __shared__ __align__(16) float s_qk[4][16][8];
    __shared__ __align__(16) uint32_t s_lut[16][32];
    __shared__ __align__(16) half s_p[8][16];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_alpha[8];
    __shared__ uint8_t s_valid[16];

    if constexpr (!Staged) fill_nf4_smem_lut(s_lut, tid);
    rotate_q_row_to_smem(q_ptr + static_cast<int64_t>(row) * stride_q_row, stride_q_head,
                         reinterpret_cast<half(*)[264]>(s_kv), warp_id, lane_id);
    if (tid < 8) {
        s_m[tid] = -1.0e20f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    const int d_warp = warp_id * 64;
    uint32_t q_frag[8];
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        q_frag[kk] = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][d_warp + kk * 8 + tid_in_g * 2]);
    }
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
    }

    const bool req_valid = (req_id >= 0) && (req_id < num_requests);
    const int64_t table_row_base = static_cast<int64_t>(req_valid ? req_id : 0) * stride_table_req;
    const int64_t idx_row_base = static_cast<int64_t>(row) * stride_idx_row;
    const int h0 = tid_in_g * 2;
    const int h1 = h0 + 1;

    for (int t = 0; t < valid_count; t += 16) {
        uint4 v_frag[4];
        const uint8_t* sb_ptr = nullptr;
        int sub_t = 0;
        bool present = false;
        if constexpr (Staged) {
            // One warp per 512-byte row. Bring V into registers during QK.
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int slot = i * 4 + warp_id;
                const int pos = t + slot;
                const int tok = pos < valid_count ? indices_ptr[idx_row_base + pos] : -1;
                const bool in_range = static_cast<unsigned>(tok) < static_cast<unsigned>(seq_len);
                const int64_t row_base = static_cast<int64_t>(in_range ? tok : 0) * 512;
                const uint4* src = reinterpret_cast<const uint4*>(staged + row_base);
                const uint4 zero = make_uint4(0, 0, 0, 0);
                const uint4 k_frag = in_range ? src[lane_id] : zero;
                v_frag[i] = in_range ? src[32 + lane_id] : zero;
                if (lane_id == 0) s_valid[slot] = in_range && stage_valid[tok];
                *reinterpret_cast<uint4*>(&s_kv[slot][lane_id * 8]) = k_frag;
            }
        } else {
            // Each 8-lane group reads one index and page, then keeps the address
            // for both halves of the sub-block. Publish only the softmax mask.
            const int slot = tid >> 3;
            const int pos = t + slot;
            int64_t base = 0;
            if (req_valid && pos < valid_count) {
                const int tok = indices_ptr[idx_row_base + pos];
                if (tok >= 0) {
                    const int page = tok / page_size;
                    if (page < page_table_width) {
                        const int phys = block_table_ptr[table_row_base + page];
                        if (phys >= 0 && phys < num_cache_blocks) {
                            const int off = tok - page * page_size;
                            base = static_cast<int64_t>(phys) * stride_kv_block +
                                   static_cast<int64_t>(off & ~15) * stride_kv_token;
                            sub_t = off & 15;
                            present = true;
                        }
                    }
                }
            }
            if ((tid & 7) == 0) s_valid[slot] = present;
            sb_ptr = kv_cache_ptr + base;
            decode_q4bms_to_lane(sb_ptr, sub_t, present, s_lut, s_kv[slot], tid);
        }
        __syncthreads();

        {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int d_col = d_warp + kk * 8 + tid_in_g * 2;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][d_col]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id + 8][d_col]);
                mma_m16n8k8_f32_f16(c0, c1, c2, c3, a0, a1, q_frag[kk], c0, c1, c2, c3);
            }
            s_qk[warp_id][group_id][h0] = c0;
            s_qk[warp_id][group_id][h1] = c1;
            s_qk[warp_id][group_id + 8][h0] = c2;
            s_qk[warp_id][group_id + 8][h1] = c3;
        }
        __syncthreads();

        {
            const int h = tid >> 4;
            const int j = tid & 15;
            const bool valid = (s_valid[j] != 0);
            float score = -1.0e20f;
            if (valid) {
                score = (s_qk[0][j][h] + s_qk[1][j][h] + s_qk[2][j][h] + s_qk[3][j][h]) * attn_scale_log2e;
            }
            float tmax = score;
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1, 16));

            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, tmax);
            const float alpha = exp2f(m_old - m_new);
            const float p = valid ? exp2f(score - m_new) : 0.0f;

            float psum = p;
            psum += __shfl_xor_sync(0xffffffffu, psum, 8, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1, 16);

            if (j == 0) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * alpha + psum;
                s_alpha[h] = alpha;
            }
            s_p[h][j] = __float2half(p);
        }

        if constexpr (Staged) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<uint4*>(&s_kv[i * 4 + warp_id][lane_id * 8]) = v_frag[i];
            }
        } else {
            decode_q4bms_to_lane(sb_ptr + Q4BMS_SUB_HALF_BYTES, sub_t, present,
                                 s_lut, s_kv[tid >> 3], tid);
        }
        __syncthreads();

        {
            const float a0_scale = s_alpha[h0];
            const float a1_scale = s_alpha[h1];
            const uint32_t p_frag0 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][tid_in_g * 2]);
            const uint32_t p_frag1 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][8 + tid_in_g * 2]);
            // Fetch the four 8x8 quadrants of V[16,16] transposed.
            // Lanes 0..7 supply the upper left tile, then upper right,
            // lower left and lower right. Each destination is an MMA A pair.
            const int vrow = (lane_id & 7) + ((lane_id & 16) >> 1);
            const int vcol = d_warp + (lane_id & 8);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[c][0] *= a0_scale; acc[c][1] *= a1_scale;
                acc[c][2] *= a0_scale; acc[c][3] *= a1_scale;
                uint32_t v0_a0, v0_a1, v1_a0, v1_a1;
                const uint32_t addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&s_kv[vrow][vcol + c * 16]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                    "{%0, %1, %2, %3}, [%4];\n"
                    : "=r"(v0_a0), "=r"(v0_a1), "=r"(v1_a0), "=r"(v1_a1)
                    : "r"(addr) : "memory");
                mma_m16n8k8_f32_f16(acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                                    v0_a0, v0_a1, p_frag0,
                                    acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
                mma_m16n8k8_f32_f16(acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                                    v1_a0, v1_a1, p_frag1,
                                    acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
            }
        }
        __syncthreads();
    }

    // Epilogue: store normalized rotated FP32 outputs into s_kv (reinterpreted as float[8][256] = 8,192 B <= 8,448 B!)
    // then inverse RHT128 in-warp + sigmoid gate + write FP16 out!
    float* s_out_f32 = reinterpret_cast<float*>(s_kv);
    const float inv_l0 = (s_l[h0] > 0.0f) ? (1.0f / s_l[h0]) : 0.0f;
    const float inv_l1 = (s_l[h1] > 0.0f) ? (1.0f / s_l[h1]) : 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int d0 = d_warp + c * 16 + group_id;
        const int d1 = d0 + 8;
        s_out_f32[h0 * 256 + d0] = acc[c][0] * inv_l0;
        s_out_f32[h1 * 256 + d0] = acc[c][1] * inv_l1;
        s_out_f32[h0 * 256 + d1] = acc[c][2] * inv_l0;
        s_out_f32[h1 * 256 + d1] = acc[c][3] * inv_l1;
    }
    __syncthreads();

    const int64_t gate_row_base = static_cast<int64_t>(row) * stride_gate_row;
    const int64_t out_row_base = static_cast<int64_t>(row) * stride_out_row;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int pair = warp_id * 4 + p;
        int h = pair >> 1;
        int half_id = pair & 1;
        int d0 = half_id * 128 + lane_id * 4;
        float4 fv = *reinterpret_cast<const float4*>(&s_out_f32[h * 256 + d0]);
        rht128_inv_warp(fv.x, fv.y, fv.z, fv.w, lane_id);

        const half* gp = output_gate_ptr + gate_row_base + static_cast<int64_t>(h) * stride_gate_head + d0;
        half* op = out_ptr + out_row_base + static_cast<int64_t>(h) * stride_out_head + d0;
        uint2 graw = *reinterpret_cast<const uint2*>(gp);
        half2 g01 = *reinterpret_cast<const half2*>(&graw.x);
        half2 g23 = *reinterpret_cast<const half2*>(&graw.y);
        float y0 = fv.x / (1.0f + __expf(-__low2float(g01)));
        float y1 = fv.y / (1.0f + __expf(-__high2float(g01)));
        float y2 = fv.z / (1.0f + __expf(-__low2float(g23)));
        float y3 = fv.w / (1.0f + __expf(-__high2float(g23)));
        half2 o01 = __floats2half2_rn(y0, y1);
        half2 o23 = __floats2half2_rn(y2, y3);
        *reinterpret_cast<uint2*>(op) = make_uint2(*reinterpret_cast<const uint32_t*>(&o01),
                                                   *reinterpret_cast<const uint32_t*>(&o23));
    }
}

// ============================================================================
// Wave 4 Kernel C: Split-K PTX m16n8k8 QSA Decode (Q4-BMS, CUDA-Graph safe)
// ============================================================================
__global__ __launch_bounds__(128, 4) void qsa_sparse_paged_q4bms_sm75_decode_splitk_kernel(
    const half* __restrict__ q_ptr,
    const uint8_t* __restrict__ kv_cache_ptr,
    const int32_t* __restrict__ indices_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_m_ptr,
    float* __restrict__ partial_l_ptr,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_kv_block,
    int64_t stride_kv_token,
    int64_t stride_idx_row,
    int64_t stride_table_req,
    int num_cache_blocks,
    int num_requests,
    int page_size,
    int page_table_width,
    int topk,
    int num_splits,
    float attn_scale_log2e
) {
    const int row = blockIdx.x;
    const int split_id = blockIdx.y;
    const int tid = threadIdx.x;

    const int raw_vc = indices_ptr[static_cast<int64_t>(row) * stride_idx_row + topk];
    const int valid_count = raw_vc < topk ? raw_vc : topk;

    const int64_t split_base = static_cast<int64_t>(row) * num_splits + split_id;
    if (valid_count <= 0) {
        if (tid < 8) {
            partial_m_ptr[split_base * 8 + tid] = -1.0e20f;
            partial_l_ptr[split_base * 8 + tid] = 0.0f;
        }
        return;
    }

    const int num_tiles = (valid_count + 15) >> 4;
    const int tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
    const int t_start = split_id * tiles_per_split * 16;
    if (t_start >= valid_count) {
        if (tid < 8) {
            partial_m_ptr[split_base * 8 + tid] = -1.0e20f;
            partial_l_ptr[split_base * 8 + tid] = 0.0f;
        }
        return;
    }
    const int t_end_raw = (split_id + 1) * tiles_per_split * 16;
    const int t_end = t_end_raw < valid_count ? t_end_raw : valid_count;

    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    __shared__ __align__(16) half s_kv[16][264];
    __shared__ __align__(16) float s_qk[4][16][8];
    __shared__ __align__(16) uint32_t s_lut[16][32];
    __shared__ __align__(16) half s_p[8][16];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_alpha[8];
    __shared__ int64_t s_k_sboff[16];
    __shared__ int64_t s_v_sboff[16];
    __shared__ uint8_t s_sub_t[16];
    __shared__ uint8_t s_valid[16];

    fill_nf4_smem_lut(s_lut, tid);
    rotate_q_row_to_smem(q_ptr + static_cast<int64_t>(row) * stride_q_row, stride_q_head,
                         reinterpret_cast<half(*)[264]>(s_kv), warp_id, lane_id);
    if (tid < 8) {
        s_m[tid] = -1.0e20f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    const int d_warp = warp_id * 64;
    uint32_t q_frag[8];
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        q_frag[kk] = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][d_warp + kk * 8 + tid_in_g * 2]);
    }
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
    }

    const int req_id = token_to_req_ptr[row];
    const bool req_valid = (req_id >= 0) && (req_id < num_requests);
    const int64_t table_row_base = static_cast<int64_t>(req_valid ? req_id : 0) * stride_table_req;
    const int64_t idx_row_base = static_cast<int64_t>(row) * stride_idx_row;
    const int h0 = tid_in_g * 2;
    const int h1 = h0 + 1;

    for (int t = t_start; t < t_end; t += 16) {
        if (tid < 16) {
            int idx_pos = t + tid;
            uint8_t v = 0, st = 0;
            int64_t k_off = 0, v_off = 0;
            if (req_valid && idx_pos < t_end) {
                int tok = indices_ptr[idx_row_base + idx_pos];
                if (tok >= 0) {
                    int logical_page = tok / page_size;
                    int page_off = tok - logical_page * page_size;
                    if (logical_page < page_table_width) {
                        int phys_page = block_table_ptr[table_row_base + logical_page];
                        if (phys_page >= 0 && phys_page < num_cache_blocks) {
                            v = 1;
                            int sb_po = page_off & ~15;
                            st = static_cast<uint8_t>(page_off & 15);
                            k_off = static_cast<int64_t>(phys_page) * stride_kv_block +
                                    static_cast<int64_t>(sb_po) * stride_kv_token;
                            v_off = k_off + Q4BMS_SUB_HALF_BYTES;
                        }
                    }
                }
            }
            s_valid[tid] = v;
            s_sub_t[tid] = st;
            s_k_sboff[tid] = k_off;
            s_v_sboff[tid] = v_off;
        }
        __syncthreads();

        load_decode_q4bms_tile(kv_cache_ptr, s_k_sboff, s_sub_t, s_valid, s_lut, s_kv, tid);
        __syncthreads();

        {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int d_col = d_warp + kk * 8 + tid_in_g * 2;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][d_col]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id + 8][d_col]);
                mma_m16n8k8_f32_f16(c0, c1, c2, c3, a0, a1, q_frag[kk], c0, c1, c2, c3);
            }
            s_qk[warp_id][group_id][h0] = c0;
            s_qk[warp_id][group_id][h1] = c1;
            s_qk[warp_id][group_id + 8][h0] = c2;
            s_qk[warp_id][group_id + 8][h1] = c3;
        }
        __syncthreads();

        {
            const int h = tid >> 4;
            const int j = tid & 15;
            const bool valid = (s_valid[j] != 0);
            float score = -1.0e20f;
            if (valid) {
                score = (s_qk[0][j][h] + s_qk[1][j][h] + s_qk[2][j][h] + s_qk[3][j][h]) * attn_scale_log2e;
            }
            float tmax = score;
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1, 16));

            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, tmax);
            const float alpha = exp2f(m_old - m_new);
            const float p = valid ? exp2f(score - m_new) : 0.0f;

            float psum = p;
            psum += __shfl_xor_sync(0xffffffffu, psum, 8, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2, 16);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1, 16);

            if (j == 0) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * alpha + psum;
                s_alpha[h] = alpha;
            }
            s_p[h][j] = __float2half(p);
        }

        load_decode_q4bms_tile(kv_cache_ptr, s_v_sboff, s_sub_t, s_valid, s_lut, s_kv, tid);
        __syncthreads();

        {
            const float a0_scale = s_alpha[h0];
            const float a1_scale = s_alpha[h1];
            const uint32_t p_frag0 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][tid_in_g * 2]);
            const uint32_t p_frag1 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][8 + tid_in_g * 2]);
            const int k0 = tid_in_g * 2;
            const int k1 = k0 + 1;
            const int k2 = 8 + k0;
            const int k3 = k2 + 1;

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[c][0] *= a0_scale; acc[c][1] *= a1_scale;
                acc[c][2] *= a0_scale; acc[c][3] *= a1_scale;
                const int d0 = d_warp + c * 16 + group_id;
                const int d1 = d0 + 8;
                uint32_t v0_a0 = pack_half2_u32(s_kv[k0][d0], s_kv[k1][d0]);
                uint32_t v0_a1 = pack_half2_u32(s_kv[k0][d1], s_kv[k1][d1]);
                mma_m16n8k8_f32_f16(acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                                    v0_a0, v0_a1, p_frag0,
                                    acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
                uint32_t v1_a0 = pack_half2_u32(s_kv[k2][d0], s_kv[k3][d0]);
                uint32_t v1_a1 = pack_half2_u32(s_kv[k2][d1], s_kv[k3][d1]);
                mma_m16n8k8_f32_f16(acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                                    v1_a0, v1_a1, p_frag1,
                                    acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
            }
        }
        __syncthreads();
    }

    if (tid < 8) {
        partial_m_ptr[split_base * 8 + tid] = s_m[tid];
        partial_l_ptr[split_base * 8 + tid] = s_l[tid];
    }
    const int64_t o_base = split_base * (8 * 256);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int d0 = d_warp + c * 16 + group_id;
        const int d1 = d0 + 8;
        partial_o_ptr[o_base + h0 * 256 + d0] = acc[c][0];
        partial_o_ptr[o_base + h1 * 256 + d0] = acc[c][1];
        partial_o_ptr[o_base + h0 * 256 + d1] = acc[c][2];
        partial_o_ptr[o_base + h1 * 256 + d1] = acc[c][3];
    }
}

// Merge kernel with fused inverse RHT128 + sigmoid output gate!
// Grid: dim3(num_tokens, 8), Block: 64 threads (warp 0 = half0 [0..127], warp 1 = half1 [128..255])
__global__ __launch_bounds__(64, 8) void qsa_sparse_paged_q4bms_sm75_decode_merge_kernel(
    const float* __restrict__ partial_o_ptr,
    const float* __restrict__ partial_m_ptr,
    const float* __restrict__ partial_l_ptr,
    const half* __restrict__ output_gate_ptr,
    half* __restrict__ out_ptr,
    int64_t stride_gate_row,
    int64_t stride_gate_head,
    int64_t stride_out_row,
    int64_t stride_out_head,
    int num_splits
) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int half_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_w[16];
    __shared__ float s_inv_l;

    if (tid == 0) {
        float m_max = -1.0e20f;
        for (int s = 0; s < num_splits; ++s) {
            int64_t idx = (static_cast<int64_t>(row) * num_splits + s) * 8 + h;
            if (partial_l_ptr[idx] > 0.0f) {
                m_max = fmaxf(m_max, partial_m_ptr[idx]);
            }
        }
        float l_sum = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            int64_t idx = (static_cast<int64_t>(row) * num_splits + s) * 8 + h;
            float ls = partial_l_ptr[idx];
            if (ls > 0.0f) {
                float w = exp2f(partial_m_ptr[idx] - m_max);
                s_w[s] = w;
                l_sum += ls * w;
            } else {
                s_w[s] = 0.0f;
            }
        }
        s_inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    }
    __syncthreads();

    const int d0 = half_id * 128 + lane * 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float w = s_w[s];
        if (w != 0.0f) {
            int64_t o_idx = ((static_cast<int64_t>(row) * num_splits + s) * 8 + h) * 256 + d0;
            float4 ov = *reinterpret_cast<const float4*>(partial_o_ptr + o_idx);
            a0 = fmaf(ov.x, w, a0);
            a1 = fmaf(ov.y, w, a1);
            a2 = fmaf(ov.z, w, a2);
            a3 = fmaf(ov.w, w, a3);
        }
    }
    float inv_l = s_inv_l;
    a0 *= inv_l; a1 *= inv_l; a2 *= inv_l; a3 *= inv_l;

    // Single inverse RHT128 in warp registers!
    rht128_inv_warp(a0, a1, a2, a3, lane);

    const half* gp = output_gate_ptr + static_cast<int64_t>(row) * stride_gate_row
                                     + static_cast<int64_t>(h) * stride_gate_head + d0;
    half* op = out_ptr + static_cast<int64_t>(row) * stride_out_row
                       + static_cast<int64_t>(h) * stride_out_head + d0;
    uint2 graw = *reinterpret_cast<const uint2*>(gp);
    half2 g01 = *reinterpret_cast<const half2*>(&graw.x);
    half2 g23 = *reinterpret_cast<const half2*>(&graw.y);
    float y0 = a0 / (1.0f + __expf(-__low2float(g01)));
    float y1 = a1 / (1.0f + __expf(-__high2float(g01)));
    float y2 = a2 / (1.0f + __expf(-__low2float(g23)));
    float y3 = a3 / (1.0f + __expf(-__high2float(g23)));
    half2 o01 = __floats2half2_rn(y0, y1);
    half2 o23 = __floats2half2_rn(y2, y3);
    *reinterpret_cast<uint2*>(op) = make_uint2(*reinterpret_cast<const uint32_t*>(&o01),
                                               *reinterpret_cast<const uint32_t*>(&o23));
}

// ============================================================================
// Wave 4 Kernel D: Fast Paged Q4-BMS -> Unrotated FP16 Unpack (for <=4096 prefill)
// Grid: dim3(seq_len, 2) -> y=0 K, y=1 V; Block: 64 threads (2 warps = 2 halves)
// ============================================================================
__global__ __launch_bounds__(64, 8) void qsa_q4bms_unpack_paged_to_fp16_kernel(
    const uint8_t* __restrict__ kv_cache_ptr,
    const int32_t* __restrict__ block_table_ptr,
    half* __restrict__ k_out_ptr,
    half* __restrict__ v_out_ptr,
    int64_t stride_kv_block,
    int64_t stride_kv_token,
    int64_t stride_table_req,
    int req_id,
    int seq_len,
    int page_size,
    int page_table_width,
    int num_cache_blocks
) {
    const int tok = blockIdx.x;
    if (tok >= seq_len) return;
    const int is_v = blockIdx.y;
    const int tid = threadIdx.x;
    const int half_id = tid >> 5;
    const int lane = tid & 31;

    int lp = tok / page_size;
    int po = tok - lp * page_size;
    int pp = (lp < page_table_width) ? block_table_ptr[static_cast<int64_t>(req_id) * stride_table_req + lp] : -1;
    half* out_row = (is_v ? v_out_ptr : k_out_ptr) + static_cast<int64_t>(tok) * 256 + half_id * 128 + lane * 4;
    if (pp < 0 || pp >= num_cache_blocks) {
        *reinterpret_cast<uint2*>(out_row) = make_uint2(0u, 0u);
        return;
    }

    int sb_po = po & ~15;
    int sub_t = po & 15;
    const uint8_t* sb_ptr = kv_cache_ptr
        + static_cast<int64_t>(pp) * stride_kv_block
        + static_cast<int64_t>(sb_po) * stride_kv_token
        + (is_v ? Q4BMS_SUB_HALF_BYTES : 0);

    uint16_t qw = *reinterpret_cast<const uint16_t*>(sb_ptr + sub_t * 128 + half_id * 64 + lane * 2);
    float ts = __half2float(*reinterpret_cast<const half*>(sb_ptr + Q4BMS_OFF_TSCL + sub_t * 4 + half_id * 2));
    float ms = __half2float(*reinterpret_cast<const half*>(sb_ptr + Q4BMS_OFF_MSCL + half_id * 2));

    auto lut_f = [](uint32_t n) -> float {
        uint16_t b = k_nf4_lut_f16[n];
        return __half2float(*reinterpret_cast<const half*>(&b));
    };
    float v0 = lut_f(qw & 0xFu) * ts;
    float v1 = lut_f((qw >> 4) & 0xFu) * ts;
    float v2 = lut_f((qw >> 8) & 0xFu) * ts;
    float v3 = lut_f((qw >> 12) & 0xFu) * ts;
    if (ms != 0.0f) {
        uint16_t mw = *reinterpret_cast<const uint16_t*>(sb_ptr + Q4BMS_OFF_MEAN + half_id * 64 + lane * 2);
        v0 = fmaf(static_cast<float>(static_cast<int>(mw & 0xFu) - 8), ms, v0);
        v1 = fmaf(static_cast<float>(static_cast<int>((mw >> 4) & 0xFu) - 8), ms, v1);
        v2 = fmaf(static_cast<float>(static_cast<int>((mw >> 8) & 0xFu) - 8), ms, v2);
        v3 = fmaf(static_cast<float>(static_cast<int>((mw >> 12) & 0xFu) - 8), ms, v3);
    }
    rht128_inv_warp(v0, v1, v2, v3, lane);
    half2 o01 = __floats2half2_rn(v0, v1);
    half2 o23 = __floats2half2_rn(v2, v3);
    *reinterpret_cast<uint2*>(out_row) = make_uint2(*reinterpret_cast<const uint32_t*>(&o01),
                                                    *reinterpret_cast<const uint32_t*>(&o23));
}

// ============================================================================
// Wave 4 Kernel E: Persistent PTX m16n8k8 QSA Indexer Decode (FP8 E4M3 uint8 K!)
// Cuts Indexer K memory AND HBM decode bandwidth by 2x vs FP16!
// ============================================================================
__global__ __launch_bounds__(128, 4) void qsa_indexer_decode_fp8_sm75_mma_kernel(
    const half* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_cache_ptr,
    const int32_t* __restrict__ page_table_ptr,
    const int32_t* __restrict__ visible_ptr,
    float* __restrict__ logits_ptr,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_k_block,
    int64_t stride_k_token,
    int64_t stride_table_req,
    int64_t stride_logits_row,
    int num_cache_blocks,
    int page_size,
    int page_table_width,
    int columns,
    int decode_query_len
) {
    const int req = blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ int s_vis[8];
    if (tid < 8) {
        s_vis[tid] = (tid < decode_query_len) ? visible_ptr[req * decode_query_len + tid] : 0;
    }
    __syncthreads();

    int max_vis = s_vis[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        if (s_vis[i] > max_vis) max_vis = s_vis[i];
    }
    if (max_vis > columns) max_vis = columns;
    const int num_tiles = (max_vis + 15) >> 4;
    if (blockIdx.x >= num_tiles) return;

    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    const int q_local = warp_id * 2 + (group_id >> 2);
    const int q_head = group_id & 3;
    uint32_t q_frag[16];
    if (q_local < decode_query_len) {
        const half* qp = q_ptr
            + static_cast<int64_t>(req * decode_query_len + q_local) * stride_q_row
            + static_cast<int64_t>(q_head) * stride_q_head;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            q_frag[kk] = *reinterpret_cast<const uint32_t*>(qp + kk * 8 + tid_in_g * 2);
        }
    } else {
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) q_frag[kk] = 0u;
    }

    __shared__ __align__(16) half s_k[16][136];
    __shared__ __align__(16) float s_scores[8][16];
    __shared__ int64_t s_k_off[16];
    __shared__ uint8_t s_k_valid[16];

    const int64_t pt_base = static_cast<int64_t>(req) * stride_table_req;
    const int64_t logits_req_base = static_cast<int64_t>(req * decode_query_len) * stride_logits_row;

    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const int col_base = tile << 4;
        if (tid < 16) {
            int col = col_base + tid;
            uint8_t valid = 0;
            int64_t off = 0;
            if (col < max_vis) {
                int lp = col / page_size;
                int po = col - lp * page_size;
                if (lp < page_table_width) {
                    int pp = page_table_ptr[pt_base + lp];
                    if (pp >= 0 && pp < num_cache_blocks) {
                        valid = 1;
                        off = static_cast<int64_t>(pp) * stride_k_block + static_cast<int64_t>(po) * stride_k_token;
                    }
                }
            }
            s_k_valid[tid] = valid;
            s_k_off[tid] = off;
        }
        __syncthreads();

        // ONLY ONE uint4 load per thread! (128 threads x 16 B = 2048 B = 16 blocks x 128 FP8 bytes)
        {
            int j = tid >> 3;          // 0..15
            int d = (tid & 7) << 4;    // 0, 16, ..., 112
            uint32_t* dst = reinterpret_cast<uint32_t*>(&s_k[j][d]);
            if (s_k_valid[j]) {
                uint4 raw = *reinterpret_cast<const uint4*>(k_cache_ptr + s_k_off[j] + d);
                uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
                decode_fp8x4_to_half2x2(raw.x, h0, h1);
                decode_fp8x4_to_half2x2(raw.y, h2, h3);
                decode_fp8x4_to_half2x2(raw.z, h4, h5);
                decode_fp8x4_to_half2x2(raw.w, h6, h7);
                *reinterpret_cast<uint4*>(dst)     = make_uint4(h0, h1, h2, h3);
                *reinterpret_cast<uint4*>(dst + 4) = make_uint4(h4, h5, h6, h7);
            } else {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst)     = z;
                *reinterpret_cast<uint4*>(dst + 4) = z;
            }
        }
        __syncthreads();

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const int d_col = kk * 8 + tid_in_g * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[group_id][d_col]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[group_id + 8][d_col]);
            mma_m16n8k8_f32_f16(c0, c1, c2, c3, a0, a1, q_frag[kk], c0, c1, c2, c3);
        }

        // Multiply by 256.0f to cancel exact 2^-8 decode_fp8x4_to_half2x2 bias shift
        float s0 = (fmaxf(c0, 0.0f) + fmaxf(c1, 0.0f)) * 256.0f;
        float s1 = (fmaxf(c2, 0.0f) + fmaxf(c3, 0.0f)) * 256.0f;
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);

        if ((tid_in_g & 1) == 0) {
            int qr = warp_id * 2 + (tid_in_g >> 1);
            s_scores[qr][group_id] = s0;
            s_scores[qr][group_id + 8] = s1;
        }
        __syncthreads();

        const int qr = tid >> 4;
        const int j = tid & 15;
        const int col = col_base + j;
        if (qr < decode_query_len && col < s_vis[qr]) {
            logits_ptr[logits_req_base + static_cast<int64_t>(qr) * stride_logits_row + col] = s_scores[qr][j];
        }
        __syncthreads();
    }
}

// Fast FP16 -> FP8 E4M3 paged store & FP8 -> FP16 paged gather for QSA Indexer
__global__ void qsa_indexer_store_fp8_kernel(
    const half* __restrict__ src_ptr,       // [N, 128]
    const int64_t* __restrict__ slots_ptr,  // [N]
    uint8_t* __restrict__ cache_ptr,        // [P, PS, 1, 128]
    int64_t stride_src_row,
    int64_t stride_k_block,
    int64_t stride_k_token,
    int num_rows,
    int page_size
) {
    int row = blockIdx.x;
    if (row >= num_rows) return;
    int64_t slot = slots_ptr[row];
    if (slot < 0) return;
    int pp = static_cast<int>(slot / page_size);
    int po = static_cast<int>(slot - static_cast<int64_t>(pp) * page_size);
    int d = threadIdx.x * 4;
    if (d >= 128) return;
    const half* sp = src_ptr + static_cast<int64_t>(row) * stride_src_row + d;
    uint2 raw = *reinterpret_cast<const uint2*>(sp);
    half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
    half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
    uint32_t packed =
        static_cast<uint32_t>(encode_f32_to_fp8_e4m3(__low2float(h01))) |
        (static_cast<uint32_t>(encode_f32_to_fp8_e4m3(__high2float(h01))) << 8) |
        (static_cast<uint32_t>(encode_f32_to_fp8_e4m3(__low2float(h23))) << 16) |
        (static_cast<uint32_t>(encode_f32_to_fp8_e4m3(__high2float(h23))) << 24);
    uint8_t* dp = cache_ptr + static_cast<int64_t>(pp) * stride_k_block
                            + static_cast<int64_t>(po) * stride_k_token + d;
    *reinterpret_cast<uint32_t*>(dp) = packed;
}

__global__ void qsa_indexer_gather_fp8_to_fp16_kernel(
    const uint8_t* __restrict__ cache_ptr,
    const int32_t* __restrict__ page_table_ptr,
    half* __restrict__ out_ptr,             // [max_vis, 128]
    int64_t stride_k_block,
    int64_t stride_k_token,
    int64_t stride_table_req,
    int req_id,
    int max_vis,
    int page_size,
    int page_table_width,
    int num_cache_blocks
) {
    int col = blockIdx.x * 8 + (threadIdx.x >> 3);  // 8 cols per CTA, 8 threads per col (16 B/thread)
    if (col >= max_vis) return;
    int d = (threadIdx.x & 7) << 4;
    int lp = col / page_size;
    int po = col - lp * page_size;
    uint32_t* dst = reinterpret_cast<uint32_t*>(out_ptr + static_cast<int64_t>(col) * 128 + d);
    if (lp < page_table_width) {
        int pp = page_table_ptr[static_cast<int64_t>(req_id) * stride_table_req + lp];
        if (pp >= 0 && pp < num_cache_blocks) {
            uint4 raw = *reinterpret_cast<const uint4*>(
                cache_ptr + static_cast<int64_t>(pp) * stride_k_block
                          + static_cast<int64_t>(po) * stride_k_token + d
            );
            uint32_t h[8];
            decode_fp8x4_to_half2x2(raw.x, h[0], h[1]);
            decode_fp8x4_to_half2x2(raw.y, h[2], h[3]);
            decode_fp8x4_to_half2x2(raw.z, h[4], h[5]);
            decode_fp8x4_to_half2x2(raw.w, h[6], h[7]);
            // Scale by 256.0 in half2 so cuBLAS FP16 GEMM gets exact values without underflow!
            const half2 s256 = __float2half2_rn(256.0f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                half2 v = __hmul2(*reinterpret_cast<const half2*>(&h[i]), s256);
                h[i] = *reinterpret_cast<const uint32_t*>(&v);
            }
            *reinterpret_cast<uint4*>(dst)     = make_uint4(h[0], h[1], h[2], h[3]);
            *reinterpret_cast<uint4*>(dst + 4) = make_uint4(h[4], h[5], h[6], h[7]);
            return;
        }
    }
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(dst)     = z;
    *reinterpret_cast<uint4*>(dst + 4) = z;
}

}  // namespace


torch::Tensor qsa_sparse_paged_attention_sm75(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor logical_indices,
    torch::Tensor block_table,
    torch::Tensor token_to_req,
    torch::Tensor output_gate,
    torch::Tensor out,
    double attn_scale,
    double v_scale
) {
    TORCH_CHECK(q.is_cuda(), "q must be CUDA");
    TORCH_CHECK(q.dtype() == torch::kFloat16, "q must be float16");
    TORCH_CHECK(output_gate.dtype() == torch::kFloat16 && out.dtype() == torch::kFloat16, "output_gate and out must be float16");
    TORCH_CHECK(k_cache.dtype() == torch::kUInt8 && v_cache.dtype() == torch::kUInt8, "k_cache/v_cache must be uint8");
    TORCH_CHECK(q.dim() == 3 && q.size(1) == 8 && q.size(2) == 256, "q must have shape [N, 8, 256]");
    TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == 1 && k_cache.size(3) == 256, "k_cache must have shape [B, P, 1, 256]");
    TORCH_CHECK(v_cache.sizes() == k_cache.sizes(), "v_cache shape mismatch");
    TORCH_CHECK(output_gate.sizes() == q.sizes() && out.sizes() == q.sizes(), "output_gate/out shape mismatch");
    TORCH_CHECK(q.stride(2) == 1 && k_cache.stride(3) == 1 && v_cache.stride(3) == 1, "last dim must be contiguous");
    TORCH_CHECK(output_gate.stride(2) == 1 && out.stride(2) == 1, "output_gate/out last dim must be contiguous");
    TORCH_CHECK((q.stride(0) & 7) == 0 && (q.stride(1) & 7) == 0, "q strides must be 16-byte aligned");
    TORCH_CHECK((k_cache.stride(0) & 15) == 0 && (k_cache.stride(1) & 15) == 0, "k_cache strides must be 16-byte aligned");
    TORCH_CHECK((v_cache.stride(0) & 15) == 0 && (v_cache.stride(1) & 15) == 0, "v_cache strides must be 16-byte aligned");
    TORCH_CHECK(logical_indices.dim() == 2 && logical_indices.size(0) == q.size(0) && logical_indices.stride(1) == 1, "invalid logical_indices");
    TORCH_CHECK(block_table.dim() == 2 && block_table.stride(1) == 1, "invalid block_table");
    TORCH_CHECK(token_to_req.dim() == 1 && token_to_req.size(0) == q.size(0) && token_to_req.stride(0) == 1, "invalid token_to_req");

    const int num_tokens = static_cast<int>(q.size(0));
    if (num_tokens == 0) {
        return out;
    }

    const int num_cache_blocks = static_cast<int>(k_cache.size(0));
    const int page_size = static_cast<int>(k_cache.size(1));
    const int num_requests = static_cast<int>(block_table.size(0));
    const int page_table_width = static_cast<int>(block_table.size(1));
    const int topk = static_cast<int>(logical_indices.size(1)) - 1;

    constexpr double kLog2E = 1.44269504088896340736;
    const float eff_qk_scale_log2e = static_cast<float>(attn_scale * 256.0 * kLog2E);
    const float eff_v_scale = static_cast<float>(v_scale * 256.0);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    qsa_sparse_paged_sm75_mma_kernel<<<num_tokens, 128, 0, stream>>>(
        reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
        k_cache.data_ptr<uint8_t>(),
        v_cache.data_ptr<uint8_t>(),
        logical_indices.data_ptr<int32_t>(),
        block_table.data_ptr<int32_t>(),
        token_to_req.data_ptr<int32_t>(),
        reinterpret_cast<const half*>(output_gate.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        logical_indices.stride(0),
        block_table.stride(0),
        output_gate.stride(0),
        output_gate.stride(1),
        out.stride(0),
        out.stride(1),
        num_cache_blocks,
        num_requests,
        page_size,
        page_table_width,
        topk,
        eff_qk_scale_log2e,
        eff_v_scale
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor qsa_sparse_paged_attention_decode_sm75(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor logical_indices,
    torch::Tensor block_table,
    torch::Tensor token_to_req,
    torch::Tensor output_gate,
    torch::Tensor out,
    double attn_scale,
    double v_scale
) {
    const int num_tokens = static_cast<int>(q.size(0));
    if (num_tokens == 0) {
        return out;
    }
    if (num_tokens > 32) {
        return qsa_sparse_paged_attention_sm75(
            q, k_cache, v_cache, logical_indices, block_table,
            token_to_req, output_gate, out, attn_scale, v_scale
        );
    }

    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kFloat16, "q must be CUDA float16");
    TORCH_CHECK(output_gate.dtype() == torch::kFloat16 && out.dtype() == torch::kFloat16, "output_gate and out must be float16");
    TORCH_CHECK(k_cache.dtype() == torch::kUInt8 && v_cache.dtype() == torch::kUInt8, "k_cache/v_cache must be uint8");
    TORCH_CHECK(q.dim() == 3 && q.size(1) == 8 && q.size(2) == 256, "q must have shape [N, 8, 256]");
    TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == 1 && k_cache.size(3) == 256, "k_cache must have shape [B, P, 1, 256]");
    TORCH_CHECK(v_cache.sizes() == k_cache.sizes(), "v_cache shape mismatch");
    TORCH_CHECK(output_gate.sizes() == q.sizes() && out.sizes() == q.sizes(), "output_gate/out shape mismatch");
    TORCH_CHECK(q.stride(2) == 1 && k_cache.stride(3) == 1 && v_cache.stride(3) == 1, "last dim must be contiguous");
    TORCH_CHECK(output_gate.stride(2) == 1 && out.stride(2) == 1, "output_gate/out last dim must be contiguous");
    TORCH_CHECK((q.stride(0) & 7) == 0 && (q.stride(1) & 7) == 0, "q strides must be 16-byte aligned");
    TORCH_CHECK((k_cache.stride(0) & 15) == 0 && (k_cache.stride(1) & 15) == 0, "k_cache strides must be 16-byte aligned");
    TORCH_CHECK((v_cache.stride(0) & 15) == 0 && (v_cache.stride(1) & 15) == 0, "v_cache strides must be 16-byte aligned");

    const int num_splits = (num_tokens <= 8) ? 8 : ((num_tokens <= 16) ? 4 : 2);
    const int num_cache_blocks = static_cast<int>(k_cache.size(0));
    const int page_size = static_cast<int>(k_cache.size(1));
    const int num_requests = static_cast<int>(block_table.size(0));
    const int page_table_width = static_cast<int>(block_table.size(1));
    const int topk = static_cast<int>(logical_indices.size(1)) - 1;

    constexpr double kLog2E = 1.44269504088896340736;
    const float eff_qk_scale_log2e = static_cast<float>(attn_scale * 256.0 * kLog2E);
    const float eff_v_scale = static_cast<float>(v_scale * 256.0);

    auto f32_opts = q.options().dtype(torch::kFloat32);
    torch::Tensor partial_o = torch::empty({num_tokens, num_splits, 8, 256}, f32_opts);
    torch::Tensor partial_m = torch::empty({num_tokens, num_splits, 8}, f32_opts);
    torch::Tensor partial_l = torch::empty({num_tokens, num_splits, 8}, f32_opts);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    dim3 split_grid(num_tokens, num_splits);
    qsa_sparse_paged_sm75_decode_splitk_kernel<<<split_grid, 128, 0, stream>>>(
        reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
        k_cache.data_ptr<uint8_t>(),
        v_cache.data_ptr<uint8_t>(),
        logical_indices.data_ptr<int32_t>(),
        block_table.data_ptr<int32_t>(),
        token_to_req.data_ptr<int32_t>(),
        partial_o.data_ptr<float>(),
        partial_m.data_ptr<float>(),
        partial_l.data_ptr<float>(),
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        logical_indices.stride(0),
        block_table.stride(0),
        num_cache_blocks,
        num_requests,
        page_size,
        page_table_width,
        topk,
        num_splits,
        eff_qk_scale_log2e
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    dim3 merge_grid(num_tokens, 8);
    qsa_sparse_paged_sm75_decode_merge_kernel<<<merge_grid, 256, 0, stream>>>(
        partial_o.data_ptr<float>(),
        partial_m.data_ptr<float>(),
        partial_l.data_ptr<float>(),
        reinterpret_cast<const half*>(output_gate.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        output_gate.stride(0),
        output_gate.stride(1),
        out.stride(0),
        out.stride(1),
        num_splits,
        eff_v_scale
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void qsa_indexer_decode_sm75(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor page_table,
    torch::Tensor visible_blocks,
    torch::Tensor logits,
    int decode_query_len
) {
    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kFloat16, "q must be CUDA float16");
    TORCH_CHECK(k_cache.is_cuda() && k_cache.dtype() == torch::kFloat16, "k_cache must be CUDA float16");
    TORCH_CHECK(logits.is_cuda() && logits.dtype() == torch::kFloat32, "logits must be CUDA float32");
    TORCH_CHECK(q.dim() == 3 && q.size(1) == 4 && q.size(2) == 128, "q must have shape [R*DQL, 4, 128]");
    TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == 1 && k_cache.size(3) == 128, "k_cache must have shape [P, PS, 1, 128]");
    TORCH_CHECK(decode_query_len >= 1 && decode_query_len <= 8, "decode_query_len must be 1..8");
    TORCH_CHECK(q.size(0) % decode_query_len == 0, "q.size(0) must be divisible by decode_query_len");
    TORCH_CHECK(q.stride(2) == 1 && k_cache.stride(3) == 1 && logits.stride(1) == 1, "last dim must be contiguous");
    TORCH_CHECK((q.stride(0) & 7) == 0 && (q.stride(1) & 7) == 0, "q strides must be 16-byte aligned");
    TORCH_CHECK((k_cache.stride(0) & 7) == 0 && (k_cache.stride(1) & 7) == 0, "k_cache strides must be 16-byte aligned");

    const int num_requests = static_cast<int>(q.size(0)) / decode_query_len;
    if (num_requests == 0) {
        return;
    }
    const int num_cache_blocks = static_cast<int>(k_cache.size(0));
    const int page_size = static_cast<int>(k_cache.size(1));
    const int page_table_width = static_cast<int>(page_table.size(1));
    const int columns = static_cast<int>(logits.size(1));
    const int max_tiles = (columns + 15) >> 4;
    const int target_ctas = (num_requests == 1) ? 136 : ((num_requests <= 4) ? 68 : 34);
    const int num_ctas_per_req = (max_tiles < target_ctas) ? max_tiles : target_ctas;
    if (num_ctas_per_req <= 0) {
        return;
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    dim3 grid(num_ctas_per_req, num_requests);
    qsa_indexer_decode_sm75_mma_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(k_cache.data_ptr<at::Half>()),
        page_table.data_ptr<int32_t>(),
        visible_blocks.data_ptr<int32_t>(),
        logits.data_ptr<float>(),
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        page_table.stride(0),
        logits.stride(0),
        num_cache_blocks,
        page_size,
        page_table_width,
        columns,
        decode_query_len
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}



// ============================================================================
// C++ / PyTorch Bindings
// ============================================================================
void qsa_q4bms_encode_sm75(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor kv_cache,
    torch::Tensor slot_mapping
) {
    const int num_tokens = static_cast<int>(key.size(0));
    if (num_tokens == 0) return;
    TORCH_CHECK(key.dtype() == torch::kFloat16 && value.dtype() == torch::kFloat16, "key/value must be float16");
    TORCH_CHECK(kv_cache.dtype() == torch::kUInt8, "kv_cache must be uint8");
    TORCH_CHECK(key.size(1) == 1 && key.size(2) == 256, "key must be [N, 1, 256]");
    TORCH_CHECK(kv_cache.dim() == 4 && kv_cache.size(2) == 1 && kv_cache.size(3) == Q4BMS_KV_TOK_BYTES,
                "kv_cache must be [B, P, 1, 288]");
    TORCH_CHECK(kv_cache.stride(1) == Q4BMS_KV_TOK_BYTES, "kv_cache token stride must be contiguous 288 bytes");

    const int page_size = static_cast<int>(kv_cache.size(1));
    TORCH_CHECK((page_size & 15) == 0,
                "Q4-BMS requires page_size to be a multiple of 16, got ", page_size);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(key.get_device()).stream();
    if (num_tokens <= 32) {
        qsa_q4bms_encode_decode_kernel<<<num_tokens, 128, 0, stream>>>(
            reinterpret_cast<const half*>(key.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(value.data_ptr<at::Half>()),
            kv_cache.data_ptr<uint8_t>(),
            slot_mapping.data_ptr<int64_t>(),
            key.stride(0),
            kv_cache.stride(0),
            kv_cache.stride(1),
            num_tokens,
            page_size
        );
    } else {
        dim3 grid((num_tokens + 15) / 16, 2);
        qsa_q4bms_encode_prefill_kernel<<<grid, 64, 0, stream>>>(
            reinterpret_cast<const half*>(key.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(value.data_ptr<at::Half>()),
            kv_cache.data_ptr<uint8_t>(),
            slot_mapping.data_ptr<int64_t>(),
            key.stride(0),
            kv_cache.stride(0),
            kv_cache.stride(1),
            num_tokens,
            page_size
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor qsa_sparse_paged_attention_q4bms_staged_sm75(
    torch::Tensor q,
    torch::Tensor kv_cache,
    torch::Tensor logical_indices,
    torch::Tensor block_table,
    torch::Tensor token_to_req,
    torch::Tensor output_gate,
    torch::Tensor out,
    double attn_scale, int req_id, int seq_len
) {
    const int num_tokens = static_cast<int>(q.size(0));
    if (num_tokens == 0) return out;
    TORCH_CHECK(kv_cache.dim() == 4 && kv_cache.size(2) == 1 && kv_cache.size(3) == Q4BMS_KV_TOK_BYTES,
                "expected [B, P, 1, 288]");
    const int num_cache_blocks = static_cast<int>(kv_cache.size(0));
    const int page_size = static_cast<int>(kv_cache.size(1));
    const int num_requests = static_cast<int>(block_table.size(0));
    const int page_table_width = static_cast<int>(block_table.size(1));
    const int topk = static_cast<int>(logical_indices.size(1)) - 1;
    constexpr double kLog2E = 1.44269504088896340736;
    const float attn_scale_log2e = static_cast<float>(attn_scale * kLog2E);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    auto launch = [&](auto staged, const half* stage, const uint8_t* valid) {
        qsa_sparse_paged_q4bms_sm75_mma_kernel<decltype(staged)::value><<<num_tokens, 128, 0, stream>>>(
            reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
            kv_cache.data_ptr<uint8_t>(),
            logical_indices.data_ptr<int32_t>(),
            block_table.data_ptr<int32_t>(),
            token_to_req.data_ptr<int32_t>(),
            reinterpret_cast<const half*>(output_gate.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            q.stride(0), q.stride(1),
            kv_cache.stride(0), kv_cache.stride(1),
            logical_indices.stride(0), block_table.stride(0),
            output_gate.stride(0), output_gate.stride(1),
            out.stride(0), out.stride(1),
            num_cache_blocks, num_requests, page_size, page_table_width, topk,
            attn_scale_log2e, req_id, seq_len, stage, valid
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (req_id >= 0 && req_id < num_requests && page_table_width > 0) {
        TORCH_CHECK(seq_len > 0 && seq_len <= page_size * page_table_width,
                    "seq_len outside request's page table");
        auto scratch = torch::empty({seq_len, 512}, q.options());
        auto mask = torch::empty({seq_len}, kv_cache.options());
        auto* stage = reinterpret_cast<half*>(scratch.data_ptr<at::Half>());
        auto* valid = mask.data_ptr<uint8_t>();
        qsa_stage_q4bms_rotated_kernel<<<dim3((seq_len + 15) / 16, 2), 128, 0, stream>>>(
            kv_cache.data_ptr<uint8_t>(),
            block_table.data_ptr<int32_t>() + req_id * block_table.stride(0),
            kv_cache.stride(0), kv_cache.stride(1), page_size,
            num_cache_blocks, seq_len, stage, valid);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        launch(std::true_type{}, stage, valid);
    } else {
        req_id = -1;
    }
    launch(std::false_type{}, nullptr, nullptr);
    return out;
}

torch::Tensor qsa_sparse_paged_attention_q4bms_sm75(
    torch::Tensor q,
    torch::Tensor kv_cache,
    torch::Tensor logical_indices,
    torch::Tensor block_table,
    torch::Tensor token_to_req,
    torch::Tensor output_gate,
    torch::Tensor out,
    double attn_scale
) {
    return qsa_sparse_paged_attention_q4bms_staged_sm75(
        q, kv_cache, logical_indices, block_table, token_to_req, output_gate, out,
        attn_scale, -1, 0);
}

torch::Tensor qsa_sparse_paged_attention_decode_q4bms_sm75(
    torch::Tensor q,
    torch::Tensor kv_cache,
    torch::Tensor logical_indices,
    torch::Tensor block_table,
    torch::Tensor token_to_req,
    torch::Tensor output_gate,
    torch::Tensor out,
    double attn_scale
) {
    const int num_tokens = static_cast<int>(q.size(0));
    if (num_tokens == 0) return out;
    if (num_tokens > 32) {
        return qsa_sparse_paged_attention_q4bms_sm75(
            q, kv_cache, logical_indices, block_table,
            token_to_req, output_gate, out, attn_scale
        );
    }
    const int num_splits = (num_tokens <= 8) ? 8 : ((num_tokens <= 16) ? 4 : 2);
    const int num_cache_blocks = static_cast<int>(kv_cache.size(0));
    const int page_size = static_cast<int>(kv_cache.size(1));
    const int num_requests = static_cast<int>(block_table.size(0));
    const int page_table_width = static_cast<int>(block_table.size(1));
    const int topk = static_cast<int>(logical_indices.size(1)) - 1;
    constexpr double kLog2E = 1.44269504088896340736;
    const float attn_scale_log2e = static_cast<float>(attn_scale * kLog2E);

    auto f32_opts = q.options().dtype(torch::kFloat32);
    torch::Tensor partial_o = torch::empty({num_tokens, num_splits, 8, 256}, f32_opts);
    torch::Tensor partial_m = torch::empty({num_tokens, num_splits, 8}, f32_opts);
    torch::Tensor partial_l = torch::empty({num_tokens, num_splits, 8}, f32_opts);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    dim3 split_grid(num_tokens, num_splits);
    qsa_sparse_paged_q4bms_sm75_decode_splitk_kernel<<<split_grid, 128, 0, stream>>>(
        reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
        kv_cache.data_ptr<uint8_t>(),
        logical_indices.data_ptr<int32_t>(),
        block_table.data_ptr<int32_t>(),
        token_to_req.data_ptr<int32_t>(),
        partial_o.data_ptr<float>(),
        partial_m.data_ptr<float>(),
        partial_l.data_ptr<float>(),
        q.stride(0), q.stride(1),
        kv_cache.stride(0), kv_cache.stride(1),
        logical_indices.stride(0), block_table.stride(0),
        num_cache_blocks, num_requests, page_size, page_table_width, topk, num_splits,
        attn_scale_log2e
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    dim3 merge_grid(num_tokens, 8);
    qsa_sparse_paged_q4bms_sm75_decode_merge_kernel<<<merge_grid, 64, 0, stream>>>(
        partial_o.data_ptr<float>(),
        partial_m.data_ptr<float>(),
        partial_l.data_ptr<float>(),
        reinterpret_cast<const half*>(output_gate.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        output_gate.stride(0), output_gate.stride(1),
        out.stride(0), out.stride(1),
        num_splits
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void qsa_q4bms_unpack_paged_sm75(
    torch::Tensor kv_cache,
    torch::Tensor block_table,
    torch::Tensor k_out,
    torch::Tensor v_out,
    int req_id,
    int seq_len
) {
    if (seq_len <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(kv_cache.get_device()).stream();
    dim3 grid(seq_len, 2);
    qsa_q4bms_unpack_paged_to_fp16_kernel<<<grid, 64, 0, stream>>>(
        kv_cache.data_ptr<uint8_t>(),
        block_table.data_ptr<int32_t>(),
        reinterpret_cast<half*>(k_out.data_ptr<at::Half>()),
        reinterpret_cast<half*>(v_out.data_ptr<at::Half>()),
        kv_cache.stride(0), kv_cache.stride(1),
        block_table.stride(0),
        req_id, seq_len,
        static_cast<int>(kv_cache.size(1)),
        static_cast<int>(block_table.size(1)),
        static_cast<int>(kv_cache.size(0))
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_indexer_decode_fp8_sm75(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor page_table,
    torch::Tensor visible_blocks,
    torch::Tensor logits,
    int decode_query_len
) {
    const int num_requests = static_cast<int>(q.size(0)) / decode_query_len;
    if (num_requests == 0) return;
    const int num_cache_blocks = static_cast<int>(k_cache.size(0));
    const int page_size = static_cast<int>(k_cache.size(1));
    const int page_table_width = static_cast<int>(page_table.size(1));
    const int columns = static_cast<int>(logits.size(1));
    const int max_tiles = (columns + 15) >> 4;
    const int target_ctas = (num_requests == 1) ? 136 : ((num_requests <= 4) ? 68 : 34);
    const int num_ctas_per_req = (max_tiles < target_ctas) ? max_tiles : target_ctas;
    if (num_ctas_per_req <= 0) return;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    dim3 grid(num_ctas_per_req, num_requests);
    qsa_indexer_decode_fp8_sm75_mma_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
        k_cache.data_ptr<uint8_t>(),
        page_table.data_ptr<int32_t>(),
        visible_blocks.data_ptr<int32_t>(),
        logits.data_ptr<float>(),
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1),
        page_table.stride(0), logits.stride(0),
        num_cache_blocks, page_size, page_table_width, columns, decode_query_len
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_indexer_store_fp8_sm75(
    torch::Tensor src,
    torch::Tensor slots,
    torch::Tensor k_cache
) {
    const int num_rows = static_cast<int>(src.size(0));
    if (num_rows == 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(src.get_device()).stream();
    qsa_indexer_store_fp8_kernel<<<num_rows, 32, 0, stream>>>(
        reinterpret_cast<const half*>(src.data_ptr<at::Half>()),
        slots.data_ptr<int64_t>(),
        k_cache.data_ptr<uint8_t>(),
        src.stride(0), k_cache.stride(0), k_cache.stride(1),
        num_rows, static_cast<int>(k_cache.size(1))
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_indexer_gather_fp8_to_fp16_sm75(
    torch::Tensor k_cache,
    torch::Tensor page_table,
    torch::Tensor out,
    int req_id,
    int max_vis
) {
    if (max_vis <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(k_cache.get_device()).stream();
    int grid = (max_vis + 7) / 8;
    qsa_indexer_gather_fp8_to_fp16_kernel<<<grid, 64, 0, stream>>>(
        k_cache.data_ptr<uint8_t>(),
        page_table.data_ptr<int32_t>(),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        k_cache.stride(0), k_cache.stride(1), page_table.stride(0),
        req_id, max_vis,
        static_cast<int>(k_cache.size(1)),
        static_cast<int>(page_table.size(1)),
        static_cast<int>(k_cache.size(0))
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qsa_sparse_paged_attention_q4bms_staged_sm75",
          &qsa_sparse_paged_attention_q4bms_staged_sm75,
          "Q4-BMS single-request prefill with rotated FP16 K/V scratch");
    m.def(
        "qsa_sparse_paged_attention_sm75",
        &qsa_sparse_paged_attention_sm75,
        "SM75 PTX m16n8k8 QSA sparse paged attention (FP8 uint8 KV cache)"
    );
    m.def(
        "qsa_sparse_paged_attention_decode_sm75",
        &qsa_sparse_paged_attention_decode_sm75,
        "SM75 PTX m16n8k8 Split-K QSA sparse paged decode attention (FP8 uint8 KV cache)"
    );
    m.def(
        "qsa_indexer_decode_sm75",
        &qsa_indexer_decode_sm75,
        "SM75 PTX m16n8k8 Persistent QSA Indexer decode kernel (FP16 K cache)"
    );
    m.def(
        "qsa_q4bms_encode_sm75",
        &qsa_q4bms_encode_sm75,
        "SM75 fused Paged Q4-BMS (RHT128 + 16-tok BMS + NF4-g128) KV encoder"
    );
    m.def(
        "qsa_sparse_paged_attention_q4bms_sm75",
        &qsa_sparse_paged_attention_q4bms_sm75,
        "SM75 PTX m16n8k8 QSA sparse paged attention (Paged Q4-BMS 288 B/tok KV)"
    );
    m.def(
        "qsa_sparse_paged_attention_decode_q4bms_sm75",
        &qsa_sparse_paged_attention_decode_q4bms_sm75,
        "SM75 PTX m16n8k8 Split-K QSA sparse paged decode attention (Paged Q4-BMS 288 B/tok KV)"
    );
    m.def(
        "qsa_q4bms_unpack_paged_sm75",
        &qsa_q4bms_unpack_paged_sm75,
        "SM75 Paged Q4-BMS to unrotated FP16 unpack (for <=4096 prefill fast paths)"
    );
    m.def(
        "qsa_indexer_decode_fp8_sm75",
        &qsa_indexer_decode_fp8_sm75,
        "SM75 PTX m16n8k8 Persistent QSA Indexer decode kernel (FP8 E4M3 uint8 K cache)"
    );
    m.def(
        "qsa_indexer_store_fp8_sm75",
        &qsa_indexer_store_fp8_sm75,
        "SM75 FP16 to FP8 E4M3 paged QSA Indexer compressed key store"
    );
    m.def(
        "qsa_indexer_gather_fp8_to_fp16_sm75",
        &qsa_indexer_gather_fp8_to_fp16_sm75,
        "SM75 FP8 E4M3 paged QSA Indexer gather and unpack to FP16 for prefill cuBLAS"
    );
}
