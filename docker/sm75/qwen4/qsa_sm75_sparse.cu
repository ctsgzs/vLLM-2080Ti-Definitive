#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <stdint.h>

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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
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
}
