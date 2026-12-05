#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

using namespace nvcuda;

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

__global__ void qsa_sparse_paged_sm75_wmma_kernel(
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
    float eff_qk_scale,
    float eff_v_scale
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    int raw_vc = indices_ptr[static_cast<int64_t>(row) * stride_idx_row + topk];
    int valid_count = raw_vc < topk ? raw_vc : topk;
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

    __shared__ __align__(16) half s_q[16][264];
    __shared__ __align__(16) half s_kv[16][264];
    __shared__ __align__(16) float s_acc[8][256];
    __shared__ __align__(16) float s_tmp[4][16][16];
    __shared__ __align__(16) half s_p[16][24];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_alpha[8];
    __shared__ int64_t s_k_off[16];
    __shared__ int64_t s_v_off[16];
    __shared__ uint8_t s_valid[16];

    // Load Q rows 0..7 and zero padding rows 8..15
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int i = tid + k * 128;
        int h = i >> 5;
        int d = (i & 31) << 3;
        *reinterpret_cast<uint4*>(&s_q[h][d]) = *reinterpret_cast<const uint4*>(
            q_ptr + static_cast<int64_t>(row) * stride_q_row + static_cast<int64_t>(h) * stride_q_head + d
        );
        *reinterpret_cast<uint4*>(&s_q[8 + h][d]) = make_uint4(0u, 0u, 0u, 0u);
    }

    // Zero s_acc[8][256] (8 * 256 / 4 = 512 float4s -> 4 iterations)
    const float4 zf4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = tid + k * 128;
        int h = i >> 6;
        int d = (i & 63) << 2;
        *reinterpret_cast<float4*>(&s_acc[h][d]) = zf4;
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

        // Load & decode 16 K tokens
        load_decode_kv_tile(k_cache_ptr, s_k_off, s_valid, s_kv, tid);
        __syncthreads();

        // QK^T via WMMA (4 warps split D=256 into 64-dim slices)
        {
            const int d_warp = warp_id * 64;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> qk_frag;
            wmma::fill_fragment(qk_frag, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::load_matrix_sync(a_frag, &s_q[0][d_warp + kk], 264);
                wmma::load_matrix_sync(b_frag, &s_kv[0][d_warp + kk], 264);
                wmma::mma_sync(qk_frag, a_frag, b_frag, qk_frag);
            }
            wmma::store_matrix_sync(&s_tmp[warp_id][0][0], qk_frag, 16, wmma::mem_row_major);
        }
        __syncthreads();

        // Online softmax over 8 heads x 16 keys (128 threads = exact 1:1)
        {
            int h = tid >> 4;
            int j = tid & 15;
            bool valid = (s_valid[j] != 0);
            float score = -1.0e20f;
            if (valid) {
                score = (s_tmp[0][h][j] + s_tmp[1][h][j] + s_tmp[2][h][j] + s_tmp[3][h][j]) * eff_qk_scale;
            }
            float tmax = score;
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2, 16));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1, 16));

            float m_old = s_m[h];
            float m_new = fmaxf(m_old, tmax);
            float alpha = expf(m_old - m_new);
            float p = valid ? expf(score - m_new) : 0.0f;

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
            s_p[h + 8][j] = __float2half(0.0f);
        }

        // Load & decode 16 V tokens into s_kv
        load_decode_kv_tile(v_cache_ptr, s_v_off, s_valid, s_kv, tid);
        __syncthreads();

        // PV via WMMA (4 warps own 64 output cols each)
        {
            const int d_warp = warp_id * 64;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> p_frag;
            wmma::load_matrix_sync(p_frag, &s_p[0][0], 24);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int d = d_warp + c * 16;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> v_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv_frag;
                wmma::load_matrix_sync(v_frag, &s_kv[0][d], 264);
                wmma::fill_fragment(pv_frag, 0.0f);
                wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
                wmma::store_matrix_sync(&s_tmp[warp_id][0][0], pv_frag, 16, wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int idx = lane_id; idx < 8 * 16; idx += 32) {
                    int h = idx >> 4;
                    int col = idx & 15;
                    s_acc[h][d + col] = s_acc[h][d + col] * s_alpha[h] + s_tmp[warp_id][h][col];
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize, scale V, apply sigmoid(output_gate), store half
    #pragma unroll
    for (int i = tid; i < 8 * 256; i += 128) {
        int h = i >> 8;
        int d = i & 255;
        float denom = s_l[h];
        float val = (denom > 0.0f) ? ((s_acc[h][d] / denom) * eff_v_scale) : 0.0f;
        float gate = __half2float(
            output_gate_ptr[static_cast<int64_t>(row) * stride_gate_row + static_cast<int64_t>(h) * stride_gate_head + d]
        );
        float gated = val / (1.0f + expf(-gate));
        out_ptr[static_cast<int64_t>(row) * stride_out_row + static_cast<int64_t>(h) * stride_out_head + d] = __float2half(gated);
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

    // _maybe_dequant byte decode produces x * 2^-8; fold 256.0 into scalar scales.
    const float eff_qk_scale = static_cast<float>(attn_scale * 256.0);
    const float eff_v_scale = static_cast<float>(v_scale * 256.0);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    qsa_sparse_paged_sm75_wmma_kernel<<<num_tokens, 128, 0, stream>>>(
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
        eff_qk_scale,
        eff_v_scale
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "qsa_sparse_paged_attention_sm75",
        &qsa_sparse_paged_attention_sm75,
        "SM75 WMMA QSA sparse paged attention (FP8 uint8 KV cache)"
    );
}
