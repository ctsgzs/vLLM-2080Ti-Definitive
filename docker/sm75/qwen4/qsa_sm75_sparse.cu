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

// Turing SM75 native PTX m16n8k8 QSA sparse attention kernel:
//   - 100% Tensor Core occupancy (N=8 heads, zero padding rows)
//   - Q resident in registers (eliminates s_q[16][264])
//   - PV accumulators resident in registers acc[4][4] (eliminates s_acc[8][256])
//   - ~10.9 KiB shared memory -> 4-5 CTAs/SM vs 2 CTAs/SM previously
//   - exp2f with folded log2(e) for fast online softmax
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
    const int group_id = lane_id >> 2;   // 0..7
    const int tid_in_g = lane_id & 3;    // 0..3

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

    // Total shared memory: 8448B + 2048B + 256B + 352B ~= 11.1 KiB
    __shared__ __align__(16) half s_kv[16][264];
    __shared__ __align__(16) float s_qk[4][16][8];
    __shared__ __align__(16) half s_p[8][16];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_alpha[8];
    __shared__ int64_t s_k_off[16];
    __shared__ int64_t s_v_off[16];
    __shared__ uint8_t s_valid[16];

    // Load warp's 64-dim slice of Q directly into registers (B fragment for m16n8k8):
    // B[k = 2*tid_in_g .. 2*tid_in_g+1, n = group_id] = Q[head = group_id, d_warp + kk*8 + 2*tid_in_g]
    const int d_warp = warp_id * 64;
    const half* q_head_ptr = q_ptr + static_cast<int64_t>(row) * stride_q_row
                                   + static_cast<int64_t>(group_id) * stride_q_head
                                   + d_warp;
    uint32_t q_frag[8];
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        q_frag[kk] = *reinterpret_cast<const uint32_t*>(q_head_ptr + kk * 8 + tid_in_g * 2);
    }

    // Register-resident PV accumulators: 4 tiles of [16 dims x 8 heads] per warp
    // Each thread holds 2 dims (d0 = group_id, d1 = group_id+8) x 2 heads (h0 = 2*tid_in_g, h1 = h0+1)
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

        // 1. Load & decode 16 K tokens into s_kv[16][264]
        load_decode_kv_tile(k_cache_ptr, s_k_off, s_valid, s_kv, tid);
        __syncthreads();

        // 2. QK^T via native PTX m16n8k8: C[16 keys, 8 heads] = K[16, 64] x Q^T[64, 8]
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

        // 3. Online softmax (128 threads = 8 heads x 16 keys) using fast exp2f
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

        // 4. Load & decode 16 V tokens into s_kv[16][264]
        // No barrier needed before overwrite because all warps finished reading K before the previous __syncthreads()!
        load_decode_kv_tile(v_cache_ptr, s_v_off, s_valid, s_kv, tid);
        __syncthreads();

        // 5. PV via native PTX m16n8k8 directly into register acc[4][4]:
        //    O^T[64 dims, 8 heads] = V^T[64, 16] x P^T[16, 8]
        {
            const float a0_scale = s_alpha[h0];
            const float a1_scale = s_alpha[h1];
            // B fragment: P^T[k = kj*8 + 2*tid_in_g .. +1, n = group_id] = s_p[group_id][kj*8 + 2*tid_in_g .. +1]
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

    // Epilogue: normalize from registers, apply sigmoid(output_gate), store directly to out_ptr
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

    // _maybe_dequant byte decode produces x * 2^-8; fold 256.0 and log2(e) into scalar scales.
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "qsa_sparse_paged_attention_sm75",
        &qsa_sparse_paged_attention_sm75,
        "SM75 PTX m16n8k8 QSA sparse paged attention (FP8 uint8 KV cache)"
    );
}
