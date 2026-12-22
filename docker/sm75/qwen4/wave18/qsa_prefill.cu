// SPDX-License-Identifier: Apache-2.0
// vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
// Q4-BMS prefill. See qsa_device.cuh for the Wave 4 RHT, NF4 and MMA definitions.
#include <cuda_runtime.h>
#include "qsa_device.cuh"

namespace {
struct __align__(16) Tile {
    uint2 kc[16], vc[16];
    uint2 km[4];
    uint32_t vm[8];
    half kt[4], vt[4], ms[2];
    int pad[3];
};
static_assert(sizeof(Tile) == 352);
// One CTA handles K or V for a sealed or open 16-token sub-block.
// Each of the 4 warps owns 64 dimensions. Within each 4-token group,
// pack K as token-major MMA A and V as dimension-major MMA A.
__global__ void qsa_pack(const uint8_t *__restrict__ cache, const int32_t *__restrict__ table,
                         int64_t block_stride, int64_t token_stride, int page_size,
                         int n_blocks, int seq_len, Tile *__restrict__ staged,
                         uint8_t *__restrict__ valid) {
    __shared__ __align__(16) uint8_t sm[16][144];
    const int tid = threadIdx.x, warp = tid >> 5;
    const int tok = blockIdx.x * 16;
    const int page = tok / page_size;
    const int phys = table[page];
    const bool present = phys >= 0 && phys < n_blocks;
    int64_t off = present ? phys * block_stride + (tok % page_size) * token_stride : 0;
    const uint8_t *data = cache + off + blockIdx.y * 2304;
    *reinterpret_cast<uint4 *>(&sm[tid / 8][tid % 8 * 16]) =
        *reinterpret_cast<const uint4 *>(data + tid * 16);
    if (tid < 16 && blockIdx.y == 0)
        valid[tok + tid] = present;
    __syncthreads();
    const int lane = tid & 15;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int b = i * 2 + (tid >> 4 & 1);
        Tile &dst = staged[(4 * blockIdx.x + b) * 4 + warp];
        uint2 w = {0, 0}, mu = {0, 0};
        int t = 4 * b;
        if (!blockIdx.y) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = 32 * warp + (lane % 4) + 4 * j;
                reinterpret_cast<uint8_t *>(&w)[j] = sm[t + lane / 4][c];
                reinterpret_cast<uint8_t *>(&mu)[j] = data[2048 + c];
            }
            dst.kc[lane] = w;
            if (lane < 4)
                dst.km[lane] = mu;
        } else {
            uint32_t m = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = 32 * warp + lane / 4 + 4 * j;
                int sh = (lane / 2 % 2) * 4;
                uint8_t lo = sm[t + 2 * (lane % 2)][c] >> sh & 15;
                uint8_t hi = sm[t + 2 * (lane % 2) + 1][c] >> sh & 15;
                reinterpret_cast<uint8_t *>(&w)[j] = lo | (hi << 4);
                m |= ((data[2048 + c] >> sh) & 15) << (4 * j);
            }
            dst.vc[lane] = w;
            if (lane % 2 == 0)
                dst.vm[lane / 2] = m;
        }
        if (lane < 4) {
            half a =
                *reinterpret_cast<const half *>(data + 2176 + (t + lane) * 4 + warp / 2 * 2);
            if (blockIdx.y)
                dst.vt[lane] = a;
            else
                dst.kt[lane] = a;
        }
        if (lane == 0)
            dst.ms[blockIdx.y] = *reinterpret_cast<const half *>(data + 2240 + warp / 2 * 2);
    }
}
struct Item {
    uint2 k, v, km;
    uint32_t vm;
    half2 kt, vt, ks, vs;
};
__device__ __forceinline__ uint32_t unpack(uint32_t code, uint32_t mean, half2 a, half2 m,
                                           const uint32_t *__restrict__ lut) {
    uint32_t q = lut[code & 255];
    uint32_t x = 0x64006400u | (mean & 15u) | ((mean & 240u) << 12);
    half2 h = __hadd2(*reinterpret_cast<half2 *>(&x), __float2half2_rn(-1032.0f));
    half2 z = __hfma2(h, m, __hmul2(*reinterpret_cast<half2 *>(&q), a));
    return *reinterpret_cast<uint32_t *>(&z);
}

__global__ __launch_bounds__(128, 4) void qsa_prefill(const half *__restrict__ q_ptr,
                                                      const int32_t *__restrict__ indices_ptr,
                                                      const half *__restrict__ output_gate_ptr,
                                                      half *__restrict__ out_ptr,

                                                      int seq_len, float attn_scale_log2e,
                                                      const Tile *__restrict__ staged,
                                                      const uint8_t *__restrict__ stage_valid) {
    constexpr int stride_q_row = 2048, stride_gate_row = 2048, stride_out_row = 2048;
    constexpr int stride_q_head = 256, stride_gate_head = 256, stride_out_head = 256;
    constexpr int stride_idx_row = 2052;
    const int row = blockIdx.x;
    const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31,
              group_id = lane_id >> 2, tid_in_g = lane_id & 3;
    const int h0 = tid_in_g * 2, h1 = h0 + 1;
    const int d_warp = warp_id * 64, idx_row_base = row * stride_idx_row;
    const int valid_count = min(2051, indices_ptr[idx_row_base + 2051]);

    __shared__ __align__(16) half s_kv[16][264];
    __shared__ __align__(16) float s_qk[4][16][8];
    __shared__ __align__(16) half s_p[8][16];
    __shared__ float s_m[8], s_l[8], s_alpha[8];
    __shared__ uint32_t pairs[256];
    for (int i = tid; i < 256; i += 128)
        pairs[i] = uint32_t(k_nf4_lut_f16[i & 15]) | (uint32_t(k_nf4_lut_f16[i >> 4]) << 16);
    rotate_q_row_to_smem(q_ptr + row * stride_q_row, stride_q_head, s_kv, warp_id, lane_id);
    if (tid < 8) {
        s_m[tid] = -1.0e20f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();
    uint32_t q_frag[8];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
        q_frag[kk] = *reinterpret_cast<const uint32_t *>(
            &s_kv[group_id][d_warp + kk * 8 + tid_in_g * 2]);
    float acc[4][4] = {};
    Item items[2];
    // The indexer expands each selected block into four consecutive tokens.
    // At 2,048, only the trailing 1-3 entries of the open group are visible.
    // Load that group once per fragment and mask the remaining softmax lanes.
    auto read = [&](int t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int kg = i * 8 + (lane_id / 16) * 4;
            const int vg = i * 8 + (tid_in_g / 2) * 4;
            int ki = indices_ptr[idx_row_base + t + (t == 2048 ? 0 : kg)];
            int vi = indices_ptr[idx_row_base + t + (t == 2048 ? 0 : vg)];
            ki = (unsigned)ki < (unsigned)seq_len ? ki : 0;
            vi = (unsigned)vi < (unsigned)seq_len ? vi : 0;

            const Tile &tk = staged[(ki / 4) * 4 + warp_id];
            const Tile &tv = staged[(vi / 4) * 4 + warp_id];
            Item &u = items[i];
            u.k = tk.kc[lane_id & 15];
            u.v = tv.vc[group_id * 2 + (lane_id & 1)];
            u.km = tk.km[tid_in_g];
            u.vm = tv.vm[group_id];
            u.kt = __half2half2(tk.kt[group_id & 3]);
            u.vt = *reinterpret_cast<const half2 *>(&tv.vt[(lane_id & 1) * 2]);
            u.ks = __half2half2(tk.ms[0]);
            u.vs = __half2half2(tv.ms[1]);
        }
    };

    for (int t = 0; t < valid_count; t += 16) {
        read(t);
        // Retain the Wave 4 order of 16-token tiles and FP32 warp reduction.
        const int h = tid >> 4, j = tid & 15;
        const int token = (t + j < valid_count) ? indices_ptr[idx_row_base + t + j] : -1;
        const bool valid = (unsigned)token < (unsigned)seq_len && stage_valid[token];
        Item active[2] = {items[0], items[1]};

        float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t a[2];
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const Item &z = active[w];
                a[w] = unpack(reinterpret_cast<const uint8_t *>(&z.k)[i],
                              reinterpret_cast<const uint8_t *>(&z.km)[i], z.kt, z.ks, pairs);
            }
            mma_m16n8k8_f32_f16(c0, c1, c2, c3, a[0], a[1], q_frag[i], c0, c1, c2, c3);
        }
        *reinterpret_cast<float2 *>(&s_qk[warp_id][group_id][h0]) = make_float2(c0, c1);
        *reinterpret_cast<float2 *>(&s_qk[warp_id][group_id + 8][h0]) = make_float2(c2, c3);
        uint4 vv[4];
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const Item &z = active[w];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t m = (z.vm >> (i * 4)) & 15;
                reinterpret_cast<uint32_t *>(vv)[w * 8 + i] = unpack(
                    reinterpret_cast<const uint8_t *>(&z.v)[i], m * 17, z.vt, z.vs, pairs);
            }
        }
        __syncthreads();
        {
            float score = -1.0e20f;
            if (valid) {
                score = (s_qk[0][j][h] + s_qk[1][j][h] + s_qk[2][j][h] + s_qk[3][j][h]) *
                        attn_scale_log2e;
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

        __syncthreads();
        const float a0_scale = s_alpha[h0];
        const float a1_scale = s_alpha[h1];
        const uint32_t p0 = *reinterpret_cast<const uint32_t *>(&s_p[group_id][tid_in_g * 2]);
        const uint32_t p1 =
            *reinterpret_cast<const uint32_t *>(&s_p[group_id][8 + tid_in_g * 2]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i][0] *= a0_scale;
            acc[i][1] *= a1_scale;
            acc[i][2] *= a0_scale;
            acc[i][3] *= a1_scale;
            uint32_t *raw = reinterpret_cast<uint32_t *>(vv);
            mma_m16n8k8_f32_f16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], raw[2 * i],
                                raw[2 * i + 1], p0, acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            mma_m16n8k8_f32_f16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], raw[8 + 2 * i],
                                raw[8 + 2 * i + 1], p1, acc[i][0], acc[i][1], acc[i][2],
                                acc[i][3]);
        }
    }
    // Wave 4 output order. Undo RHT and apply sigmoid after normalization.
    float *s_out_f32 = reinterpret_cast<float *>(s_kv);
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
        float4 fv = *reinterpret_cast<const float4 *>(&s_out_f32[h * 256 + d0]);
        rht128_inv_warp(fv.x, fv.y, fv.z, fv.w, lane_id);

        const half *gp =
            output_gate_ptr + gate_row_base + static_cast<int64_t>(h) * stride_gate_head + d0;
        half *op = out_ptr + out_row_base + static_cast<int64_t>(h) * stride_out_head + d0;
        uint2 graw = *reinterpret_cast<const uint2 *>(gp);
        half2 g01 = *reinterpret_cast<const half2 *>(&graw.x);
        half2 g23 = *reinterpret_cast<const half2 *>(&graw.y);
        float y0 = fv.x / (1.0f + __expf(-__low2float(g01)));
        float y1 = fv.y / (1.0f + __expf(-__high2float(g01)));
        float y2 = fv.z / (1.0f + __expf(-__low2float(g23)));
        float y3 = fv.w / (1.0f + __expf(-__high2float(g23)));
        half2 o01 = __floats2half2_rn(y0, y1);
        half2 o23 = __floats2half2_rn(y2, y3);
        *reinterpret_cast<uint2 *>(op) = make_uint2(*reinterpret_cast<const uint32_t *>(&o01),
                                                    *reinterpret_cast<const uint32_t *>(&o23));
    }
}

} // namespace

extern "C" int qsa(const half *q, const uint8_t *kv, const int *ids, const int *table,
                   const half *gate, half *out, uint4 *scratch, uint8_t *valid,
                   cudaStream_t stream, int64_t stride, int blocks, int seq) {
    qsa_pack<<<dim3(seq / 16, 2), 128, 0, stream>>>(kv, table, stride, 288, 4032, blocks, seq,
                                                    reinterpret_cast<Tile *>(scratch), valid);
    qsa_prefill<<<4032, 128, 0, stream>>>(q, ids, gate, out, seq,
                                          float(1.44269504088896340736 / 16.0),
                                          reinterpret_cast<Tile *>(scratch), valid);
    return cudaGetLastError();
}
