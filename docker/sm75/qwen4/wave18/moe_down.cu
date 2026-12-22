// SPDX-License-Identifier: Apache-2.0
// Wave 18 SM75 opt-in Qwen4 prefill kernel. Based on upstream vLLM and github.com/weicj
// vLLM 2080 Ti Definitive Edition. Marlin packing follows Wave 14.
// Groupwise int8 tensor operations inspired by 2954-ly/shale (MIT).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int M = 4032, K = 256, N = 2048, E = 256, R = M * 8;
constexpr int KG = K / 32, KS = K / 128, NS = N / 64;
using u32 = unsigned;
__global__ void quant(uint4 *src, const float *__restrict__ p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 x = src[i];
    float mx = 0.f, f[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        f[j] = __half2float(reinterpret_cast<const half *>(&x)[j]);
        mx = fmaxf(mx, fabsf(f[j]));
    }
    mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
    float inv = mx > 0.f ? 127.f / mx : 0.f;
    float dot = 0.f, sq = 0.f;
    u32 q0 = 0, q1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int u = __float2int_rn(f[j] * inv), v = __float2int_rn(f[j + 4] * inv);
        q0 |= (u & 255u) << (8 * j);
        q1 |= (v & 255u) << (8 * j);
        dot += float(u) * f[j] + float(v) * f[j + 4];
        sq += float(u * u + v * v);
    }
    // For fixed int8 codes, the least-squares scale minimizes group activation error.
    dot += __shfl_xor_sync(~0u, dot, 1);
    dot += __shfl_xor_sync(~0u, dot, 2);
    sq += __shfl_xor_sync(~0u, sq, 1);
    sq += __shfl_xor_sync(~0u, sq, 2);
    int r = i / 32;
    // Marlin W4 codes are shifted into signed high nibbles for the INT8
    // MMA. Fold the inverse shift and per-route weight into the scale.
    float scale = 0.0625f * p[r] * (sq > 0.f ? dot / sq : 0.f);
    u32 other0 = __shfl_xor_sync(~0u, q0, 1);
    u32 other1 = __shfl_xor_sync(~0u, q1, 1);
    u32 lo = i % 2 ? other1 : q0;
    u32 hi = i % 2 ? q1 : other0;
    // Each warp owns exactly one 256-half activation. After the last read,
    // overwrite bytes 0..255 with packed INT8 and bytes 256..287 with scales.
    __syncwarp();
    uint2 *a = reinterpret_cast<uint2 *>(src);
    if (!(i & 3))
        reinterpret_cast<float *>(a)[r * 128 + 64 + (i / 4) % 8] = scale;
    a[r * 64 + i % 32] = make_uint2(__byte_perm(lo, hi, 0x5140), __byte_perm(lo, hi, 0x7362));
}
__device__ __forceinline__ void mma(int &d0, int &d1, u32 a, u32 b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d0), "+r"(d1)
                 : "r"(a), "r"(b));
}
// Each Marlin 64-row block maps to two 32 x 128 tiles.
__global__ __launch_bounds__(256, 2) void proj(
    const uint4 *__restrict__ a, const float *__restrict__ as, const uint4 *__restrict__ w,
    const half *__restrict__ ws, const int *__restrict__ routes,
    const int *__restrict__ experts, const int *__restrict__ count, half2 *__restrict__ out) {
    constexpr int NR = 2, NC = 4, MT = 32;
    const int bid = blockIdx.y, nt = blockIdx.x * 2, tid = threadIdx.x;
    if (bid * MT >= *count)
        return;
    const int e = experts[bid / 2];
    routes += bid * MT;
    if (unsigned(routes[0]) >= R)
        return; // The upper tile can be entirely padding.
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row = (warp / 4) * NR * 8 + g;
    const int col = (warp % 4) * 16;
    const int ra = tid / 8, qa = tid % 8;
    __shared__ uint4 pool[MT * 8 + 512];
    uint4(*xa)[8] = reinterpret_cast<uint4(*)[8]>(pool);
    __shared__ float sa[MT][4];
    u32(*xb)[8][128] = reinterpret_cast<u32(*)[8][128]>(pool + MT * 8);
    __shared__ half sb[2][256];
    int ar = unsigned(routes[ra]) < R ? routes[ra] : 0;
    w += (e * (K / 16) + warp) * (N / 2) + nt * 32 + lane;
    ws += (e * KG + tid / 64) * N + nt * 64 + tid % 64;
    float acc[NR][NC][2] = {};
    uint4 aa, bb[2];
    float scale_a;
    half scale_b[2];
    auto load = [&](int k) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            bb[j] = w[k * 8 * (N / 2) + j * 32];
            scale_b[j] = ws[k * 4 * N + j * 64];
        }
        aa = a[ar * (K / 8) + k * 8 + qa];
        if (qa < 4)
            scale_a = as[ar * 128 + 64 + k * 4 + qa];
    };
    load(0);
#pragma unroll
    for (int k = 0; k < KS; ++k) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            xb[j][warp][lane] = bb[j].x;
            xb[j][warp][32 + lane] = bb[j].y;
            xb[j][warp][64 + lane] = bb[j].z;
            xb[j][warp][96 + lane] = bb[j].w;
            sb[j][(tid / 64) * 64 + (tid % 8) * 8 + (tid % 64) / 8] = scale_b[j];
        }
        xa[ra][qa ^ (ra & 7)] = aa;
        if (qa < 4)
            sa[ra][qa] = scale_a;
        __syncthreads();
        if (k + 1 < KS)
            load(k + 1);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            u32 ax[NR][2], bx[NC][2];
            float sca[NR];
            float2 scb[NC];
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                int r = row + i * 8;
                sca[i] = sa[r][h];
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    ax[i][j] = reinterpret_cast<u32 *>(&xa[r][(2 * h + j) ^ g])[t];
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int c = col + 8 * (j % 2);
                if ((j & 1) == 0) {
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const u32 v = xb[j / 2][h * 2 + b][(c / 16) * 32 + lane];
                        u32 lo = ((v << 4) & 0xf0f0f0f0u) ^ 0x80808080u;
                        u32 hi = (v & 0xf0f0f0f0u) ^ 0x80808080u;
                        bx[j][b] = __byte_perm(lo, hi, 0x6240);
                        bx[j + 1][b] = __byte_perm(lo, hi, 0x7351);
                    }
                }
                scb[j] = __half22float2(reinterpret_cast<half2 *>(sb[j / 2] + h * 64 + c)[t]);
            }
#pragma unroll
            for (int i = 0; i < NR; ++i) {
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    int d0 = 0, d1 = 0;
                    mma(d0, d1, ax[i][0], bx[j][0]);
                    mma(d0, d1, ax[i][1], bx[j][1]);
                    acc[i][j][0] += float(d0) * (sca[i] * scb[j].x);
                    acc[i][j][1] += float(d1) * (sca[i] * scb[j].y);
                }
            }
        }
    }

    // Reuse the input tiles to turn scattered half2 stores into 128-byte
    // row segments. The down projection and moe_sum keep native route order.
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NR; ++i) {
        const int r = row + i * 8;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int c = (col + 8 * (j % 2) + 64 * (j / 2)) / 2 + t;
            reinterpret_cast<half2 *>(pool)[r * 64 + (c ^ ((r & 7) * 4))] =
                __floats2half2_rn(acc[i][j][0], acc[i][j][1]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NR; ++i) {
        const int r = tid / 16 + i * 16;
        int rt = routes[r];
        if (unsigned(rt) < R)
            reinterpret_cast<uint4 *>(out)[rt * 256 + nt * 8 + tid % 16] =
                pool[r * 16 + ((tid % 16) ^ (r & 7))];
    }
}
} // namespace
extern "C" int down_int8(uint4 *x, const uint4 *w, const half *s, const int *routes,
                         const int *experts, const int *count, const float *weights, half2 *out,
                         cudaStream_t stream) {
    quant<<<R *(K / 8) / 256, 256, 0, stream>>>(x, weights);
    const auto scales = reinterpret_cast<const float *>(x);
    proj<<<dim3(NS / 2, (R / 64 + E) * 2), 256, 0, stream>>>(x, scales, w, s, routes, experts,
                                                             count, out);
    return static_cast<int>(cudaGetLastError());
}
