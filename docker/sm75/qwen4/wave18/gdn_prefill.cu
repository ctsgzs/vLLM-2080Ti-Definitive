// SPDX-License-Identifier: MIT
// SM75 Qwen4 prefill specialization for vLLM 2080 Ti Definitive Edition (github.com/weicj).
// Based on upstream vLLM and FlashQLA. Keep the FP32 recurrence and FP16 output.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
constexpr int D = 128;
constexpr int T = 4032;
constexpr int Cols = 2;
constexpr int Warps = 2;
constexpr int Steps = 3;
constexpr int Hk = 8;
constexpr int Hv = 16;
constexpr int G = Hv / Hk;
constexpr int W = 16;
constexpr int PerLane = D / W;

// Butterfly order matches the 8, 4, 2, 1 lane-0 reduction. Every lane
// needs this sum for the state update, so no final broadcast is needed.
__device__ __forceinline__ float reduce16(float x) {
#pragma unroll
    for (int offset = 8; offset; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffU, x, offset, W);
    }
    return x;
}
__device__ __forceinline__ float reduce16_lane0(float x) {
#pragma unroll
    for (int offset = 8; offset; offset >>= 1) {
        x += __shfl_down_sync(0xffffffffU, x, offset, W);
    }
    return x;
}

__global__ void gdn_prefill(const half *__restrict__ q, const half *__restrict__ k,
                            const half *__restrict__ v, const float *__restrict__ gate,
                            const float *__restrict__ beta, float *__restrict__ state,
                            half *__restrict__ out, float scale) {
    constexpr int NCol = Cols * 2 * Warps;
    const int hv = blockIdx.x;
    const int col = blockIdx.y * NCol + (threadIdx.x / W) * Cols;
    const int lane = threadIdx.x % W;
    const int row = lane * PerLane;
    float s[Cols][PerLane];
    float *init = state + (hv * D + col) * D + row;
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
#pragma unroll
        for (int i = 0; i < PerLane; ++i)
            s[c][i] = init[c * D + i];
    }

    using PackedV = half2;
    struct Chunk {
        uint4 q, k;
        float gate, beta;
        PackedV v;
    };
    auto read = [&](int t) {
        const int q_i = (t * Hk + hv / G) * D + row;
        const int v_i = (t * Hv + hv) * D + col;
        Chunk next;
        next.q = *reinterpret_cast<const uint4 *>(q + q_i);
        next.k = *reinterpret_cast<const uint4 *>(k + q_i);
        next.v = *reinterpret_cast<const PackedV *>(v + v_i);
        next.gate = gate[t * Hv + hv];
        next.beta = beta[t * Hv + hv];
        return next;
    };
    auto update = [&](const Chunk &cur, int t) {
        const float decay = __expf(cur.gate);
        float key[PerLane], query[PerLane];
#pragma unroll
        for (int i = 0; i < PerLane; ++i) {
            key[i] = __half2float(reinterpret_cast<const half *>(&cur.k)[i]);
            query[i] = __half2float(reinterpret_cast<const half *>(&cur.q)[i]);
        }
        PackedV ret;
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            float partial = s[c][0] * key[0];
#pragma unroll
            for (int i = 1; i < PerLane; ++i)
                partial = fmaf(s[c][i], key[i], partial);
            const float dot = reduce16(partial);
            const float val = __half2float(reinterpret_cast<const half *>(&cur.v)[c]);
            const float delta = (val - decay * dot) * cur.beta;
#pragma unroll
            for (int i = 0; i < PerLane; ++i)
                s[c][i] = fmaf(key[i], delta, decay * s[c][i]);
            float response = s[c][0] * query[0];
#pragma unroll
            for (int i = 1; i < PerLane; ++i)
                response = fmaf(s[c][i], query[i], response);
            reinterpret_cast<half *>(&ret)[c] = __float2half(reduce16_lane0(response) * scale);
        }
        if (lane == 0)
            *reinterpret_cast<PackedV *>(out + (t * Hv + hv) * D + col) = ret;
    };
    static_assert(T % Steps == 0);
    // Overlap global reads with the recurrent FP32 update.
    Chunk buf[Steps];
#pragma unroll
    for (int u = 0; u < Steps; ++u)
        buf[u] = read(u);
#pragma unroll 1
    for (int t = 0; t < T; t += Steps) {
#pragma unroll
        for (int u = 0; u < Steps; ++u) {
            const Chunk cur = buf[u];
            if (t < T - Steps)
                buf[u] = read(t + Steps + u);
            update(cur, t + u);
        }
    }

#pragma unroll
    for (int c = 0; c < Cols; ++c) {
#pragma unroll
        for (int i = 0; i < PerLane; ++i)
            init[c * D + i] = s[c][i];
    }
}
} // namespace

extern "C" int sm75_gdn_prefill(const half *q, const half *k, const half *v, const float *gate,
                                const float *beta, float *state, half *out, float scale,
                                cudaStream_t stream) {
    const dim3 grid(Hv, D / (2 * Cols * Warps));
    gdn_prefill<<<grid, 32 * Warps, 0, stream>>>(q, k, v, gate, beta, state, out, scale);
    return cudaGetLastError();
}
