// SPDX-License-Identifier: Apache-2.0
// SM75 QSA prefill for vLLM 2080 Ti Definitive Edition (github.com/weicj).
// Based on upstream vLLM's Qwen4 NVIDIA indexer. Inspired by the two-scan
// approach in 2954-ly/shale. The output here is vLLM's block IDs.
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>

namespace {
constexpr int K = 512;
constexpr int CAND = 2 * K;

struct Table {
    int hist[K], partial[32];
    int digit, above, count;
    int ngt, neq;
    int chosen[K];
    unsigned keys[CAND];
    int ids[CAND];
};

// Scores sum four ReLUs. Clear the sign of -0 for unsigned bit ordering.
__device__ __forceinline__ unsigned score(unsigned bits) {
    return bits & 0x7fffffffu;
}

// Six high mantissa bits and eight exponents, centered on QSA's measured
// range. Fold outliers into edge buckets; refinement compares full scores.
__device__ __forceinline__ int bucket(unsigned bits) {
    return min(K - 1, max(0, int(score(bits) >> 17) - (130 << 6)));
}

__device__ __forceinline__ int prefix(int n, int lane) {
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        int prev = __shfl_up_sync(0xffffffff, n, step);
        if (lane >= step) n += prev;
    }
    return n;
}

// Locate the bucket holding zero-based rank and count all larger entries.
__device__ __forceinline__ void pivot(Table& s, int rank) {
    __syncthreads();
    const int i = threadIdx.x, lane = i % 32, warp = i / 32;
    const int v = s.hist[K - 1 - i];
    const int n = prefix(v, lane);
    if (lane == 31) s.partial[warp] = n;
    __syncthreads();
    if (warp == 0) {
        const int a = lane < K / 32 ? s.partial[lane] : 0;
        s.partial[lane] = prefix(a, lane) - a;
    }
    __syncthreads();
    const int greater = s.partial[warp] + n - v;
    if (greater <= rank && rank < greater + v) {
        s.digit = K - 1 - i;
        s.above = greater;
        s.count = v;
    }
    __syncthreads();
}

__device__ __forceinline__ void wide_ties(
    Table& s, const unsigned* row, int n) {
    // Too many candidates for shared memory. Find the exact FP32 cutoff
    // byte by byte. As in persistent_topk, equal scores can exchange IDs.
    unsigned mask = 0, value = 0;
    int rank = K - 1;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s.hist[threadIdx.x] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += K) {
            const unsigned x = score(row[i]);
            if ((x & mask) == value) atomicAdd(&s.hist[(x >> shift) & 255], 1);
        }
        pivot(s, rank);
        value |= unsigned(s.digit) << shift;
        mask |= 255u << shift;
        rank -= s.above;
        __syncthreads();
    }
    for (int i = threadIdx.x; i < n; i += K) {
        const unsigned x = score(row[i]);
        if (x > value || (x == value && atomicAdd(&s.neq, 1) <= rank))
            s.chosen[atomicAdd(&s.ngt, 1)] = i;
    }
}

__global__ void topk(const unsigned* __restrict__ logits,
                     const int* __restrict__ visible,
                     int* __restrict__ out, int stride) {
    __shared__ Table s;
    const int r = blockIdx.x, i = threadIdx.x;
    const unsigned* row = logits + r * stride;
    const int n = visible[r];
    out += r * K;
    if (n <= K) {
        out[i] = i < n ? i : -1;
        return;
    }
    s.hist[i] = 0;
    if (i == 0) s.ngt = s.neq = 0;
    __syncthreads();
    for (int j = i; j < n / 4; j += K) {
        uint4 v = reinterpret_cast<const uint4*>(row)[j];
        atomicAdd(&s.hist[bucket(v.x)], 1);
        atomicAdd(&s.hist[bucket(v.y)], 1);
        atomicAdd(&s.hist[bucket(v.z)], 1);
        atomicAdd(&s.hist[bucket(v.w)], 1);
    }
    if (i < n % 4) atomicAdd(&s.hist[bucket(row[n / 4 * 4 + i])], 1);
    pivot(s, K - 1);
    if (s.count > CAND) {
        wide_ties(s, row, n);
    } else {
        const int cut = s.digit, count = s.count, above = s.above;
        // Vectorized second scan. Publish IDs above the pivot bucket in
        // arbitrary order and retain only pivot candidates for refinement.
        for (int j = i; j < (n + 3) / 4; j += K) {
            uint4 v = reinterpret_cast<const uint4*>(row)[j];
            unsigned a[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int id = 4 * j + k;
                const int b = bucket(a[k]);
                if (b >= cut && id < n) {
                    if (b > cut) s.chosen[atomicAdd(&s.ngt, 1)] = id;
                    else {
                        const int pos = atomicAdd(&s.neq, 1);
                        s.keys[pos] = score(a[k]);
                        s.ids[pos] = id;
                    }
                }
            }
        }
        __syncthreads();
        for (int j = i; j < count; j += K) {
            const unsigned key = s.keys[j];
            const int id = s.ids[j];
            int rank = above;
            #pragma unroll 8
            for (int k = 0; k < count; ++k) {
                const unsigned other = s.keys[k];
                rank += other > key || (other == key && s.ids[k] < id);
            }
            if (rank < K) s.chosen[rank] = id;
        }
    }
    __syncthreads();
    out[i] = s.chosen[i];
}

void topk512(at::Tensor x, at::Tensor vis, at::Tensor out) {
    const int64_t rows = x.size(0), stride = x.size(1);
    TORCH_CHECK(rows > 0 && rows <= 960 && stride > 0 && stride <= 262144 &&
                stride % 4 == 0 && x.dim() == 2 && x.is_cuda() &&
                x.is_contiguous() && x.scalar_type() == at::kFloat &&
                reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0);
    TORCH_CHECK(vis.device() == x.device() && vis.scalar_type() == at::kInt &&
                vis.is_contiguous() && vis.numel() == rows);
    TORCH_CHECK(out.device() == x.device() && out.scalar_type() == at::kInt &&
                out.is_contiguous() && out.sizes() == at::IntArrayRef({rows, K}));
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream();
    topk<<<rows, K, 0, stream>>>(static_cast<const unsigned*>(x.data_ptr()),
                                 vis.data_ptr<int>(), out.data_ptr<int>(), stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("topk512", &topk512); }
