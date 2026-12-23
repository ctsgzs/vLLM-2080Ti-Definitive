// SPDX-License-Identifier: Apache-2.0
// vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
// Stream-ordered version of Wave 7 sm75_ple_cpu_gather_u8 for NF4-g32.
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstring>
#include <new>

namespace {
// The embedding owns the persistent int64 IDs, mmap and pinned staging area.
// The CUDA host function runs between the two copies and calls no CUDA APIs.
struct Gather {
  const int64_t* ids;
  const uint8_t* table;
  uint8_t* out;
  int count;
  int64_t rows;
  int stride;
};

void CUDART_CB gather(void* data) {
  auto* job = static_cast<Gather*>(data);
  for (int i = 0; i < job->count; ++i) {
    const auto row = job->ids[i];
    auto* dst = job->out + i * job->stride;
    if (row >= 0 && row < job->rows) {
      std::memcpy(dst, job->table + row * job->stride, job->stride);
    } else {
      std::memset(dst, 0, job->stride);
    }
  }
  delete job;
}
}  // namespace

extern "C" int enqueue_gather(cudaStream_t stream, const int64_t* ids,
                              const uint8_t* table, uint8_t* out, int count,
                              int64_t rows, int stride) {
  auto* job = new (std::nothrow) Gather{ids, table, out, count, rows, stride};
  if (!job) return cudaErrorMemoryAllocation;
  auto status = cudaLaunchHostFunc(stream, gather, job);
  if (status != cudaSuccess) delete job;
  return status;
}
