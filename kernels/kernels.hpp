#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace cross_entropy::kernels {

inline constexpr int warp_size_threads = 32;
inline constexpr int max_warps_per_block = 32;

// Forward cross-entropy kernel entry points.
//
// Preconditions enforced by the caller (host_api and dispatch):
// - logits points to row_count * column_count finite float32 values (row-major).
// - labels points to row_count int32 values, each in [0, column_count) or
//   equal to ignore_index.
// - row_losses points to row_count writable float32 values and does not alias
//   logits or labels.
// - row_count > 0 and column_count > 0.
// - For block_two_pass and block_online, blockDim.x must be a positive
//   multiple of warp_size_threads and at most warp_size_threads *
//   max_warps_per_block, with gridDim.x >= row_count (one block per row).
//
// Output contract:
// - Ignored rows (label == ignore_index) write exactly +0.0f.
// - Valid rows write log(sum_j exp(logits[row, j])) - logits[row, label].
// - No atomics, no device allocation, no host I/O.

__global__ void naive_forward_kernel(
    const float* logits,
    const std::int32_t* labels,
    float* row_losses,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
);

__global__ void block_two_pass_forward_kernel(
    const float* logits,
    const std::int32_t* labels,
    float* row_losses,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
);

__global__ void block_online_forward_kernel(
    const float* logits,
    const std::int32_t* labels,
    float* row_losses,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
);

// Thin launch adapters forwarding caller-selected launch geometry and stream.
// Launch policy and error checking live in dispatch/, not here.
void launch_naive_forward_kernel(
    dim3 grid_dim,
    dim3 block_dim,
    cudaStream_t stream,
    const float* logits,
    const std::int32_t* labels,
    float* row_losses,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
);

void launch_block_two_pass_forward_kernel(
    dim3 grid_dim,
    dim3 block_dim,
    cudaStream_t stream,
    const float* logits,
    const std::int32_t* labels,
    float* row_losses,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
);

void launch_block_online_forward_kernel(
    dim3 grid_dim,
    dim3 block_dim,
    cudaStream_t stream,
    const float* logits,
    const std::int32_t* labels,
    float* row_losses,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
);

}  // namespace cross_entropy::kernels
