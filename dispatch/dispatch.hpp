#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "dispatch/kernel_variant.hpp"

namespace cross_entropy {

inline constexpr std::uint32_t forward_block_threads = 256;
inline constexpr std::int64_t forward_block_reduction_levels = 8;

struct VariantMetadata {
    std::int64_t threads_per_row = 0;
    std::int64_t serial_elements_per_thread = 0;
    std::int64_t reduction_tree_levels = 0;
    std::uint32_t block_threads = 0;
};

struct LaunchGeometry {
    std::uint32_t grid_blocks = 0;
    std::uint32_t block_threads = 0;
};

struct ForwardOptions {
    KernelVariant variant = KernelVariant::block_online;
    std::int64_t row_count = 0;
    std::int64_t column_count = 0;
    const float* device_logits = nullptr;
    const std::int32_t* device_labels = nullptr;
    float* device_row_losses = nullptr;
    std::int32_t ignore_index = -100;
    cudaStream_t stream = nullptr;
};

// Returns pure per-variant reduction metadata matching
// docs/numerical-analysis.md (S = serial_elements_per_thread,
// L = reduction_tree_levels). Throws CrossEntropyError if the variant is
// unsupported or column_count <= 0.
VariantMetadata describe_kernel_variant(
    KernelVariant variant,
    std::int64_t column_count
);

// Computes explicit launch geometry for the variant and row count.
// Throws CrossEntropyError on unsupported variant, non-positive row_count, or
// grid dimension overflow.
LaunchGeometry select_forward_launch_geometry(
    KernelVariant variant,
    std::int64_t row_count
);

// Validates pointers, dimensions, overflow, and variant; launches the selected
// kernel on options.stream; does NOT call cudaGetLastError(). Intended only
// for timed batch loops where the caller must call check_cuda_launch() once
// after the batch completes. Does not allocate or own any device memory.
LaunchGeometry dispatch_forward_for_batch(const ForwardOptions& options);

// Validates pointers, dimensions, overflow, and variant; launches the selected
// kernel on options.stream; checks launch errors with typed context. Does not
// allocate or own any device memory.
LaunchGeometry dispatch_forward(const ForwardOptions& options);

}  // namespace cross_entropy
