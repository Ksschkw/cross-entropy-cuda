#include "dispatch/dispatch.hpp"

#include <cstdint>
#include <limits>
#include <sstream>
#include <string>

#include "driver/cuda_support.hpp"
#include "driver/errors.hpp"
#include "kernels/kernels.hpp"

namespace cross_entropy {

namespace {

constexpr std::int64_t max_grid_blocks_x =
    static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max());

void validate_positive_dimensions(
    std::int64_t row_count,
    std::int64_t column_count
) {
    if (row_count <= 0) {
        std::ostringstream context;
        context << "row_count must be positive, got " << row_count;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "dispatch_forward",
            context.str()
        );
    }
    if (column_count <= 0) {
        std::ostringstream context;
        context << "column_count must be positive, got " << column_count;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "dispatch_forward",
            context.str()
        );
    }
    const auto row_u64 = static_cast<std::uint64_t>(row_count);
    const auto col_u64 = static_cast<std::uint64_t>(column_count);
    if (row_u64
        > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
            / col_u64) {
        std::ostringstream context;
        context << "row_count=" << row_count
                << " * column_count=" << column_count
                << " overflows int64_t";
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "dispatch_forward",
            context.str()
        );
    }
}

void validate_pointers(const ForwardOptions& options) {
    if (options.device_logits == nullptr) {
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "dispatch_forward",
            "device_logits must not be null"
        );
    }
    if (options.device_labels == nullptr) {
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "dispatch_forward",
            "device_labels must not be null"
        );
    }
    if (options.device_row_losses == nullptr) {
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "dispatch_forward",
            "device_row_losses must not be null"
        );
    }
}

[[noreturn]] void throw_unsupported_variant(
    const char* operation,
    KernelVariant variant
) {
    std::ostringstream context;
    context << "unsupported kernel variant id=" << static_cast<int>(variant)
            << " name=" << kernel_variant_name(variant);
    throw CrossEntropyError(
        ErrorCode::unsupported_kernel,
        operation,
        context.str()
    );
}

}  // namespace

VariantMetadata describe_kernel_variant(
    KernelVariant variant,
    std::int64_t column_count
) {
    if (column_count <= 0) {
        std::ostringstream context;
        context << "column_count must be positive, got " << column_count;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "describe_kernel_variant",
            context.str()
        );
    }

    const std::int64_t block_threads_i64 =
        static_cast<std::int64_t>(forward_block_threads);
    switch (variant) {
        case KernelVariant::naive:
            return VariantMetadata{
                1,
                column_count,
                0,
                forward_block_threads,
            };
        case KernelVariant::block_two_pass:
        case KernelVariant::block_online:
            return VariantMetadata{
                block_threads_i64,
                (column_count - 1) / block_threads_i64 + 1,
                forward_block_reduction_levels,
                forward_block_threads,
            };
    }
    throw_unsupported_variant("describe_kernel_variant", variant);
}

LaunchGeometry select_forward_launch_geometry(
    KernelVariant variant,
    std::int64_t row_count
) {
    if (row_count <= 0) {
        std::ostringstream context;
        context << "row_count must be positive, got " << row_count;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "select_forward_launch_geometry",
            context.str()
        );
    }

    const std::int64_t block_threads_i64 =
        static_cast<std::int64_t>(forward_block_threads);
    std::int64_t grid_blocks = 0;
    switch (variant) {
        case KernelVariant::naive:
            grid_blocks = (row_count - 1) / block_threads_i64 + 1;
            break;
        case KernelVariant::block_two_pass:
        case KernelVariant::block_online:
            grid_blocks = row_count;
            break;
        default:
            throw_unsupported_variant("select_forward_launch_geometry", variant);
    }

    if (grid_blocks > max_grid_blocks_x) {
        std::ostringstream context;
        context << "grid_blocks=" << grid_blocks
                << " exceeds supported limit=" << max_grid_blocks_x;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "select_forward_launch_geometry",
            context.str()
        );
    }

    return LaunchGeometry{
        static_cast<std::uint32_t>(grid_blocks),
        forward_block_threads,
    };
}

LaunchGeometry dispatch_forward_for_batch(const ForwardOptions& options) {
    validate_positive_dimensions(options.row_count, options.column_count);
    validate_pointers(options);
    const LaunchGeometry geometry =
        select_forward_launch_geometry(options.variant, options.row_count);

    const dim3 grid_dim(geometry.grid_blocks);
    const dim3 block_dim(geometry.block_threads);

    switch (options.variant) {
        case KernelVariant::naive:
            kernels::launch_naive_forward_kernel(
                grid_dim,
                block_dim,
                options.stream,
                options.device_logits,
                options.device_labels,
                options.device_row_losses,
                options.row_count,
                options.column_count,
                options.ignore_index
            );
            break;
        case KernelVariant::block_two_pass:
            kernels::launch_block_two_pass_forward_kernel(
                grid_dim,
                block_dim,
                options.stream,
                options.device_logits,
                options.device_labels,
                options.device_row_losses,
                options.row_count,
                options.column_count,
                options.ignore_index
            );
            break;
        case KernelVariant::block_online:
            kernels::launch_block_online_forward_kernel(
                grid_dim,
                block_dim,
                options.stream,
                options.device_logits,
                options.device_labels,
                options.device_row_losses,
                options.row_count,
                options.column_count,
                options.ignore_index
            );
            break;
        default:
            throw_unsupported_variant(
                "dispatch_forward_for_batch",
                options.variant
            );
    }

    return geometry;
}

LaunchGeometry dispatch_forward(const ForwardOptions& options) {
    const LaunchGeometry geometry = dispatch_forward_for_batch(options);
    std::ostringstream context;
    context << "variant=" << kernel_variant_name(options.variant)
            << " rows=" << options.row_count
            << " cols=" << options.column_count
            << " grid_blocks=" << geometry.grid_blocks
            << " block_threads=" << geometry.block_threads;
    check_cuda_launch("dispatch_forward", context.str());
    return geometry;
}

}  // namespace cross_entropy
