#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "dispatch/dispatch.hpp"
#include "dispatch/kernel_variant.hpp"
#include "driver/cuda_support.hpp"
#include "driver/errors.hpp"
#include "memory/device_buffer.hpp"
#include "tests/reference/cpu_reference.hpp"
#include "tests/support/test_harness.hpp"

namespace {

constexpr double float32_unit_roundoff = 5.960464477539063e-08;

double combined_allowance(
    cross_entropy::KernelVariant variant,
    std::int64_t column_count,
    double reference_loss
) {
    const cross_entropy::VariantMetadata metadata =
        cross_entropy::describe_kernel_variant(variant, column_count);
    const double absolute_allowance =
        2.0 * float32_unit_roundoff
            * static_cast<double>(
                metadata.serial_elements_per_thread
                + metadata.reduction_tree_levels
                + 16
            )
        + 1.0e-6;
    return absolute_allowance
        + 4.0 * float32_unit_roundoff * std::abs(reference_loss);
}

void test_metadata_and_geometry(cross_entropy::test::TestRunner& runner) {
    using cross_entropy::ErrorCode;
    using cross_entropy::KernelVariant;
    using cross_entropy::LaunchGeometry;
    using cross_entropy::VariantMetadata;
    using cross_entropy::describe_kernel_variant;
    using cross_entropy::select_forward_launch_geometry;

    const VariantMetadata naive_meta =
        describe_kernel_variant(KernelVariant::naive, 32000);
    CES_EXPECT_EQ(runner, naive_meta.threads_per_row, static_cast<std::int64_t>(1));
    CES_EXPECT_EQ(runner, naive_meta.serial_elements_per_thread, static_cast<std::int64_t>(32000));
    CES_EXPECT_EQ(runner, naive_meta.reduction_tree_levels, static_cast<std::int64_t>(0));

    const VariantMetadata two_pass_meta =
        describe_kernel_variant(KernelVariant::block_two_pass, 257);
    CES_EXPECT_EQ(runner, two_pass_meta.threads_per_row, static_cast<std::int64_t>(256));
    CES_EXPECT_EQ(runner, two_pass_meta.serial_elements_per_thread, static_cast<std::int64_t>(2));
    CES_EXPECT_EQ(runner, two_pass_meta.reduction_tree_levels, static_cast<std::int64_t>(8));

    const VariantMetadata online_meta =
        describe_kernel_variant(KernelVariant::block_online, 32000);
    CES_EXPECT_EQ(runner, online_meta.threads_per_row, static_cast<std::int64_t>(256));
    CES_EXPECT_EQ(runner, online_meta.serial_elements_per_thread, static_cast<std::int64_t>(125));
    CES_EXPECT_EQ(runner, online_meta.reduction_tree_levels, static_cast<std::int64_t>(8));

    CES_EXPECT_ERROR(
        runner,
        describe_kernel_variant(KernelVariant::naive, 0),
        ErrorCode::invalid_argument
    );
    CES_EXPECT_ERROR(
        runner,
        describe_kernel_variant(static_cast<KernelVariant>(99), 16),
        ErrorCode::unsupported_kernel
    );

    const LaunchGeometry naive_1 = select_forward_launch_geometry(KernelVariant::naive, 1);
    CES_EXPECT_EQ(runner, naive_1.grid_blocks, static_cast<std::uint32_t>(1));
    CES_EXPECT_EQ(runner, naive_1.block_threads, static_cast<std::uint32_t>(256));

    const LaunchGeometry naive_257 = select_forward_launch_geometry(KernelVariant::naive, 257);
    CES_EXPECT_EQ(runner, naive_257.grid_blocks, static_cast<std::uint32_t>(2));
    CES_EXPECT_EQ(runner, naive_257.block_threads, static_cast<std::uint32_t>(256));

    const LaunchGeometry two_pass_257 =
        select_forward_launch_geometry(KernelVariant::block_two_pass, 257);
    CES_EXPECT_EQ(runner, two_pass_257.grid_blocks, static_cast<std::uint32_t>(257));
    CES_EXPECT_EQ(runner, two_pass_257.block_threads, static_cast<std::uint32_t>(256));

    const LaunchGeometry online_17 =
        select_forward_launch_geometry(KernelVariant::block_online, 17);
    CES_EXPECT_EQ(runner, online_17.grid_blocks, static_cast<std::uint32_t>(17));
    CES_EXPECT_EQ(runner, online_17.block_threads, static_cast<std::uint32_t>(256));

    CES_EXPECT_ERROR(
        runner,
        select_forward_launch_geometry(KernelVariant::naive, 0),
        ErrorCode::invalid_argument
    );
    CES_EXPECT_ERROR(
        runner,
        select_forward_launch_geometry(static_cast<KernelVariant>(99), 4),
        ErrorCode::unsupported_kernel
    );
    CES_EXPECT_ERROR(
        runner,
        select_forward_launch_geometry(
            KernelVariant::block_online,
            static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()) + 1
        ),
        ErrorCode::invalid_argument
    );
}

void test_dispatch_boundary_errors(cross_entropy::test::TestRunner& runner) {
    using cross_entropy::DeviceBuffer;
    using cross_entropy::ErrorCode;
    using cross_entropy::ForwardOptions;
    using cross_entropy::KernelVariant;
    using cross_entropy::dispatch_forward;

    DeviceBuffer<float> logits(16);
    DeviceBuffer<std::int32_t> labels(4);
    DeviceBuffer<float> losses(4);

    ForwardOptions valid;
    valid.variant = KernelVariant::block_online;
    valid.row_count = 4;
    valid.column_count = 4;
    valid.device_logits = logits.data();
    valid.device_labels = labels.data();
    valid.device_row_losses = losses.data();

    ForwardOptions bad = valid;
    bad.row_count = 0;
    CES_EXPECT_ERROR(runner, dispatch_forward(bad), ErrorCode::invalid_argument);

    bad = valid;
    bad.column_count = -3;
    CES_EXPECT_ERROR(runner, dispatch_forward(bad), ErrorCode::invalid_argument);

    bad = valid;
    bad.row_count = std::numeric_limits<std::int64_t>::max();
    bad.column_count = 2;
    CES_EXPECT_ERROR(runner, dispatch_forward(bad), ErrorCode::invalid_argument);

    bad = valid;
    bad.device_logits = nullptr;
    CES_EXPECT_ERROR(runner, dispatch_forward(bad), ErrorCode::invalid_argument);

    bad = valid;
    bad.device_labels = nullptr;
    CES_EXPECT_ERROR(runner, dispatch_forward(bad), ErrorCode::invalid_argument);

    bad = valid;
    bad.device_row_losses = nullptr;
    CES_EXPECT_ERROR(runner, dispatch_forward(bad), ErrorCode::invalid_argument);

    bad = valid;
    bad.variant = static_cast<KernelVariant>(99);
    CES_EXPECT_ERROR(runner, dispatch_forward(bad), ErrorCode::unsupported_kernel);
}

void test_dispatch_all_variants(cross_entropy::test::TestRunner& runner) {
    using cross_entropy::CudaStream;
    using cross_entropy::DeviceBuffer;
    using cross_entropy::ForwardOptions;
    using cross_entropy::KernelVariant;
    using cross_entropy::LaunchGeometry;
    using cross_entropy::dispatch_forward;
    using cross_entropy::test::CpuReferenceResult;
    using cross_entropy::test::compute_cpu_reference;

    // 257 rows ensures naive uses 2 blocks while block_* uses 257 blocks.
    // A naive -> block_* mis-dispatch leaves rows 2..256 at the sentinel value.
    constexpr std::int64_t row_count = 257;
    constexpr std::int64_t column_count = 17;
    constexpr std::int32_t ignore_index = -100;

    std::vector<float> host_logits(static_cast<std::size_t>(row_count * column_count));
    std::vector<std::int32_t> host_labels(static_cast<std::size_t>(row_count));
    for (std::int64_t row = 0; row < row_count; ++row) {
        for (std::int64_t col = 0; col < column_count; ++col) {
            const float value =
                static_cast<float>(((row * 7 + col * 13) % 19) - 9) * 0.25f;
            host_logits[static_cast<std::size_t>(row * column_count + col)] = value;
        }
        host_labels[static_cast<std::size_t>(row)] =
            (row % 11 == 0) ? ignore_index : static_cast<std::int32_t>(row % column_count);
    }

    const CpuReferenceResult reference = compute_cpu_reference(
        host_logits,
        host_labels,
        row_count,
        column_count,
        ignore_index
    );

    DeviceBuffer<float> device_logits(host_logits.size());
    DeviceBuffer<std::int32_t> device_labels(host_labels.size());
    DeviceBuffer<float> device_losses(static_cast<std::size_t>(row_count));
    CudaStream stream;

    device_logits.copy_from_host_async(host_logits.data(), host_logits.size(), stream.get());
    device_labels.copy_from_host_async(host_labels.data(), host_labels.size(), stream.get());

    const std::vector<KernelVariant> variants = {
        KernelVariant::naive,
        KernelVariant::block_two_pass,
        KernelVariant::block_online,
    };
    const std::vector<float> sentinel(static_cast<std::size_t>(row_count), -999.0f);

    for (const KernelVariant variant : variants) {
        device_losses.copy_from_host_async(sentinel.data(), sentinel.size(), stream.get());
        ForwardOptions options;
        options.variant = variant;
        options.row_count = row_count;
        options.column_count = column_count;
        options.device_logits = device_logits.data();
        options.device_labels = device_labels.data();
        options.device_row_losses = device_losses.data();
        options.ignore_index = ignore_index;
        options.stream = stream.get();

        const LaunchGeometry geometry = dispatch_forward(options);
        const std::uint32_t expected_grid =
            (variant == KernelVariant::naive) ? 2u : static_cast<std::uint32_t>(row_count);
        CES_EXPECT_EQ(runner, geometry.grid_blocks, expected_grid);
        CES_EXPECT_EQ(runner, geometry.block_threads, 256u);

        std::vector<float> actual_losses(static_cast<std::size_t>(row_count), 0.0f);
        device_losses.copy_to_host_async(actual_losses.data(), actual_losses.size(), stream.get());
        stream.synchronize();

        for (std::int64_t row = 0; row < row_count; ++row) {
            const std::size_t idx = static_cast<std::size_t>(row);
            if (host_labels[idx] == ignore_index) {
                CES_EXPECT_EQ(runner, actual_losses[idx], 0.0f);
                CES_EXPECT_TRUE(runner, !std::signbit(actual_losses[idx]));
                continue;
            }
            const double expected = reference.row_losses[idx];
            const double tolerance =
                combined_allowance(variant, column_count, expected);
            CES_EXPECT_NEAR(
                runner,
                static_cast<double>(actual_losses[idx]),
                expected,
                tolerance,
                "docs/numerical-analysis.md combined_allowance"
            );
        }
    }
}

}  // namespace

int main() {
    cross_entropy::test::TestRunner runner("dispatch_test");
    try {
        const int device_count = cross_entropy::get_cuda_device_count();
        CES_EXPECT_TRUE(runner, device_count > 0);
        if (device_count <= 0) {
            return runner.finish();
        }
        cross_entropy::set_cuda_device(0);
        test_metadata_and_geometry(runner);
        test_dispatch_boundary_errors(runner);
        test_dispatch_all_variants(runner);
    } catch (const cross_entropy::CrossEntropyError& error) {
        std::printf(
            "[FAIL] uncaught CrossEntropyError code=%d op=%s ctx=%s\n",
            static_cast<int>(error.code()),
            error.operation().c_str(),
            error.context().c_str()
        );
        return 1;
    }
    return runner.finish();
}
