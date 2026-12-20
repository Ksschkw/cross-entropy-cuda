#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "dispatch/dispatch.hpp"
#include "driver/cuda_support.hpp"
#include "driver/errors.hpp"
#include "host_api/benchmark_input.hpp"
#include "host_api/benchmark_options.hpp"
#include "host_api/benchmark_report.hpp"
#include "host_api/benchmark_runner.hpp"
#include "memory/device_buffer.hpp"
#include "reference/cpu_reference.hpp"
#include "tests/support/test_harness.hpp"

namespace {

using cross_entropy::BenchmarkInput;
using cross_entropy::BenchmarkOptions;
using cross_entropy::BenchmarkResult;
using cross_entropy::CpuReferenceResult;
using cross_entropy::CrossEntropyError;
using cross_entropy::CudaStream;
using cross_entropy::DeviceBuffer;
using cross_entropy::ErrorCode;
using cross_entropy::ForwardOptions;
using cross_entropy::KernelVariant;
using cross_entropy::VariantMetadata;
using cross_entropy::compute_cpu_reference;
using cross_entropy::compute_logical_bandwidth_gbps;
using cross_entropy::describe_kernel_variant;
using cross_entropy::dispatch_forward;
using cross_entropy::generate_benchmark_input;
using cross_entropy::get_cuda_device_count;
using cross_entropy::run_benchmark;
using cross_entropy::set_cuda_device;
using cross_entropy::verify_row_losses;
using cross_entropy::write_benchmark_csv;
using cross_entropy::test::TestRunner;

void test_verify_on_and_off_and_csv(TestRunner& runner) {
    BenchmarkOptions options;
    options.kernel = KernelVariant::block_online;
    options.row_count = 16;
    options.column_count = 257;
    options.seed = 42;
    options.warmup_iterations = 2;
    options.measured_iterations = 5;
    options.trial_count = 3;
    options.ignored_rows = 2;
    options.ignore_index = -100;
    options.verify_enabled = true;

    const BenchmarkResult verified = run_benchmark(options);
    CES_EXPECT_EQ(runner, static_cast<int>(verified.kernel), static_cast<int>(KernelVariant::block_online));
    CES_EXPECT_TRUE(runner, !verified.device_name.empty());
    CES_EXPECT_TRUE(runner, verified.compute_major >= 1);
    CES_EXPECT_TRUE(runner, verified.driver_version > 0);
    CES_EXPECT_TRUE(runner, verified.runtime_version > 0);
    CES_EXPECT_EQ(runner, verified.valid_row_count, static_cast<std::int64_t>(14));
    CES_EXPECT_EQ(runner, verified.grid_blocks, 16u);
    CES_EXPECT_EQ(runner, verified.block_threads, 256u);
    CES_EXPECT_TRUE(runner, verified.verify_enabled);
    CES_EXPECT_TRUE(runner, verified.verification_passed);
    CES_EXPECT_TRUE(runner, verified.min_kernel_time_ms > 0.0);
    CES_EXPECT_TRUE(runner, verified.min_kernel_time_ms <= verified.median_kernel_time_ms);
    CES_EXPECT_TRUE(runner, verified.median_kernel_time_ms <= verified.max_kernel_time_ms);
    CES_EXPECT_TRUE(runner, verified.logical_bandwidth_gbps > 0.0);
    CES_EXPECT_NEAR(
        runner,
        verified.logical_bandwidth_gbps,
        compute_logical_bandwidth_gbps(
            verified.row_count,
            verified.column_count,
            verified.median_kernel_time_ms
        ),
        1.0e-9,
        "exact logical bandwidth definition"
    );
    CES_EXPECT_TRUE(runner, verified.max_abs_row_error >= 0.0);
    CES_EXPECT_TRUE(runner, verified.mean_abs_error >= 0.0);

    // CSV output creation check.
    const std::filesystem::path csv_path =
        std::filesystem::temp_directory_path() / "ces_runner_test_output.csv";
    write_benchmark_csv(csv_path.string(), verified);
    std::ifstream in(csv_path);
    std::ostringstream csv_stream;
    csv_stream << in.rdbuf();
    in.close();
    std::filesystem::remove(csv_path);
    const std::string csv_text = csv_stream.str();
    CES_EXPECT_TRUE(
        runner,
        csv_text.find("median_kernel_time_ms") != std::string::npos
    );
    CES_EXPECT_TRUE(
        runner,
        csv_text.find("block_online,") == 0
            || csv_text.find("\nblock_online,") != std::string::npos
    );

    // Verify-off run executes and computes the same host double mean.
    options.verify_enabled = false;
    const BenchmarkResult unverified = run_benchmark(options);
    CES_EXPECT_TRUE(runner, !unverified.verify_enabled);
    CES_EXPECT_TRUE(runner, !unverified.verification_passed);
    CES_EXPECT_TRUE(runner, unverified.min_kernel_time_ms > 0.0);
    CES_EXPECT_TRUE(runner, unverified.min_kernel_time_ms <= unverified.median_kernel_time_ms);
    CES_EXPECT_TRUE(runner, unverified.median_kernel_time_ms <= unverified.max_kernel_time_ms);
    CES_EXPECT_NEAR(
        runner,
        unverified.measured_mean_loss,
        verified.measured_mean_loss,
        1.0e-12,
        "deterministic kernel output across verify on/off"
    );

    // Also confirm naive variant runs cleanly through the runner.
    options.kernel = KernelVariant::naive;
    options.verify_enabled = true;
    const BenchmarkResult naive_res = run_benchmark(options);
    CES_EXPECT_EQ(runner, naive_res.grid_blocks, 1u);
    CES_EXPECT_TRUE(runner, naive_res.verification_passed);
    CES_EXPECT_TRUE(runner, naive_res.median_kernel_time_ms > 0.0);
}

void test_verification_mismatch_path(TestRunner& runner) {
    // Run the real GPU kernel, then compare its real output against a
    // deliberately perturbed reference expectation without changing production
    // code.
    BenchmarkOptions options;
    options.kernel = KernelVariant::block_two_pass;
    options.row_count = 8;
    options.column_count = 17;
    options.seed = 99;
    options.ignored_rows = 1;
    options.ignore_index = -100;

    const BenchmarkInput input = generate_benchmark_input(options);
    CpuReferenceResult perturbed = compute_cpu_reference(
        input.logits,
        input.labels,
        options.row_count,
        options.column_count,
        options.ignore_index
    );
    perturbed.row_losses[2] += 0.5;

    CudaStream stream;
    DeviceBuffer<float> dev_logits(input.logits.size());
    DeviceBuffer<std::int32_t> dev_labels(input.labels.size());
    DeviceBuffer<float> dev_losses(static_cast<std::size_t>(options.row_count));
    dev_logits.copy_from_host_async(input.logits.data(), input.logits.size(), stream.get());
    dev_labels.copy_from_host_async(input.labels.data(), input.labels.size(), stream.get());

    ForwardOptions fwd;
    fwd.variant = options.kernel;
    fwd.row_count = options.row_count;
    fwd.column_count = options.column_count;
    fwd.device_logits = dev_logits.data();
    fwd.device_labels = dev_labels.data();
    fwd.device_row_losses = dev_losses.data();
    fwd.ignore_index = options.ignore_index;
    fwd.stream = stream.get();
    (void)dispatch_forward(fwd);

    std::vector<float> host_losses(static_cast<std::size_t>(options.row_count), -1.0f);
    dev_losses.copy_to_host_async(host_losses.data(), host_losses.size(), stream.get());
    stream.synchronize();

    const VariantMetadata meta =
        describe_kernel_variant(options.kernel, options.column_count);
    bool caught = false;
    try {
        (void)verify_row_losses(
            host_losses,
            input.labels,
            options.ignore_index,
            perturbed.row_losses,
            perturbed.mean_loss,
            meta.serial_elements_per_thread,
            meta.reduction_tree_levels
        );
    } catch (const CrossEntropyError& error) {
        caught = true;
        CES_EXPECT_EQ(
            runner,
            static_cast<int>(error.code()),
            static_cast<int>(ErrorCode::verification_mismatch)
        );
        CES_EXPECT_TRUE(
            runner,
            error.context().find("row=2") != std::string::npos
        );
    }
    CES_EXPECT_TRUE(runner, caught);
}

void test_invalid_runner_options(TestRunner& runner) {
    BenchmarkOptions bad;
    bad.measured_iterations = 0;
    CES_EXPECT_ERROR(runner, run_benchmark(bad), ErrorCode::invalid_argument);

    bad = BenchmarkOptions{};
    bad.trial_count = 0;
    CES_EXPECT_ERROR(runner, run_benchmark(bad), ErrorCode::invalid_argument);

    bad = BenchmarkOptions{};
    bad.warmup_iterations = -1;
    CES_EXPECT_ERROR(runner, run_benchmark(bad), ErrorCode::invalid_argument);
}

}  // namespace

int main() {
    TestRunner runner("benchmark_runner_test");
    try {
        const int device_count = get_cuda_device_count();
        CES_EXPECT_TRUE(runner, device_count > 0);
        if (device_count <= 0) {
            return runner.finish();
        }
        set_cuda_device(0);
        test_verify_on_and_off_and_csv(runner);
        test_verification_mismatch_path(runner);
        test_invalid_runner_options(runner);
    } catch (const CrossEntropyError& error) {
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
