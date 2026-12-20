#include "host_api/benchmark_runner.hpp"

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "dispatch/dispatch.hpp"
#include "driver/cuda_support.hpp"
#include "driver/errors.hpp"
#include "host_api/benchmark_input.hpp"
#include "memory/device_buffer.hpp"
#include "reference/cpu_reference.hpp"

namespace cross_entropy {

namespace {

constexpr int target_device_index = 0;
constexpr float sentinel_row_loss = -777.0f;

void validate_iteration_options(const BenchmarkOptions& options) {
    if (options.warmup_iterations < 0
        || options.warmup_iterations > max_warmup_iterations) {
        std::ostringstream context;
        context << "warmup_iterations must be in [0, " << max_warmup_iterations
                << "], got " << options.warmup_iterations;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "run_benchmark",
            context.str()
        );
    }
    if (options.measured_iterations < 1
        || options.measured_iterations > max_measured_iterations) {
        std::ostringstream context;
        context << "measured_iterations must be in [1, "
                << max_measured_iterations << "], got "
                << options.measured_iterations;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "run_benchmark",
            context.str()
        );
    }
    if (options.trial_count < 1 || options.trial_count > max_trial_count) {
        std::ostringstream context;
        context << "trial_count must be in [1, " << max_trial_count << "], got "
                << options.trial_count;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "run_benchmark",
            context.str()
        );
    }
}

}  // namespace

BenchmarkResult run_benchmark(const BenchmarkOptions& options) {
    validate_iteration_options(options);

    const CudaDeviceInfo device = query_cuda_device(target_device_index);
    set_cuda_device(target_device_index);

    const BenchmarkInput input = generate_benchmark_input(options);
    const std::int64_t valid_row_count = validate_benchmark_input(input, options);
    const VariantMetadata metadata =
        describe_kernel_variant(options.kernel, options.column_count);

    CpuReferenceResult reference;
    if (options.verify_enabled) {
        reference = compute_cpu_reference(
            input.logits,
            input.labels,
            options.row_count,
            options.column_count,
            options.ignore_index
        );
    }

    CudaStream stream;
    DeviceBuffer<float> device_logits(input.logits.size());
    DeviceBuffer<std::int32_t> device_labels(input.labels.size());
    DeviceBuffer<float> device_row_losses(
        static_cast<std::size_t>(options.row_count)
    );

    // Upload inputs once per run and reuse resident buffers for all launches.
    device_logits.copy_from_host_async(
        input.logits.data(),
        input.logits.size(),
        stream.get()
    );
    device_labels.copy_from_host_async(
        input.labels.data(),
        input.labels.size(),
        stream.get()
    );

    ForwardOptions forward_options;
    forward_options.variant = options.kernel;
    forward_options.row_count = options.row_count;
    forward_options.column_count = options.column_count;
    forward_options.device_logits = device_logits.data();
    forward_options.device_labels = device_labels.data();
    forward_options.device_row_losses = device_row_losses.data();
    forward_options.ignore_index = options.ignore_index;
    forward_options.stream = stream.get();

    std::vector<float> host_row_losses(
        static_cast<std::size_t>(options.row_count),
        sentinel_row_loss
    );
    VerificationMetrics verification;
    LaunchGeometry geometry;

    if (options.verify_enabled) {
        // Pre-fill device output with a non-zero sentinel so ignored rows must
        // explicitly write +0.0f during the correctness launch.
        device_row_losses.copy_from_host_async(
            host_row_losses.data(),
            host_row_losses.size(),
            stream.get()
        );
        geometry = dispatch_forward(forward_options);
        device_row_losses.copy_to_host_async(
            host_row_losses.data(),
            host_row_losses.size(),
            stream.get()
        );
        stream.synchronize();
        verification = verify_row_losses(
            host_row_losses,
            input.labels,
            options.ignore_index,
            reference.row_losses,
            reference.mean_loss,
            metadata.serial_elements_per_thread,
            metadata.reduction_tree_levels
        );
    } else {
        stream.synchronize();
        geometry = select_forward_launch_geometry(
            options.kernel,
            options.row_count
        );
    }

    // Warmup launches complete before any timed trial begins.
    for (std::int64_t iter = 0; iter < options.warmup_iterations; ++iter) {
        geometry = dispatch_forward_for_batch(forward_options);
    }
    check_cuda_launch("run_benchmark", "warmup batch launch failed");
    stream.synchronize();

    // Timed trials measure only the batched kernel launches between CUDA
    // events on the explicit stream.
    CudaEvent start_event;
    CudaEvent stop_event;
    std::vector<double> trial_times_ms;
    trial_times_ms.reserve(static_cast<std::size_t>(options.trial_count));

    for (std::int64_t trial = 0; trial < options.trial_count; ++trial) {
        start_event.record(stream.get());
        for (std::int64_t iter = 0; iter < options.measured_iterations; ++iter) {
            geometry = dispatch_forward_for_batch(forward_options);
        }
        stop_event.record(stream.get());
        std::ostringstream batch_context;
        batch_context << "timed batch trial=" << trial
                      << " variant=" << kernel_variant_name(options.kernel)
                      << " rows=" << options.row_count
                      << " cols=" << options.column_count;
        check_cuda_launch("run_benchmark", batch_context.str());
        stop_event.synchronize();

        const float elapsed_ms =
            CudaEvent::elapsed_milliseconds(start_event, stop_event);
        const double per_launch_ms =
            static_cast<double>(elapsed_ms)
            / static_cast<double>(options.measured_iterations);
        trial_times_ms.push_back(per_launch_ms);
    }

    const TimingSummary timing = summarize_trial_times_ms(trial_times_ms);
    const double bandwidth_gbps = compute_logical_bandwidth_gbps(
        options.row_count,
        options.column_count,
        timing.median_ms
    );

    // Read final row losses back outside the timed interval and reduce mean in
    // double precision on the host.
    device_row_losses.copy_to_host_async(
        host_row_losses.data(),
        host_row_losses.size(),
        stream.get()
    );
    stream.synchronize();
    const double final_measured_mean = compute_valid_row_mean(
        host_row_losses,
        input.labels,
        options.ignore_index
    );

    BenchmarkResult result;
    result.kernel = options.kernel;
    result.device_name = device.name;
    result.compute_major = device.compute_major;
    result.compute_minor = device.compute_minor;
    result.driver_version = device.driver_version;
    result.runtime_version = device.runtime_version;
    result.row_count = options.row_count;
    result.column_count = options.column_count;
    result.seed = options.seed;
    result.ignored_rows = options.ignored_rows;
    result.ignore_index = options.ignore_index;
    result.valid_row_count = valid_row_count;
    result.warmup_iterations = options.warmup_iterations;
    result.measured_iterations = options.measured_iterations;
    result.trial_count = options.trial_count;
    result.grid_blocks = geometry.grid_blocks;
    result.block_threads = geometry.block_threads;
    result.median_kernel_time_ms = timing.median_ms;
    result.min_kernel_time_ms = timing.min_ms;
    result.max_kernel_time_ms = timing.max_ms;
    result.logical_bandwidth_gbps = bandwidth_gbps;
    result.verify_enabled = options.verify_enabled;
    result.verification_passed = options.verify_enabled;
    result.reference_mean_loss =
        options.verify_enabled ? reference.mean_loss : 0.0;
    result.measured_mean_loss =
        options.verify_enabled ? verification.measured_mean_loss : final_measured_mean;
    result.max_abs_row_error =
        options.verify_enabled ? verification.max_abs_row_error : 0.0;
    result.mean_abs_error =
        options.verify_enabled ? verification.mean_abs_error : 0.0;
    return result;
}

}  // namespace cross_entropy
