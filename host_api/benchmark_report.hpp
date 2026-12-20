#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "dispatch/kernel_variant.hpp"

namespace cross_entropy {

// Pure C++ benchmark result summary, independent of CUDA headers so formatting
// and verification helpers are testable in CPU-only builds.
struct BenchmarkResult {
    KernelVariant kernel = KernelVariant::block_online;
    std::string device_name;
    int compute_major = 0;
    int compute_minor = 0;
    int driver_version = 0;
    int runtime_version = 0;
    std::int64_t row_count = 0;
    std::int64_t column_count = 0;
    std::uint64_t seed = 0;
    std::int64_t ignored_rows = 0;
    std::int32_t ignore_index = -100;
    std::int64_t valid_row_count = 0;
    std::int64_t warmup_iterations = 0;
    std::int64_t measured_iterations = 0;
    std::int64_t trial_count = 0;
    std::uint32_t grid_blocks = 0;
    std::uint32_t block_threads = 0;
    double median_kernel_time_ms = 0.0;
    double min_kernel_time_ms = 0.0;
    double max_kernel_time_ms = 0.0;
    double logical_bandwidth_gbps = 0.0;
    bool verify_enabled = true;
    bool verification_passed = false;
    double reference_mean_loss = 0.0;
    double measured_mean_loss = 0.0;
    double max_abs_row_error = 0.0;
    double mean_abs_error = 0.0;
};

struct TimingSummary {
    double median_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
};

struct VerificationMetrics {
    double measured_mean_loss = 0.0;
    double max_abs_row_error = 0.0;
    double mean_abs_error = 0.0;
    std::int64_t valid_row_count = 0;
};

// RFC 4180 CSV field escaping: wraps in double quotes and doubles interior
// quotes when value contains comma, quote, CR, or LF.
std::string escape_csv_field(std::string_view value);

// Computes median, minimum, and maximum over a non-empty list of finite
// non-negative trial times in milliseconds.
TimingSummary summarize_trial_times_ms(
    const std::vector<double>& trial_times_ms
);

// Logical bandwidth = row_count * column_count * sizeof(float) / median_seconds
// converted to GB/s (1e9 bytes/s).
double compute_logical_bandwidth_gbps(
    std::int64_t row_count,
    std::int64_t column_count,
    double median_kernel_time_ms
);

// Computes the double-precision mean of valid float32 row losses in fixed row
// order without running oracle verification.
double compute_valid_row_mean(
    const std::vector<float>& row_losses,
    const std::vector<std::int32_t>& labels,
    std::int32_t ignore_index
);

// Allowance policy from docs/numerical-analysis.md:
//   u = 2^-24 = 5.960464477539063e-08
//   absolute_allowance = 2 * u * (S + L + 16) + 1.0e-6
//   combined_allowance = absolute_allowance + 4 * u * abs(reference_loss)
double compute_combined_allowance(
    std::int64_t serial_elements_per_thread,
    std::int64_t reduction_tree_levels,
    double reference_loss
);

// Verifies every ignored row equals exact +0.0f, every valid row matches
// reference_row_losses within the docs/numerical-analysis.md allowance, and
// the double-precision host mean matches reference_mean_loss within the same
// policy. Throws CrossEntropyError(ErrorCode::verification_mismatch) naming
// the failing row (or mean), actual value, reference value, and allowance.
VerificationMetrics verify_row_losses(
    const std::vector<float>& actual_row_losses,
    const std::vector<std::int32_t>& labels,
    std::int32_t ignore_index,
    const std::vector<double>& reference_row_losses,
    double reference_mean_loss,
    std::int64_t serial_elements_per_thread,
    std::int64_t reduction_tree_levels
);

std::string format_benchmark_text(const BenchmarkResult& result);
std::string format_benchmark_csv_header();
std::string format_benchmark_csv_row(const BenchmarkResult& result);
std::string format_benchmark_csv(const BenchmarkResult& result);

// Writes format_benchmark_csv(result) to path. Throws CrossEntropyError with
// path and diagnostic context if the file cannot be opened or written.
void write_benchmark_csv(const std::string& path, const BenchmarkResult& result);

}  // namespace cross_entropy
