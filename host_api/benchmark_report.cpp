#include "host_api/benchmark_report.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "driver/errors.hpp"

namespace cross_entropy {

namespace {

// float32 unit roundoff (2^-24) from docs/numerical-analysis.md.
constexpr double float32_unit_roundoff = 5.960464477539063e-08;
constexpr double bytes_per_gigabyte = 1.0e9;
constexpr double ms_per_second = 1.0e3;

std::string format_compute_capability(int major, int minor) {
    std::ostringstream out;
    out << major << "." << minor;
    return out.str();
}

std::string format_double_fixed_precision(double value) {
    std::ostringstream out;
    out << std::setprecision(9) << std::defaultfloat << value;
    return out.str();
}

}  // namespace

std::string escape_csv_field(std::string_view value) {
    bool needs_quoting = false;
    for (const char ch : value) {
        if (ch == ',' || ch == '"' || ch == '\n' || ch == '\r') {
            needs_quoting = true;
            break;
        }
    }
    if (!needs_quoting) {
        return std::string(value);
    }

    std::string escaped;
    escaped.reserve(value.size() + 2);
    escaped.push_back('"');
    for (const char ch : value) {
        if (ch == '"') {
            escaped.push_back('"');
        }
        escaped.push_back(ch);
    }
    escaped.push_back('"');
    return escaped;
}

TimingSummary summarize_trial_times_ms(
    const std::vector<double>& trial_times_ms
) {
    if (trial_times_ms.empty()) {
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "summarize_trial_times_ms",
            "trial_times_ms must not be empty"
        );
    }
    for (std::size_t index = 0; index < trial_times_ms.size(); ++index) {
        const double value = trial_times_ms[index];
        if (!std::isfinite(value) || value < 0.0) {
            std::ostringstream context;
            context << "trial time at index " << index
                    << " must be finite and non-negative, got " << value;
            throw CrossEntropyError(
                ErrorCode::invalid_argument,
                "summarize_trial_times_ms",
                context.str()
            );
        }
    }

    std::vector<double> sorted = trial_times_ms;
    std::sort(sorted.begin(), sorted.end());
    const std::size_t count = sorted.size();
    const double median = (count % 2 == 1)
        ? sorted[count / 2]
        : 0.5 * (sorted[count / 2 - 1] + sorted[count / 2]);
    return TimingSummary{median, sorted.front(), sorted.back()};
}

double compute_logical_bandwidth_gbps(
    std::int64_t row_count,
    std::int64_t column_count,
    double median_kernel_time_ms
) {
    if (row_count <= 0 || column_count <= 0) {
        std::ostringstream context;
        context << "row_count and column_count must be positive; rows="
                << row_count << ", cols=" << column_count;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "compute_logical_bandwidth_gbps",
            context.str()
        );
    }
    if (!std::isfinite(median_kernel_time_ms) || median_kernel_time_ms <= 0.0) {
        std::ostringstream context;
        context << "median_kernel_time_ms must be finite and positive, got "
                << median_kernel_time_ms;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "compute_logical_bandwidth_gbps",
            context.str()
        );
    }
    const double bytes =
        static_cast<double>(row_count)
        * static_cast<double>(column_count)
        * static_cast<double>(sizeof(float));
    const double median_seconds = median_kernel_time_ms / ms_per_second;
    return (bytes / median_seconds) / bytes_per_gigabyte;
}

double compute_valid_row_mean(
    const std::vector<float>& row_losses,
    const std::vector<std::int32_t>& labels,
    std::int32_t ignore_index
) {
    if (row_losses.size() != labels.size()) {
        std::ostringstream context;
        context << "row_losses size (" << row_losses.size()
                << ") must equal labels size (" << labels.size() << ")";
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "compute_valid_row_mean",
            context.str()
        );
    }

    double valid_sum = 0.0;
    std::int64_t valid_count = 0;
    for (std::size_t row = 0; row < row_losses.size(); ++row) {
        if (labels[row] == ignore_index) {
            continue;
        }
        valid_sum += static_cast<double>(row_losses[row]);
        ++valid_count;
    }
    if (valid_count == 0) {
        throw CrossEntropyError(
            ErrorCode::no_valid_rows,
            "compute_valid_row_mean",
            "all rows have labels equal to ignore_index"
        );
    }
    return valid_sum / static_cast<double>(valid_count);
}

double compute_combined_allowance(
    std::int64_t serial_elements_per_thread,
    std::int64_t reduction_tree_levels,
    double reference_loss
) {
    const double absolute_allowance =
        2.0 * float32_unit_roundoff
            * static_cast<double>(
                serial_elements_per_thread + reduction_tree_levels + 16
            )
        + 1.0e-6;
    return absolute_allowance
        + 4.0 * float32_unit_roundoff * std::abs(reference_loss);
}

VerificationMetrics verify_row_losses(
    const std::vector<float>& actual_row_losses,
    const std::vector<std::int32_t>& labels,
    std::int32_t ignore_index,
    const std::vector<double>& reference_row_losses,
    double reference_mean_loss,
    std::int64_t serial_elements_per_thread,
    std::int64_t reduction_tree_levels
) {
    if (actual_row_losses.size() != labels.size()
        || reference_row_losses.size() != labels.size()) {
        std::ostringstream context;
        context << "size mismatch: actual=" << actual_row_losses.size()
                << " labels=" << labels.size()
                << " reference=" << reference_row_losses.size();
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "verify_row_losses",
            context.str()
        );
    }

    double valid_sum = 0.0;
    double max_abs_row_error = 0.0;
    std::int64_t valid_count = 0;

    for (std::size_t row = 0; row < actual_row_losses.size(); ++row) {
        const float actual_f32 = actual_row_losses[row];
        if (labels[row] == ignore_index) {
            if (actual_f32 != 0.0f || std::signbit(actual_f32)) {
                std::ostringstream context;
                context << "ignored row=" << row
                        << " actual=" << actual_f32
                        << " reference=0 allowance=0 (must be exact +0.0)";
                throw CrossEntropyError(
                    ErrorCode::verification_mismatch,
                    "verify_row_losses",
                    context.str()
                );
            }
            continue;
        }

        const double actual = static_cast<double>(actual_f32);
        const double reference = reference_row_losses[row];
        const double allowance = compute_combined_allowance(
            serial_elements_per_thread,
            reduction_tree_levels,
            reference
        );
        const double abs_error = std::abs(actual - reference);
        if (!std::isfinite(actual) || !std::isfinite(reference)
            || abs_error > allowance) {
            std::ostringstream context;
            context << std::setprecision(9)
                    << "row=" << row
                    << " actual=" << actual
                    << " reference=" << reference
                    << " abs_error=" << abs_error
                    << " allowance=" << allowance;
            throw CrossEntropyError(
                ErrorCode::verification_mismatch,
                "verify_row_losses",
                context.str()
            );
        }
        if (abs_error > max_abs_row_error) {
            max_abs_row_error = abs_error;
        }
        valid_sum += actual;
        ++valid_count;
    }

    if (valid_count == 0) {
        throw CrossEntropyError(
            ErrorCode::no_valid_rows,
            "verify_row_losses",
            "all rows have labels equal to ignore_index"
        );
    }

    const double measured_mean = valid_sum / static_cast<double>(valid_count);
    const double mean_allowance = compute_combined_allowance(
        serial_elements_per_thread,
        reduction_tree_levels,
        reference_mean_loss
    );
    const double mean_abs_error = std::abs(measured_mean - reference_mean_loss);
    if (!std::isfinite(measured_mean) || !std::isfinite(reference_mean_loss)
        || mean_abs_error > mean_allowance) {
        std::ostringstream context;
        context << std::setprecision(9)
                << "mean mismatch actual=" << measured_mean
                << " reference=" << reference_mean_loss
                << " abs_error=" << mean_abs_error
                << " allowance=" << mean_allowance;
        throw CrossEntropyError(
            ErrorCode::verification_mismatch,
            "verify_row_losses",
            context.str()
        );
    }

    return VerificationMetrics{
        measured_mean,
        max_abs_row_error,
        mean_abs_error,
        valid_count,
    };
}

std::string format_benchmark_text(const BenchmarkResult& result) {
    std::ostringstream out;
    out << "kernel=" << kernel_variant_name(result.kernel) << '\n';
    out << "device_name=" << result.device_name << '\n';
    out << "compute_capability="
        << format_compute_capability(result.compute_major, result.compute_minor)
        << '\n';
    out << "driver_version=" << result.driver_version << '\n';
    out << "runtime_version=" << result.runtime_version << '\n';
    out << "shape=" << result.row_count << "x" << result.column_count << '\n';
    out << "seed=" << result.seed << '\n';
    out << "ignored_rows=" << result.ignored_rows << '\n';
    out << "ignore_index=" << result.ignore_index << '\n';
    out << "valid_row_count=" << result.valid_row_count << '\n';
    out << "warmup_iterations=" << result.warmup_iterations << '\n';
    out << "measured_iterations=" << result.measured_iterations << '\n';
    out << "trial_count=" << result.trial_count << '\n';
    out << "launch_geometry=" << result.grid_blocks << "x"
        << result.block_threads << '\n';
    out << std::setprecision(6) << std::fixed;
    out << "median_kernel_time_ms=" << result.median_kernel_time_ms << '\n';
    out << "min_kernel_time_ms=" << result.min_kernel_time_ms << '\n';
    out << "max_kernel_time_ms=" << result.max_kernel_time_ms << '\n';
    out << std::setprecision(3) << std::fixed;
    out << "logical_bandwidth_gbps=" << result.logical_bandwidth_gbps << '\n';
    out << "verify_enabled=" << (result.verify_enabled ? "true" : "false")
        << '\n';
    if (!result.verify_enabled) {
        out << "verification_status=not_run\n";
    } else {
        out << "verification_status="
            << (result.verification_passed ? "PASS" : "FAIL") << '\n';
    }
    out << "reference_mean_loss="
        << format_double_fixed_precision(result.reference_mean_loss) << '\n';
    out << "measured_mean_loss="
        << format_double_fixed_precision(result.measured_mean_loss) << '\n';
    out << std::scientific << std::setprecision(6);
    out << "max_abs_row_error=" << result.max_abs_row_error << '\n';
    out << "mean_abs_error=" << result.mean_abs_error << '\n';
    return out.str();
}

std::string format_benchmark_csv_header() {
    return "kernel,device_name,compute_capability,driver_version,"
           "runtime_version,row_count,column_count,seed,ignored_rows,"
           "ignore_index,valid_row_count,warmup_iterations,"
           "measured_iterations,trial_count,grid_blocks,block_threads,"
           "median_kernel_time_ms,min_kernel_time_ms,max_kernel_time_ms,"
           "logical_bandwidth_gbps,verify_enabled,verification_passed,"
           "reference_mean_loss,measured_mean_loss,max_abs_row_error,"
           "mean_abs_error";
}

std::string format_benchmark_csv_row(const BenchmarkResult& result) {
    std::ostringstream out;
    out << escape_csv_field(kernel_variant_name(result.kernel)) << ',';
    out << escape_csv_field(result.device_name) << ',';
    out << format_compute_capability(result.compute_major, result.compute_minor)
        << ',';
    out << result.driver_version << ',';
    out << result.runtime_version << ',';
    out << result.row_count << ',';
    out << result.column_count << ',';
    out << result.seed << ',';
    out << result.ignored_rows << ',';
    out << result.ignore_index << ',';
    out << result.valid_row_count << ',';
    out << result.warmup_iterations << ',';
    out << result.measured_iterations << ',';
    out << result.trial_count << ',';
    out << result.grid_blocks << ',';
    out << result.block_threads << ',';
    out << std::setprecision(9) << std::defaultfloat;
    out << result.median_kernel_time_ms << ',';
    out << result.min_kernel_time_ms << ',';
    out << result.max_kernel_time_ms << ',';
    out << result.logical_bandwidth_gbps << ',';
    out << (result.verify_enabled ? "true" : "false") << ',';
    out << (result.verification_passed ? "true" : "false") << ',';
    out << result.reference_mean_loss << ',';
    out << result.measured_mean_loss << ',';
    out << result.max_abs_row_error << ',';
    out << result.mean_abs_error;
    return out.str();
}

std::string format_benchmark_csv(const BenchmarkResult& result) {
    return format_benchmark_csv_header() + "\n"
        + format_benchmark_csv_row(result) + "\n";
}

void write_benchmark_csv(
    const std::string& path,
    const BenchmarkResult& result
) {
    if (path.empty()) {
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "write_benchmark_csv",
            "CSV output path must not be empty"
        );
    }
    std::ofstream stream(path, std::ios::out | std::ios::trunc);
    if (!stream.is_open()) {
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "write_benchmark_csv",
            "failed to open CSV output path '" + path + "' for writing"
        );
    }
    const std::string payload = format_benchmark_csv(result);
    stream.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    stream.flush();
    if (!stream.good()) {
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            "write_benchmark_csv",
            "failed to write CSV output to path '" + path + "'"
        );
    }
}

}  // namespace cross_entropy
