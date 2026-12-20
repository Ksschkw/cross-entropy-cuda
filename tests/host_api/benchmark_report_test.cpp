#include "host_api/benchmark_report.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "driver/errors.hpp"
#include "tests/support/test_harness.hpp"

namespace {

using cross_entropy::BenchmarkResult;
using cross_entropy::CrossEntropyError;
using cross_entropy::ErrorCode;
using cross_entropy::KernelVariant;
using cross_entropy::TimingSummary;
using cross_entropy::VerificationMetrics;
using cross_entropy::compute_combined_allowance;
using cross_entropy::compute_logical_bandwidth_gbps;
using cross_entropy::compute_valid_row_mean;
using cross_entropy::escape_csv_field;
using cross_entropy::format_benchmark_csv;
using cross_entropy::format_benchmark_csv_header;
using cross_entropy::format_benchmark_csv_row;
using cross_entropy::format_benchmark_text;
using cross_entropy::summarize_trial_times_ms;
using cross_entropy::verify_row_losses;
using cross_entropy::write_benchmark_csv;
using cross_entropy::test::TestRunner;

BenchmarkResult sample_result() {
    BenchmarkResult result;
    result.kernel = KernelVariant::block_online;
    result.device_name = "Tesla T4, \"Special\"";
    result.compute_major = 7;
    result.compute_minor = 5;
    result.driver_version = 13000;
    result.runtime_version = 13000;
    result.row_count = 1024;
    result.column_count = 32000;
    result.seed = 1234;
    result.ignored_rows = 2;
    result.ignore_index = -100;
    result.valid_row_count = 1022;
    result.warmup_iterations = 5;
    result.measured_iterations = 20;
    result.trial_count = 3;
    result.grid_blocks = 1024;
    result.block_threads = 256;
    result.median_kernel_time_ms = 0.5;
    result.min_kernel_time_ms = 0.45;
    result.max_kernel_time_ms = 0.55;
    result.logical_bandwidth_gbps = 262.144;
    result.verify_enabled = true;
    result.verification_passed = true;
    result.reference_mean_loss = 10.5;
    result.measured_mean_loss = 10.500001;
    result.max_abs_row_error = 1.0e-6;
    result.mean_abs_error = 5.0e-7;
    return result;
}

void test_csv_escaping(TestRunner& runner) {
    CES_EXPECT_EQ(runner, escape_csv_field("Tesla T4"), std::string("Tesla T4"));
    CES_EXPECT_EQ(runner, escape_csv_field("A,B"), std::string("\"A,B\""));
    CES_EXPECT_EQ(
        runner,
        escape_csv_field("A \"quoted\", device"),
        std::string("\"A \"\"quoted\"\", device\"")
    );
    CES_EXPECT_EQ(runner, escape_csv_field("line1\nline2"), std::string("\"line1\nline2\""));
    CES_EXPECT_EQ(runner, escape_csv_field(""), std::string(""));
}

void test_timing_and_bandwidth(TestRunner& runner) {
    const TimingSummary odd = summarize_trial_times_ms({0.8, 0.2, 0.5});
    CES_EXPECT_NEAR(runner, odd.min_ms, 0.2, 1.0e-12, "exact sort min");
    CES_EXPECT_NEAR(runner, odd.median_ms, 0.5, 1.0e-12, "exact odd median");
    CES_EXPECT_NEAR(runner, odd.max_ms, 0.8, 1.0e-12, "exact sort max");

    const TimingSummary even = summarize_trial_times_ms({1.0, 0.2, 0.6, 0.4});
    CES_EXPECT_NEAR(runner, even.min_ms, 0.2, 1.0e-12, "exact sort min");
    CES_EXPECT_NEAR(runner, even.median_ms, 0.5, 1.0e-12, "exact even median");
    CES_EXPECT_NEAR(runner, even.max_ms, 1.0, 1.0e-12, "exact sort max");

    CES_EXPECT_ERROR(runner, summarize_trial_times_ms({}), ErrorCode::invalid_argument);
    CES_EXPECT_ERROR(runner, summarize_trial_times_ms({-0.1}), ErrorCode::invalid_argument);
    CES_EXPECT_ERROR(
        runner,
        summarize_trial_times_ms({std::numeric_limits<double>::quiet_NaN()}),
        ErrorCode::invalid_argument
    );

    // 1024 * 32000 * 4 bytes = 131072000 bytes; / 0.0005 s / 1e9 = 262.144 GB/s.
    const double gbps = compute_logical_bandwidth_gbps(1024, 32000, 0.5);
    CES_EXPECT_NEAR(runner, gbps, 262.144, 1.0e-9, "exact arithmetic formula");
    CES_EXPECT_ERROR(
        runner,
        compute_logical_bandwidth_gbps(0, 32000, 0.5),
        ErrorCode::invalid_argument
    );
    CES_EXPECT_ERROR(
        runner,
        compute_logical_bandwidth_gbps(1024, 32000, 0.0),
        ErrorCode::invalid_argument
    );
}

void test_verification_and_mean(TestRunner& runner) {
    const std::vector<std::int32_t> labels = {0, -100, 1};
    const std::vector<float> losses = {1.5f, 0.0f, 2.5f};
    const std::vector<double> ref_losses = {1.5, 0.0, 2.5};
    const double mean = compute_valid_row_mean(losses, labels, -100);
    CES_EXPECT_NEAR(runner, mean, 2.0, 1.0e-12, "exact double mean");

    const VerificationMetrics ok =
        verify_row_losses(losses, labels, -100, ref_losses, 2.0, 1, 8);
    CES_EXPECT_EQ(runner, ok.valid_row_count, static_cast<std::int64_t>(2));
    CES_EXPECT_NEAR(runner, ok.measured_mean_loss, 2.0, 1.0e-12, "exact match");
    CES_EXPECT_NEAR(runner, ok.max_abs_row_error, 0.0, 1.0e-12, "exact match");

    // Check docs/numerical-analysis.md example at C=32000, block_online (S=125, L=8).
    const double allowance_32k = compute_combined_allowance(125, 8, 0.0);
    CES_EXPECT_NEAR(runner, allowance_32k, 1.8762184e-05, 1.0e-9, "docs/numerical-analysis.md formula");

    // Valid-row mismatch throws verification_mismatch naming the row.
    const std::vector<double> bad_ref = {1.5, 0.0, 3.0};
    bool caught_row = false;
    try {
        (void)verify_row_losses(losses, labels, -100, bad_ref, 2.25, 1, 8);
    } catch (const CrossEntropyError& error) {
        caught_row = true;
        CES_EXPECT_EQ(
            runner,
            static_cast<int>(error.code()),
            static_cast<int>(ErrorCode::verification_mismatch)
        );
        CES_EXPECT_TRUE(
            runner,
            error.context().find("row=2") != std::string::npos
        );
        CES_EXPECT_TRUE(
            runner,
            error.context().find("allowance=") != std::string::npos
        );
    }
    CES_EXPECT_TRUE(runner, caught_row);

    // Ignored row non-zero (or -0.0) throws verification_mismatch.
    CES_EXPECT_ERROR(
        runner,
        verify_row_losses({1.5f, 1.0f, 2.5f}, labels, -100, ref_losses, 2.0, 1, 8),
        ErrorCode::verification_mismatch
    );
    CES_EXPECT_ERROR(
        runner,
        verify_row_losses({1.5f, -0.0f, 2.5f}, labels, -100, ref_losses, 2.0, 1, 8),
        ErrorCode::verification_mismatch
    );

    // Mean-only mismatch throws verification_mismatch naming mean.
    bool caught_mean = false;
    try {
        (void)verify_row_losses(losses, labels, -100, ref_losses, 9.0, 1, 8);
    } catch (const CrossEntropyError& error) {
        caught_mean = true;
        CES_EXPECT_EQ(
            runner,
            static_cast<int>(error.code()),
            static_cast<int>(ErrorCode::verification_mismatch)
        );
        CES_EXPECT_TRUE(
            runner,
            error.context().find("mean mismatch") != std::string::npos
        );
    }
    CES_EXPECT_TRUE(runner, caught_mean);

    CES_EXPECT_ERROR(
        runner,
        compute_valid_row_mean({1.0f}, {-100}, -100),
        ErrorCode::no_valid_rows
    );
}

void test_text_csv_and_file_write(TestRunner& runner) {
    const BenchmarkResult result = sample_result();
    const std::string text = format_benchmark_text(result);
    CES_EXPECT_TRUE(runner, text.find("kernel=block_online\n") != std::string::npos);
    CES_EXPECT_TRUE(runner, text.find("compute_capability=7.5\n") != std::string::npos);
    CES_EXPECT_TRUE(runner, text.find("shape=1024x32000\n") != std::string::npos);
    CES_EXPECT_TRUE(runner, text.find("launch_geometry=1024x256\n") != std::string::npos);
    CES_EXPECT_TRUE(runner, text.find("logical_bandwidth_gbps=262.144\n") != std::string::npos);
    CES_EXPECT_TRUE(runner, text.find("verification_status=PASS\n") != std::string::npos);

    BenchmarkResult unverified = result;
    unverified.verify_enabled = false;
    unverified.verification_passed = false;
    const std::string unverified_text = format_benchmark_text(unverified);
    CES_EXPECT_TRUE(
        runner,
        unverified_text.find("verification_status=not_run\n") != std::string::npos
    );

    const std::string header = format_benchmark_csv_header();
    const std::string row = format_benchmark_csv_row(result);
    const std::string full = format_benchmark_csv(result);
    CES_EXPECT_TRUE(
        runner,
        row.find("\"Tesla T4, \"\"Special\"\"\"") != std::string::npos
    );
    CES_EXPECT_EQ(runner, full, header + "\n" + row + "\n");

    const std::filesystem::path temp_path =
        std::filesystem::temp_directory_path() / "ces_benchmark_report_test.csv";
    write_benchmark_csv(temp_path.string(), result);
    std::ifstream in(temp_path);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    in.close();
    std::filesystem::remove(temp_path);
    CES_EXPECT_EQ(runner, buffer.str(), full);

    CES_EXPECT_ERROR(runner, write_benchmark_csv("", result), ErrorCode::invalid_argument);
    CES_EXPECT_ERROR(
        runner,
        write_benchmark_csv("/nonexistent_ces_dir_xyz/out.csv", result),
        ErrorCode::invalid_argument
    );
}

}  // namespace

int main() {
    TestRunner runner("benchmark_report_test");
    test_csv_escaping(runner);
    test_timing_and_bandwidth(runner);
    test_verification_and_mean(runner);
    test_text_csv_and_file_write(runner);
    return runner.finish();
}
