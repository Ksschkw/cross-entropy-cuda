#include "host_api/cli.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "driver/errors.hpp"
#include "host_api/benchmark_options.hpp"
#include "tests/support/test_harness.hpp"

namespace {

using cross_entropy::BenchmarkOptions;
using cross_entropy::CrossEntropyError;
using cross_entropy::ErrorCode;
using cross_entropy::KernelVariant;
using cross_entropy::parse_benchmark_options;
using cross_entropy::test::TestRunner;

void expect_parse_error(
    TestRunner& runner,
    const std::vector<std::string>& arguments,
    ErrorCode expected_code,
    const std::string& expected_context_fragment
) {
    try {
        (void)parse_benchmark_options(arguments);
        runner.expect_true(false, "parse_benchmark_options must throw", __FILE__, __LINE__);
    } catch (const CrossEntropyError& error) {
        CES_EXPECT_EQ(
            runner,
            static_cast<int>(error.code()),
            static_cast<int>(expected_code)
        );
        CES_EXPECT_EQ(
            runner,
            error.operation(),
            std::string("parse_benchmark_options")
        );
        CES_EXPECT_TRUE(
            runner,
            error.context().find(expected_context_fragment) != std::string::npos
        );
    }
}

void test_defaults(TestRunner& runner) {
    const BenchmarkOptions options = parse_benchmark_options({});
    CES_EXPECT_EQ(
        runner,
        static_cast<int>(options.kernel),
        static_cast<int>(KernelVariant::block_online)
    );
    CES_EXPECT_EQ(runner, options.row_count, 1024);
    CES_EXPECT_EQ(runner, options.column_count, 32000);
    CES_EXPECT_EQ(runner, options.seed, std::uint64_t{1234});
    CES_EXPECT_EQ(runner, options.warmup_iterations, 5);
    CES_EXPECT_EQ(runner, options.measured_iterations, 20);
    CES_EXPECT_EQ(runner, options.trial_count, 3);
    CES_EXPECT_EQ(runner, options.ignored_rows, 0);
    CES_EXPECT_EQ(runner, options.ignore_index, -100);
    CES_EXPECT_TRUE(runner, options.verify_enabled);
    CES_EXPECT_TRUE(runner, options.csv_path.empty());
}

void test_all_options(TestRunner& runner) {
    const BenchmarkOptions options = parse_benchmark_options({
        "--kernel", "naive",
        "--rows", "7",
        "--cols", "13",
        "--seed", "18446744073709551615",
        "--warmup", "0",
        "--iters", "1",
        "--trials", "1",
        "--ignored-rows", "6",
        "--ignore-index", "-2147483648",
        "--no-verify",
        "--csv", "results/example.csv"
    });
    CES_EXPECT_EQ(
        runner,
        static_cast<int>(options.kernel),
        static_cast<int>(KernelVariant::naive)
    );
    CES_EXPECT_EQ(runner, options.row_count, 7);
    CES_EXPECT_EQ(runner, options.column_count, 13);
    CES_EXPECT_EQ(
        runner,
        options.seed,
        std::numeric_limits<std::uint64_t>::max()
    );
    CES_EXPECT_EQ(runner, options.warmup_iterations, 0);
    CES_EXPECT_EQ(runner, options.measured_iterations, 1);
    CES_EXPECT_EQ(runner, options.trial_count, 1);
    CES_EXPECT_EQ(runner, options.ignored_rows, 6);
    CES_EXPECT_EQ(
        runner,
        static_cast<std::int64_t>(options.ignore_index),
        static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min())
    );
    CES_EXPECT_TRUE(runner, !options.verify_enabled);
    CES_EXPECT_EQ(
        runner,
        options.csv_path,
        std::string("results/example.csv")
    );
}

void test_verify_flags_are_last_wins(TestRunner& runner) {
    BenchmarkOptions options = parse_benchmark_options({"--no-verify", "--verify"});
    CES_EXPECT_TRUE(runner, options.verify_enabled);
    options = parse_benchmark_options({"--verify", "--no-verify"});
    CES_EXPECT_TRUE(runner, !options.verify_enabled);
}

void test_kernel_names(TestRunner& runner) {
    CES_EXPECT_EQ(
        runner,
        static_cast<int>(
            parse_benchmark_options({"--kernel", "block_two_pass"}).kernel
        ),
        static_cast<int>(KernelVariant::block_two_pass)
    );
    CES_EXPECT_EQ(
        runner,
        static_cast<int>(
            parse_benchmark_options({"--kernel", "block_online"}).kernel
        ),
        static_cast<int>(KernelVariant::block_online)
    );
    expect_parse_error(
        runner,
        {"--kernel", "block_online_vec4"},
        ErrorCode::unsupported_kernel,
        "--kernel"
    );
    expect_parse_error(
        runner,
        {"--kernel", "Naive"},
        ErrorCode::unsupported_kernel,
        "--kernel"
    );
}

void test_numeric_bounds(TestRunner& runner) {
    expect_parse_error(runner, {"--rows", "0"}, ErrorCode::invalid_argument, "--rows");
    expect_parse_error(
        runner,
        {"--rows", "1048577"},
        ErrorCode::invalid_argument,
        "--rows"
    );
    expect_parse_error(runner, {"--cols", "0"}, ErrorCode::invalid_argument, "--cols");
    expect_parse_error(
        runner,
        {"--cols", "67108865"},
        ErrorCode::invalid_argument,
        "--cols"
    );
    expect_parse_error(
        runner,
        {"--rows", "1048576", "--cols", "67108864"},
        ErrorCode::invalid_argument,
        "row_count * column_count"
    );
    expect_parse_error(
        runner,
        {"--warmup", "-1"},
        ErrorCode::invalid_argument,
        "--warmup"
    );
    expect_parse_error(
        runner,
        {"--warmup", "1001"},
        ErrorCode::invalid_argument,
        "--warmup"
    );
    expect_parse_error(
        runner,
        {"--iters", "0"},
        ErrorCode::invalid_argument,
        "--iters"
    );
    expect_parse_error(
        runner,
        {"--iters", "10001"},
        ErrorCode::invalid_argument,
        "--iters"
    );
    expect_parse_error(
        runner,
        {"--trials", "0"},
        ErrorCode::invalid_argument,
        "--trials"
    );
    expect_parse_error(
        runner,
        {"--trials", "101"},
        ErrorCode::invalid_argument,
        "--trials"
    );
    expect_parse_error(
        runner,
        {"--seed", "-1"},
        ErrorCode::invalid_argument,
        "--seed"
    );
    expect_parse_error(
        runner,
        {"--seed", "18446744073709551616"},
        ErrorCode::invalid_argument,
        "--seed"
    );
    expect_parse_error(
        runner,
        {"--ignore-index", "2147483648"},
        ErrorCode::invalid_argument,
        "--ignore-index"
    );
    expect_parse_error(
        runner,
        {"--ignore-index", "-2147483649"},
        ErrorCode::invalid_argument,
        "--ignore-index"
    );
    expect_parse_error(
        runner,
        {"--rows", "1x"},
        ErrorCode::invalid_argument,
        "--rows"
    );
    const BenchmarkOptions maximum_ignore =
        parse_benchmark_options({"--ignore-index", "2147483647"});
    CES_EXPECT_EQ(
        runner,
        maximum_ignore.ignore_index,
        std::numeric_limits<std::int32_t>::max()
    );
}

void test_ignored_rows_bounds(TestRunner& runner) {
    CES_EXPECT_EQ(
        runner,
        parse_benchmark_options({"--rows", "7", "--ignored-rows", "6"}).ignored_rows,
        6
    );
    expect_parse_error(
        runner,
        {"--ignored-rows", "-1"},
        ErrorCode::invalid_argument,
        "--ignored-rows"
    );
    expect_parse_error(
        runner,
        {"--rows", "7", "--ignored-rows", "7"},
        ErrorCode::invalid_argument,
        "--ignored-rows"
    );
}

void test_argument_shape_errors(TestRunner& runner) {
    expect_parse_error(
        runner,
        {"--bogus"},
        ErrorCode::invalid_argument,
        "--bogus"
    );
    expect_parse_error(
        runner,
        {"5"},
        ErrorCode::invalid_argument,
        "unexpected argument"
    );
    expect_parse_error(
        runner,
        {"--rows"},
        ErrorCode::invalid_argument,
        "--rows"
    );
    expect_parse_error(
        runner,
        {"--kernel"},
        ErrorCode::invalid_argument,
        "--kernel"
    );
    expect_parse_error(
        runner,
        {"--rows", "--cols", "10"},
        ErrorCode::invalid_argument,
        "--rows"
    );
    expect_parse_error(
        runner,
        {"--csv", ""},
        ErrorCode::invalid_argument,
        "--csv"
    );
}

}  // namespace

int main() {
    TestRunner runner("cli_test");
    test_defaults(runner);
    test_all_options(runner);
    test_verify_flags_are_last_wins(runner);
    test_kernel_names(runner);
    test_numeric_bounds(runner);
    test_ignored_rows_bounds(runner);
    test_argument_shape_errors(runner);
    return runner.finish();
}
