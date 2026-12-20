#include "host_api/benchmark_input.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "driver/errors.hpp"
#include "host_api/benchmark_options.hpp"
#include "host_api/cli.hpp"
#include "tests/support/test_harness.hpp"

namespace {

using cross_entropy::BenchmarkInput;
using cross_entropy::BenchmarkOptions;
using cross_entropy::CrossEntropyError;
using cross_entropy::ErrorCode;
using cross_entropy::count_valid_rows;
using cross_entropy::generate_benchmark_input;
using cross_entropy::parse_benchmark_options;
using cross_entropy::test::TestRunner;
using cross_entropy::validate_benchmark_input;

void expect_generation_error(
    TestRunner& runner,
    const BenchmarkOptions& options,
    ErrorCode expected_code,
    const std::string& expected_context_fragment
) {
    try {
        (void)generate_benchmark_input(options);
        runner.expect_true(
            false,
            "generate_benchmark_input must throw",
            __FILE__,
            __LINE__
        );
    } catch (const CrossEntropyError& error) {
        CES_EXPECT_EQ(
            runner,
            static_cast<int>(error.code()),
            static_cast<int>(expected_code)
        );
        CES_EXPECT_EQ(
            runner,
            error.operation(),
            std::string("generate_benchmark_input")
        );
        CES_EXPECT_TRUE(
            runner,
            error.context().find(expected_context_fragment) != std::string::npos
        );
    }
}

void expect_validation_error(
    TestRunner& runner,
    const BenchmarkInput& input,
    const BenchmarkOptions& options,
    ErrorCode expected_code,
    const std::string& expected_context_fragment
) {
    try {
        (void)validate_benchmark_input(input, options);
        runner.expect_true(
            false,
            "validate_benchmark_input must throw",
            __FILE__,
            __LINE__
        );
    } catch (const CrossEntropyError& error) {
        CES_EXPECT_EQ(
            runner,
            static_cast<int>(error.code()),
            static_cast<int>(expected_code)
        );
        CES_EXPECT_EQ(
            runner,
            error.operation(),
            std::string("validate_benchmark_input")
        );
        CES_EXPECT_TRUE(
            runner,
            error.context().find(expected_context_fragment) != std::string::npos
        );
    }
}

void test_generation_shape_ranges_and_golden_labels(TestRunner& runner) {
    const BenchmarkOptions options = parse_benchmark_options({
        "--rows", "5",
        "--cols", "7",
        "--seed", "42"
    });
    const BenchmarkInput input = generate_benchmark_input(options);
    CES_EXPECT_EQ(runner, input.logits.size(), std::size_t{35});
    CES_EXPECT_EQ(runner, input.labels.size(), std::size_t{5});
    for (const float logit : input.logits) {
        CES_EXPECT_TRUE(runner, std::isfinite(logit));
        CES_EXPECT_TRUE(runner, logit >= -4.0f);
        CES_EXPECT_TRUE(runner, logit < 4.0f);
    }
    const std::vector<std::int32_t> expected_labels = {0, 2, 5, 3, 4};
    for (std::size_t row = 0; row < expected_labels.size(); ++row) {
        CES_EXPECT_EQ(
            runner,
            input.labels[row],
            expected_labels[row]
        );
    }
    CES_EXPECT_EQ(runner, validate_benchmark_input(input, options), 5);
}

void test_generation_ignored_rows(TestRunner& runner) {
    const BenchmarkOptions options = parse_benchmark_options({
        "--rows", "8",
        "--cols", "5",
        "--seed", "7",
        "--ignored-rows", "3"
    });
    const BenchmarkInput input = generate_benchmark_input(options);
    for (std::size_t row = 0; row < 3; ++row) {
        CES_EXPECT_EQ(runner, input.labels[row], -100);
    }
    for (std::size_t row = 3; row < input.labels.size(); ++row) {
        CES_EXPECT_TRUE(runner, input.labels[row] >= 0);
        CES_EXPECT_TRUE(runner, input.labels[row] < 5);
    }
    CES_EXPECT_EQ(runner, validate_benchmark_input(input, options), 5);
}

void test_generation_is_deterministic(TestRunner& runner) {
    const BenchmarkOptions options = parse_benchmark_options({
        "--rows", "16",
        "--cols", "9",
        "--seed", "1234"
    });
    const BenchmarkInput first = generate_benchmark_input(options);
    const BenchmarkInput second = generate_benchmark_input(options);
    // Same seed and code: these float and integer sequences are bit-exact by
    // construction, so vector equality is the contract under test.
    CES_EXPECT_TRUE(runner, first.logits == second.logits);
    CES_EXPECT_TRUE(runner, first.labels == second.labels);

    const BenchmarkOptions other_options = parse_benchmark_options({
        "--rows", "16",
        "--cols", "9",
        "--seed", "1235"
    });
    const BenchmarkInput other = generate_benchmark_input(other_options);
    CES_EXPECT_TRUE(runner, first.logits != other.logits);
    CES_EXPECT_TRUE(runner, first.labels != other.labels);
}

void test_in_range_ignore_index_is_not_generated_for_valid_rows(
    TestRunner& runner
) {
    const BenchmarkOptions options = parse_benchmark_options({
        "--rows", "20",
        "--cols", "2",
        "--seed", "11",
        "--ignore-index", "1",
        "--ignored-rows", "2"
    });
    const BenchmarkInput input = generate_benchmark_input(options);
    for (std::size_t row = 0; row < 2; ++row) {
        CES_EXPECT_EQ(runner, input.labels[row], 1);
    }
    for (std::size_t row = 2; row < input.labels.size(); ++row) {
        CES_EXPECT_EQ(runner, input.labels[row], 0);
    }
    CES_EXPECT_EQ(runner, validate_benchmark_input(input, options), 18);
}

void test_count_valid_rows(TestRunner& runner) {
    CES_EXPECT_EQ(
        runner,
        count_valid_rows({0, -100, 2, -100}, -100),
        2
    );
    CES_EXPECT_EQ(runner, count_valid_rows({}, -100), 0);
}

void test_validation_accepts_signed_zero_and_subnormal(TestRunner& runner) {
    const BenchmarkOptions options = parse_benchmark_options({
        "--rows", "2",
        "--cols", "3",
        "--seed", "5"
    });
    BenchmarkInput input = generate_benchmark_input(options);
    input.logits[0] = -0.0f;
    input.logits[1] = std::numeric_limits<float>::denorm_min();
    CES_EXPECT_EQ(runner, validate_benchmark_input(input, options), 2);
}

void test_validation_rejects_shape_errors(TestRunner& runner) {
    const BenchmarkOptions options = parse_benchmark_options({
        "--rows", "2",
        "--cols", "3",
        "--seed", "5"
    });
    const BenchmarkInput valid_input = generate_benchmark_input(options);

    BenchmarkInput short_logits = valid_input;
    short_logits.logits.pop_back();
    expect_validation_error(
        runner,
        short_logits,
        options,
        ErrorCode::invalid_argument,
        "logits size"
    );

    BenchmarkInput short_labels = valid_input;
    short_labels.labels.pop_back();
    expect_validation_error(
        runner,
        short_labels,
        options,
        ErrorCode::invalid_argument,
        "labels size"
    );
}

void test_validation_rejects_bad_labels(TestRunner& runner) {
    const BenchmarkOptions options = parse_benchmark_options({
        "--rows", "2",
        "--cols", "3",
        "--seed", "5"
    });
    BenchmarkInput input = generate_benchmark_input(options);
    input.labels[0] = 3;
    expect_validation_error(
        runner,
        input,
        options,
        ErrorCode::invalid_argument,
        "label at row 0"
    );

    input = generate_benchmark_input(options);
    input.labels[1] = -1;
    expect_validation_error(
        runner,
        input,
        options,
        ErrorCode::invalid_argument,
        "label at row 1"
    );
}

void test_validation_rejects_non_finite_logits(TestRunner& runner) {
    const BenchmarkOptions options = parse_benchmark_options({
        "--rows", "2",
        "--cols", "3",
        "--seed", "5"
    });
    BenchmarkInput input = generate_benchmark_input(options);
    input.logits[2] = std::numeric_limits<float>::quiet_NaN();
    expect_validation_error(
        runner,
        input,
        options,
        ErrorCode::non_finite_logit,
        "not finite"
    );

    input = generate_benchmark_input(options);
    input.logits[2] = std::numeric_limits<float>::infinity();
    expect_validation_error(
        runner,
        input,
        options,
        ErrorCode::non_finite_logit,
        "not finite"
    );

    input = generate_benchmark_input(options);
    input.logits[2] = -std::numeric_limits<float>::infinity();
    expect_validation_error(
        runner,
        input,
        options,
        ErrorCode::non_finite_logit,
        "not finite"
    );
}

void test_validation_rejects_zero_valid_rows(TestRunner& runner) {
    const BenchmarkOptions options = parse_benchmark_options({
        "--rows", "2",
        "--cols", "3",
        "--seed", "5"
    });
    BenchmarkInput input = generate_benchmark_input(options);
    input.labels = {-100, -100};
    expect_validation_error(
        runner,
        input,
        options,
        ErrorCode::no_valid_rows,
        "ignore_index"
    );

    const BenchmarkOptions single_column_options = parse_benchmark_options({
        "--rows", "2",
        "--cols", "1",
        "--seed", "5",
        "--ignore-index", "0"
    });
    const BenchmarkInput single_column =
        generate_benchmark_input(single_column_options);
    CES_EXPECT_EQ(runner, single_column.labels[0], 0);
    CES_EXPECT_EQ(runner, single_column.labels[1], 0);
    expect_validation_error(
        runner,
        single_column,
        single_column_options,
        ErrorCode::no_valid_rows,
        "ignore_index"
    );
}

void test_generation_rejects_invalid_options(TestRunner& runner) {
    BenchmarkOptions options = parse_benchmark_options({});
    options.row_count = 0;
    expect_generation_error(
        runner,
        options,
        ErrorCode::invalid_argument,
        "row_count"
    );

    options = parse_benchmark_options({});
    options.ignored_rows = options.row_count;
    expect_generation_error(
        runner,
        options,
        ErrorCode::invalid_argument,
        "ignored_rows"
    );

    options = parse_benchmark_options({});
    options.row_count = 1048576;
    options.column_count = 100000;
    expect_generation_error(
        runner,
        options,
        ErrorCode::invalid_argument,
        "row_count * column_count"
    );
}

}  // namespace

int main() {
    TestRunner runner("benchmark_input_test");
    test_generation_shape_ranges_and_golden_labels(runner);
    test_generation_ignored_rows(runner);
    test_generation_is_deterministic(runner);
    test_in_range_ignore_index_is_not_generated_for_valid_rows(runner);
    test_count_valid_rows(runner);
    test_validation_accepts_signed_zero_and_subnormal(runner);
    test_validation_rejects_shape_errors(runner);
    test_validation_rejects_bad_labels(runner);
    test_validation_rejects_non_finite_logits(runner);
    test_validation_rejects_zero_valid_rows(runner);
    test_generation_rejects_invalid_options(runner);
    return runner.finish();
}
