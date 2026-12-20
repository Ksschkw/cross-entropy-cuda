#include "tests/reference/cpu_reference.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "driver/errors.hpp"
#include "tests/support/test_harness.hpp"

namespace {

using cross_entropy::ErrorCode;
using cross_entropy::test::CpuReferenceResult;
using cross_entropy::test::TestRunner;
using cross_entropy::test::compute_cpu_reference;

constexpr double reference_tolerance = 1.0e-12;
const char* const reference_tolerance_reason =
    "double-precision reference on tiny deterministic inputs";

void test_uniform_rows(TestRunner& runner) {
    const std::vector<float> logits(6, 0.25f);
    const std::vector<std::int32_t> labels = {0, 2};
    const CpuReferenceResult result =
        compute_cpu_reference(logits, labels, 2, 3, -100);
    const double expected_row_loss = std::log(3.0);
    CES_EXPECT_EQ(runner, result.valid_row_count, 2);
    CES_EXPECT_NEAR(
        runner,
        result.row_losses[0],
        expected_row_loss,
        reference_tolerance,
        reference_tolerance_reason
    );
    CES_EXPECT_NEAR(
        runner,
        result.row_losses[1],
        expected_row_loss,
        reference_tolerance,
        reference_tolerance_reason
    );
    CES_EXPECT_NEAR(
        runner,
        result.mean_loss,
        expected_row_loss,
        reference_tolerance,
        reference_tolerance_reason
    );
}

void test_shift_stability(TestRunner& runner) {
    const std::vector<float> logits = {
        1000.0f, 1000.0f,
        -1000.0f, -1000.0f,
        0.0f, 0.0f
    };
    const std::vector<std::int32_t> labels = {0, 0, 0};
    const CpuReferenceResult result =
        compute_cpu_reference(logits, labels, 3, 2, -100);
    const double expected = std::log(2.0);
    for (std::size_t row = 0; row < result.row_losses.size(); ++row) {
        CES_EXPECT_NEAR(
            runner,
            result.row_losses[row],
            expected,
            reference_tolerance,
            reference_tolerance_reason
        );
    }
}

void test_single_column_loss_is_zero(TestRunner& runner) {
    const std::vector<float> logits = {3.0f};
    const std::vector<std::int32_t> labels = {0};
    const CpuReferenceResult result =
        compute_cpu_reference(logits, labels, 1, 1, -100);
    CES_EXPECT_EQ(runner, result.valid_row_count, 1);
    CES_EXPECT_NEAR(
        runner,
        result.mean_loss,
        0.0,
        reference_tolerance,
        reference_tolerance_reason
    );
}

void test_ignored_rows_change_the_mean(TestRunner& runner) {
    const std::vector<float> logits = {
        0.0f, 0.0f,
        10.0f, 10.0f,
        1.0f, 1.0f
    };
    const std::vector<std::int32_t> labels = {0, -100, 1};
    const CpuReferenceResult result =
        compute_cpu_reference(logits, labels, 3, 2, -100);
    const double expected = std::log(2.0);
    CES_EXPECT_EQ(runner, result.valid_row_count, 2);
    CES_EXPECT_NEAR(
        runner,
        result.row_losses[0],
        expected,
        reference_tolerance,
        reference_tolerance_reason
    );
    CES_EXPECT_NEAR(
        runner,
        result.row_losses[1],
        0.0,
        reference_tolerance,
        reference_tolerance_reason
    );
    CES_EXPECT_NEAR(
        runner,
        result.row_losses[2],
        expected,
        reference_tolerance,
        reference_tolerance_reason
    );
    CES_EXPECT_NEAR(
        runner,
        result.mean_loss,
        expected,
        reference_tolerance,
        reference_tolerance_reason
    );
}

void test_zero_and_subnormal_logits_are_accepted(TestRunner& runner) {
    const float subnormal = std::numeric_limits<float>::denorm_min();
    const std::vector<float> logits = {
        -0.0f, 0.0f,
        subnormal, 0.0f
    };
    const std::vector<std::int32_t> labels = {0, 0};
    const CpuReferenceResult result =
        compute_cpu_reference(logits, labels, 2, 2, -100);
    CES_EXPECT_EQ(runner, result.valid_row_count, 2);
    for (std::size_t row = 0; row < result.row_losses.size(); ++row) {
        CES_EXPECT_NEAR(
            runner,
            result.row_losses[row],
            std::log(2.0),
            reference_tolerance,
            reference_tolerance_reason
        );
    }
}

void test_invalid_inputs(TestRunner& runner) {
    const std::vector<float> logits = {0.0f, 0.0f};
    const std::vector<std::int32_t> labels = {0};
    CES_EXPECT_ERROR(
        runner,
        compute_cpu_reference(logits, labels, 0, 2, -100),
        ErrorCode::invalid_argument
    );
    CES_EXPECT_ERROR(
        runner,
        compute_cpu_reference(logits, labels, 1, 0, -100),
        ErrorCode::invalid_argument
    );
    CES_EXPECT_ERROR(
        runner,
        compute_cpu_reference(logits, labels, 1, 3, -100),
        ErrorCode::invalid_argument
    );
    CES_EXPECT_ERROR(
        runner,
        compute_cpu_reference(logits, {}, 1, 2, -100),
        ErrorCode::invalid_argument
    );
    CES_EXPECT_ERROR(
        runner,
        compute_cpu_reference(logits, {2}, 1, 2, -100),
        ErrorCode::invalid_argument
    );
    CES_EXPECT_ERROR(
        runner,
        compute_cpu_reference(logits, {-101}, 1, 2, -100),
        ErrorCode::invalid_argument
    );
}

void test_no_valid_rows(TestRunner& runner) {
    const std::vector<float> logits = {0.0f, 0.0f, 1.0f, 1.0f};
    const std::vector<std::int32_t> labels = {-100, -100};
    CES_EXPECT_ERROR(
        runner,
        compute_cpu_reference(logits, labels, 2, 2, -100),
        ErrorCode::no_valid_rows
    );
}

void test_non_finite_logits(TestRunner& runner) {
    const std::int32_t labels = {0};
    const std::vector<std::int32_t> label_vector = {labels};
    const float nan_value = std::numeric_limits<float>::quiet_NaN();
    const float positive_infinity = std::numeric_limits<float>::infinity();
    const float negative_infinity = -std::numeric_limits<float>::infinity();
    CES_EXPECT_ERROR(
        runner,
        compute_cpu_reference({nan_value, 0.0f}, label_vector, 1, 2, -100),
        ErrorCode::non_finite_logit
    );
    CES_EXPECT_ERROR(
        runner,
        compute_cpu_reference(
            {positive_infinity, 0.0f},
            label_vector,
            1,
            2,
            -100
        ),
        ErrorCode::non_finite_logit
    );
    CES_EXPECT_ERROR(
        runner,
        compute_cpu_reference(
            {negative_infinity, 0.0f},
            label_vector,
            1,
            2,
            -100
        ),
        ErrorCode::non_finite_logit
    );
}

}  // namespace

int main() {
    TestRunner runner("cpu_reference_test");
    test_uniform_rows(runner);
    test_shift_stability(runner);
    test_single_column_loss_is_zero(runner);
    test_ignored_rows_change_the_mean(runner);
    test_zero_and_subnormal_logits_are_accepted(runner);
    test_invalid_inputs(runner);
    test_no_valid_rows(runner);
    test_non_finite_logits(runner);
    return runner.finish();
}
