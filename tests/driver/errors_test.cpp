#include <string>

#include "driver/errors.hpp"
#include "tests/support/test_harness.hpp"

namespace {

using cross_entropy::CrossEntropyError;
using cross_entropy::ErrorCode;
using cross_entropy::exit_code_for;
using cross_entropy::test::TestRunner;

void test_exit_code_table(TestRunner& runner) {
    CES_EXPECT_EQ(runner, exit_code_for(ErrorCode::invalid_argument), 2);
    CES_EXPECT_EQ(runner, exit_code_for(ErrorCode::cuda_error), 3);
    CES_EXPECT_EQ(runner, exit_code_for(ErrorCode::verification_mismatch), 4);
    CES_EXPECT_EQ(runner, exit_code_for(ErrorCode::no_valid_rows), 5);
    CES_EXPECT_EQ(runner, exit_code_for(ErrorCode::unsupported_kernel), 6);
    CES_EXPECT_EQ(runner, exit_code_for(ErrorCode::non_finite_logit), 7);
}

void test_error_fields(TestRunner& runner) {
    const CrossEntropyError error(
        ErrorCode::invalid_argument,
        "parse_benchmark_options",
        "row_count must be positive, got 0"
    );
    CES_EXPECT_EQ(
        runner,
        static_cast<int>(error.code()),
        static_cast<int>(ErrorCode::invalid_argument)
    );
    CES_EXPECT_EQ(
        runner,
        error.operation(),
        std::string("parse_benchmark_options")
    );
    CES_EXPECT_EQ(
        runner,
        error.context(),
        std::string("row_count must be positive, got 0")
    );
    CES_EXPECT_TRUE(
        runner,
        std::string(error.what()).find("parse_benchmark_options") != std::string::npos
    );
    CES_EXPECT_TRUE(
        runner,
        std::string(error.what()).find("row_count must be positive, got 0")
            != std::string::npos
    );
}

}  // namespace

int main() {
    TestRunner runner("errors_test");
    test_exit_code_table(runner);
    test_error_fields(runner);
    return runner.finish();
}
