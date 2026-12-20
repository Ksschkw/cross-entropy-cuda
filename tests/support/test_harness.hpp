#pragma once

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "driver/errors.hpp"

namespace cross_entropy::test {

class TestRunner {
public:
    explicit TestRunner(std::string_view suite_name)
        : suite_name_(suite_name) {}

    template <typename T, typename U>
    void expect_equal(
        const T& actual,
        const U& expected,
        std::string_view expression,
        const char* file,
        int line
    ) {
        ++check_count_;
        if (actual == expected) {
            return;
        }
        std::ostringstream message;
        message << expression << " expected [" << expected << "] got ["
                << actual << "]";
        report_failure(file, line, message.str());
    }

    void expect_true(
        bool condition,
        std::string_view expression,
        const char* file,
        int line
    ) {
        ++check_count_;
        if (!condition) {
            report_failure(file, line, std::string(expression) + " is false");
        }
    }

    void expect_near(
        double actual,
        double expected,
        double tolerance,
        std::string_view tolerance_reason,
        std::string_view expression,
        const char* file,
        int line
    ) {
        ++check_count_;
        if (std::isfinite(actual) && std::isfinite(expected)
            && std::abs(actual - expected) <= tolerance) {
            return;
        }
        std::ostringstream message;
        message << expression << " expected [" << expected << "] got ["
                << actual << "] tolerance [" << tolerance << "] reason ["
                << tolerance_reason << "]";
        report_failure(file, line, message.str());
    }

    template <typename Callable>
    void expect_error_code(
        Callable&& callable,
        ErrorCode expected_code,
        std::string_view expression,
        const char* file,
        int line
    ) {
        ++check_count_;
        try {
            callable();
        } catch (const CrossEntropyError& error) {
            if (error.code() == expected_code) {
                return;
            }
            std::ostringstream message;
            message << expression << " expected error code ["
                    << static_cast<int>(expected_code) << "] got ["
                    << static_cast<int>(error.code()) << "] operation ["
                    << error.operation() << "] context [" << error.context()
                    << "]";
            report_failure(file, line, message.str());
            return;
        } catch (const std::exception& error) {
            report_failure(
                file,
                line,
                std::string(expression) + " threw non-CrossEntropyError: "
                    + error.what()
            );
            return;
        }
        report_failure(
            file,
            line,
            std::string(expression) + " did not throw"
        );
    }

    int finish() const {
        if (failure_count_ == 0) {
            std::printf(
                "[OK] %s: %d checks passed\n",
                suite_name_.c_str(),
                check_count_
            );
            return 0;
        }
        std::printf(
            "[FAIL] %s: %d of %d checks failed\n",
            suite_name_.c_str(),
            failure_count_,
            check_count_
        );
        return 1;
    }

private:
    void report_failure(const char* file, int line, const std::string& message) {
        ++failure_count_;
        std::printf("[FAIL] %s:%d: %s\n", file, line, message.c_str());
    }

    std::string suite_name_;
    int check_count_ = 0;
    int failure_count_ = 0;
};

}  // namespace cross_entropy::test

#define CES_EXPECT_TRUE(runner, condition) \
    (runner).expect_true((condition), #condition, __FILE__, __LINE__)

#define CES_EXPECT_EQ(runner, actual, expected) \
    (runner).expect_equal((actual), (expected), #actual, __FILE__, __LINE__)

#define CES_EXPECT_NEAR(runner, actual, expected, tolerance, reason) \
    (runner).expect_near( \
        (actual), (expected), (tolerance), (reason), #actual, __FILE__, __LINE__ \
    )

#define CES_EXPECT_ERROR(runner, expression, code) \
    (runner).expect_error_code( \
        [&]() { (void)(expression); }, (code), #expression, __FILE__, __LINE__ \
    )
