#include "host_api/cli.hpp"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>

#include "driver/errors.hpp"
#include "dispatch/kernel_variant.hpp"

namespace cross_entropy {

namespace {

constexpr std::string_view cli_operation = "parse_benchmark_options";

[[noreturn]] void fail_invalid(const std::string& context) {
    throw CrossEntropyError(
        ErrorCode::invalid_argument,
        std::string(cli_operation),
        context
    );
}

[[noreturn]] void fail_unsupported_kernel(const std::string& context) {
    throw CrossEntropyError(
        ErrorCode::unsupported_kernel,
        std::string(cli_operation),
        context
    );
}

std::int64_t parse_int64(
    std::string_view text,
    std::string_view option,
    std::int64_t minimum,
    std::int64_t maximum
) {
    std::int64_t value = 0;
    const char* const begin = text.data();
    const char* const end = text.data() + text.size();
    const auto result = std::from_chars(begin, end, value);
    if (result.ec != std::errc{} || result.ptr != end) {
        std::ostringstream context;
        context << option << " must be an integer in [" << minimum << ", "
                << maximum << "], got '" << text << "'";
        fail_invalid(context.str());
    }
    if (value < minimum || value > maximum) {
        std::ostringstream context;
        context << option << " must be in [" << minimum << ", " << maximum
                << "], got " << value;
        fail_invalid(context.str());
    }
    return value;
}

std::uint64_t parse_uint64(std::string_view text, std::string_view option) {
    std::uint64_t value = 0;
    const char* const begin = text.data();
    const char* const end = text.data() + text.size();
    const auto result = std::from_chars(begin, end, value);
    if (result.ec != std::errc{} || result.ptr != end) {
        std::ostringstream context;
        context << option
                << " must be an unsigned 64-bit decimal integer, got '"
                << text << "'";
        fail_invalid(context.str());
    }
    return value;
}

std::string required_value(
    const std::vector<std::string>& arguments,
    std::size_t& index,
    std::string_view option
) {
    if (index + 1 >= arguments.size()) {
        fail_invalid(std::string(option) + " is missing its value");
    }
    if (arguments[index + 1].rfind("--", 0) == 0) {
        fail_invalid(std::string(option) + " is missing its value");
    }
    ++index;
    return arguments[index];
}

}  // namespace

BenchmarkOptions parse_benchmark_options(
    const std::vector<std::string>& arguments
) {
    BenchmarkOptions options;

    for (std::size_t index = 0; index < arguments.size(); ++index) {
        const std::string& argument = arguments[index];
        if (argument == "--kernel") {
            const std::string value = required_value(arguments, index, argument);
            const auto parsed = parse_kernel_variant(value);
            if (!parsed.has_value()) {
                fail_unsupported_kernel(
                    "--kernel must be one of naive, block_two_pass, "
                    "block_online; got '"
                    + value + "'"
                );
            }
            options.kernel = *parsed;
        } else if (argument == "--rows") {
            const std::string value = required_value(arguments, index, argument);
            options.row_count = parse_int64(
                value,
                argument,
                1,
                max_row_count
            );
        } else if (argument == "--cols") {
            const std::string value = required_value(arguments, index, argument);
            options.column_count = parse_int64(
                value,
                argument,
                1,
                max_column_count
            );
        } else if (argument == "--seed") {
            const std::string value = required_value(arguments, index, argument);
            options.seed = parse_uint64(value, argument);
        } else if (argument == "--warmup") {
            const std::string value = required_value(arguments, index, argument);
            options.warmup_iterations = parse_int64(
                value,
                argument,
                0,
                max_warmup_iterations
            );
        } else if (argument == "--iters") {
            const std::string value = required_value(arguments, index, argument);
            options.measured_iterations = parse_int64(
                value,
                argument,
                1,
                max_measured_iterations
            );
        } else if (argument == "--trials") {
            const std::string value = required_value(arguments, index, argument);
            options.trial_count = parse_int64(
                value,
                argument,
                1,
                max_trial_count
            );
        } else if (argument == "--ignored-rows") {
            const std::string value = required_value(arguments, index, argument);
            options.ignored_rows = parse_int64(
                value,
                argument,
                0,
                std::numeric_limits<std::int64_t>::max()
            );
        } else if (argument == "--ignore-index") {
            const std::string value = required_value(arguments, index, argument);
            const std::int64_t parsed = parse_int64(
                value,
                argument,
                std::numeric_limits<std::int32_t>::min(),
                std::numeric_limits<std::int32_t>::max()
            );
            options.ignore_index = static_cast<std::int32_t>(parsed);
        } else if (argument == "--verify") {
            options.verify_enabled = true;
        } else if (argument == "--no-verify") {
            options.verify_enabled = false;
        } else if (argument == "--csv") {
            const std::string value = required_value(arguments, index, argument);
            if (value.empty()) {
                fail_invalid("--csv path must not be empty");
            }
            options.csv_path = value;
        } else if (argument.rfind("--", 0) == 0) {
            fail_invalid("unknown option '" + argument + "'");
        } else {
            fail_invalid("unexpected argument '" + argument + "'");
        }
    }

    if (options.row_count > max_logit_count / options.column_count) {
        std::ostringstream context;
        context << "row_count * column_count must not exceed "
                << max_logit_count << " logits; rows=" << options.row_count
                << ", cols=" << options.column_count;
        fail_invalid(context.str());
    }
    if (options.ignored_rows < 0 || options.ignored_rows >= options.row_count) {
        std::ostringstream context;
        context << "--ignored-rows must be in [0, rows - 1]; rows="
                << options.row_count << ", got " << options.ignored_rows;
        fail_invalid(context.str());
    }

    return options;
}

}  // namespace cross_entropy
