#include "host_api/benchmark_input.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>

#include "driver/errors.hpp"

namespace cross_entropy {

namespace {

constexpr float logit_minimum = -4.0f;
constexpr float logit_maximum = 4.0f;
constexpr float unit_interval_denominator = 16777216.0f;
constexpr std::uint64_t splitmix_increment = 0x9E3779B97F4A7C15ULL;
constexpr std::uint64_t splitmix_multiplier_one = 0xBF58476D1CE4E5B9ULL;
constexpr std::uint64_t splitmix_multiplier_two = 0x94D049BB133111EBULL;
constexpr int splitmix_first_shift = 30;
constexpr int splitmix_second_shift = 27;
constexpr int splitmix_third_shift = 31;
constexpr int uniform_mantissa_shift = 40;

class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t seed)
        : state_(seed) {}

    std::uint64_t next_u64() noexcept {
        state_ += splitmix_increment;
        std::uint64_t value = state_;
        value = (value ^ (value >> splitmix_first_shift))
            * splitmix_multiplier_one;
        value = (value ^ (value >> splitmix_second_shift))
            * splitmix_multiplier_two;
        return value ^ (value >> splitmix_third_shift);
    }

    float next_logit() noexcept {
        const std::uint64_t bits = next_u64();
        const auto mantissa = static_cast<std::uint32_t>(
            bits >> uniform_mantissa_shift
        );
        const float unit_interval =
            static_cast<float>(mantissa) / unit_interval_denominator;
        return logit_minimum
            + (logit_maximum - logit_minimum) * unit_interval;
    }

private:
    std::uint64_t state_;
};

std::size_t checked_logit_count(
    std::int64_t row_count,
    std::int64_t column_count,
    std::string_view operation
) {
    if (row_count < 1 || row_count > max_row_count) {
        std::ostringstream context;
        context << "row_count must be in [1, " << max_row_count << "], got "
                << row_count;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            std::string(operation),
            context.str()
        );
    }
    if (column_count < 1 || column_count > max_column_count) {
        std::ostringstream context;
        context << "column_count must be in [1, " << max_column_count
                << "], got " << column_count;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            std::string(operation),
            context.str()
        );
    }
    if (row_count > max_logit_count / column_count) {
        std::ostringstream context;
        context << "row_count * column_count must not exceed "
                << max_logit_count << " logits; rows=" << row_count
                << ", cols=" << column_count;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            std::string(operation),
            context.str()
        );
    }
    const auto count = static_cast<std::size_t>(row_count)
        * static_cast<std::size_t>(column_count);
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            std::string(operation),
            "logit byte size overflows size_t"
        );
    }
    return count;
}

void check_ignored_rows(
    const BenchmarkOptions& options,
    std::string_view operation
) {
    if (options.ignored_rows < 0 || options.ignored_rows >= options.row_count) {
        std::ostringstream context;
        context << "ignored_rows must be in [0, row_count - 1]; row_count="
                << options.row_count << ", got " << options.ignored_rows;
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            std::string(operation),
            context.str()
        );
    }
}

}  // namespace

std::int64_t count_valid_rows(
    const std::vector<std::int32_t>& labels,
    std::int32_t ignore_index
) {
    std::int64_t valid_count = 0;
    for (const std::int32_t label : labels) {
        if (label != ignore_index) {
            ++valid_count;
        }
    }
    return valid_count;
}

BenchmarkInput generate_benchmark_input(const BenchmarkOptions& options) {
    const std::size_t logit_count = checked_logit_count(
        options.row_count,
        options.column_count,
        "generate_benchmark_input"
    );
    check_ignored_rows(options, "generate_benchmark_input");

    SplitMix64 generator(options.seed);
    BenchmarkInput input;
    input.logits.resize(logit_count);
    input.labels.resize(static_cast<std::size_t>(options.row_count));

    for (float& logit : input.logits) {
        logit = generator.next_logit();
    }

    for (std::int64_t row = 0; row < options.row_count; ++row) {
        const auto raw_label = static_cast<std::int32_t>(
            generator.next_u64()
            % static_cast<std::uint64_t>(options.column_count)
        );
        std::int32_t label = raw_label;
        if (row < options.ignored_rows) {
            label = options.ignore_index;
        } else if (options.ignore_index >= 0
            && options.ignore_index < options.column_count
            && label == options.ignore_index) {
            label = static_cast<std::int32_t>(
                (static_cast<std::int64_t>(label) + 1) % options.column_count
            );
        }
        input.labels[static_cast<std::size_t>(row)] = label;
    }

    return input;
}

std::int64_t validate_benchmark_input(
    const BenchmarkInput& input,
    const BenchmarkOptions& options
) {
    constexpr std::string_view operation = "validate_benchmark_input";
    const std::size_t logit_count = checked_logit_count(
        options.row_count,
        options.column_count,
        operation
    );
    if (input.logits.size() != logit_count) {
        std::ostringstream context;
        context << "logits size must be " << logit_count << ", got "
                << input.logits.size();
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            std::string(operation),
            context.str()
        );
    }
    if (input.labels.size() != static_cast<std::size_t>(options.row_count)) {
        std::ostringstream context;
        context << "labels size must be " << options.row_count << ", got "
                << input.labels.size();
        throw CrossEntropyError(
            ErrorCode::invalid_argument,
            std::string(operation),
            context.str()
        );
    }

    for (std::size_t index = 0; index < input.logits.size(); ++index) {
        if (!std::isfinite(input.logits[index])) {
            const auto row =
                index / static_cast<std::size_t>(options.column_count);
            const auto column =
                index % static_cast<std::size_t>(options.column_count);
            std::ostringstream context;
            context << "logit at row " << row << ", column " << column
                    << " is not finite";
            throw CrossEntropyError(
                ErrorCode::non_finite_logit,
                std::string(operation),
                context.str()
            );
        }
    }

    std::int64_t valid_count = 0;
    for (std::int64_t row = 0; row < options.row_count; ++row) {
        const std::int32_t label =
            input.labels[static_cast<std::size_t>(row)];
        if (label == options.ignore_index) {
            continue;
        }
        if (label < 0 || label >= options.column_count) {
            std::ostringstream context;
            context << "label at row " << row << " must be in [0, "
                    << options.column_count << ") or equal ignore_index "
                    << options.ignore_index << ", got " << label;
            throw CrossEntropyError(
                ErrorCode::invalid_argument,
                std::string(operation),
                context.str()
            );
        }
        ++valid_count;
    }
    if (valid_count == 0) {
        throw CrossEntropyError(
            ErrorCode::no_valid_rows,
            std::string(operation),
            "all rows have labels equal to ignore_index"
        );
    }
    return valid_count;
}

}  // namespace cross_entropy
