#include "tests/reference/cpu_reference.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>

#include "driver/errors.hpp"

namespace cross_entropy::test {

namespace {

constexpr std::string_view reference_operation = "compute_cpu_reference";

CrossEntropyError invalid_shape(const std::string& context) {
    return CrossEntropyError(
        ErrorCode::invalid_argument,
        std::string(reference_operation),
        context
    );
}

std::size_t checked_logit_count(
    std::int64_t row_count,
    std::int64_t column_count
) {
    if (row_count <= 0) {
        std::ostringstream context;
        context << "row_count must be positive, got " << row_count;
        throw invalid_shape(context.str());
    }
    if (column_count <= 0) {
        std::ostringstream context;
        context << "column_count must be positive, got " << column_count;
        throw invalid_shape(context.str());
    }
    const auto row_elements = static_cast<std::uint64_t>(row_count);
    const auto column_elements = static_cast<std::uint64_t>(column_count);
    if (row_elements
        > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())
            / column_elements) {
        throw invalid_shape("row_count * column_count overflows size_t");
    }
    return static_cast<std::size_t>(row_elements * column_elements);
}

}  // namespace

CpuReferenceResult compute_cpu_reference(
    const std::vector<float>& logits,
    const std::vector<std::int32_t>& labels,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
) {
    const std::size_t logit_count =
        checked_logit_count(row_count, column_count);
    if (logits.size() != logit_count) {
        std::ostringstream context;
        context << "logits size must be " << logit_count << ", got "
                << logits.size();
        throw invalid_shape(context.str());
    }
    if (labels.size() != static_cast<std::size_t>(row_count)) {
        std::ostringstream context;
        context << "labels size must be " << row_count << ", got "
                << labels.size();
        throw invalid_shape(context.str());
    }

    for (std::size_t index = 0; index < logits.size(); ++index) {
        if (!std::isfinite(logits[index])) {
            const auto row = index / static_cast<std::size_t>(column_count);
            const auto column =
                index % static_cast<std::size_t>(column_count);
            std::ostringstream context;
            context << "logit at row " << row << ", column " << column
                    << " is not finite";
            throw CrossEntropyError(
                ErrorCode::non_finite_logit,
                std::string(reference_operation),
                context.str()
            );
        }
    }

    CpuReferenceResult result;
    result.row_losses.assign(static_cast<std::size_t>(row_count), 0.0);
    double valid_loss_sum = 0.0;

    for (std::int64_t row = 0; row < row_count; ++row) {
        const std::int32_t label = labels[static_cast<std::size_t>(row)];
        if (label == ignore_index) {
            continue;
        }
        if (label < 0 || label >= column_count) {
            std::ostringstream context;
            context << "label at row " << row << " must be in [0, "
                    << column_count << ") or equal ignore_index "
                    << ignore_index << ", got " << label;
            throw invalid_shape(context.str());
        }

        const std::size_t row_offset =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(column_count);
        double maximum = -std::numeric_limits<double>::infinity();
        for (std::int64_t column = 0; column < column_count; ++column) {
            const double value =
                static_cast<double>(logits[row_offset + static_cast<std::size_t>(column)]);
            if (value > maximum) {
                maximum = value;
            }
        }

        double exponential_sum = 0.0;
        for (std::int64_t column = 0; column < column_count; ++column) {
            const double value =
                static_cast<double>(logits[row_offset + static_cast<std::size_t>(column)]);
            exponential_sum += std::exp(value - maximum);
        }
        const double target_logit = static_cast<double>(
            logits[row_offset + static_cast<std::size_t>(label)]
        );
        const double row_loss =
            maximum + std::log(exponential_sum) - target_logit;
        result.row_losses[static_cast<std::size_t>(row)] = row_loss;
        valid_loss_sum += row_loss;
        ++result.valid_row_count;
    }

    if (result.valid_row_count == 0) {
        throw CrossEntropyError(
            ErrorCode::no_valid_rows,
            std::string(reference_operation),
            "all rows have labels equal to ignore_index"
        );
    }
    result.mean_loss =
        valid_loss_sum / static_cast<double>(result.valid_row_count);
    return result;
}

}  // namespace cross_entropy::test
