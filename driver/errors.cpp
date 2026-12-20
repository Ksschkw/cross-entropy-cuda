#include "driver/errors.hpp"

#include <utility>

namespace cross_entropy {

namespace {

std::string format_message(
    const std::string& operation,
    const std::string& context
) {
    return operation + ": " + context;
}

}  // namespace

CrossEntropyError::CrossEntropyError(
    ErrorCode code,
    std::string operation,
    std::string context
)
    : std::runtime_error(format_message(operation, context)),
      code_(code),
      operation_(std::move(operation)),
      context_(std::move(context)) {}

ErrorCode CrossEntropyError::code() const noexcept {
    return code_;
}

const std::string& CrossEntropyError::operation() const noexcept {
    return operation_;
}

const std::string& CrossEntropyError::context() const noexcept {
    return context_;
}

int exit_code_for(ErrorCode code) noexcept {
    return static_cast<int>(code);
}

}  // namespace cross_entropy
