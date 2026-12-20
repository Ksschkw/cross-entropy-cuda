#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace cross_entropy {

enum class ErrorCode : std::int32_t {
    invalid_argument = 2,
    cuda_error = 3,
    verification_mismatch = 4,
    no_valid_rows = 5,
    unsupported_kernel = 6,
    non_finite_logit = 7,
};

class CrossEntropyError : public std::runtime_error {
public:
    CrossEntropyError(ErrorCode code, std::string operation, std::string context);

    ErrorCode code() const noexcept;
    const std::string& operation() const noexcept;
    const std::string& context() const noexcept;

private:
    ErrorCode code_;
    std::string operation_;
    std::string context_;
};

int exit_code_for(ErrorCode code) noexcept;

}  // namespace cross_entropy
