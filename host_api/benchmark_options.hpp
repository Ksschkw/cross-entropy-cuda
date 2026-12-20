#pragma once

#include <cstdint>
#include <string>

#include "dispatch/kernel_variant.hpp"

namespace cross_entropy {

inline constexpr std::int64_t max_row_count = 1048576;
inline constexpr std::int64_t max_column_count = 67108864;
inline constexpr std::int64_t max_logit_count = 1073741824;
inline constexpr std::int64_t max_warmup_iterations = 1000;
inline constexpr std::int64_t max_measured_iterations = 10000;
inline constexpr std::int64_t max_trial_count = 100;

inline constexpr std::int64_t default_row_count = 1024;
inline constexpr std::int64_t default_column_count = 32000;
inline constexpr std::uint64_t default_seed = 1234;
inline constexpr std::int64_t default_warmup_iterations = 5;
inline constexpr std::int64_t default_measured_iterations = 20;
inline constexpr std::int64_t default_trial_count = 3;
inline constexpr std::int32_t default_ignore_index = -100;

struct BenchmarkOptions {
    KernelVariant kernel = KernelVariant::block_online;
    std::int64_t row_count = default_row_count;
    std::int64_t column_count = default_column_count;
    std::uint64_t seed = default_seed;
    std::int64_t warmup_iterations = default_warmup_iterations;
    std::int64_t measured_iterations = default_measured_iterations;
    std::int64_t trial_count = default_trial_count;
    std::int64_t ignored_rows = 0;
    std::int32_t ignore_index = default_ignore_index;
    bool verify_enabled = true;
    std::string csv_path;
};

}  // namespace cross_entropy
