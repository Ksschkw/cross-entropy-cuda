#pragma once

#include <cstdint>
#include <vector>

#include "host_api/benchmark_options.hpp"

namespace cross_entropy {

struct BenchmarkInput {
    std::vector<float> logits;
    std::vector<std::int32_t> labels;
};

// Generates deterministic finite logits in [-4, 4) and valid labels for the
// supplied options. The first ignored_rows labels equal ignore_index. Every
// other label is in [0, column_count) and, when possible, differs from an
// in-range ignore_index.
BenchmarkInput generate_benchmark_input(const BenchmarkOptions& options);

// Counts labels that are not equal to ignore_index. A label equal to
// ignore_index is skipped; this function does not validate the range.
std::int64_t count_valid_rows(
    const std::vector<std::int32_t>& labels,
    std::int32_t ignore_index
);

// Validates shapes, dimensions, labels and finiteness before upload and
// returns the number of valid rows. Throws CrossEntropyError with an operation
// and context on failure. This function does not allocate device memory.
std::int64_t validate_benchmark_input(
    const BenchmarkInput& input,
    const BenchmarkOptions& options
);

}  // namespace cross_entropy
