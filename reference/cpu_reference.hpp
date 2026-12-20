#pragma once

#include <cstdint>
#include <vector>

namespace cross_entropy {

struct CpuReferenceResult {
    std::vector<double> row_losses;
    double mean_loss = 0.0;
    std::int64_t valid_row_count = 0;
};

// Double-precision CPU oracle for the fused softmax cross-entropy definition.
// Validates shapes, labels and finiteness, computes each valid row in double
// precision, and throws CrossEntropyError on an invalid input or zero valid
// rows.
CpuReferenceResult compute_cpu_reference(
    const std::vector<float>& logits,
    const std::vector<std::int32_t>& labels,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
);

}  // namespace cross_entropy
