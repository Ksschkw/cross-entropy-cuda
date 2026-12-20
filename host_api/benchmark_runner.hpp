#pragma once

#include "host_api/benchmark_options.hpp"
#include "host_api/benchmark_report.hpp"

namespace cross_entropy {

// Runs the end-to-end forward cross-entropy benchmark on CUDA device 0 using
// validated options: generates deterministic inputs, validates boundaries,
// optionally verifies against the double-precision CPU oracle before timing,
// runs warmup and CUDA-event-timed trial batches on an explicit stream, and
// returns the populated BenchmarkResult.
BenchmarkResult run_benchmark(const BenchmarkOptions& options);

}  // namespace cross_entropy
