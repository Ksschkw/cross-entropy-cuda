#pragma once

#include <string>
#include <vector>

#include "host_api/benchmark_options.hpp"

namespace cross_entropy {

// Parses and validates argv[1..] style arguments. Throws CrossEntropyError with
// an operation and a context naming the offending option on invalid input.
BenchmarkOptions parse_benchmark_options(
    const std::vector<std::string>& arguments
);

}  // namespace cross_entropy
