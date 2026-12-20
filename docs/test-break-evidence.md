# Test Break Evidence

Date: 2026-12-20
Scope: CPU-only foundation and CLI parser tests. GPU tests have not been
written yet.
Rule: a test is only accepted after it fails when the production code is
deliberately broken. Mutations were applied to a temporary copy of the
repository; the working tree was not modified.

## Unmutated baseline

Configured with:

    cmake -S . -B build/cmake-cpu -DCROSS_ENTROPY_ENABLE_CUDA=OFF
    cmake --build build/cmake-cpu -j
    ctest --test-dir build/cmake-cpu --output-on-failure

Compiler: GCC 13.3.0, C++17, warnings as errors. Result: 6 of 6 CTest tests
pass (four CPU suites plus the architecture and hygiene checks).

    [OK] cpu_reference_test: 27 checks passed
    [OK] errors_test: 11 checks passed
    [OK] kernel_variant_test: 10 checks passed
    [OK] cli_test: 106 checks passed

The same suites pass under ASan and UBSan with
`-DCROSS_ENTROPY_CPU_SANITIZERS=ON`; CTest reports 6 of 6 passing.

## Mutation results

Each row was compiled and run as a separate temporary copy. The failure shown
is the first reported failure or the process termination caused by the mutated
code.

| Mutation | Suite | Result |
| --- | --- | --- |
| Remove the finite-logit check (`if (false)`) | cpu_reference_test | fails: "compute_cpu_reference({nan_value, 0.0f}, ...) did not throw" |
| Make an ignored label fall through to label validation | cpu_reference_test | fails: uncaught CrossEntropyError, non-zero exit |
| Remove the zero-valid-rows check | cpu_reference_test | fails: "compute_cpu_reference(logits, labels, 2, 2, -100) did not throw" |
| Change the input-validation error code | cpu_reference_test | fails: expected code [2] got [6] |
| Remove max subtraction from the exponential | cpu_reference_test | fails: expected [1.09861] got [1.34861] |
| Reject non-positive finite logits | cpu_reference_test | fails: uncaught CrossEntropyError, non-zero exit |
| Replace the target logit with zero | cpu_reference_test | fails: expected [1.09861] got [1.34861] |
| Return exit code 0 for every error | errors_test | fails: expected [2] got [0] |
| Drop the context from the error message | errors_test | fails: message no longer contains "row_count must be positive, got 0" |
| Rename block_online in the kernel name function | kernel_variant_test | fails: expected [block_online] got [online] |
| Accept the uppercase "Naive" kernel name | kernel_variant_test | fails: parse_kernel_variant("Naive") must not have a value |
| Change the default kernel to block_two_pass | cli_test | fails: expected kernel [2] got [1] |
| Change the default verify mode to off | cli_test | fails: options.verify_enabled is false |
| Remove the logit-count product check | cli_test | fails: parse_benchmark_options must throw is false |
| Remove the ignored-rows upper bound | cli_test | fails: parse_benchmark_options must throw is false |
| Allow row_count zero in the numeric parser | cli_test | fails: error context no longer names --rows; the later ignored-rows error is reported |
| Allow an empty CSV path | cli_test | fails: parse_benchmark_options must throw is false |
| Throw invalid_argument for an unsupported kernel | cli_test | fails: expected error code [6] got [2] |
| Allow ignore_index outside int32 range | cli_test | fails: parse_benchmark_options must throw is false |

Two preliminary mutations were discarded because they failed to compile under
`-Werror` (an unused variable and an unused parameter). They are not counted as
test evidence. The corresponding tests were re-run with compile-clean mutations
that changed behavior.

## Coverage limitation

The GPU kernels, CUDA launch wrappers, benchmark timing, and compute-sanitizer
checks do not exist yet. Their tests and break evidence are required before any
GPU result is reported.
