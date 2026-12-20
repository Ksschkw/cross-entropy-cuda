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

Compiler: GCC 13.3.0, C++17, warnings as errors. Result: 7 of 7 CTest tests
pass (five CPU suites plus the architecture and hygiene checks).

    [OK] cpu_reference_test: 27 checks passed
    [OK] errors_test: 11 checks passed
    [OK] kernel_variant_test: 10 checks passed
    [OK] cli_test: 106 checks passed
    [OK] benchmark_input_test: 193 checks passed

The same suites pass under ASan and UBSan with
`-DCROSS_ENTROPY_CPU_SANITIZERS=ON`; CTest reports 7 of 7 passing.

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

## Input generation and validation mutation results

| Mutation | Suite | Result |
| --- | --- | --- |
| Ignore the seed when constructing SplitMix64 | benchmark_input_test | fails: golden label expected [0] got [3] |
| Change the generated logit upper bound from 4.0 to 5.0 | benchmark_input_test | fails: logit < 4.0f is false |
| Make ignored_rows an inclusive off-by-one bound | benchmark_input_test | fails: golden label expected [0] got [-100] |
| Shift the generated label sequence by one | benchmark_input_test | fails: golden label expected [0] got [1] |
| Stop remapping labels that collide with an in-range ignore_index | benchmark_input_test | fails: valid-row label expected [0] got [1] |
| Remove the finite-logit validation | benchmark_input_test | fails: validate_benchmark_input must throw is false |
| Remove the label range validation | benchmark_input_test | fails: validate_benchmark_input must throw is false |
| Remove the zero-valid-rows validation | benchmark_input_test | fails: validate_benchmark_input must throw is false |
| Remove the logits-size validation | benchmark_input_test | fails: validate_benchmark_input must throw is false |
| Change the labels-size error code | benchmark_input_test | fails: expected error code [2] got [7] |
| Count ignored labels as valid | benchmark_input_test | fails: count_valid_rows expected [2] got [4] |
| Remove the ignored-rows upper bound in option validation | benchmark_input_test | fails: generate_benchmark_input must throw is false |
| Reject negative zero in validation | benchmark_input_test | fails: uncaught CrossEntropyError, non-zero exit |

A preliminary "count all labels" mutation failed to compile under `-Werror`
(unused variable and a tautological comparison); it was replaced by the
ignore_index + 1 mutation above and re-run.

## Coverage limitation

The GPU kernels, CUDA launch wrappers, benchmark timing, and compute-sanitizer
checks do not exist yet. Their tests and break evidence are required before any
GPU result is reported.
