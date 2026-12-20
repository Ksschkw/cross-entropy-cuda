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

## GPU vertical-slice baseline (Task 001)

Date: 2026-12-20
Provider: Kaggle free GPU (`okaforkosisochukwujp/ces-task-001-v1`, version 2,
private script kernel)
Device: GPU 0, `Tesla T4`, compute capability `7.5` (`sm_75`), driver
`580.178.04`, CUDA runtime `13000`, CUDA toolkit `13.0, V13.0.88`
Remote toolchain: CMake `3.31.10`, GCC `13.3.0`, `compute-sanitizer 2025.3.1.0`
Source snapshot SHA-256:
`020046d5ee4f62c98787c83b8c4f8872565bbdd2ba091f37d1891e005ca7a595`

Build and test commands (inside `/tmp/ces_task001_remote`):

    /usr/local/bin/cmake -S /tmp/ces_task001_remote/src -B /tmp/ces_task001_remote/build-release-sm75 -DCMAKE_BUILD_TYPE=Release -DCROSS_ENTROPY_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
    /usr/local/bin/cmake --build /tmp/ces_task001_remote/build-release-sm75 -j
    /usr/local/bin/ctest --test-dir /tmp/ces_task001_remote/build-release-sm75 --output-on-failure

Result: 11 of 11 CTest tests passed (0 warnings, 0 errors):

    [OK] cuda_support_test: 98 checks passed
    [OK] device_buffer_test: 1081 checks passed
    [OK] forward_kernels_test: 280 checks passed
    [OK] dispatch_test: 879 checks passed

Sanitizers:

    /usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode=1 /tmp/ces_task001_remote/build-release-sm75/forward_kernels_test
    # exit 0: ERROR SUMMARY: 0 errors

    /usr/local/cuda/bin/compute-sanitizer --tool racecheck --error-exitcode=1 /tmp/ces_task001_remote/build-release-sm75/forward_kernels_test
    # exit 0: RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)

## GPU mutation results (Task 001)

Each mutation was applied inside the isolated remote copy at
`/tmp/ces_task001_remote/src`, rebuilt incrementally in Release mode for
`sm_75`, executed directly on Tesla T4 device 0, and restored from original
bytes. The final restored source tree SHA-256 matched the unmutated extraction
(`source_restored_verified: True`), and a final unmutated `ctest` run passed
11 of 11 tests.

| Mutation | File | Command | Exit | First failure lines |
| --- | --- | --- | --- | --- |
| Drop caller context in `build_cuda_error_context` | `driver/cuda_support.cu` | `/tmp/ces_task001_remote/build-release-sm75/cuda_support_test` | 1 | `[FAIL] /tmp/ces_task001_remote/src/tests/driver/cuda_support_test.cu:53: error.context().find("synthetic_context_value=99") != std::string::npos is false` / `[FAIL] cuda_support_test: 1 of 98 checks failed` |
| Drop `size_bytes` in `DeviceBuffer::allocate` OOM context | `memory/device_buffer.hpp` | `/tmp/ces_task001_remote/build-release-sm75/device_buffer_test` | 1 | `[FAIL] /tmp/ces_task001_remote/src/tests/memory/device_buffer_test.cu:193: error.context().find(expected_bytes) != std::string::npos is false` / `[FAIL] device_buffer_test: 1 of 1081 checks failed` |
| Replace `target_logit` with `0.0f` in `finalize_loss` | `kernels/forward_kernels.cu` | `/tmp/ces_task001_remote/build-release-sm75/forward_kernels_test` | 1 | `[FAIL] /tmp/ces_task001_remote/src/tests/kernels/forward_kernels_test.cu:209: static_cast<double>(actual) expected [0] got [2.53153] tolerance [3.02656e-06] reason [docs/numerical-analysis.md combined_allowance]` / `[FAIL] forward_kernels_test: 141 of 280 checks failed` |
| Write `1.0f` instead of `0.0f` for ignored rows in `block_online_forward_kernel` | `kernels/forward_kernels.cu` | `/tmp/ces_task001_remote/build-release-sm75/forward_kernels_test` | 1 | `[FAIL] /tmp/ces_task001_remote/src/tests/kernels/forward_kernels_test.cu:195: actual expected [0] got [1]` / `[FAIL] forward_kernels_test: 16 of 280 checks failed` |
| Remove `- row_maximum` in `block_two_pass_forward_kernel` exponential sum | `kernels/forward_kernels.cu` | `/tmp/ces_task001_remote/build-release-sm75/forward_kernels_test` | 1 | `[FAIL] /tmp/ces_task001_remote/src/tests/kernels/forward_kernels_test.cu:209: static_cast<double>(actual) expected [0] got [2.53153] tolerance [3.98023e-06] reason [docs/numerical-analysis.md combined_allowance]` / `[FAIL] forward_kernels_test: 47 of 280 checks failed` |
| Route `KernelVariant::naive` to `launch_block_online_forward_kernel` in `dispatch_forward` | `dispatch/dispatch.cu` | `/tmp/ces_task001_remote/build-release-sm75/dispatch_test` | 1 | `[FAIL] /tmp/ces_task001_remote/src/tests/dispatch/dispatch_test.cu:245: static_cast<double>(actual_losses[idx]) expected [5.4824] got [-999] tolerance [6.24101e-06] reason [docs/numerical-analysis.md combined_allowance]` / `[FAIL] dispatch_test: 278 of 879 checks failed` |

## Host benchmark runner and CLI baseline (Task 002)

Date: 2026-12-20
Provider: Kaggle free GPU (`okaforkosisochukwujp/ces-task-002-v1`, version 1,
private script kernel)
Device: GPU 0, `Tesla T4`, compute capability `7.5` (`sm_75`), driver
`580.178.04`, CUDA runtime `13000`, CUDA toolkit `13.0, V13.0.88`
Remote toolchain: CMake `3.31.10`, GCC `13.3.0`, `compute-sanitizer 2025.3.1.0`
Source snapshot SHA-256:
`588f9e7580fb71e5dca923bd112e4f8f5f568f50aceb61793eb05fbe5d1cd2ef`

Build and test commands (inside `/tmp/ces_task002_remote`):

    /usr/local/bin/cmake -S /tmp/ces_task002_remote/src -B /tmp/ces_task002_remote/build-release-sm75 -DCMAKE_BUILD_TYPE=Release -DCROSS_ENTROPY_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
    /usr/local/bin/cmake --build /tmp/ces_task002_remote/build-release-sm75 -j
    /usr/local/bin/ctest --test-dir /tmp/ces_task002_remote/build-release-sm75 --output-on-failure

Result: 14 of 14 CTest tests passed (0 warnings, 0 errors):

    [OK] cuda_support_test: 98 checks passed
    [OK] device_buffer_test: 1081 checks passed
    [OK] forward_kernels_test: 280 checks passed
    [OK] dispatch_test: 879 checks passed
    [OK] benchmark_runner_test: 35 checks passed
    [OK] cli_e2e_test: 6 checks passed

Sanitizers on `benchmark_runner_test`:

    /usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode=1 /tmp/ces_task002_remote/build-release-sm75/benchmark_runner_test
    # exit 0: ERROR SUMMARY: 0 errors

    /usr/local/cuda/bin/compute-sanitizer --tool racecheck --error-exitcode=1 /tmp/ces_task002_remote/build-release-sm75/benchmark_runner_test
    # exit 0: RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)

## Host benchmark runner and CLI mutation results (Task 002)

Each mutation was applied inside the isolated remote copy at
`/tmp/ces_task002_remote/src`, rebuilt incrementally in Release mode for
`sm_75`, executed on Tesla T4 device 0, and restored from original bytes.
`source_restored_verified: True`; final unmutated `ctest` passed 14 of 14 tests.

| Mutation | File | Command | Exit | First failure lines |
| --- | --- | --- | --- | --- |
| Return unquoted string in `escape_csv_field` | `host_api/benchmark_report.cpp` | `/tmp/ces_task002_remote/build-release-sm75/benchmark_report_test` | 1 | `[FAIL] /tmp/ces_task002_remote/src/tests/host_api/benchmark_report_test.cpp:71: escape_csv_field("A,B") expected ["A,B"] got [A,B]` / `[FAIL] benchmark_report_test: 4 of 44 checks failed` |
| Replace `sizeof(float)` with `1.0` in `compute_logical_bandwidth_gbps` | `host_api/benchmark_report.cpp` | `/tmp/ces_task002_remote/build-release-sm75/benchmark_report_test` | 1 | `[FAIL] /tmp/ces_task002_remote/src/tests/host_api/benchmark_report_test.cpp:102: gbps expected [262.144] got [65.536] tolerance [1e-09] reason [exact arithmetic formula]` / `[FAIL] benchmark_report_test: 1 of 44 checks failed` |
| Disable row-mismatch throw in `verify_row_losses` | `host_api/benchmark_report.cpp` | `/tmp/ces_task002_remote/build-release-sm75/benchmark_runner_test` | 1 | `[FAIL] /tmp/ces_task002_remote/src/tests/host_api/benchmark_runner_test.cu:202: caught is false` / `[FAIL] benchmark_runner_test: 1 of 33 checks failed` |
| Force `verification_passed = false` in `run_benchmark` | `host_api/benchmark_runner.cu` | `/tmp/ces_task002_remote/build-release-sm75/benchmark_runner_test` | 1 | `[FAIL] /tmp/ces_task002_remote/src/tests/host_api/benchmark_runner_test.cu:69: verified.verification_passed is false` / `[FAIL] benchmark_runner_test: 2 of 35 checks failed` |
| Return exit code 0 on `CrossEntropyError` in `host_api/main.cpp` | `host_api/main.cpp` | `/usr/bin/python3 /tmp/ces_task002_remote/src/tests/host_api/cli_e2e_test.py /tmp/ces_task002_remote/build-release-sm75/cross_entropy_bench` | 1 | `[FAIL] cli_e2e_test: invalid --rows expected exit 2, got 0` |

## Coverage limitation

Vectorized and split-row kernels, backward pass, and PyTorch baselines do not
exist yet. Nsight Compute counters remain blocked on this Kaggle GPU with
`ERR_NVGPUCTRPERM` (`RmProfilingAdminOnly: 1`) and were not run.
`compute-sanitizer` has been run on `forward_kernels_test` (Task 001) and
`benchmark_runner_test` (Task 002), not yet on `cuda_support_test`,
`device_buffer_test`, or `dispatch_test`.
