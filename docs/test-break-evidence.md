# Test Break Evidence

Date: 2026-12-20
Scope: CPU-only foundation tests. GPU tests have not been written yet.
Rule: a test is only accepted after it fails when the production code is
deliberately broken. Mutations were applied to a temporary copy of the
repository; the working tree was not modified.

## Unmutated baseline

Compiled with GCC 13.3.0, C++17, `-O2 -Wall -Wextra -Wpedantic -Werror`.

    [OK] cpu_reference_test: 27 checks passed
    [OK] errors_test: 11 checks passed
    [OK] kernel_variant_test: 10 checks passed

The same three suites pass under ASan and UBSan with
`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`.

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

Two preliminary mutations were discarded because they failed to compile under
`-Werror` (an unused variable and an unused parameter). They are not counted as
test evidence. The corresponding tests were re-run with compile-clean mutations
that changed behavior.

## Coverage limitation

The GPU kernels, CUDA launch wrappers, benchmark timing, and compute-sanitizer
checks do not exist yet. Their tests and break evidence are required before any
GPU result is reported.
