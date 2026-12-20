# cross-entropy-cuda

**Fused softmax cross-entropy forward kernels in CUDA, with correctness tests, a numerical contract, and measured optimization steps on a Tesla T4.**

[GitHub repository](https://github.com/Ksschkw/cross-entropy-cuda) |
[Author](https://github.com/Ksschkw)

This is a forward-pass CUDA operator project for the loss used in language-model
training. It computes, per row of logits:

    loss[row] = log(sum_j exp(logits[row, j])) - logits[row, label[row]]

The softmax probabilities are never materialized. Ignored rows (`label ==
ignore_index`) are skipped and write exact `+0.0f`. The operator returns one
float32 loss per row; the host computes the final mean in double precision.

The project is deliberately built as an optimization ladder: each step changes
one scheduling or algorithmic decision, is checked against a double-precision
CPU oracle, and is measured with CUDA events on the same GPU. It is not a fork
and does not vendor another repository's code. PyTorch is not a runtime
dependency.

**Status:** the forward kernel ladder (naive, block two-pass, block online) is
implemented, verified, and Nsight Systems profiled on a Tesla T4. Vectorized
loads, block-size tuning, split-row kernels, the backward pass and a PyTorch
baseline are the next steps.

**Last verified:** 2026-12-20 on a free Kaggle Tesla T4 (sm_75), CUDA 13.0,
driver 580.178.04.

## Headline results

All runs used seed `1234`, warmup 5, measured iterations 20, 3 trials, device 0,
and verification enabled. Timings are kernel-only CUDA-event medians. Input
generation, host validation, device transfer, oracle verification and the host
mean reduction are outside the timed interval.

| Kernel | Shape (rows x cols) | Grid x block | Median (ms) | Min (ms) | Max (ms) | Logical GB/s | Speedup vs naive |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| naive | 1024 x 32000 | 4 x 256 | 8.902859 | 8.901431 | 8.908896 | 14.722 | 1.00x |
| block_two_pass | 1024 x 32000 | 1024 x 256 | 0.970038 | 0.968195 | 0.973210 | 135.120 | 9.18x |
| block_online | 1024 x 32000 | 1024 x 256 | 0.593266 | 0.593174 | 0.612984 | 220.933 | 15.01x |
| naive | 4096 x 32000 | 16 x 256 | 10.356838 | 10.344215 | 12.367033 | 50.622 | 1.00x |
| block_two_pass | 4096 x 32000 | 4096 x 256 | 3.940877 | 3.931242 | 3.956762 | 133.038 | 2.63x |
| block_online | 4096 x 32000 | 4096 x 256 | 3.018035 | 2.970312 | 3.034502 | 173.718 | 3.43x |

Logical GB/s is the minimum one-pass logits byte count divided by median kernel
time. It is not a hardware-counter measurement. A two-pass kernel reads the
logits twice; the table intentionally reports the minimum required bytes, not
the actual DRAM traffic. Nsight Compute counters were not available on this GPU
(see [Profiling limitation](#profiling-limitation)).

Verification passed for all six rows. The largest valid-row absolute errors
were:

| Shape | naive | block_two_pass | block_online |
| --- | ---: | ---: | ---: |
| 1024 x 32000 | 1.038e-05 | 1.197e-06 | 1.197e-06 |
| 4096 x 32000 | 1.038e-05 | 1.465e-06 | 1.469e-06 |

These compare against the allowances in
[docs/numerical-analysis.md](docs/numerical-analysis.md). The full CSVs and
per-run values are in [results/benchmarks/](results/benchmarks/).

## What is being optimized

The target is a memory-bound row reduction with a numerically stable
log-sum-exp. Softmax cross-entropy matters because the vocabulary dimension is
large (32,000 to 128,000+ in language models) and the output loss is a single
scalar per row.

### 0. Naive

One thread owns a full row and walks its columns serially. It reads each logit
once, but adjacent threads in a warp read addresses `column_count` floats
apart, so the access pattern is not coalesced. At 1024 rows the whole kernel
launches only four 256-thread blocks.

### 1. Block two-pass

One 256-thread block owns a row. The first pass finds the row maximum; the
second pass sums `exp(logit - maximum)`. Reads are coalesced and parallel across
the row. The cost is a second read of the logits and two block-wide
reductions.

### 2. Block online

One 256-thread block owns a row, but each thread maintains an online
`(maximum, sum_exp)` state. Warps merge state with shuffle instructions and
thread 0 merges the per-warp states in fixed order. The logits are read once,
with extra exponential work to absorb a new maximum into the running sum.

The measured effect of changing from naive to the two-pass schedule is 9.18x
at 1024 rows and 2.63x at 4096 rows. Switching from two-pass to online adds
1.64x and 1.31x respectively. The step-by-step reasoning, including what did
not change, is in [docs/optimization-log.md](docs/optimization-log.md).

One result from the initial 3-trial sweep looked lower for `block_online` at
4096 rows (`173.7 GB/s`) than at 1024 rows (`220.9 GB/s`). A controlled
10-trial forward/reverse repeat in [docs/profiling.md](docs/profiling.md)
reversed that ordering (`201.8 GB/s` at 4096 rows vs `185.2-193.3 GB/s` at 1024
rows) while showing discrete ~14-19% trial swings across both shapes. The
underlying cause of those trial swings remains unresolved without intra-run
clock telemetry or hardware counters.

## Correctness and numerical contract

The oracle lives in [reference/cpu_reference.cpp](reference/cpu_reference.cpp).
It computes the same definition in double precision and validates shapes,
labels, finite logits and the presence of at least one valid row.

The host boundary rejects NaN, +Inf and -Inf logits before upload. The kernels
therefore operate on a finite float32 domain. `-0.0` and subnormal finite
values are accepted and tested. Ignored rows must produce exact `+0.0f`, and
the verification path checks that sign bit.

The tolerance is not chosen because a test happens to pass. It is derived from
the float32 reduction depth of each variant:

    u = 2^-24
    absolute_allowance = 2 * u * (serial_terms + reduction_levels + 16) + 1e-6
    combined_allowance = absolute_allowance + 4 * u * abs(reference_loss)

naive has a long serial reduction and therefore a larger allowance; the
256-thread variants have a short per-thread chain plus a tree reduction. The
full reasoning and example values are in
[docs/numerical-analysis.md](docs/numerical-analysis.md).

Evidence gathered on the remote Tesla T4:

- 14/14 CTest tests passed, including 98 CUDA driver checks, 1,081 device
  buffer checks, 280 kernel checks, 879 dispatch checks, 35 runner checks and
  a 6-check CLI end-to-end suite.
- CPU-only CTest: 8/8 passed; ASan/UBSan: 8/8 passed.
- compute-sanitizer memcheck and racecheck: 0 errors and 0 hazards on the
  forward-kernel test and the benchmark-runner test.
- Every new test suite was broken deliberately, observed to fail, restored and
  re-run. The exact failures and source-restoration hash are recorded in
  [docs/test-break-evidence.md](docs/test-break-evidence.md).
- The six benchmark runs used `--verify` and all reported PASS.

The tests cover the driver, device-memory ownership, all three kernels, dispatch
boundaries, deterministic input generation, report formatting, verification
mismatch, the benchmark runner and the CLI. This is strong evidence for the
tested shapes, not a proof for arbitrary inputs.

## Profiling limitation

The free Kaggle T4 has `RmProfilingAdminOnly: 1` on the host driver. Nsight
Compute 2025.3.1.0 is installed but counter collection fails with
`ERR_NVGPUCTRPERM`. No Nsight Compute metric is claimed.

Nsight Systems 2025.3.1.0 and compute-sanitizer 2025.3.1.0 are available.
All six kernel-level Nsight Systems profiles (3 variants x 2 shapes) and a
controlled forward/reverse timing-variance experiment are documented in
[docs/profiling.md](docs/profiling.md). The measurements above come from CUDA
events, so they do not require Nsight Compute counters.

The complete probed environment is in
[results/environment/kaggle_t4_preflight.md](results/environment/kaggle_t4_preflight.md)
and [toolchain.txt](toolchain.txt).

## Build and run

GPU host requirements: a CUDA toolkit with support for the target architecture
(C++17, CMake 3.24 or newer). The verified remote environment used CMake
3.31.10, GCC 13.3.0 and CUDA 13.0 V13.0.88.

On a GPU host with an sm_75 target:

```bash
cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DCROSS_ENTROPY_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
```

Run one benchmark:

```bash
./build-cuda/cross_entropy_bench \
  --kernel block_online \
  --rows 1024 \
  --cols 32000 \
  --seed 1234 \
  --warmup 5 \
  --iters 20 \
  --trials 3 \
  --verify \
  --csv results/benchmarks/block_online_1024x32000_seed1234.csv
```

To reproduce all six initial rows in this README on a GPU host:

```bash
scripts/run_benchmark_sweep.sh
```

Variants: `naive`, `block_two_pass`, `block_online`. `--verify` is the default;
`--no-verify` skips the CPU oracle comparison for a timing-only run. Without
`--csv`, the result is printed as text. The CLI uses CUDA device 0.

For a CPU-only host without a CUDA toolkit:

```bash
cmake -S . -B build-cpu -DCROSS_ENTROPY_ENABLE_CUDA=OFF
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
```

The CPU-only build includes the CPU oracle, input generator, parser, report
formatting and the architecture/hygiene checks. It does not compile the CUDA
kernels. The development laptop used for this project has no NVIDIA GPU; all
GPU measurements were made on the remote T4.

## Repository structure

```text
driver/       CUDA runtime wrappers, typed errors, streams and events
memory/       move-only typed device buffers with transfer checks
kernels/      naive, two-pass and online CUDA forward kernels
dispatch/     variant metadata, launch geometry and batch dispatch
reference/    double-precision CPU oracle used by verification and tests
host_api/     CLI, deterministic input, benchmark runner and result reporting
tests/        mirrored tests and the test harness
scripts/      architecture and text-hygiene checks
docs/         architecture notes, numerical policy, optimization log and evidence
results/      environment probe, benchmark CSVs and (ignored) raw profiler files
```

## Documentation

- [Architecture and invariants](.architecture)
- [Toolchain and target](toolchain.txt)
- [Implementation plan](docs/v0.1-implementation-plan.md)
- [Optimization log](docs/optimization-log.md)
- [Profiling evidence](docs/profiling.md)
- [Numerical analysis](docs/numerical-analysis.md)
- [Test-break evidence](docs/test-break-evidence.md)
- [Environment probe](results/environment/kaggle_t4_preflight.md)
- [References](docs/references.md)
- [Benchmark CSVs](results/benchmarks/)

## Known limitations and next steps

- Forward pass only. The backward gradient kernel is not implemented yet.
- No PyTorch or Triton baseline yet; comparisons are within this kernel family
  on the T4.
- No vectorized `float4` loads, block-size sweep or split-row variant yet.
- Nsight Systems kernel summaries and a controlled variance check now exist
  ([docs/profiling.md](docs/profiling.md)); Nsight Compute counters remain
  blocked on this provider, and the cause of the observed ~14-19% trial-to-trial
  timing swings is still unresolved.
- The scalar mean is reduced on the host, not in a second GPU kernel.
- Only device 0 on a two-T4 Kaggle allocation has been exercised.
- compute-sanitizer has run on the kernel test and benchmark-runner test, not
  on every GPU test executable.

The next steps are: block-size and vectorized-load experiments, a split-row
variant for long rows and small batches, per-trial timing/clock logging, a
backward-pass kernel, and a PyTorch cross-entropy comparison on the same GPU.
Every step will keep the same verification and evidence requirements.

## Attribution and license

The kernel code and harness were written for this project; no upstream
repository was forked and no third-party source was copied. The online
log-sum-exp idea and warp-reduction patterns are cited in
[docs/references.md](docs/references.md).

MIT License. See [LICENSE](LICENSE).
