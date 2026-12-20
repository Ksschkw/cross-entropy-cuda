# Optimization Log

Date: 2026-12-20
Target: Tesla T4 (sm_75), 40 SMs, 15,360 MiB, device 0
Toolchain: CUDA 13.0, driver 580.178.04, CMake 3.31.10, GCC 13.3.0
Benchmark protocol: seed 1234, warmup 5, measured iterations 20, trials 3,
CUDA-event timing, device-resident buffers, verification enabled.

The raw results are committed in `results/benchmarks/`. Every row is a
separate CSV with the exact CLI settings.

## Results

| Variant | Shape | Median ms | Logical GB/s | Speedup vs naive |
| --- | --- | ---: | ---: | ---: |
| naive | 1024 x 32000 | 8.902859 | 14.722 | 1.00x |
| block_two_pass | 1024 x 32000 | 0.970038 | 135.120 | 9.18x |
| block_online | 1024 x 32000 | 0.593266 | 220.933 | 15.01x |
| naive | 4096 x 32000 | 10.356838 | 50.622 | 1.00x |
| block_two_pass | 4096 x 32000 | 3.940877 | 133.038 | 2.63x |
| block_online | 4096 x 32000 | 3.018035 | 173.718 | 3.43x |

Logical bandwidth uses the one-pass logits byte count. It is not a measured
DRAM traffic number. The two-pass kernel reads the logits twice.

## Step 0: naive, one thread per row

Implementation: one CUDA thread scans one complete row with a stable online
log-sum-exp. Adjacent threads in a warp read the same column of different
rows, which is `column_count` floats apart. It is the correct baseline, not a
straw man.

Observation: at 1024 rows the grid is only 4 blocks of 256 threads. The GPU is
underfilled and the reads are strided. At 4096 rows the kernel has 16 blocks
and 4096 threads, so more of the GPU is used even though the problem is four
times larger. This is consistent with the measured times: 8.903 ms at 1024
rows versus 10.357 ms at 4096 rows.

## Step 1: block two-pass, one block per row

Hypothesis: a 256-thread block per row gives coalesced reads along the row and
roughly 256x more parallel work per row. The cost is two reads of the logits
and two block reductions.

Change:

- 256 threads per row, one block per row;
- pass 1 reduces the row maximum with warp shuffles and shared memory;
- pass 2 reduces `sum(exp(logit - maximum))`;
- ignored rows write exact `+0.0f` and return early;
- the launch policy checks no launch errors inside the timed batch, then checks
  after the batch.

Result:

- 1024 x 32000: 8.902859 ms -> 0.970038 ms, 9.18x faster than naive.
- 4096 x 32000: 10.356838 ms -> 3.940877 ms, 2.63x faster than naive.

Conclusion: coalescing and occupancy mattered, especially at the small row
count. The two-pass memory cost is still present. The next step should remove
the second read.

## Step 2: block online, one pass

Hypothesis: if each thread carries an online `(maximum, sum_exp)` state and
the states are merged with an associative combine, the row is read once. For
finite inputs and the current shapes, the saved read should outweigh the extra
exponential work in the merge.

Change:

- one 256-thread block per row;
- each thread scans its strided columns once, updating its online state;
- warp-level shuffle reduction of the states;
- a fixed-order shared-memory merge of the warp states;
- the final loss is `(row_maximum - target_logit) + logf(row_sum_exp)`, which
  avoids cancellation when a row has a large constant offset.

Result:

- 1024 x 32000: 0.970038 ms -> 0.593266 ms, 1.64x faster than two-pass and
  15.01x faster than naive.
- 4096 x 32000: 3.940877 ms -> 3.018035 ms, 1.31x faster than two-pass and
  3.43x faster than naive.

Conclusion: removing the second read produced a real improvement on both
shapes, even with the extra online-update arithmetic.

## Open observation

The 1024-row online case reports 220.933 GB/s of minimum-byte logical bandwidth;
the 4096-row online case reports 173.718 GB/s. The current evidence cannot
separate GPU clock behavior, block scheduling/tail effects, L2 behavior or a
per-run measurement effect. Nsight Compute counters are blocked on this Kaggle
provider, so I am not inventing a bottleneck explanation. The next profiling
pass will:

- repeat the two shapes in a randomised order with more trials;
- capture an Nsight Systems timeline of the timed batches;
- profile with Nsight Compute only if a provider permits performance counters.

## Correctness checks around the measurements

Before timing, the runner launches the selected kernel, copies row losses back,
and compares every valid row and the host-computed mean against the CPU double
oracle. Thresholds come from `docs/numerical-analysis.md`. The worst observed
row errors for all six rows are below the documented allowances, and all six
runs reported `verification_status=PASS`.

The kernel test suite (280 checks), dispatch suite (879 checks), driver and
buffer suites, compute-sanitizer memcheck/racecheck, and the mutation evidence
in `docs/test-break-evidence.md` support the correctness claim. The mutation
runs include replacing the target logit with zero, writing `1.0f` for ignored
rows, deleting the max shift from the two-pass sum, and routing naive to the
wrong kernel; each failed the relevant test.

## Next experiments

1. Vectorize logits reads with `float4` and handle unaligned rows/tails.
2. Sweep block sizes (128, 256, 512) and record occupancy/register effects.
3. Add a split-row kernel for small batches and long vocabularies.
4. Capture Nsight Systems timelines for the selected variants.
5. Add a PyTorch cross-entropy baseline on the same GPU and same timing method.
6. Implement the backward gradient kernel and verify it against a CPU oracle.
7. Repeat measurements with more trials before quoting a narrower spread.
