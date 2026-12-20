# Profiling Evidence (Nsight Systems and Variance Check)

Date: 2026-12-20
Provider: Kaggle free GPU (`okaforkosisochukwujp/ces-task-003-v1`, private script kernel, `id_no: 153605032`)
Source snapshot SHA-256: `ddcb046e9dd78554d170a7af64e24aa1b9dd4d75207b9414b1d952d230447d52`
Device targeted: `CUDA_VISIBLE_DEVICES=0`, `Tesla T4`, compute capability `7.5` (`sm_75`), driver `580.178.04`, PCI `00000000:00:04.0`
Remote toolchain: CMake `3.31.10`, GCC `13.3.0`, CUDA toolkit `13.0, V13.0.88`, Nsight Systems `2025.3.1.0`

No production kernel arithmetic was changed. No Nsight Compute (`ncu`) command was run.

## Nsight Compute Limitation

The remote host driver sets `RmProfilingAdminOnly: 1`. As confirmed in the
access probe ([results/environment/kaggle_t4_preflight.md](../results/environment/kaggle_t4_preflight.md)),
Nsight Compute `2025.3.1.0` fails with `ERR_NVGPUCTRPERM` when reading GPU
performance counters. No Nsight Compute metrics are claimed in this repository.

## Nsight Systems Profiles

Six short profiles (`--warmup 1 --iters 3 --trials 1 --no-verify`, 4 total
launches per variant) were collected on device 0 in Release mode
(`-DCMAKE_CUDA_ARCHITECTURES=75`). CUDA-event timings remain the headline
performance numbers; Nsight Systems output is used here for kernel identity,
launch sequence, transfer sizes, and timeline confirmation.

Command template:

```bash
/usr/local/bin/nsys profile \
  --trace=cuda \
  --force-overwrite=true \
  -o /tmp/ces_task003_remote/nsys_reports/<variant>_<rows>x32000_seed1234 \
  --stats=true \
  /tmp/ces_task003_remote/build-release-sm75/cross_entropy_bench \
  --kernel <variant> --rows <rows> --cols 32000 --seed 1234 \
  --warmup 1 --iters 3 --trials 1 --no-verify
```

All six `nsys profile` runs exited `0`. A follow-up `nsys stats --report
cuda_gpu_kern_sum --format csv <file>.nsys-rep` returned exit `1` because
`nsys profile --stats=true` had already created a `.sqlite` export and the
follow-up call lacked `--force-export=true`. The complete verbatim
`--stats=true` reports were saved under `results/profiling/nsys_*_summary.txt`,
and `scripts/run_nsys_profile.sh` passes `--force-export=true` for future runs.

### Kernel Identity Confirmation

Every profile executed exactly 4 instances (1 warmup + 3 measured launches) of
its intended kernel, accounting for 100.0% of GPU kernel time:

| Variant | Shape | Expected Kernel | Confirmed in `nsys` | Instances |
| --- | --- | --- | --- | ---: |
| `naive` | `1024 x 32000` | `naive_forward_kernel` | Yes (`cross_entropy::kernels::naive_forward_kernel(...)`) | 4 |
| `block_two_pass` | `1024 x 32000` | `block_two_pass_forward_kernel` | Yes (`cross_entropy::kernels::block_two_pass_forward_kernel(...)`) | 4 |
| `block_online` | `1024 x 32000` | `block_online_forward_kernel` | Yes (`cross_entropy::kernels::block_online_forward_kernel(...)`) | 4 |
| `naive` | `4096 x 32000` | `naive_forward_kernel` | Yes (`cross_entropy::kernels::naive_forward_kernel(...)`) | 4 |
| `block_two_pass` | `4096 x 32000` | `block_two_pass_forward_kernel` | Yes (`cross_entropy::kernels::block_two_pass_forward_kernel(...)`) | 4 |
| `block_online` | `4096 x 32000` | `block_online_forward_kernel` | Yes (`cross_entropy::kernels::block_online_forward_kernel(...)`) | 4 |

### `cuda_gpu_kern_sum` Summary (Reference Only, Not Headline Timing)

| Variant | Shape | Total (ns) | Avg (ns) | Med (ns) | Min (ns) | Max (ns) | StdDev (ns) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` | `1024 x 32000` | 75,543,200 | 18,885,800.0 | 18,855,552.5 | 18,811,010 | 19,021,085 | 92,603.3 |
| `block_two_pass` | `1024 x 32000` | 3,916,585 | 979,146.3 | 979,066.0 | 978,603 | 979,850 | 563.1 |
| `block_online` | `1024 x 32000` | 3,036,254 | 759,063.5 | 759,391.0 | 757,456 | 760,016 | 1,138.8 |
| `naive` | `4096 x 32000` | 61,324,214 | 15,331,053.5 | 15,322,237.5 | 15,293,807 | 15,385,932 | 40,343.8 |
| `block_two_pass` | `4096 x 32000` | 15,853,571 | 3,963,392.8 | 3,963,449.0 | 3,961,416 | 3,965,257 | 1,892.8 |
| `block_online` | `4096 x 32000` | 10,560,023 | 2,640,005.8 | 2,640,022.0 | 2,638,981 | 2,640,998 | 1,093.0 |

Transfer sizes (`cuda_gpu_mem_size_sum`) matched the host-resident protocol:
two H2D transfers totaling `131.076 MB` (`131.072 MB` logits + `0.004 MB`
labels) and one `0.004 MB` D2H row-loss transfer at `1024 x 32000`; two H2D
transfers totaling `524.304 MB` (`524.288 MB` logits + `0.016 MB` labels) and
one `0.016 MB` D2H transfer at `4096 x 32000`. No per-iteration transfers
occurred.

Raw summary files:

- [nsys_naive_1024x32000_seed1234_summary.txt](../results/profiling/nsys_naive_1024x32000_seed1234_summary.txt)
- [nsys_block_two_pass_1024x32000_seed1234_summary.txt](../results/profiling/nsys_block_two_pass_1024x32000_seed1234_summary.txt)
- [nsys_block_online_1024x32000_seed1234_summary.txt](../results/profiling/nsys_block_online_1024x32000_seed1234_summary.txt)
- [nsys_naive_4096x32000_seed1234_summary.txt](../results/profiling/nsys_naive_4096x32000_seed1234_summary.txt)
- [nsys_block_two_pass_4096x32000_seed1234_summary.txt](../results/profiling/nsys_block_two_pass_4096x32000_seed1234_summary.txt)
- [nsys_block_online_4096x32000_seed1234_summary.txt](../results/profiling/nsys_block_online_4096x32000_seed1234_summary.txt)

## Controlled Timing-Variance Experiment (`block_online`)

Task 002 (`warmup=5, iters=20, trials=3`) reported `220.933 GB/s`
(`0.593266 ms`) for `1024 x 32000` and `173.718 GB/s` (`3.018035 ms`) for
`4096 x 32000`. To test whether that gap was systematic, `block_online` was run
with `--warmup 5 --iters 50 --trials 10 --verify --seed 1234` in forward order
(`1024`, then `4096`) and immediately repeated in reverse order (`4096`, then
`1024`), querying `nvidia-smi` immediately before and after each run:

```bash
nvidia-smi -i 0 \
  --query-gpu=timestamp,name,pstate,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,power.limit,temperature.gpu,utilization.gpu \
  --format=csv,noheader
```

| Order / Label | Shape | Median (ms) | Min (ms) | Max (ms) | Logical GB/s | Verify | Max Abs Err | Telemetry Before | Telemetry After |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| `fwd_1_1024x32000` | `1024 x 32000` | 0.707852 | 0.670344 | 0.747413 | 185.169 | PASS | 1.196777e-06 | `P8, 360/1590 MHz, 405/5001 MHz, 19.57 W, 55 C, 0%` | `P0, 1575/1590 MHz, 5000/5001 MHz, 40.61 W, 58 C, 100%` |
| `fwd_2_4096x32000` | `4096 x 32000` | 2.597680 | 2.593219 | 3.103366 | 201.829 | PASS | 1.468552e-06 | `P0, 1575/1590 MHz, 5000/5001 MHz, 40.61 W, 57 C, 22%` | `P0, 1575/1590 MHz, 5000/5001 MHz, 40.88 W, 59 C, 69%` |
| `rev_3_4096x32000` | `4096 x 32000` | 2.598960 | 2.596575 | 3.013673 | 201.730 | PASS | 1.468552e-06 | `P0, 1590/1590 MHz, 5000/5001 MHz, 40.88 W, 59 C, 69%` | `P0, 1575/1590 MHz, 5000/5001 MHz, 40.79 W, 60 C, 12%` |
| `rev_4_1024x32000` | `1024 x 32000` | 0.678079 | 0.595038 | 0.688803 | 193.299 | PASS | 1.196777e-06 | `P0, 1590/1590 MHz, 5000/5001 MHz, 38.05 W, 60 C, 12%` | `P0, 1575/1590 MHz, 5000/5001 MHz, 40.32 W, 60 C, 72%` |

Saved CSVs:

- [variance_block_online_fwd_1_1024x32000.csv](../results/profiling/variance_block_online_fwd_1_1024x32000.csv)
- [variance_block_online_fwd_2_4096x32000.csv](../results/profiling/variance_block_online_fwd_2_4096x32000.csv)
- [variance_block_online_rev_3_4096x32000.csv](../results/profiling/variance_block_online_rev_3_4096x32000.csv)
- [variance_block_online_rev_4_1024x32000.csv](../results/profiling/variance_block_online_rev_4_1024x32000.csv)

## What the Evidence Establishes and What Remains Unknown

Established:

- All six `nsys` profiles launched the exact intended kernel (`naive_forward_kernel`, `block_two_pass_forward_kernel`, `block_online_forward_kernel`) 4 times each with no extra kernels and no per-iteration host-device copies.
- The Task 002 observation that `4096 x 32000` had lower logical bandwidth than `1024 x 32000` (`173.7 GB/s` vs `220.9 GB/s`) did **not** reproduce in the controlled repeat: both `4096 x 32000` runs achieved higher median logical bandwidth (`201.829 GB/s` forward, `201.730 GB/s` reverse) than both `1024 x 32000` runs (`185.169 GB/s` forward, `193.299 GB/s` reverse).
- Notice the spread overlaps the Task 002 values: at `1024 x 32000`, `rev_4` recorded `min=0.595038 ms` (near Task 002's `0.593266 ms`); at `4096 x 32000`, `fwd_2` and `rev_3` recorded `max=3.103366 ms` and `3.013673 ms` (near Task 002's `3.018035 ms`).
- Power (`38.05-40.88 W` vs `70.00 W` cap) and temperature (`55-60 C`) stayed well below limits across all four variance runs.
- `fwd_1_1024x32000` began at idle `P8` (`360 MHz` SM / `405 MHz` mem) and transitioned to `P0` during the run, whereas the remaining three runs started and ended in `P0` (`1575-1590 MHz` SM / `5000 MHz` mem).
- Numerical verification passed identically across all repeated runs (`max_abs_row_error=1.196777e-06` at `1024 x 32000`, `1.468552e-06` at `4096 x 32000`).

Still unresolved:

- The exact cause of the discrete ~14-19% trial-to-trial jumps (`0.595 ms` vs `0.678-0.747 ms` at `1024 x 32000`, and `2.598 ms` vs `3.014-3.103 ms` at `4096 x 32000`). Telemetry was sampled only before and after each process, not inside the timed loop, and `ncu` counters are unavailable.
- Why `naive` ran slower at `1024 x 32000` (`18.886 ms`) than at `4096 x 32000` (`15.331 ms`) inside `nsys`, and slower than Task 002's CUDA-event medians (`8.903 ms` and `10.357 ms`).
- No per-trial CSV export exists in `cross_entropy_bench` yet, so the distribution (bimodal vs single outlier) within the 10 trials is not recorded.

Next measurements to narrow this down:

1. Log per-trial CUDA-event durations (not only min/median/max) in a separate diagnostic flag or branch.
2. Add an explicit GPU warmup spin before starting the benchmark suite so runs do not begin from `P8`, and query `nvidia-smi` throttle/clock-event reasons.
3. Repeat the `1024 x 32000` vs `4096 x 32000` sweep alongside `block_two_pass` and `2048 x 32000` with continuous background clock sampling (e.g., `nvidia-smi dmon`).
4. Collect Nsight Compute DRAM/cache/occupancy counters only if a GPU host with `RmProfilingAdminOnly=0` becomes available.
