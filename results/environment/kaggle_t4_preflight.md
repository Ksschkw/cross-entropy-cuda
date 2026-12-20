# Kaggle T4 Access Probe

Date: 2026-12-20
Provider: Kaggle free GPU
Private probe kernel: okaforkosisochukwujp/ces-gpu-probe-v1
The probe ran on two attached Tesla T4 GPUs; device 0 was exercised.

## Status

| Check | Result | Note |
| --- | --- | --- |
| Remote GPU access | PASS | 2 x Tesla T4, sm_75, 15360 MiB each |
| nvcc | PASS | /usr/local/cuda/bin/nvcc, CUDA 13.0, V13.0.88 |
| Vector-add correctness | PASS | 1,048,576 float32 elements, sm_75, max_abs_error=0, mismatch_count=0 |
| Nsight Systems | PASS | nsys 2025.3.1.0, profile rc 0 |
| Nsight Compute counters | FAIL | ncu 2025.3.1.0 installed, ERR_NVGPUCTRPERM |
| compute-sanitizer | available | version 2025.3.1.0, execution not yet tested |

## Device

    gpu_name=Tesla T4
    compute_capability=7.5
    sm_count=40
    warp_size=32
    total_global_mem_bytes=15636037632
    cuda_driver_version=13000
    cuda_runtime_version=13000
    driver=580.178.04
    remote_host_gcc=13.3.0
    remote_cmake=not captured in the probe

The host profiling parameter was `RmProfilingAdminOnly: 1`.

## Vector-add output

    device_count=2
    cuda_driver_version=13000
    cuda_runtime_version=13000
    gpu_name=Tesla T4
    compute_capability=7.5
    sm_count=40
    warp_size=32
    total_global_mem_bytes=15636037632
    element_count=1048576
    threads_per_block=256
    blocks_per_grid=4096
    max_abs_error=0
    mismatch_count=0
    vector_add_verify=PASS

## Nsight Compute permission result

The probe ran:

    /usr/local/cuda/bin/ncu \
      --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum \
      --kernel-name vector_add_kernel --launch-count 1 \
      /tmp/ces_remote_build/vector_add_probe

The run returned 1 with:

    ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.

The vector-add process itself still printed `vector_add_verify=PASS` after the
profiler error. Nsight Compute metrics are therefore not available on this
free Kaggle GPU. CUDA events, Nsight Systems timelines and compute-sanitizer
are the available evidence path for v0.1.

## Not verified by this probe

- Nsight Compute counters on a different provider.
- compute-sanitizer memcheck and racecheck execution.
- The second T4 (GPU 1) under load.
- The remote CMake version.
- The full remote compiler output for the project; only the g++ version was
  captured.

Raw probe outputs remain under `/tmp/ces_gpu_probe/output/` on the local host
at the time of this report. They are not committed because they contain
environment details that are not needed in the repository.
