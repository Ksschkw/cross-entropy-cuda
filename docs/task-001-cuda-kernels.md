# Task 001: CUDA Forward Kernels and Correctness Tests

Give this prompt to AGY only after the exposed Kaggle token has been revoked
and a new token is stored securely. Never include a credential in the prompt.

```text
Task 001: implement the CUDA forward-kernel vertical slice and prove it
correct on the remote Tesla T4.

Workspace: /home/ksschkw/kss/gpueng/cross-entropy-cuda

Read first:
- /home/ksschkw/kss/gpueng/house-standard-sys.md
- .architecture
- .project-init-assumptions.md
- toolchain.txt
- docs/numerical-analysis.md
- docs/v0.1-implementation-plan.md
- docs/test-break-evidence.md
- host_api/benchmark_options.hpp
- tests/reference/cpu_reference.hpp
- tests/reference/cpu_reference.cpp

Security gate:
The previous Kaggle token was exposed in chat. Before running any remote
Kaggle job, verify that ~/.kaggle/access_token was replaced after the exposure
(its modification time must be newer than that old file, or report a different
new authentication source). Do not print, cat, copy, or upload any credential.
If the file still appears to be the exposed one, stop and tell the owner.

Scope:
Implement the CUDA driver, memory, kernel and dispatch layers for the forward
operator, and the GPU correctness tests for those layers. Do not implement the
benchmark runner, CLI main, timing, vectorized kernels, split-row kernels,
backward pass, PyTorch baseline, README results or public deployment. Do not
use Nsight Compute: its counters are blocked on this Kaggle GPU with
ERR_NVGPUCTRPERM. Do not create, commit or push a GitHub repository. Do not
commit changes; leave them in the working tree for lead review.

Current verified state:
- CPU-only build passes: 7 CTest tests, 347 checks, ASan/UBSan green.
- Kaggle free GPU: 2 x Tesla T4, sm_75, driver 580.178.04, CUDA 13.0.
- Nsight Systems and compute-sanitizer are available; ncu counters are blocked.
- Remote CMake version is not yet captured; report it before building.
- The project must remain buildable with CROSS_ENTROPY_ENABLE_CUDA=OFF.

Required work:

1. driver/cuda_support.hpp and driver/cuda_support.cu (or .cpp):
   - typed CUDA error checking that throws CrossEntropyError with operation and
     context, never a generic message;
   - query CUDA device count and device properties: name, compute capability,
     total global memory, driver version, runtime version;
   - move-only RAII CudaStream and CudaEvent wrappers;
   - explicit device selection if tests need it.

2. memory/device_buffer.hpp:
   - typed, move-only DeviceBuffer with checked cudaMalloc/cudaFree ownership;
   - checked element-count and byte-size arithmetic;
   - explicit host-to-device and device-to-host transfer functions;
   - allocation failure reports size in bytes and element count.

3. kernels/kernels.hpp and kernels/forward_kernels.cu:
   - three variants: naive, block_two_pass, block_online;
   - naive: one thread per row, serial stable online logsumexp;
   - block_two_pass and block_online: one 256-thread block per row;
   - block_two_pass: max pass then exponential-sum pass;
   - block_online: per-thread online (max, sum) state, warp-shuffle reduction,
     then a fixed-order shared-memory reduction of warp states;
   - ignored rows (label == ignore_index) write exactly 0.0f;
   - valid rows write logsumexp(row) - logit[label];
   - finite float32 inputs only; the host boundary already rejects non-finite
     logits;
   - no atomics, no device allocation, no I/O;
   - launch geometry belongs in dispatch, not in the kernel bodies.

4. dispatch/dispatch.hpp and dispatch/dispatch.cu:
   - a clear ForwardOptions structure with variant, dimensions, device pointers,
     ignore_index, output pointer and stream;
   - validate null pointers and positive dimensions at the call boundary;
   - select the correct kernel variant and explicit launch geometry;
   - launch on the supplied stream and check launch errors with typed context;
   - expose the pure per-variant serial/reduction metadata needed by the
     tolerance policy in docs/numerical-analysis.md;
   - no allocation or data ownership in dispatch.

5. CMake:
   - add the CUDA build when CROSS_ENTROPY_ENABLE_CUDA=ON;
   - the target architecture is passed explicitly as 75 on the remote GPU;
   - add a CUDA library and GPU test executables with CTest label "gpu";
   - keep the CPU-only build and all existing tests working;
   - do not add third-party dependencies;
   - CMake must fail clearly if CUDA is requested but no compiler is found.

6. Tests (mirroring the production modules):
   - tests/driver/cuda_support_test.cu: real device query, stream ordering,
     event timing and checked-error behavior;
   - tests/memory/device_buffer_test.cu: allocate, transfer round trip,
     move-only behavior, and a controlled allocation-failure path;
   - tests/kernels/forward_kernels_test.cu: every variant against the existing
     double-precision CPU oracle;
   - tests/dispatch/dispatch_test.cu: valid dispatch and boundary errors;
   - shapes must include 1x1, 1x7, 7x13, 13x17, 5x257 and a larger shape such
     as 16x4099; include ignored rows, one-column rows, -0.0 and subnormal
     finite logits, and large finite offsets;
   - compare every valid row loss and use the tolerance policy from
     docs/numerical-analysis.md; do not invent a new tolerance;
   - GPU tests must fail, not silently skip, if no CUDA device is present.
   - tests must not depend on PyTorch or a network connection.

7. Test-break verification:
   - For every new test suite, introduce a real production bug, run the suite
     on the remote GPU and show it fails, restore the code, and show it passes.
     At minimum break: the target-logit term, the ignored-row output, the
     max-subtraction in one kernel, and the dispatch variant selection. Keep
     the mutation changes out of the final working tree.
   - Append the actual command and first failure lines to
     docs/test-break-evidence.md. A test without this evidence is not done.

Remote execution:
- Use only the free Kaggle GPU. Device 0 is the target; record the device.
- Package the working tree privately (for example a private Kaggle dataset or
  a self-contained private script kernel). Do not publish the repository and
  do not include credentials. Report the packaging mechanism.
- Report the remote cmake and g++ versions. If CMake is below 3.24, install a
  user-local CMake 3.28.3 for the job or stop and report; do not change the
  project's minimum requirement silently.
- Build a Release configuration with CMAKE_CUDA_ARCHITECTURES=75 and run the
  GPU CTest label. Capture all output.
- Run compute-sanitizer memcheck and racecheck on the kernel test executable
  and capture the exact commands and outputs.
- Do not run ncu. Do not use Nsight Compute metrics or claim any.
- Do not spend paid resources and do not use more than the confirmed free
  quota.

Reporting:
Return:
- files added or changed, with git diff --stat and git status;
- a digest or archive hash of the exact source snapshot sent to Kaggle;
- exact build and test commands with results;
- remote cmake/g++ versions, GPU name and compute capability;
- compute-sanitizer commands and results;
- mutation evidence and the unmutated rerun;
- every failure, skipped test or unverified item;
- your packaging mechanism and the private job identifier.
Do not claim a test passed unless the command output is included. Stop and ask
when a requirement is ambiguous or cannot be satisfied.
```
