# Preflight GPU Access Task

Use this prompt after the exposed Kaggle token has been revoked and a new token
is stored securely outside the repository. Never include the token in a chat
message or an agent prompt.

```text
Preflight task: establish free remote NVIDIA GPU access and probe the CUDA
toolchain and Nsight counter permission.

Workspace: /home/ksschkw/kss/gpueng/cross-entropy-cuda

Read first:
- /home/ksschkw/kss/gpueng/house-standard-sys.md
- /home/ksschkw/kss/gpueng/cross-entropy-cuda/.architecture
- /home/ksschkw/kss/gpueng/cross-entropy-cuda/.project-init-assumptions.md
- /home/ksschkw/kss/gpueng/cross-entropy-cuda/docs/v0.1-implementation-plan.md

Scope:
Do not modify any file inside cross-entropy-cuda. Create probe files only under
/tmp/ces_gpu_probe. Do not commit, push, or create a GitHub repository.

Non-negotiables:
- Use a free Kaggle GPU first, T4 or P100. Colab is the fallback. Do not enter
  payment details, enable paid resources, or use TPU quota.
- Never print, cat, log, upload, or otherwise expose any Kaggle credential.
  The possible credential paths are ~/.kaggle/access_token (new KGAT-style
  token), ~/.kaggle/kaggle.json (legacy username/key), or KAGGLE_API_TOKEN in
  the environment. Check existence, file permissions, and whether a variable
  is set without printing values.
- If no credential is present, install the Kaggle CLI if useful, then stop and
  report the exact human setup steps. Do not ask the human to paste a token
  into chat. If the installed CLI cannot authenticate with a KGAT-style token,
  report the exact error and instruct the human to create and download the
  legacy kaggle.json without exposing its contents.
- The previous Kaggle token was exposed and must already have been revoked by
  the owner. Do not attempt to use any token found in shell history or chat.
- Do not guess CLI syntax. Use --help and read the output. Read installed tool
  versions before reporting them.
- If the same step fails twice for the same reason, stop and report the exact
  command and output. Do not hide failed attempts or silently retry.
- Do not install NVIDIA drivers.
- No emojis or non-ASCII characters in files you create.
- The Kaggle CLI 2.2.5 is already installed through pipx, with its binary at
  /home/ksschkw/.local/bin/kaggle. Verify that command and version; do not
  reinstall it unless the existing installation fails.

Tasks:
1. Report the local environment: uname, whether nvcc and nvidia-smi are present
   (expect them absent), g++ and cmake versions, whether the Kaggle CLI is
   installed and its version, and which credential path exists with its
   permissions. Do not display credential contents.
2. Confirm the Kaggle CLI version and authentication with a read-only command
   that requires the authenticated account, such as 'kaggle kernels list -m'.
   If the installed CLI is missing or cannot authenticate, report the exact
   error; do not reinstall over it without saying why. Do not create a
   repository or change the project.
3. If credentials are missing, or Kaggle says the account needs phone
   verification or does not allow GPU use, stop and report the exact human
   setup steps. Do not bypass this.
4. Create a private, free Kaggle script kernel with GPU enabled and internet
   enabled. The kernel must:
   a. print nvidia-smi information and the CUDA toolkit version;
   b. compile and run a small CUDA vector-add probe with nvcc using the actual
      GPU architecture and report the chosen architecture;
   c. verify the vector-add result against a CPU computation;
   d. report whether ncu and nsys are installed and their versions;
   e. if ncu exists, run it on the vector-add kernel with a small metric set
      and capture the exact stdout and stderr, including any permission error
      such as ERR_NVGPUCTRPERM. Do not hide or reinterpret the result;
   f. if ncu is absent, report every path you checked and do not claim the
      counter check passed.
   Write all outputs to /tmp/ces_gpu_probe, download them locally, and keep the
   exact current directory listing.
5. Return a structured report with:
   - PASS/FAIL for remote GPU access, nvcc, vector-add correctness, ncu
     counters, and nsys;
   - GPU name, compute capability, driver version, CUDA runtime version, and
     CUDA toolkit version;
   - exact commands used and the relevant full output;
   - files created and their paths;
   - what the human must do next;
   - anything you could not verify.
   Do not call this complete unless the GPU access evidence exists. If blocked,
   say exactly where and why.
```
