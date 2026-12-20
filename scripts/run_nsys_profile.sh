#!/usr/bin/env bash

# Captures short Nsight Systems profiles for all three forward variants at
# 1024x32000 and 4096x32000, plus a forward/reverse variance check for
# block_online. Does not use Nsight Compute (ncu) or any credentials.
# Usage: scripts/run_nsys_profile.sh [path-to-cross_entropy_bench] [output-dir]

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
binary="${1:-${repo_root}/build-cuda/cross_entropy_bench}"
output_dir="${2:-${repo_root}/results/profiling}"
raw_dir="${output_dir}/raw"

if [[ ! -x "${binary}" ]]; then
    echo "[FAIL] binary not executable: ${binary}" >&2
    exit 2
fi

if ! command -v nsys >/dev/null 2>&1; then
    echo "[FAIL] nsys not found on PATH" >&2
    exit 2
fi

mkdir -p "${output_dir}" "${raw_dir}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

for rows in 1024 4096; do
    for variant in naive block_two_pass block_online; do
        tag="${variant}_${rows}x32000_seed1234"
        rep_prefix="${raw_dir}/${tag}"
        echo "[NSYS] ${tag}"
        nsys profile \
            --trace=cuda \
            --force-overwrite=true \
            -o "${rep_prefix}" \
            --stats=true \
            "${binary}" \
            --kernel "${variant}" \
            --rows "${rows}" \
            --cols 32000 \
            --seed 1234 \
            --warmup 1 \
            --iters 3 \
            --trials 1 \
            --no-verify \
            > "${output_dir}/nsys_${tag}_summary.txt" 2>&1
        nsys stats \
            --force-export=true \
            --report cuda_gpu_kern_sum \
            --format csv \
            "${rep_prefix}.nsys-rep" \
            > "${output_dir}/nsys_${tag}_kern_sum.csv"
    done
done

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[TELEMETRY] before variance runs:"
    nvidia-smi -i 0 \
        --query-gpu=timestamp,name,pstate,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,power.limit,temperature.gpu,utilization.gpu \
        --format=csv,noheader
fi

for entry in \
    "fwd_1_1024x32000 1024" \
    "fwd_2_4096x32000 4096" \
    "rev_3_4096x32000 4096" \
    "rev_4_1024x32000 1024"; do
    read -r label rows <<< "${entry}"
    echo "[VARIANCE] ${label}"
    "${binary}" \
        --kernel block_online \
        --rows "${rows}" \
        --cols 32000 \
        --seed 1234 \
        --warmup 5 \
        --iters 50 \
        --trials 10 \
        --verify \
        --csv "${output_dir}/variance_block_online_${label}.csv"
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi -i 0 \
            --query-gpu=timestamp,name,pstate,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,power.limit,temperature.gpu,utilization.gpu \
            --format=csv,noheader
    fi
done

echo "[OK] profiling complete: ${output_dir}"
