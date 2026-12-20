#!/usr/bin/env bash

# Reproduces the six initial T4 benchmark rows in README.md.
# Usage: scripts/run_benchmark_sweep.sh [path-to-cross_entropy_bench] [output-dir]

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
binary="${1:-${repo_root}/build-cuda/cross_entropy_bench}"
output_dir="${2:-${repo_root}/results/benchmarks}"

if [[ ! -x "${binary}" ]]; then
    echo "[FAIL] binary not executable: ${binary}" >&2
    exit 2
fi

mkdir -p "${output_dir}"

for variant in naive block_two_pass block_online; do
    for rows in 1024 4096; do
        echo "[RUN] ${variant} ${rows}x32000"
        "${binary}" \
            --kernel "${variant}" \
            --rows "${rows}" \
            --cols 32000 \
            --seed 1234 \
            --warmup 5 \
            --iters 20 \
            --trials 3 \
            --verify \
            --csv "${output_dir}/${variant}_${rows}x32000_seed1234.csv"
    done
done

echo "[OK] benchmark sweep complete: ${output_dir}"
