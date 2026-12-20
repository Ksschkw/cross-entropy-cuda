#!/usr/bin/env python3
"""End-to-end smoke tests for the cross_entropy_bench CLI executable."""

from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
from pathlib import Path


def run_cli(binary: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [binary, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
        check=False,
    )


def fail(message: str) -> int:
    print(f"[FAIL] cli_e2e_test: {message}")
    return 1


def main() -> int:
    if len(sys.argv) != 2:
        return fail("expected path to cross_entropy_bench binary as argv[1]")
    binary = sys.argv[1]
    checks = 0

    with tempfile.TemporaryDirectory(prefix="ces_cli_e2e_") as temp_dir:
        csv_path = Path(temp_dir) / "verify_on.csv"

        # 1. verify-on with CSV output
        res = run_cli(binary, [
            "--kernel", "block_online",
            "--rows", "8",
            "--cols", "33",
            "--seed", "77",
            "--warmup", "1",
            "--iters", "3",
            "--trials", "3",
            "--ignored-rows", "1",
            "--csv", str(csv_path),
        ])
        checks += 1
        if res.returncode != 0:
            return fail(f"verify-on exited {res.returncode}: stderr={res.stderr.strip()}")
        if "verification_status=PASS" not in res.stdout:
            return fail(f"verify-on missing verification_status=PASS: {res.stdout}")
        if not csv_path.is_file():
            return fail("verify-on did not create CSV file")
        with csv_path.open("r", encoding="ascii", newline="") as handle:
            rows = list(csv.DictReader(handle))
        checks += 1
        if len(rows) != 1:
            return fail(f"expected 1 CSV data row, got {len(rows)}")
        row = rows[0]
        if row["kernel"] != "block_online" or row["verification_passed"] != "true":
            return fail(f"unexpected CSV row values: {row}")
        if float(row["median_kernel_time_ms"]) <= 0.0:
            return fail(f"non-positive median time: {row['median_kernel_time_ms']}")

        # 2. verify-off run
        res_off = run_cli(binary, [
            "--kernel", "block_two_pass",
            "--rows", "8",
            "--cols", "33",
            "--seed", "77",
            "--warmup", "1",
            "--iters", "2",
            "--trials", "2",
            "--no-verify",
        ])
        checks += 1
        if res_off.returncode != 0:
            return fail(f"verify-off exited {res_off.returncode}: stderr={res_off.stderr.strip()}")
        if "verification_status=not_run" not in res_off.stdout:
            return fail(f"verify-off missing verification_status=not_run: {res_off.stdout}")

        # 3. invalid argument exits with code 2
        res_bad = run_cli(binary, ["--rows", "0"])
        checks += 1
        if res_bad.returncode != 2:
            return fail(f"invalid --rows expected exit 2, got {res_bad.returncode}")
        if not res_bad.stderr.strip():
            return fail("invalid --rows produced empty stderr")

        # 4. unsupported kernel exits with code 6
        res_unk = run_cli(binary, ["--kernel", "not_a_kernel"])
        checks += 1
        if res_unk.returncode != 6:
            return fail(f"unsupported kernel expected exit 6, got {res_unk.returncode}")

        # 5. unwritable CSV path exits with code 2
        res_csv = run_cli(binary, [
            "--rows", "4",
            "--cols", "8",
            "--warmup", "0",
            "--iters", "1",
            "--trials", "1",
            "--csv", "/nonexistent_ces_dir_xyz/out.csv",
        ])
        checks += 1
        if res_csv.returncode != 2:
            return fail(f"unwritable --csv expected exit 2, got {res_csv.returncode}")

    print(f"[OK] cli_e2e_test: {checks} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
