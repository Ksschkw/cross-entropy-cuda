#!/usr/bin/env python3
"""Reject non-ASCII characters and banned hygiene markers in project text files."""

from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

EXCLUDED_DIRS = {
    ".git",
    "__pycache__",
    "venv",
    ".venv",
}

EXCLUDED_PREFIXES = (
    "build",
    "results/raw/",
)

TEXT_SUFFIXES = {
    ".md",
    ".txt",
    ".h",
    ".hpp",
    ".c",
    ".cc",
    ".cpp",
    ".cu",
    ".cuh",
    ".cmake",
    ".csv",
    ".py",
    ".sh",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".clang-format",
}

TEXT_NAMES = {
    ".architecture",
    ".gitignore",
    ".clang-format",
    "CMakeLists.txt",
}

TASK_MARKER_PATTERN = re.compile(
    r"\b" + "TO" + "DO" + r"\b(?!\s*\([^)]*,[^)]*\))"
)


def excluded(path: Path) -> bool:
    relative = path.relative_to(ROOT).as_posix()
    if any(part in EXCLUDED_DIRS for part in path.parts):
        return True
    return any(relative == prefix or relative.startswith(prefix) for prefix in EXCLUDED_PREFIXES)


def is_text_file(path: Path) -> bool:
    return path.suffix in TEXT_SUFFIXES or path.name in TEXT_NAMES


def main() -> int:
    errors: list[str] = []
    checked = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or excluded(path):
            continue
        if not is_text_file(path):
            continue
        checked += 1
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            errors.append(
                f"{path.relative_to(ROOT)} is not valid UTF-8: {exc.reason}"
            )
            continue
        for line_number, line in enumerate(text.splitlines(), start=1):
            if any(ord(character) > 127 for character in line):
                errors.append(
                    f"{path.relative_to(ROOT)}:{line_number}: non-ASCII character"
                )
            if TASK_MARKER_PATTERN.search(line):
                errors.append(
                    f"{path.relative_to(ROOT)}:{line_number}: unowned task marker"
                )
    if errors:
        for error in errors:
            print(f"[FAIL] {error}")
        print(f"[FAIL] text hygiene: {len(errors)} violation(s)")
        return 1
    print(f"[OK] text hygiene: {checked} files, ASCII only, no unowned task markers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
