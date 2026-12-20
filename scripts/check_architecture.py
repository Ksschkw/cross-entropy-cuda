#!/usr/bin/env python3
"""Check production include directions and cycles for cross-entropy-cuda."""

from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

LAYERS = {
    "driver",
    "memory",
    "kernels",
    "dispatch",
    "reference",
    "host_api",
}

TEST_ROOTS = {"tests"}

ALLOWED_PRODUCTION_IMPORTS = {
    "driver": {"driver"},
    "memory": {"memory", "driver"},
    "kernels": {"kernels"},
    "dispatch": {"dispatch", "kernels", "driver"},
    "reference": {"reference", "driver"},
    "host_api": {"host_api", "dispatch", "memory", "driver", "reference"},
}

SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cu"}
TEXT_SUFFIXES = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp"}

INCLUDE_PATTERN = re.compile(r"""
    ^\s*\#\s*include\s*
    (?P<open>[<"])
    (?P<target>[^>"]+)
    (?P<close>[>"])
""", re.VERBOSE)


def relative_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def production_layer(relative: str) -> str | None:
    first = relative.split("/", 1)[0]
    return first if first in LAYERS else None


def is_test_file(relative: str) -> bool:
    return relative == "tests" or relative.startswith("tests/")


def is_project_source(relative: str) -> bool:
    return Path(relative).suffix in TEXT_SUFFIXES


def collect_sources() -> list[Path]:
    sources: list[Path] = []
    for directory in sorted(LAYERS | {"tests"}):
        layer_path = ROOT / directory
        if not layer_path.exists():
            continue
        for path in sorted(layer_path.rglob("*")):
            if not path.is_file():
                continue
            if any(part in {"build", "__pycache__"} for part in path.parts):
                continue
            if path.suffix in TEXT_SUFFIXES:
                sources.append(path)
    return sources


def resolve_include(source: Path, target: str) -> Path | None:
    if target.startswith(("host_api/", "dispatch/", "kernels/", "memory/", "driver/", "reference/", "tests/")):
        candidate = ROOT / target
    elif target.startswith(("./", "../")):
        candidate = (source.parent / target).resolve()
        try:
            candidate.relative_to(ROOT)
        except ValueError:
            return None
    else:
        candidate = source.parent / target
        if not candidate.exists():
            return None
    return candidate if candidate.exists() else None


def check_direction(source: Path, target: Path, errors: list[str]) -> None:
    source_rel = relative_path(source)
    target_rel = relative_path(target)
    source_layer = production_layer(source_rel)
    target_layer = production_layer(target_rel)
    source_is_test = is_test_file(source_rel)
    target_is_test = is_test_file(target_rel)

    if target_is_test and not source_is_test:
        errors.append(
            f"production file includes test file: {source_rel} -> {target_rel}"
        )
        return

    if source_layer is None:
        if source_is_test:
            return
        return

    if target_layer is None:
        if target_rel.startswith("tests/"):
            errors.append(
                f"production file includes test file: {source_rel} -> {target_rel}"
            )
            return
        errors.append(
            f"production file includes non-production target: {source_rel} -> {target_rel}"
        )
        return

    if target_layer not in ALLOWED_PRODUCTION_IMPORTS[source_layer]:
        errors.append(
            "illegal layer dependency: "
            f"{source_layer} ({source_rel}) -> {target_layer} ({target_rel})"
        )

    if source_layer == target_layer and target.suffix in SOURCE_SUFFIXES:
        errors.append(
            f"same-layer import must target an interface header: {source_rel} -> {target_rel}"
        )


def check_file(source: Path, errors: list[str]) -> list[Path]:
    targets: list[Path] = []
    source_rel = relative_path(source)
    text = source.read_text(encoding="utf-8")
    for line_number, line in enumerate(text.splitlines(), start=1):
        match = INCLUDE_PATTERN.match(line)
        if not match:
            continue
        target_text = match.group("target").strip()
        target = resolve_include(source, target_text)
        if target is None:
            continue
        if not is_project_source(relative_path(target)):
            continue
        targets.append(target)
        try:
            check_direction(source, target, errors)
        except Exception as exc:  # pragma: no cover - defensive diagnostic
            errors.append(
                f"include check failed at {source_rel}:{line_number}: {exc}"
            )
    return targets


def find_cycles(graph: dict[Path, list[Path]], errors: list[str]) -> None:
    state: dict[Path, int] = {}
    stack: list[Path] = []

    def visit(node: Path) -> None:
        state[node] = 1
        stack.append(node)
        for neighbor in graph.get(node, []):
            if state.get(neighbor, 0) == 0:
                visit(neighbor)
            elif state.get(neighbor, 0) == 1:
                start = stack.index(neighbor)
                cycle = " -> ".join(relative_path(p) for p in stack[start:] + [neighbor])
                errors.append(f"include cycle: {cycle}")
        stack.pop()
        state[node] = 2

    for node in sorted(graph, key=relative_path):
        if state.get(node, 0) == 0:
            visit(node)


def main() -> int:
    errors: list[str] = []
    graph: dict[Path, list[Path]] = {}
    sources = collect_sources()
    if not sources:
        print("[FAIL] architecture check found no source files")
        return 1
    for source in sources:
        graph[source] = check_file(source, errors)
    find_cycles(graph, errors)
    if errors:
        for error in errors:
            print(f"[FAIL] {error}")
        print(f"[FAIL] architecture check: {len(errors)} violation(s)")
        return 1
    print(f"[OK] architecture check: {len(sources)} source files, no violations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
