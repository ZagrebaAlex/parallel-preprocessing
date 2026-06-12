#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "results" / "logs"
OUT_CSV = ROOT / "results" / "experiments_summary.csv"


FILENAME_RE = re.compile(
    r"^(?P<size>small|medium|large)_(?P<mode>standard|minmax)_(?P<backend>serial|simd|omp|mpi|cuda)"
    r"(?:_(?P<kind>t|p)(?P<parallel>\d+))?_br(?P<br>\d+)\.log$"
)

ROWS_RE = re.compile(r"^\s*rows:\s*(\d+)\s*$", re.M)
COLS_RE = re.compile(r"^\s*cols:\s*(\d+)\s*$", re.M)
STATUS_RE = re.compile(r"^Status:\s*(OK|FAILED(?:\s*\((\d+)\))?)\s*$", re.M)
REAL_RE = re.compile(r"^real\s+([0-9.]+)\s*$", re.M)
PROGRAM_RUNTIME_RE = re.compile(r"^(Serial|SIMD|OpenMP|MPI|CUDA) runtime:\s*([0-9.]+)\s*ms\s*$", re.M)
LOAD_US_RE = re.compile(r"^(Serial|SIMD|OpenMP|MPI|CUDA) load_us:\s*([0-9.]+)\s*us\s*$", re.M)
LOAD_MS_RE = re.compile(r"^(Serial|SIMD|OpenMP|MPI|CUDA) load:\s*([0-9.]+)\s*ms\s*$", re.M)
STATS_US_RE = re.compile(r"^(Serial|SIMD|OpenMP|MPI|CUDA) stats_us:\s*([0-9.]+)\s*us\s*$", re.M)
STATS_MS_RE = re.compile(r"^(Serial|SIMD|OpenMP|MPI|CUDA) stats:\s*([0-9.]+)\s*ms\s*$", re.M)
TRANSFORM_US_RE = re.compile(r"^(Serial|SIMD|OpenMP|MPI|CUDA) transform_us:\s*([0-9.]+)\s*us\s*$", re.M)
TRANSFORM_MS_RE = re.compile(r"^(Serial|SIMD|OpenMP|MPI|CUDA) transform:\s*([0-9.]+)\s*ms\s*$", re.M)
SAVE_US_RE = re.compile(r"^(Serial|SIMD|OpenMP|MPI|CUDA) save_us:\s*([0-9.]+)\s*us\s*$", re.M)
SAVE_MS_RE = re.compile(r"^(Serial|SIMD|OpenMP|MPI|CUDA) save:\s*([0-9.]+)\s*ms\s*$", re.M)
MPIRUN_TAG_RE = re.compile(r"^\[\d+,\d+\]<(?:stdout|stderr)>:(.*)$")


def size_to_shape(size: str) -> tuple[int, int]:
    if size == "small":
        return 1_000_000, 32
    if size == "medium":
        return 5_000_000, 64
    if size == "large":
        return 10_000_000, 128
    raise ValueError(size)


def normalize_log_text(text: str) -> str:
    """Strip mpirun --tag-output prefixes so the timing regexes can match."""
    normalized_lines: list[str] = []
    for line in text.splitlines():
        match = MPIRUN_TAG_RE.match(line)
        if match:
            normalized_lines.append(match.group(1))
        else:
            normalized_lines.append(line)
    return "\n".join(normalized_lines)


def parse_log(path: Path) -> dict[str, str]:
    text = normalize_log_text(path.read_text(errors="ignore"))
    match = FILENAME_RE.match(path.name)
    if not match:
        raise ValueError(f"Unrecognized log filename: {path.name}")

    size = match.group("size")
    mode = match.group("mode")
    backend = match.group("backend")
    kind = match.group("kind") or ""
    parallel = match.group("parallel") or ""
    batch_size = match.group("br") or ""
    rows, cols = size_to_shape(size)

    rows_match = ROWS_RE.search(text)
    cols_match = COLS_RE.search(text)
    status_match = STATUS_RE.search(text)
    real_match = REAL_RE.search(text)
    runtime_match = PROGRAM_RUNTIME_RE.search(text)
    load_us_match = LOAD_US_RE.search(text)
    load_ms_match = LOAD_MS_RE.search(text)
    stats_us_match = STATS_US_RE.search(text)
    stats_ms_match = STATS_MS_RE.search(text)
    transform_us_match = TRANSFORM_US_RE.search(text)
    transform_ms_match = TRANSFORM_MS_RE.search(text)
    save_us_match = SAVE_US_RE.search(text)
    save_ms_match = SAVE_MS_RE.search(text)

    def normalized_time(us_match: re.Match[str] | None, ms_match: re.Match[str] | None) -> str:
        if us_match:
            return us_match.group(2)
        if ms_match:
            value_us = float(ms_match.group(2)) * 1000.0
            return str(int(round(value_us)))
        return ""

    return {
        "approach": backend,
        "dataset_size": size,
        "mode": mode,
        "rows": rows_match.group(1) if rows_match else str(rows),
        "cols": cols_match.group(1) if cols_match else str(cols),
        "parallel_kind": kind,
        "parallel_value": parallel,
        "batch_size": batch_size,
        "program_runtime_ms": runtime_match.group(2) if runtime_match else "",
        "load_us": normalized_time(load_us_match, load_ms_match),
        "stats_us": normalized_time(stats_us_match, stats_ms_match),
        "transform_us": normalized_time(transform_us_match, transform_ms_match),
        "save_us": normalized_time(save_us_match, save_ms_match),
        "real_sec": real_match.group(1) if real_match else "",
        "status": status_match.group(1) if status_match else "",
        "log_file": path.name,
    }


def main() -> None:
    rows: list[dict[str, str]] = []
    for path in sorted(LOG_DIR.glob("*.log")):
        rows.append(parse_log(path))

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "approach",
        "dataset_size",
        "mode",
        "rows",
        "cols",
        "parallel_kind",
        "parallel_value",
        "batch_size",
        "program_runtime_ms",
        "load_us",
        "stats_us",
        "transform_us",
        "save_us",
        "real_sec",
        "status",
        "log_file",
    ]
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {OUT_CSV} with {len(rows)} rows")


if __name__ == "__main__":
    main()
