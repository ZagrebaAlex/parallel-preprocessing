#!/usr/bin/env python3
"""
Plot a timing breakdown for each backend across all 3 dataset sizes.

This script expects results/experiments_summary.csv to contain:
  - approach
  - dataset_size
  - mode
  - batch_size
  - status
  - load_us
  - stats_us
  - transform_us
  - save_us

It produces 4 figures:
  - standard + small batch
  - standard + large batch
  - minmax + small batch
  - minmax + large batch

Each figure has 3 subplots, one per dataset size, and shows stacked bars per backend.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "results" / "experiments_summary.csv"
PLOTS_DIR = ROOT / "results" / "plots"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        delimiter = ";" if sample.count(";") > sample.count(",") else ","
        return list(csv.DictReader(f, delimiter=delimiter))


def to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def best_row_by_backend(rows: list[dict[str, str]], mode: str, batch_size: str) -> dict[tuple[str, str], dict[str, str]]:
    """
    For each (dataset_size, backend), choose the fastest successful run for the given mode/batch.
    """
    best: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        if row.get("mode") != mode or row.get("batch_size") != batch_size:
            continue
        if not row.get("status", "").startswith("OK"):
            continue

        key = (row.get("dataset_size", ""), row.get("approach", ""))
        runtime = to_float(row.get("program_runtime_ms"))
        if runtime is None:
            continue

        current = best.get(key)
        current_runtime = to_float(current.get("program_runtime_ms")) if current else None
        if current is None or current_runtime is None or runtime < current_runtime:
            best[key] = row

    return best


def add_float(row: dict[str, str], key: str) -> float:
    return to_float(row.get(key)) or 0.0


def phase_ms(row: dict[str, str], us_key: str, ms_key: str) -> float:
    if row.get(us_key, "") != "":
        return add_float(row, us_key) / 1000.0
    return add_float(row, ms_key)


def try_import_matplotlib():
    try:
        import matplotlib.pyplot as plt  # type: ignore
        return plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "matplotlib is not installed. Install it with:\n"
            "  python3 -m pip install matplotlib\n"
        ) from exc


def plot_breakdown(rows: list[dict[str, str]], mode: str, batch_size: str) -> None:
    dataset_order = ["small", "medium", "large"]
    colors = {
        "load": "#9ecae1",
        "stats": "#6baed6",
        "transform": "#3182bd",
        "save": "#de2d26",
    }

    best = best_row_by_backend(rows, mode, batch_size)
    backends = sorted({backend for (_, backend) in best.keys()})
    if not backends:
        return

    plt = try_import_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    if len(dataset_order) == 1:
        axes = [axes]

    for ax, dataset_size in zip(axes, dataset_order):
        loads = []
        stats = []
        transforms = []
        saves = []

        for backend in backends:
            row = best.get((dataset_size, backend))
            loads.append(phase_ms(row, "load_us", "load_ms") if row else 0.0)
            stats.append(phase_ms(row, "stats_us", "stats_ms") if row else 0.0)
            transforms.append(phase_ms(row, "transform_us", "transform_ms") if row else 0.0)
            saves.append(phase_ms(row, "save_us", "save_ms") if row else 0.0)

        x = range(len(backends))
        ax.bar(x, loads, color=colors["load"], label="load")
        bottom2 = loads
        ax.bar(x, stats, bottom=bottom2, color=colors["stats"], label="stats")
        bottom3 = [a + b for a, b in zip(loads, stats)]
        ax.bar(x, transforms, bottom=bottom3, color=colors["transform"], label="transform")
        bottom4 = [a + b for a, b in zip(bottom3, transforms)]
        ax.bar(x, saves, bottom=bottom4, color=colors["save"], label="save")

        ax.set_title(dataset_size)
        ax.set_xticks(list(x))
        ax.set_xticklabels(backends, rotation=25, ha="right")
        ax.grid(True, axis="y", alpha=0.25)
        ax.set_xlabel("Backend")

    axes[0].set_ylabel("Milliseconds")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.suptitle(f"Timing breakdown by backend - {mode} - batch {batch_size}", y=1.02)
    fig.tight_layout()
    out = PLOTS_DIR / f"backend_breakdown_{mode}_{batch_size}_all_sizes.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows = load_rows(CSV_PATH)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    for mode in ["standard", "minmax"]:
        for batch_size in ["100000", "500000"]:
            plot_breakdown(rows, mode, batch_size)

    print(f"Wrote plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
