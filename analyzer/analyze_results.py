"""Multi-seed plots for one experiment, generated from its aggregated results.json.

Sequential runs get bit flips and BWT per task, the class-incremental and task-incremental
R matrices, accuracy versus seen classes and accuracy per epoch. JOINT runs get accuracy per
epoch, final accuracy, the normalized confusion matrix and total bit flips. Every plot shows
the mean and the population standard deviation across seeds. The function records an
"analysis" section in results.json so that later scans can tell the experiment is done.

Example:
    python analyzer/analyze_results.py cl/results/ER_ACE/<experiment>/results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.metrics import (
    plot_accuracy_history,
    plot_accuracy_vs_classes,
    plot_matrix,
    plot_task_metric,
)


def seed_statistics(values: list[Any]) -> dict[str, Any]:
    """Return element-wise mean, population std and count across seeds.

    Arrays of different lengths are padded with NaN, so a seed with fewer entries only
    contributes to the positions it has.
    """
    arrays = [np.asarray(value, dtype=float) for value in values]
    shape = tuple(
        max((array.shape[axis] if axis < array.ndim else 0) for array in arrays)
        for axis in range(max((array.ndim for array in arrays), default=0))
    )
    data = np.full((len(arrays), *shape), np.nan)
    for index, array in enumerate(arrays):
        slices = (index,) + tuple(slice(0, size) for size in array.shape)
        data[slices] = array

    count = np.sum(~np.isnan(data), axis=0)
    total = np.nansum(data, axis=0)
    mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
    centered = data - mean
    variance = np.divide(
        np.nansum(centered * centered, axis=0),
        count,
        out=np.full_like(total, np.nan),
        where=count > 0,
    )
    return {"mean": mean, "std": np.sqrt(np.maximum(variance, 0.0)), "count": count}


def _save_curve(
    values: list[Any],
    path: Path,
    ylabel: str,
    *,
    x_values: list[float] | None = None,
    percentage: bool = False,
) -> dict[str, Any]:
    """Plot a per-task curve (or accuracy versus seen classes when x_values is given)."""
    stats = seed_statistics(values)
    mean = np.asarray(stats["mean"], dtype=float).reshape(-1)
    standard_deviation = np.asarray(stats["std"], dtype=float).reshape(-1)
    if x_values is not None:
        plot_accuracy_vs_classes(
            mean.tolist(),
            list(x_values),
            path,
            standard_deviation=standard_deviation.tolist(),
        )
    else:
        plot_task_metric(
            mean.tolist(),
            ylabel,
            "",
            path,
            percentage_axis=percentage,
            standard_deviation=standard_deviation.tolist(),
        )
    return stats


def _save_history(values: list[Any], path: Path) -> dict[str, Any]:
    """Plot the per-epoch accuracy history of a sequential run, one line per task."""
    stats = seed_statistics(values)
    mean = np.asarray(stats["mean"], dtype=float)
    standard_deviation = np.asarray(stats["std"], dtype=float)
    if mean.ndim == 1:
        mean = mean[None, :]
        standard_deviation = standard_deviation[None, :]
    plot_accuracy_history(
        mean.tolist(),
        path,
        title=None,
        standard_deviation_history=standard_deviation.tolist(),
        show_markers=False,
    )
    return stats


def _save_joint_history(values: list[Any], path: Path) -> dict[str, Any]:
    """Plot the per-epoch accuracy history of a JOINT run as a single mean line."""
    stats = seed_statistics(values)
    mean = np.asarray(stats["mean"], dtype=float).reshape(-1)
    standard_deviation = np.asarray(stats["std"], dtype=float).reshape(-1)
    plot_accuracy_history(
        [mean.tolist()],
        path,
        title=None,
        standard_deviation_history=[standard_deviation.tolist()],
        show_markers=False,
        legend_labels=["Mean ± SD"],
    )
    return stats


def _save_joint_point(
    values: list[Any],
    path: Path,
    ylabel: str,
    labels: list[Any],
    *,
    scale: float = 1.0,
    label_format: str = "{:.2f}%",
) -> dict[str, Any]:
    """Plot a single JOINT metric as one labelled point with its error bar."""
    stats = seed_statistics(values)
    mean = np.asarray(stats["mean"], dtype=float).reshape(-1) * scale
    standard_deviation = np.asarray(stats["std"], dtype=float).reshape(-1) * scale
    plot_task_metric(
        mean.tolist(),
        ylabel,
        "",
        path,
        connect_points=False,
        point_labels=np.asarray(labels, dtype=float).reshape(-1).tolist(),
        label_format=label_format,
        standard_deviation=standard_deviation.tolist(),
        standard_deviation_as_errorbar=True,
    )
    return stats


def _save_matrix(values: list[Any], path: Path, *, show_values: bool = True) -> dict[str, Any]:
    """Plot the mean matrix across seeds, annotated with mean ± std per cell."""
    stats = seed_statistics(values)
    mean = np.asarray(stats["mean"], dtype=float)
    standard_deviation = np.asarray(stats["std"], dtype=float)
    annotations = [
        [
            f"{mean[row, col]:.4f}\n±{standard_deviation[row, col]:.4f}"
            if not np.isnan(mean[row, col])
            else ""
            for col in range(mean.shape[1])
        ]
        for row in range(mean.shape[0])
    ]
    plot_matrix(
        mean,
        "",
        path,
        xlabel="Evaluated task",
        ylabel="Training task",
        annotations=annotations,
        show_values=show_values,
        show_tick_labels=show_values,
    )
    return stats


def _normalize_confusion_matrices(values: list[Any]) -> list[list[list[float]]]:
    """Convert per-class confusion counts into row-normalized accuracies."""
    normalized = []
    for value in values:
        matrix = np.asarray(value, dtype=float)
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized.append(
            np.divide(matrix, row_totals, out=np.zeros_like(matrix), where=row_totals > 0).tolist()
        )
    return normalized


def _plot_sequential(collect, output_dir: Path) -> None:
    """Write every plot of a sequential experiment."""
    for key, filename, ylabel in (
        ("bit_flips", "bitflips_per_task.png", "Bit flips"),
        ("bwt", "bwt_per_task.png", "BWT"),
    ):
        values = collect(key)
        if values:
            _save_curve(values, output_dir / filename, ylabel)

    for key, filename in (
        ("standard_class_incremental", "standard_r_matrix.png"),
        ("task_incremental", "task_incremental_r_matrix.png"),
    ):
        values = collect(key)
        if values:
            _save_matrix(values, output_dir / filename)

    values = collect("accuracy_vs_classes")
    if values:
        _save_curve(
            [item["accuracy_percent"] for item in values],
            output_dir / "accuracy_vs_classes.png",
            "Accuracy (%)",
            x_values=values[0]["classes_seen"],
            percentage=True,
        )

    values = collect("accuracy_history")
    if values:
        _save_history(values, output_dir / "accuracy_per_epoch.png")


def _plot_joint(collect, output_dir: Path) -> None:
    """Write every plot of a JOINT experiment."""
    values = collect("accuracy_history")
    if values:
        _save_joint_history(values, output_dir / "accuracy_per_epoch.png")

    values = collect("final_accuracy") or collect("final_accuracy_on_test")
    if values:
        final_mean = float(np.asarray(seed_statistics(values)["mean"]).reshape(-1)[0])
        _save_joint_point(
            values,
            output_dir / "final_accuracy.png",
            "Accuracy (%)",
            [final_mean * 100.0],
            scale=100.0,
        )

    values = collect("confusion_matrix")
    if values:
        _save_matrix(
            _normalize_confusion_matrices(values),
            output_dir / "confusion_matrix.png",
            show_values=False,
        )

    values = collect("total_bit_flips")
    percentages = collect("bit_flip_percentage")
    if values and percentages:
        mean_percentage = float(np.asarray(seed_statistics(percentages)["mean"]).reshape(-1)[0])
        _save_joint_point(
            values,
            output_dir / "bitflips_total.png",
            "Flipped bits",
            [mean_percentage],
            label_format="{:.4f}%",
        )


def analyze_results(results_path: str | Path) -> dict[str, Any]:
    """Create the experiment plots next to results.json and record the analysis in it.

    Accepts both an aggregated file with a "seeds" object and a single-run file (treated
    as one seed with zero standard deviation). Raises ValueError for experiment types other
    than sequential and JOINT.
    """
    results_path = Path(results_path)
    if results_path.suffix.lower() != ".json":
        raise ValueError(f"Expected a JSON file, got: {results_path}")
    if not results_path.is_file():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    results = json.loads(results_path.read_text(encoding="utf-8"))
    seeds = results.get("seeds")
    if isinstance(seeds, dict) and seeds:
        runs = list(seeds.values())
    elif "experiment_type" in results:
        seeds = {str(results.get("seed", "single")): results}
        runs = [results]
    else:
        raise ValueError("The JSON must contain a non-empty 'seeds' object or a single run.")

    def collect(key: str) -> list[Any]:
        """Return the value of key for every seed, or an empty list if any seed lacks it."""
        values = [run.get(key) for run in runs]
        return values if all(value is not None for value in values) else []

    output_dir = results_path.parent
    experiment_type = str(results.get("experiment_type", "")).lower()
    if "sequential" in experiment_type:
        _plot_sequential(collect, output_dir)
    elif "joint" in experiment_type:
        _plot_joint(collect, output_dir)
    else:
        raise ValueError("Unsupported experiment_type. Expected 'sequential' or 'joint'.")

    results.pop("statistics", None)
    results["analysis"] = {
        "num_seeds": len(runs),
        "seed_values": list(seeds),
        "plots_directory": str(output_dir),
    }
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    """Command-line entry point: analyze one results.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_json", type=Path, help="aggregated results.json of an experiment")
    args = parser.parse_args()
    analyze_results(args.results_json)
    print(f"Plots written to {args.results_json.parent}")


if __name__ == "__main__":
    main()
