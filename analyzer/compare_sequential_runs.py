"""Comparison plots of the sequential runs in cl/results, one line per run.

Writes to analyzer/comparison_plots/: class-incremental accuracy versus seen classes (with
JOINT, linear probe and SLDA references), task-incremental accuracy versus seen classes, bit
flips per task and BWT per task. With BEST_RUN_PER_METHOD only the run with the highest final
class-incremental accuracy of each method folder is drawn.

Example:
    python -m analyzer.compare_sequential_runs
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyzer.analyze_results import seed_statistics
from cl.results_layout import RESULTS_ROOT, experiment_dirs, results_dir

OUTPUT_DIR = ROOT / "analyzer" / "comparison_plots"
BEST_RUN_PER_METHOD = True
REFERENCE_STYLES = {
    "JOINT": {"color": "black", "linestyle": "--"},
    "Linear probe": {"color": "#555555", "linestyle": "-."},
}
SLDA_STYLE = {"color": "#777777", "linestyle": "--", "marker": "x", "linewidth": 1.8, "markersize": 6}
COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf", "#006d77", "#f4a261", "#2a9d8f", "#e9c46a", "#264653",
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "p", "h", "H", "8", "<", ">"]
CURVE_METRICS = ("accuracy_vs_classes", "task_incremental_accuracy_vs_classes")


def _clean_experiment_name(folder_name: str) -> str:
    """Turn an experiment folder name into a short legend label."""
    text = folder_name.removeprefix("cifar100_avalanche_")
    if text.startswith("metaplasticity"):
        if "paper" in text:
            return "Metaplasticity paper"
        match = re.search(r"v(\d+)(?:_m(\d+))?", text)
        if match:
            version, momentum = match.groups()
            return f"Metaplasticity v{version}" + (f" m{momentum}" if momentum else "")
        return "Metaplasticity"
    if text.startswith("naive_random"):
        return "Naive random"
    if text.startswith("naive"):
        return "Naive checkpoint"
    for token in ("_checkpoint_resneta_3seeds", "_random_resneta_3seeds", "_resneta_3seeds", "_checkpoint", "_random"):
        text = text.replace(token, "")
    for token in ("_v2", "_v3", "_v4", "_m3", "_m6"):
        text = text.replace(token, " " + token[1:])
    return text.replace("_", " ").strip()


def _read_json(path: Path) -> dict[str, Any] | None:
    """Return the parsed JSON file, or None if it is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _load_sequential_results() -> list[tuple[str, dict[str, Any], str]]:
    """Return (folder name, results.json, method group) of every sequential run with seeds."""
    results: list[tuple[str, dict[str, Any], str]] = []
    for folder in experiment_dirs(RESULTS_ROOT):
        payload = _read_json(folder / "results.json")
        if not isinstance(payload, dict):
            continue
        if "joint" in str(payload.get("experiment_type", "")).lower():
            continue
        if not isinstance(payload.get("seeds"), dict) or not payload["seeds"]:
            continue
        results.append((folder.name, payload, folder.parent.name))
    return results


def _final_class_incremental(series: dict[str, Any]) -> float:
    """Return the final class-incremental accuracy (%) averaged over seeds, or -inf if absent."""
    curve = series.get("accuracy_vs_classes")
    if curve is None:
        return float("-inf")
    return float(np.asarray(curve[1], dtype=float)[-1])


def _best_run_per_method(runs: list[tuple[str, dict[str, Any], str]]) -> list[tuple[str, dict[str, Any], str]]:
    """Keep, for each method group, the run with the highest final class-incremental accuracy."""
    best: dict[str, tuple[float, tuple[str, dict[str, Any], str]]] = {}
    for run in runs:
        score = _final_class_incremental(_series_from_experiment(run[1]))
        if score == float("-inf"):
            continue
        if run[2] not in best or score > best[run[2]][0]:
            best[run[2]] = (score, run)
    print("Best run per method (final Class-IL):")
    for group, (score, run) in sorted(best.items()):
        print(f"  {group:15s} {score:6.2f}%  {run[0]}")
    return [run for _, run in best.values()]


def _load_reference_lines() -> dict[str, float]:
    """Return the final accuracy (%) of JOINT and of the linear probe, when available."""
    references: dict[str, float] = {}
    joint = _read_json(results_dir("JOINT") / "cifar100_avalanche_JOINT_checkpoint_resneta_3seeds" / "results.json")
    if joint and isinstance(joint.get("seeds"), dict):
        values = [
            float(seed["final_accuracy_percent"])
            for seed in joint["seeds"].values()
            if isinstance(seed, dict) and "final_accuracy_percent" in seed
        ]
        if values:
            references["JOINT"] = float(np.mean(values))
    probe = _read_json(results_dir("linear_probe") / "cifar100_linear_probe_checkpoint_resneta_3seeds" / "results.json")
    if probe:
        value = probe.get("test_accuracy_at_best_val_percent", {}).get("mean")
        if value is not None:
            references["Linear probe"] = float(value)
    return references


def _load_slda_curve() -> tuple[np.ndarray, np.ndarray] | None:
    """Return the class-incremental curve of SLDA on the frozen backbone, when available."""
    heads = _read_json(
        results_dir("statistical_heads") / "cifar100_statistical_heads_resneta_3seeds" / "results.json"
    )
    if not heads:
        return None
    y = heads.get("heads", {}).get("slda", {}).get("accuracy_vs_classes_percent")
    if not isinstance(y, list) or not y:
        return None
    y_arr = np.asarray(y, dtype=float)
    return 10.0 * np.arange(1, len(y_arr) + 1), y_arr


def _mean_across_runs(values: list[Any]) -> np.ndarray:
    """Return the flattened mean across seeds."""
    return np.asarray(seed_statistics(values)["mean"], dtype=float).reshape(-1)


def _per_seed_lists(seeds: dict[str, Any], key: str) -> list[list[Any]]:
    """Return the list stored under key for every seed that has one."""
    return [run[key] for run in seeds.values() if isinstance(run, dict) and isinstance(run.get(key), list)]


def _series_from_experiment(experiment: dict[str, Any]) -> dict[str, Any]:
    """Extract the seed-averaged curves of a sequential run (only those present)."""
    seeds = experiment.get("seeds")
    if not isinstance(seeds, dict):
        return {}
    series: dict[str, Any] = {}

    til_curves, x_til = [], None
    accuracies, classes = [], []
    for run in seeds.values():
        if not isinstance(run, dict):
            continue
        matrix = run.get("task_incremental")
        if isinstance(matrix, list) and matrix and isinstance(matrix[0], list):
            arr = np.asarray(matrix, dtype=float)
            if arr.ndim == 2 and arr.size:
                row_mean = np.nanmean(arr, axis=1)
                classes_per_task = int(run.get("classes_per_task", 10) or 10)
                x_til = classes_per_task * np.arange(1, len(row_mean) + 1, dtype=float)
                til_curves.append(100.0 * row_mean)
        entry = run.get("accuracy_vs_classes")
        if isinstance(entry, dict):
            accuracies.append(entry.get("accuracy_percent"))
            classes.append(entry.get("classes_seen"))

    if til_curves:
        series["task_incremental_accuracy_vs_classes"] = (x_til, np.nanmean(np.asarray(til_curves), axis=0))
    if accuracies and classes and all(isinstance(values, list) for values in accuracies):
        y = np.mean(np.vstack([np.asarray(values, dtype=float) for values in accuracies]), axis=0)
        series["accuracy_vs_classes"] = (np.asarray(classes[0], dtype=float), y)
    for key in ("bit_flips", "bwt"):
        values = _per_seed_lists(seeds, key)
        if values:
            series[key] = _mean_across_runs(values)
    return series


def _save_comparison_plot(
    series_by_experiment: dict[str, dict[str, Any]],
    *,
    metric_key: str,
    output_path: Path,
    xlabel: str,
    ylabel: str,
    y_formatter: Any | None = None,
    reference_lines: dict[str, float] | None = None,
    slda_curve: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """Draw one metric for every run, with optional reference lines and SLDA curve."""
    fig, axis = plt.subplots(figsize=(10, 6))
    for idx, (experiment_name, series) in enumerate(sorted(series_by_experiment.items())):
        if metric_key not in series:
            continue
        if metric_key in CURVE_METRICS:
            x, y = series[metric_key]
        else:
            y = series[metric_key]
            x = np.arange(1, len(y) + 1)
        axis.plot(
            x, y,
            marker=MARKERS[idx % len(MARKERS)],
            linewidth=2,
            markersize=6,
            color=COLORS[idx % len(COLORS)],
            label=experiment_name,
        )
    if slda_curve is not None:
        x, y = slda_curve
        axis.plot(x, y, label=f"SLDA, no buffer ({y[-1]:.1f}%)", **SLDA_STYLE)
    for name, value in (reference_lines or {}).items():
        style = REFERENCE_STYLES.get(name, {"color": "gray", "linestyle": "--"})
        axis.axhline(value, linewidth=1.5, label=f"{name} ({value:.1f}%)", **style)

    axis.set_xlabel(xlabel, fontsize=11)
    axis.set_ylabel(ylabel, fontsize=11)
    axis.grid(True, alpha=0.35)
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.0, -0.12, 1.0, 0.0),
        mode="expand",
        ncol=min(4, max(1, len(labels))),
        frameon=False,
        fontsize=9,
        borderaxespad=0.0,
    )
    if y_formatter is not None:
        axis.yaxis.set_major_formatter(y_formatter)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_comparison_plots(output_dir: Path | None = None) -> list[Path]:
    """Write the four comparison plots and return their paths."""
    output_dir = output_dir or OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = _load_sequential_results()
    if not runs:
        raise FileNotFoundError("No sequential experiment results were found under cl/results.")
    if BEST_RUN_PER_METHOD:
        runs = _best_run_per_method(runs)

    all_series: dict[str, dict[str, Any]] = {}
    for folder_name, payload, _ in runs:
        series = _series_from_experiment(payload)
        if series:
            all_series[_clean_experiment_name(folder_name)] = series
    if not all_series:
        raise ValueError("No valid sequential runs with the expected metrics were found.")
    bitflip_series = {label: series for label, series in all_series.items() if label != "Naive random"}

    plots = [
        (all_series, "accuracy_vs_classes", "accuracy_vs_classes_comparison.png", "Number of seen classes",
         "Accuracy (%)", {"reference_lines": _load_reference_lines(), "slda_curve": _load_slda_curve()}),
        (all_series, "task_incremental_accuracy_vs_classes", "task_incremental_r_matrix_comparison.png",
         "Number of seen classes", "Accuracy (%)", {}),
        (bitflip_series, "bit_flips", "bitflips_per_task_comparison.png", "Task", "Bit flips", {}),
        (all_series, "bwt", "bwt_per_task_comparison.png", "Task", "BWT (%)",
         {"y_formatter": FuncFormatter(lambda value, _: f"{value:.0f}%")}),
    ]
    generated = []
    for series, metric, filename, xlabel, ylabel, extra in plots:
        path = output_dir / filename
        _save_comparison_plot(series, metric_key=metric, output_path=path, xlabel=xlabel, ylabel=ylabel, **extra)
        generated.append(path)
    return generated


def main() -> None:
    """Command-line entry point: write the comparison plots."""
    paths = generate_comparison_plots()
    print("Created:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
