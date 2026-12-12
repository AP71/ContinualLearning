"""Growth of the latent binary-weight norm along the task sequence.

In the A&B-BNN binary convolutions (HardBinaryScaledStdConv2d) the forward pass only sees
z = (W - mu) / sigma, so only the direction of W matters, not its length. The gradient is
orthogonal to (W - mu), so ||W - mu|| can only grow, and an Adam step rotates W by roughly
lr / ||W - mu||. A growing norm therefore lowers plasticity by itself, whatever the method.

For the best run of each method (same criterion as results_table: highest final Class-IL) and
for JOINT, initial.h5, after_task_01.h5, ... of every seed are read and, for every binary layer,
the mean norm of the centered filters ||W - mu_filter|| is computed.

Reported ratios (r = norm / initial norm):

- r_start_last: norm at the start of the last task / norm at the start of task 1. With Adam the
  effective learning rate of the last task is about lr / r_start_last (JOINT: final norm).
- r_final: norm after the last task / initial norm.

Per-experiment results go to <experiment>/latent_norms.json and are reused when present (use
--force to recompute). Shared outputs in analyzer/comparison_plots/: latent_norms.csv,
latent_norms_per_task.png and latent_norms_per_layer.png.

Examples (from the repository root):
    python -m analyzer.latent_norms
    python -m analyzer.latent_norms --force
    python -m analyzer.latent_norms --all-runs
    python -m analyzer.latent_norms --include-random
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyzer.results_table import collect_rows
from cl.results_layout import RESULTS_ROOT, find_experiment
from utils.checkpoint_analysis import _default_binary_layer, _load_state_dict

OUTPUT_DIR = ROOT / "analyzer" / "comparison_plots"
JSON_NAME = "latent_norms.json"
SCHEMA_VERSION = 1

NEGLIGIBLE, NOTABLE = 1.05, 1.30


@torch.no_grad()
def checkpoint_norms(path: Path) -> tuple[dict[str, float], float]:
    """Return the mean centered-filter norm of every binary layer and the global norm."""
    state = _load_state_dict(path)
    layers: dict[str, float] = {}
    total_sq = 0.0
    for name, w in state.items():
        if not (name.endswith(".weight") and w.ndim == 4 and _default_binary_layer(name, w)):
            continue
        wc = w.float() - w.float().mean(dim=(1, 2, 3), keepdim=True)
        per_filter = wc.flatten(1).norm(dim=1)
        layers[name] = float(per_filter.mean())
        total_sq += float(per_filter.pow(2).sum())
    if not layers:
        raise ValueError(f"no binary layer in {path}")
    return layers, total_sq ** 0.5


def checkpoint_chain(checkpoints: Path) -> list[Path]:
    """Return [initial, after_task_01, ...], or an empty list if any part is missing."""
    initial = checkpoints / "initial.h5"
    tasks = sorted(checkpoints.glob("after_task_*.h5"))
    return [initial, *tasks] if initial.is_file() and tasks else []


def analyze_experiment(exp: Path, force: bool) -> dict[str, Any] | None:
    """Compute (or reload) the per-checkpoint norms of every seed of one experiment."""
    out_path = exp / JSON_NAME
    if out_path.is_file() and not force:
        data = json.loads(out_path.read_text(encoding="utf-8"))
        if data.get("schema_version") == SCHEMA_VERSION:
            print(f"  -> already computed, read from {JSON_NAME}")
            return data

    seeds: dict[str, Any] = {}
    for seed_dir in sorted(d for d in exp.glob("seed*") if (d / "checkpoints").is_dir()):
        chain = checkpoint_chain(seed_dir / "checkpoints")
        if not chain:
            print(f"    {seed_dir.name}: incomplete checkpoints, skipped")
            continue
        per_layer: dict[str, list[float]] = {}
        global_norm: list[float] = []
        for ckpt in chain:
            layers, g = checkpoint_norms(ckpt)
            for name, value in layers.items():
                per_layer.setdefault(name, []).append(value)
            global_norm.append(g)
        seeds[seed_dir.name] = {
            "checkpoints": [c.stem for c in chain],
            "layers": per_layer,
            "global": global_norm,
        }
        print(f"    {seed_dir.name}: {len(chain)} checkpoint, "
              f"global norm {global_norm[0]:.3f} -> {global_norm[-1]:.3f}")
    if not seeds:
        return None

    data = {"schema_version": SCHEMA_VERSION, "experiment": exp.name, "seeds": seeds}
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _ratios(values: list[float]) -> np.ndarray:
    """Return the values divided by the first one."""
    arr = np.asarray(values, dtype=float)
    return arr / arr[0]


def _sample_std(values: list[float]) -> float:
    """Return the sample standard deviation, or 0 for a single value."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def summarize(data: dict[str, Any]) -> dict[str, Any]:
    """Compute the ratios per seed, then their mean and sample std across seeds."""
    curves, start_last, final, layer_final = [], [], [], []
    layer_names: list[str] | None = None
    for run in data["seeds"].values():
        r = _ratios(run["global"])
        curves.append(r)
        start_last.append(r[-2] if len(r) > 2 else r[-1])
        final.append(r[-1])
        names = list(run["layers"])
        layer_names = layer_names or names
        layer_final.append([_ratios(run["layers"][n])[-1] for n in layer_names])

    n_steps = min(len(c) for c in curves)
    curves = np.stack([c[:n_steps] for c in curves])
    layer_final = np.asarray(layer_final)
    layer_mean = layer_final.mean(axis=0)
    worst = int(np.argmax(layer_mean))
    return {
        "seeds": len(curves),
        "curve_mean": curves.mean(axis=0),
        "curve_std": curves.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros(n_steps),
        "r_start_last": (float(np.mean(start_last)), _sample_std(start_last)),
        "r_final": (float(np.mean(final)), _sample_std(final)),
        "layer_names": layer_names,
        "layer_final": layer_mean,
        "worst_layer": (layer_names[worst], float(layer_mean[worst])),
    }


def verdict(r: float) -> str:
    """Classify the effective learning-rate drop implied by a norm ratio."""
    if r < NEGLIGIBLE:
        return "negligible"
    if r < NOTABLE:
        return "worth mentioning"
    return "real effect"


def _label(row: dict[str, Any]) -> str:
    """Return the legend label of a row, prefixed by its method when needed."""
    run, group = row["run"], row["group"]
    return run if run.lower().startswith(group.lower()) or group == "Reference" else f"{group} – {run}"


def _short_layer(name: str) -> str:
    """Return a compact layer name for axis labels."""
    return name.removeprefix("feature.").removesuffix(".weight").replace("binary_", "")


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write the summary table as a semicolon-separated CSV file."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle, delimiter=";")
        w.writerow(["Method", "Run", "Seeds",
                    "r_start_last", "r_start_last std", "Adam lr_eff last task (%)",
                    "r_final", "r_final std", "Layer max r_final", "r_final layer max", "Verdict"])
        for row in rows:
            s = row["summary"]
            r = s["r_start_last"][0]
            w.writerow([row["group"], row["run"], s["seeds"],
                        f"{r:.4f}", f"{s['r_start_last'][1]:.4f}", f"{(1 / r - 1) * 100:+.1f}",
                        f"{s['r_final'][0]:.4f}", f"{s['r_final'][1]:.4f}",
                        _short_layer(s["worst_layer"][0]), f"{s['worst_layer'][1]:.4f}",
                        verdict(r)])


_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "p", "h", "H", "8", "<", ">"]


def _legend_below(ax) -> None:
    """Place the legend below the x axis across the full width."""
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.0, -0.14, 1.0, 0.0), mode="expand",
              ncol=min(4, max(1, len(labels))), frameon=False, fontsize=9, borderaxespad=0.0)


def plot_per_task(rows: list[dict[str, Any]], path: Path) -> None:
    """Plot the relative global norm after every task, one line per method."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for idx, row in enumerate(rows):
        s = row["summary"]
        label = _label(row)
        if row["is_joint"]:
            ax.axhline(s["r_final"][0], ls="--", lw=1.2, color="gray", label=f"{label} (final)")
            continue
        x = np.arange(len(s["curve_mean"]))
        (line,) = ax.plot(x, s["curve_mean"], marker=_MARKERS[idx % len(_MARKERS)], ms=6, lw=2, label=label)
        ax.fill_between(x, s["curve_mean"] - s["curve_std"], s["curve_mean"] + s["curve_std"],
                        alpha=0.15, color=line.get_color())
    for y, ls in ((NEGLIGIBLE, ":"), (NOTABLE, "-.")):
        ax.axhline(y, ls=ls, lw=0.8, color="black", alpha=0.5)
    ax.set_xlabel("Checkpoint (0 = initial, t = after task t)")
    ax.set_ylabel(r"$\|W-\mu\|_t \,/\, \|W-\mu\|_0$  (all binary layers)")
    ax.set_title("Latent weight norm growth (Adam: effective lr ∝ 1 / ratio)")
    ax.grid(alpha=0.3)
    _legend_below(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_per_layer(rows: list[dict[str, Any]], path: Path) -> None:
    """Plot r_final for every binary layer, one line per method."""
    fig, ax = plt.subplots(figsize=(13, 6))
    names = rows[0]["summary"]["layer_names"]
    for idx, row in enumerate(rows):
        s = row["summary"]
        if s["layer_names"] != names:
            print(f"  [plot layer] {row['run']}: different layers, skipped")
            continue
        ax.plot(range(len(names)), s["layer_final"], marker=_MARKERS[idx % len(_MARKERS)], ms=6, lw=1.5,
                ls="--" if row["is_joint"] else "-", label=_label(row))
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([_short_layer(n) for n in names], rotation=90, fontsize=7)
    ax.set_ylabel(r"$\|W-\mu\|_{final} \,/\, \|W-\mu\|_0$")
    ax.set_title("Latent norm growth per binary layer (end of sequence)")
    ax.grid(alpha=0.3)
    _legend_below(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def select_rows(all_runs: bool, include_random: bool) -> list[dict[str, Any]]:
    """Select the best run of each method (or every run) plus JOINT."""
    selected = []
    for row in collect_rows(RESULTS_ROOT):
        folder = row["folder"].lower()
        is_joint = "joint" in folder
        if "_random_" in folder and not include_random:
            continue
        if is_joint or (row["kind"] == "run" and (all_runs or row.get("best"))):
            selected.append({**row, "is_joint": is_joint})
    return selected


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="recompute even if latent_norms.json exists")
    parser.add_argument("--all-runs", action="store_true", help="every run, not only the best per method")
    parser.add_argument("--include-random", action="store_true", help="include runs from random initialization")
    args = parser.parse_args()

    rows = []
    for row in select_rows(args.all_runs, args.include_random):
        exp = find_experiment(row["folder"])
        print(f"[{row['group']}] {row['folder']}")
        if exp is None:
            print("  -> folder not found, skipped")
            continue
        try:
            data = analyze_experiment(exp, args.force)
        except Exception as exc:
            print(f"  -> ERROR: {exc!r}")
            continue
        if data is None:
            print("  -> no checkpoints, skipped")
            continue
        rows.append({**row, "summary": summarize(data)})

    if not rows:
        raise SystemExit("No experiment with checkpoints found.")
    rows.sort(key=lambda r: (r["is_joint"], r["group"].lower()))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "latent_norms.csv"
    write_csv(rows, csv_path)
    plot_per_task(rows, OUTPUT_DIR / "latent_norms_per_task.png")
    plot_per_layer(rows, OUTPUT_DIR / "latent_norms_per_layer.png")

    print(f"\n{'Method':16s}{'Run':42s}{'r_start_last':>14s}{'lr_eff':>9s}{'r_final':>10s}  verdict")
    for row in rows:
        s = row["summary"]
        r = s["r_start_last"][0]
        print(f"{row['group']:16s}{row['run'][:41]:42s}{r:14.4f}{(1 / r - 1) * 100:+8.1f}%"
              f"{s['r_final'][0]:10.4f}  {verdict(r)}")
    print(f"\n  {csv_path}\n  {OUTPUT_DIR / 'latent_norms_per_task.png'}\n  {OUTPUT_DIR / 'latent_norms_per_layer.png'}")


if __name__ == "__main__":
    main()
