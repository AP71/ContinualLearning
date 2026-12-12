"""Recompute the bit flips of every experiment from its checkpoints, with the effective A&B-BNN
bits sign(W - filter mean) (see utils.checkpoint_analysis.sws_bits).

For every experiment in cl/results and every seed, consecutive checkpoints are compared
(initial -> after_task_01 -> after_task_02 -> ...), the same pairs as CheckpointAndBitFlipPlugin.
The script then updates seedXX/results.json, seedXX/plot_points.json and the aggregated
results.json, and regenerates the plots with analyze_results. The first time a file is
modified a *.pre_sws.json backup is saved. Experiments already recomputed are skipped.

Examples (from the repository root):
    python -m analyzer.recompute_bitflips
    python -m analyzer.recompute_bitflips LwF naive
    python -m analyzer.recompute_bitflips --force
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyzer.analyze_results import analyze_results
from cl.results_layout import RESULTS_ROOT, experiment_dirs
from utils.checkpoint_analysis import compare_checkpoints

METHOD = "sws"


def _read(path: Path) -> dict[str, Any]:
    """Return the parsed JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: dict[str, Any]) -> None:
    """Write the JSON file, saving a *.pre_sws.json backup the first time."""
    backup = path.with_name(path.stem + ".pre_sws.json")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _checkpoint_chain(checkpoints: Path) -> list[Path]:
    """Return [initial, after_task_01, ...], or an empty list if any part is missing."""
    tasks = sorted(checkpoints.glob("after_task_*.h5"))
    initial = checkpoints / "initial.h5"
    return [initial, *tasks] if initial.is_file() and tasks else []


def _seed_flips(chain: list[Path]) -> dict[str, Any]:
    """Return the bit-flip fields of one seed computed from its checkpoint chain."""
    flips, percentages, total_bits = [], [], None
    for previous, current in zip(chain, chain[1:]):
        summary = compare_checkpoints(previous, current, distribution_sample_size=1)["binary_summary"]
        flips.append(int(summary["bit_flips"]))
        percentages.append(float(summary["bit_flip_percentage"]))
        total_bits = int(summary["total_bits"])
    return {
        "bit_flips": flips,
        "bit_flip_percentages": percentages,
        "total_binary_bits": total_bits,
        "bit_flip_percentage": (
            float(sum(flips) / (total_bits * len(flips)) * 100.0) if total_bits and flips else None
        ),
        "total_bit_flips": int(sum(flips)),
        "bit_flip_method": METHOD,
    }


def _apply(run: dict[str, Any], new: dict[str, Any]) -> None:
    """Copy the new fields into a run; total_bit_flips only where it already exists (JOINT)."""
    for key, value in new.items():
        if key == "total_bit_flips" and key not in run:
            continue
        run[key] = value


def _update_seed(seed_dir: Path, seeds: dict[str, Any]) -> None:
    """Recompute one seed and update its files and its entry in the aggregated results."""
    chain = _checkpoint_chain(seed_dir / "checkpoints")
    if not chain:
        print(f"    {seed_dir.name}: incomplete checkpoints, skipped")
        return
    new = _seed_flips(chain)
    old = None
    seed_json = seed_dir / "results.json"
    if seed_json.is_file():
        run = _read(seed_json)
        old = run.get("bit_flips")
        _apply(run, new)
        _write(seed_json, run)
    points_json = seed_dir / "plot_points.json"
    if points_json.is_file():
        points = _read(points_json)
        if "bitflips_per_task" in points:
            points["bitflips_per_task"]["x"] = list(range(len(new["bit_flips"])))
            points["bitflips_per_task"]["y"] = new["bit_flips"]
            _write(points_json, points)
    key = seed_dir.name.removeprefix("seed")
    key = key if key in seeds else seed_dir.name
    if key in seeds:
        _apply(seeds[key], new)
    old_total = sum(old) if isinstance(old, list) else None
    print(f"    {seed_dir.name}: total flips {old_total} -> {new['total_bit_flips']}")


def process_experiment(experiment: Path, force: bool) -> str:
    """Recompute the bit flips of one experiment and return a short outcome message."""
    aggregate_path = experiment / "results.json"
    seed_folders = sorted(d for d in experiment.glob("seed*") if (d / "checkpoints").is_dir())
    if not aggregate_path.is_file() or not seed_folders:
        return "skip (no results.json or checkpoints)"
    aggregate = _read(aggregate_path)
    seeds = aggregate.get("seeds", {})
    if not force and seeds and all(run.get("bit_flip_method") == METHOD for run in seeds.values()):
        return "skip (already recomputed)"
    for seed_dir in seed_folders:
        _update_seed(seed_dir, seeds)
    _write(aggregate_path, aggregate)
    analyze_results(aggregate_path)
    return "ok"


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("filters", nargs="*", help="substrings to match in the experiment folder name")
    parser.add_argument("--force", action="store_true", help="recompute even if already done")
    args = parser.parse_args()

    experiments = sorted(
        path
        for path in experiment_dirs(RESULTS_ROOT)
        if not args.filters or any(text.lower() in path.name.lower() for text in args.filters)
    )
    for experiment in experiments:
        print(f"[{experiment.name}]")
        try:
            print(f"  -> {process_experiment(experiment, args.force)}")
        except Exception as exc:
            print(f"  -> ERROR: {exc!r}")


if __name__ == "__main__":
    main()
