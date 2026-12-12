"""Status of every run in cl/results: which seeds are done, missing, stale or incomplete.

A seed of a sequential experiment is:

- ok: seed<N>/results.json exists, its class order is the one class_order_for_seed assigns
  to the seed, and all checkpoints (initial + one per task) are present;
- stale: results exist but were trained with another class order (runs made before the class
  order depended on the seed have no "class_order" field and used the natural order);
- incomplete: results are valid but some checkpoints are missing (no forgetting analysis);
- missing: no results for the seed.

JOINT experiments are checked for the presence of their seeds only; other experiment types are
ignored. The report ends with the runs still to launch, grouped by method, with the seeds to
pass to run_method.

With --archive-stale the stale seed folders are moved to cl/results_archive/<group>/<experiment>/,
together with the experiment-level forgetting.json that depends on them,
and the aggregated results.json is rewritten without those seeds and without its "analysis"
section. Nothing is deleted.

Examples:
    python analyzer/check_runs.py
    python analyzer/check_runs.py --all
    python analyzer/check_runs.py --archive-stale
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avalanche_plugin.utils import class_order_for_seed
from cl.results_layout import RESULTS_ROOT, experiment_dirs

SEEDS = (42, 2023, 3047)
NUM_TASKS = 10
ARCHIVE_ROOT = ROOT / "cl" / "results_archive"
DEPENDENT_FILES = ("forgetting.json",)
FOLDER_PATTERN = re.compile(
    r"^cifar100_avalanche_(?P<name>.+?)_(?P<init>checkpoint|random)_(?P<model>[^_]+)_3seeds(?P<suffix>.*)$"
)
STATUS_MARK = {"ok": "ok", "stale": "STALE", "incomplete": "no-ckpt", "missing": "-"}


@dataclass
class Experiment:
    """Seed statuses of one experiment folder."""

    path: Path
    kind: str
    seeds: dict[int, str] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """Return group/folder, as printed in the report."""
        return f"{self.path.parent.name}/{self.path.name}"

    def seeds_with(self, *statuses: str) -> list[int]:
        """Return the seeds whose status is one of the given ones."""
        return [seed for seed, status in self.seeds.items() if status in statuses]


def _read_json(path: Path) -> dict[str, Any] | None:
    """Return the parsed JSON file, or None if it is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _kind(experiment: Path) -> str | None:
    """Return "sequential" or "joint" for analyzable experiments, None otherwise."""
    aggregate = _read_json(experiment / "results.json") or {}
    experiment_type = str(aggregate.get("experiment_type", "")).lower()
    if "joint" in experiment_type or "joint" in experiment.name.lower():
        return "joint"
    if "sequential" in experiment_type or (not experiment_type and any(experiment.glob("seed*/results.json"))):
        return "sequential"
    return None


def _checkpoints_complete(seed_dir: Path) -> bool:
    """Return True if the seed has initial.h5 and one checkpoint per task."""
    checkpoints = seed_dir / "checkpoints"
    names = ["initial.h5"] + [f"after_task_{t:02d}.h5" for t in range(1, NUM_TASKS + 1)]
    return all((checkpoints / name).is_file() for name in names)


def seed_status(experiment: Path, seed: int, kind: str, aggregate: dict[str, Any] | None = None) -> str:
    """Return ok, stale, incomplete or missing for one seed of an experiment.

    An existing seed folder decides alone (a folder without results.json is an interrupted run);
    only experiments merged without seed folders fall back to the aggregated results.json.
    """
    seed_dir = experiment / f"seed{seed}"
    if seed_dir.is_dir():
        results = _read_json(seed_dir / "results.json")
    else:
        results = ((aggregate or {}).get("seeds") or {}).get(str(seed))
    if not isinstance(results, dict):
        return "missing"
    if kind == "joint":
        return "ok"
    stored = results.get("class_order")
    order = [int(c) for c in stored] if stored else list(range(100))
    if order != class_order_for_seed(seed):
        return "stale"
    return "ok" if _checkpoints_complete(seed_dir) else "incomplete"


def scan(results_root: Path = RESULTS_ROOT) -> list[Experiment]:
    """Return the seed statuses of every sequential and JOINT experiment."""
    experiments = []
    for path in experiment_dirs(results_root):
        kind = _kind(path)
        if kind is None:
            continue
        aggregate = _read_json(path / "results.json")
        statuses = {seed: seed_status(path, seed, kind, aggregate) for seed in SEEDS}
        experiments.append(Experiment(path, kind, statuses))
    return experiments


def archive_stale(experiment: Experiment, archive_root: Path = ARCHIVE_ROOT) -> list[int]:
    """Move the stale seeds of an experiment to the archive and refresh its aggregated JSON."""
    stale = experiment.seeds_with("stale")
    if not stale:
        return []
    target = archive_root / experiment.path.parent.name / experiment.path.name
    target.mkdir(parents=True, exist_ok=True)
    for seed in stale:
        seed_dir = experiment.path / f"seed{seed}"
        if seed_dir.is_dir():
            shutil.move(str(seed_dir), str(target / f"seed{seed}"))
        experiment.seeds[seed] = "missing"
    for name in DEPENDENT_FILES:
        if (experiment.path / name).is_file():
            shutil.move(str(experiment.path / name), str(target / name))

    aggregate_path = experiment.path / "results.json"
    aggregate = _read_json(aggregate_path)
    if aggregate is not None:
        if not (target / "results.json").exists():
            shutil.copy2(aggregate_path, target / "results.json")
        seeds = aggregate.get("seeds") or {}
        aggregate["seeds"] = {key: run for key, run in seeds.items() if int(key) not in stale}
        aggregate.pop("analysis", None)
        aggregate_path.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    return stale


def _print_table(experiments: list[Experiment], show_all: bool) -> None:
    """Print one line per experiment with the status of each seed."""
    header = "  ".join(f"{f'seed{seed}':>8s}" for seed in SEEDS)
    print(f"{header}  experiment")
    for experiment in experiments:
        if not show_all and all(status == "ok" for status in experiment.seeds.values()):
            continue
        marks = "  ".join(f"{STATUS_MARK[experiment.seeds[seed]]:>8s}" for seed in SEEDS)
        print(f"{marks}  {experiment.label}")


def _print_todo(experiments: list[Experiment]) -> None:
    """Print the runs still to launch, grouped by method folder."""
    print("\n================ Runs to launch ================")
    current_group = None
    for experiment in experiments:
        seeds = experiment.seeds_with("missing", "stale")
        if not seeds:
            continue
        if experiment.path.parent.name != current_group:
            current_group = experiment.path.parent.name
            print(f"\n[{current_group}]")
        match = FOLDER_PATTERN.match(experiment.path.name)
        if match:
            details = f"name={match['name']!r} init={match['init']} suffix={match['suffix']!r}"
        else:
            details = "folder name not in the run_method format"
        print(f"  SEEDS = {seeds}  {details}")
        print(f"      {experiment.path.name}")


def _print_summary(experiments: list[Experiment]) -> None:
    """Print totals per status."""
    totals = {status: 0 for status in STATUS_MARK}
    for experiment in experiments:
        for status in experiment.seeds.values():
            totals[status] += 1
    complete = sum(all(s == "ok" for s in e.seeds.values()) for e in experiments)
    print("\n================ Summary ================")
    print(f"Experiments: {len(experiments)}  complete: {complete}  to finish: {len(experiments) - complete}")
    print(
        f"Seed runs  ok: {totals['ok']}  stale: {totals['stale']}  missing: {totals['missing']}  "
        f"without checkpoints: {totals['incomplete']}"
    )
    print(f"Runs to launch: {totals['stale'] + totals['missing']}")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="also list complete experiments")
    parser.add_argument("--archive-stale", action="store_true", help="move stale seeds to cl/results_archive")
    args = parser.parse_args()

    experiments = scan()
    if not experiments:
        raise FileNotFoundError(f"No experiments found in {RESULTS_ROOT}")
    if args.archive_stale:
        for experiment in experiments:
            moved = archive_stale(experiment)
            if moved:
                print(f"[archived] {experiment.label}: seeds {moved}")
        print()
    _print_table(experiments, args.all)
    _print_todo(experiments)
    _print_summary(experiments)


if __name__ == "__main__":
    main()
