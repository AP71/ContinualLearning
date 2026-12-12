"""Full analysis of every experiment: multi-seed plots first, then layer-wise forgetting.

For each folder cl/results/<group>/<experiment>:

1. plots (analyze_results): run when results.json holds all seeds of SEEDS and the plots are
   missing, were made with fewer seeds, or a main plot (EXPECTED_PLOTS) is absent;
2. forgetting (forgetting_analysis): run on sequential experiments whose three seeds have all
   per-task checkpoints, when forgetting.json is missing or uses an older schema.

Steps already done are skipped, so the script can be rerun at any time. Experiment types other
than sequential and JOINT (linear probe, statistical heads) are skipped.

Examples:
    python analyzer/run_all_analysis.py
    python analyzer/run_all_analysis.py cl/results/DER/<experiment> --force-plots
    python analyzer/run_all_analysis.py --skip-forgetting
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyzer.analyze_results import analyze_results
from analyzer.forgetting_analysis import (
    DEFAULT_DATASET_PATH,
    analyze_forgetting,
    is_outdated,
    missing_checkpoint_seeds,
    plot_forgetting_results,
)
from cl.results_layout import RESULTS_ROOT, experiment_dirs

SEEDS = ("42", "2023", "3047")
EXPECTED_PLOTS = {"sequential": "standard_r_matrix.png", "joint": "accuracy_per_epoch.png"}
FORGETTING_PLOT = "CIL_forgetting_gain_by_layer.png"
BATCH_SIZE = 256
NUM_WORKERS = 0


@dataclass
class Report:
    """Outcome of every step, grouped by status, for the final summary."""

    done: dict[str, list[str]] = field(default_factory=dict)

    def add(self, status: str, label: str) -> None:
        """Record that one experiment ended a step with the given status."""
        self.done.setdefault(status, []).append(label)

    def count(self, status: str) -> int:
        """Return how many experiments ended a step with the given status."""
        return len(self.done.get(status, []))


def _read_results(experiment: Path) -> dict[str, Any] | None:
    """Return the parsed results.json of an experiment, or None if missing or unreadable."""
    try:
        return json.loads((experiment / "results.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _kind(results: dict[str, Any]) -> str | None:
    """Return "sequential", "joint" or None for experiment types that are not analyzed."""
    experiment_type = str(results.get("experiment_type", "")).lower()
    if "joint" in experiment_type:
        return "joint"
    if "sequential" in experiment_type:
        return "sequential"
    return None


def plots_status(experiment: Path, results: dict[str, Any], force: bool = False) -> tuple[str, str]:
    """Return (status, reason) of the plot step: todo, present, incomplete or invalid."""
    seeds = results.get("seeds")
    if not isinstance(seeds, dict):
        return "invalid", "no 'seeds' section"
    missing = [seed for seed in SEEDS if seed not in seeds]
    if missing:
        return "incomplete", "missing seeds " + ", ".join(missing)
    if force:
        return "todo", "forced"
    analysis = results.get("analysis")
    if not isinstance(analysis, dict):
        return "todo", "never analyzed"
    if int(analysis.get("num_seeds", 0)) < len(seeds):
        return "todo", f"analyzed with {analysis.get('num_seeds')} of {len(seeds)} seeds"
    expected = EXPECTED_PLOTS[_kind(results)]
    if not (experiment / expected).is_file():
        return "todo", f"missing {expected}"
    return "present", "plots already present"


def forgetting_status(experiment: Path, results: dict[str, Any], force: bool = False) -> tuple[str, str]:
    """Return (status, reason) of the forgetting step: todo, replot, present, incomplete or unsupported."""
    if _kind(results) != "sequential":
        return "unsupported", "not a sequential run"
    missing = missing_checkpoint_seeds(experiment)
    if missing:
        return "incomplete", "missing checkpoints for " + ", ".join(missing)
    json_path = experiment / "forgetting.json"
    if force:
        return "todo", "forced"
    if not json_path.is_file():
        return "todo", "no forgetting.json"
    if is_outdated(json_path):
        return "todo", "outdated forgetting.json"
    if not (experiment / FORGETTING_PLOT).is_file():
        return "replot", f"missing {FORGETTING_PLOT}"
    return "present", "forgetting.json already present"


def full_analysis(
    experiment: str | Path,
    *,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    force_plots: bool = False,
    force_forgetting: bool = False,
    skip_forgetting: bool = False,
    report: Report | None = None,
) -> Report:
    """Run analyze_results and then the forgetting analysis on one experiment folder.

    Each step runs only when needed (see plots_status and forgetting_status) or when forced.
    A failure in one step is printed and recorded without stopping the other step.
    """
    experiment = Path(experiment)
    report = report or Report()
    label = f"{experiment.parent.name}/{experiment.name}"
    results = _read_results(experiment)
    if results is None:
        print(f"[skip] {label}: results.json missing or unreadable")
        report.add("invalid", label)
        return report
    if _kind(results) is None:
        print(f"[skip] {label}: experiment_type '{results.get('experiment_type')}' is not analyzed")
        report.add("unsupported", label)
        return report

    status, reason = plots_status(experiment, results, force_plots)
    if status == "todo":
        print(f"[plots] {label} ({reason})")
        try:
            analyze_results(experiment / "results.json")
            report.add("plots_done", label)
        except Exception:
            traceback.print_exc()
            print(f"[plots failed] {label}")
            report.add("plots_failed", label)
    else:
        report.add(f"plots_{status}", label)
        if status != "present":
            print(f"[plots skipped] {label}: {reason}")

    if skip_forgetting:
        return report
    status, reason = forgetting_status(experiment, results, force_forgetting)
    if status == "todo":
        print(f"[forgetting] {label} ({reason})")
        json_path = experiment / "forgetting.json"
        try:
            analyze_forgetting(
                experiment,
                dataset_path,
                output_path=json_path,
                batch_size=batch_size,
                num_workers=num_workers,
            )
            plot_forgetting_results(json_path)
            report.add("forgetting_done", label)
        except Exception:
            traceback.print_exc()
            print(f"[forgetting failed] {label}")
            report.add("forgetting_failed", label)
    elif status == "replot":
        print(f"[forgetting plots] {label} ({reason})")
        try:
            plot_forgetting_results(experiment / "forgetting.json")
            report.add("forgetting_replotted", label)
        except Exception:
            traceback.print_exc()
            print(f"[forgetting failed] {label}")
            report.add("forgetting_failed", label)
    else:
        report.add(f"forgetting_{status}", label)
        if status == "incomplete":
            print(f"[forgetting skipped] {label}: {reason}")
    return report


def _print_summary(report: Report) -> None:
    """Print how many experiments ended each step with each status, and list the failures."""
    print("\n================ Summary ================")
    print(
        f"Plots       created: {report.count('plots_done')}  already present: {report.count('plots_present')}  "
        f"incomplete: {report.count('plots_incomplete')}  invalid: {report.count('plots_invalid')}  "
        f"failed: {report.count('plots_failed')}"
    )
    print(
        f"Forgetting  computed: {report.count('forgetting_done')}  replotted: {report.count('forgetting_replotted')}  already present: {report.count('forgetting_present')}  "
        f"incomplete: {report.count('forgetting_incomplete')}  not sequential: {report.count('forgetting_unsupported')}  "
        f"failed: {report.count('forgetting_failed')}"
    )
    print(f"Skipped     unsupported type: {report.count('unsupported')}  unreadable: {report.count('invalid')}")
    for status in ("plots_failed", "forgetting_failed"):
        for label in report.done.get(status, []):
            print(f"  {status.replace('_', ' ')}: {label}")


def main() -> None:
    """Command-line entry point: analyze the given experiments, or all of cl/results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", type=Path, nargs="*", help="experiment folders (default: all of cl/results)")
    parser.add_argument("--force-plots", action="store_true", help="regenerate plots even if present")
    parser.add_argument("--force-forgetting", action="store_true", help="rerun forgetting even if present")
    parser.add_argument("--skip-forgetting", action="store_true", help="only generate the plots")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="CIFAR-100 folder")
    args = parser.parse_args()

    experiments = args.experiments or experiment_dirs(RESULTS_ROOT)
    if not experiments:
        raise FileNotFoundError(f"No experiments found in {RESULTS_ROOT}")
    report = Report()
    for experiment in experiments:
        full_analysis(
            experiment,
            dataset_path=args.dataset,
            force_plots=args.force_plots,
            force_forgetting=args.force_forgetting,
            skip_forgetting=args.skip_forgetting,
            report=report,
        )
    _print_summary(report)


if __name__ == "__main__":
    main()
