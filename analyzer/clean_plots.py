"""Delete the PNG plots of the experiment folders in cl/results, so they can be regenerated.

By default only the plots at the top of each experiment folder are removed: the multi-seed plots
of analyze_results and the forgetting plots, both redrawn by analyzer/run_all_analysis.py. With
--seeds the PNG files inside the seed folders are removed too, including the per-task latent
distributions written during training (compare/task_XX/latent_distributions.png), which only a
new training run recreates. JSON files, checkpoints and logs are never touched.

Without --yes the script only lists what it would delete.

Examples:
    python analyzer/clean_plots.py
    python analyzer/clean_plots.py --yes
    python analyzer/clean_plots.py --seeds --yes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cl.results_layout import RESULTS_ROOT, experiment_dirs


def plot_files(experiment: Path, include_seeds: bool) -> list[Path]:
    """Return the PNG files of one experiment folder (and of its seed folders if requested)."""
    files = sorted(experiment.glob("*.png"))
    if include_seeds:
        files += sorted(path for path in experiment.glob("seed*/**/*.png") if path.is_file())
    return files


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", action="store_true", help="also delete the PNG files inside seed folders")
    parser.add_argument("--yes", action="store_true", help="delete the files instead of only listing them")
    args = parser.parse_args()

    total, total_bytes = 0, 0
    for experiment in experiment_dirs(RESULTS_ROOT):
        files = plot_files(experiment, args.seeds)
        if not files:
            continue
        size = sum(path.stat().st_size for path in files)
        print(f"{experiment.parent.name}/{experiment.name}: {len(files)} files ({size / 1e6:.1f} MB)")
        if args.yes:
            for path in files:
                path.unlink()
        total += len(files)
        total_bytes += size

    action = "Deleted" if args.yes else "Would delete"
    print(f"\n{action} {total} PNG files ({total_bytes / 1e6:.1f} MB).")
    if not args.yes and total:
        print("Run again with --yes to delete them, then regenerate with: python analyzer/run_all_analysis.py")


if __name__ == "__main__":
    main()
