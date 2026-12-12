"""Merge runs of the same experiment launched with different seeds into one folder.

The seed<N> folders of every SOURCE (checkpoints, plots and logs included) are copied into
DEST and DEST/results.json is rebuilt with all seeds, in the run_three_seeds format. A SOURCE
without seed<N> folders but with a results.json containing "seeds" has those results written
to DEST/seed<N>/results.json. A seed already in DEST is kept unless --overwrite is given.
SOURCE folders are never modified. The "analysis" block is not copied: rerun
analyzer/run_all_analysis.py afterwards.

Example:
    python analyzer/merge_seeds.py DEST SOURCE [SOURCE ...] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

SEED_ORDER = (42, 2023, 3047)


def seed_dirs(folder: Path) -> dict[int, Path]:
    """Return {seed: folder} for every seed<N> subfolder that contains a results.json."""
    return {
        int(d.name.removeprefix("seed")): d
        for d in folder.glob("seed*")
        if d.is_dir() and d.name.removeprefix("seed").isdigit() and (d / "results.json").exists()
    }


def _seed_sort_key(seed: int) -> tuple[bool, int]:
    """Sort the standard seeds in SEED_ORDER first, any other seed after them by value."""
    return (seed not in SEED_ORDER, SEED_ORDER.index(seed) if seed in SEED_ORDER else seed)


def _merge_source(src: Path, dest: Path, meta: dict[str, Any], existing: dict[int, Path], overwrite: bool) -> None:
    """Copy the seeds of one source into dest, updating existing and meta in place."""
    if src.resolve() == dest.resolve():
        sys.exit(f"{src} is the destination folder.")
    found = seed_dirs(src)
    embedded: dict[int, Any] = {}
    if not found and (src / "results.json").exists():
        src_json = json.loads((src / "results.json").read_text(encoding="utf-8"))
        embedded = {int(seed): run for seed, run in src_json.get("seeds", {}).items()}
        for key in ("strategy", "model_name", "initialization"):
            meta.setdefault(key, src_json.get(key))
    if not found and not embedded:
        sys.exit(f"{src}: no seeds found.")

    for seed in sorted(set(found) | set(embedded)):
        if seed in existing and not overwrite:
            sys.exit(f"Seed {seed} is already in {dest.name}: use --overwrite to replace it.")
        target = dest / f"seed{seed}"
        if seed in found:
            shutil.copytree(found[seed], target, dirs_exist_ok=True)
            print(f"copied seed{seed} from {src.name}")
        else:
            target.mkdir(parents=True, exist_ok=True)
            (target / "results.json").write_text(json.dumps(embedded[seed], indent=2), encoding="utf-8")
            print(f"wrote seed{seed}/results.json from {src.name} (results only)")
        existing[seed] = target


def merge_seeds(dest: Path, sources: list[Path], overwrite: bool = False) -> list[int]:
    """Merge the seeds of sources into dest, rebuild dest/results.json and return the seeds."""
    meta_path = dest / "results.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    existing = seed_dirs(dest)
    for src in sources:
        _merge_source(src, dest, meta, existing, overwrite)

    order = sorted(existing, key=_seed_sort_key)
    by_seed = {}
    for seed in order:
        result = json.loads((existing[seed] / "results.json").read_text(encoding="utf-8"))
        result["seed"] = seed
        by_seed[str(seed)] = result
    aggregate = {
        "schema_version": 2,
        "experiment_type": "sequential",
        "strategy": meta.get("strategy"),
        "model_name": meta.get("model_name"),
        "initialization": meta.get("initialization"),
        "seeds": by_seed,
    }
    meta_path.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    return order


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dest", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    order = merge_seeds(args.dest, args.sources, args.overwrite)
    print(f"[Merged] {args.dest.name}: seeds {order}")


if __name__ == "__main__":
    main()
