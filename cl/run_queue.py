"""Run a queue of experiments, resuming from the seeds that are still missing.

The jobs are listed in cl/queue_jobs.py as (method file, parameters): the method file is one of
cl/methods/*.py and the parameters override its top-level constants (ALPHA, HEAD_FIX, ...),
exactly as if they had been edited in the file. SEEDS is set by the runner.

For every job the runner first resolves the experiment folder with the method's own suffix
logic, without training, and checks each seed with analyzer/check_runs.py:

- seeds with valid results are skipped;
- missing seeds are trained, one job at a time, in a separate process;
- stale seeds (trained with another class order) stop the job: archive them first with
  ``python analyzer/check_runs.py --archive-stale``.

A seed interrupted half-way has no results.json yet, so it is trained again from scratch at the
next launch. The queue can therefore be stopped at any moment (Ctrl+C) and relaunched.
Every start, end and failure is appended to cl/queue_log.txt.

With --parallel N up to N seeds train at the same time, each in its own process (seeds of the
same experiment included); their output goes to cl/queue_logs/<experiment>_seed<N>.txt instead
of the console. With --gpus the processes are spread over the given GPUs. Each results.json
records how many runs were sharing the machine ("concurrent_runs"), because training time is
not comparable across different values.

Examples:
    python -m cl.run_queue --list
    python -m cl.run_queue
    python -m cl.run_queue --only der er_ace
    python -m cl.run_queue --parallel 3
    python -m cl.run_queue --parallel 4 --gpus 0 1
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METHODS_DIR = ROOT / "cl" / "methods"
LOG_PATH = ROOT / "cl" / "queue_log.txt"
RUN_LOGS_DIR = ROOT / "cl" / "queue_logs"
POLL_SECONDS = 5
SEEDS = (42, 2023, 3047)


def method_path(method: str) -> Path:
    """Return the path of a method file given its name (e.g. "der" -> cl/methods/der.py)."""
    path = METHODS_DIR / f"{method.removesuffix('.py')}.py"
    if not path.is_file():
        raise FileNotFoundError(f"Method file not found: {path}")
    return path


def patched_source(path: Path, params: dict[str, Any]) -> ast.Module:
    """Return the method module with its top-level constants replaced by params.

    Raises ValueError for a parameter that is not a top-level constant of the file, so a typo
    never runs an experiment with the default value.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = set()
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            for name in names:
                if name in params:
                    node.value = ast.parse(repr(params[name]), mode="eval").body
                    found.add(name)
    unknown = sorted(set(params) - found)
    if unknown:
        raise ValueError(f"{path.name}: unknown parameters {unknown}")
    return ast.fix_missing_locations(tree)


def execute_method(method: str, params: dict[str, Any]) -> None:
    """Execute a method file as __main__ with the given constant overrides."""
    path = method_path(method)
    code = compile(patched_source(path, params), str(path), "exec")
    exec(code, {"__name__": "__main__", "__file__": str(path)})


def resolve_folder(method: str, params: dict[str, Any]) -> Path:
    """Return the experiment folder a job writes to, running the method file without training."""
    import cl.avalanche_trainer_methods as trainer

    resolved: list[Path] = []

    def probe(name, build_optimizer=None, build_strategy=None, cfg=None, initialization="checkpoint",
              suffix="", seeds=None):
        """Record the experiment folder instead of training."""
        resolved.append(trainer.experiment_dir(name, cfg or trainer.TrainConfig(), initialization, suffix))

    original = trainer.run_method
    trainer.run_method = probe
    try:
        execute_method(method, params)
    finally:
        trainer.run_method = original
    if len(resolved) != 1:
        raise RuntimeError(f"{method}: expected one run_method call, got {len(resolved)}")
    return resolved[0]


def seed_statuses(folder: Path) -> dict[int, str]:
    """Return ok, stale, incomplete or missing for every seed of an experiment folder."""
    from analyzer.check_runs import seed_status

    aggregate = None
    if (folder / "results.json").is_file():
        aggregate = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    return {seed: seed_status(folder, seed, "sequential", aggregate) for seed in SEEDS}


def load_jobs() -> list[tuple[str, dict[str, Any]]]:
    """Return the jobs of cl/queue_jobs.py."""
    from cl.queue_jobs import JOBS

    return [(method, dict(params)) for method, params in JOBS]


def log(message: str) -> None:
    """Print a message and append it with a timestamp to the queue log."""
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def plan(jobs: list[tuple[str, dict[str, Any]]], only: list[str]) -> list[dict[str, Any]]:
    """Resolve the folder and the seeds still to run of every selected job."""
    entries = []
    for index, (method, params) in enumerate(jobs, start=1):
        folder = resolve_folder(method, params)
        label = f"{folder.parent.name}/{folder.name}"
        if only and not any(text.lower() in f"{method} {label}".lower() for text in only):
            continue
        statuses = seed_statuses(folder)
        entries.append({
            "index": index,
            "method": method,
            "params": params,
            "folder": folder,
            "label": label,
            "statuses": statuses,
            "todo": [seed for seed, status in statuses.items() if status == "missing"],
            "stale": [seed for seed, status in statuses.items() if status == "stale"],
        })
    return entries


def print_plan(entries: list[dict[str, Any]]) -> None:
    """Print the status of every job and what the next launch would train."""
    marks = {"ok": "ok", "incomplete": "no-ckpt", "stale": "STALE", "missing": "-"}
    print(f"{'#':>3s}  " + "  ".join(f"{f'seed{s}':>8s}" for s in SEEDS) + "  experiment")
    for entry in entries:
        cells = "  ".join(f"{marks[entry['statuses'][s]]:>8s}" for s in SEEDS)
        print(f"{entry['index']:3d}  {cells}  {entry['label']}")
    runs = sum(len(e["todo"]) for e in entries if not e["stale"])
    stale = [e["label"] for e in entries if e["stale"]]
    print(f"\nSeed runs to launch: {runs}")
    if stale:
        print(f"Jobs blocked by stale seeds ({len(stale)}): run python analyzer/check_runs.py --archive-stale")


def seed_units(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one unit of work per missing seed of every runnable job, in queue order."""
    return [
        {**entry, "seed": seed, "name": f"#{entry['index']} {entry['label']} seed{seed}"}
        for entry in entries
        if not entry["stale"]
        for seed in entry["todo"]
    ]


def start_unit(unit: dict[str, Any], parallel: int, gpu: str | None) -> dict[str, Any]:
    """Start the child process that trains one seed and return its bookkeeping."""
    payload = json.dumps({"method": unit["method"], "params": {**unit["params"], "SEEDS": [unit["seed"]]}})
    env = {**os.environ, "CL_CONCURRENT_RUNS": str(parallel)}
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    output = None
    if parallel > 1:
        RUN_LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_path = RUN_LOGS_DIR / f"{unit['folder'].name}_seed{unit['seed']}.txt"
        output = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-m", "cl.run_queue", "--child", payload],
        cwd=ROOT,
        env=env,
        stdout=output,
        stderr=subprocess.STDOUT if output else None,
    )
    log(f"start  {unit['name']}" + (f" (GPU {gpu})" if gpu is not None else ""))
    return {"unit": unit, "process": process, "output": output, "gpu": gpu, "start": time.perf_counter()}


def finish_unit(running: dict[str, Any]) -> bool:
    """Close the bookkeeping of a finished child process and return True on success."""
    if running["output"] is not None:
        running["output"].close()
    minutes = (time.perf_counter() - running["start"]) / 60
    code = running["process"].returncode
    if code == 0:
        log(f"done   {running['unit']['name']} ({minutes:.1f} min)")
        return True
    log(f"FAILED {running['unit']['name']} (exit code {code}, {minutes:.1f} min)")
    return False


def run_units(units: list[dict[str, Any]], parallel: int, gpus: list[str], stop_on_error: bool) -> list[str]:
    """Train the units with at most `parallel` processes at a time and return the failed ones."""
    queue = list(units)
    running: list[dict[str, Any]] = []
    failed: list[str] = []
    try:
        while queue or running:
            while queue and len(running) < parallel and not (failed and stop_on_error):
                busy = [r["gpu"] for r in running]
                gpu = min(gpus, key=busy.count) if gpus else None
                running.append(start_unit(queue.pop(0), parallel, gpu))
            if not running:
                break
            time.sleep(POLL_SECONDS if parallel > 1 else 1)
            for item in [r for r in running if r["process"].poll() is not None]:
                running.remove(item)
                if not finish_unit(item):
                    failed.append(item["unit"]["name"])
    except KeyboardInterrupt:
        for item in running:
            item["process"].terminate()
        for item in running:
            item["process"].wait()
            if item["output"] is not None:
                item["output"].close()
        log("stopped by the user: relaunch to resume from the missing seeds")
        sys.exit(130)
    return failed


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="only show the status of the jobs")
    parser.add_argument("--only", nargs="+", default=[], help="run only jobs whose method or folder contains these")
    parser.add_argument("--stop-on-error", action="store_true", help="stop the queue at the first failed job")
    parser.add_argument("--parallel", type=int, default=1, help="number of seeds trained at the same time")
    parser.add_argument("--gpus", nargs="+", default=[], help="GPU indices to spread the processes over")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        job = json.loads(args.child)
        execute_method(job["method"], job["params"])
        return

    entries = plan(load_jobs(), args.only)
    print_plan(entries)
    if args.list:
        return
    units = seed_units(entries)
    failed = run_units(units, max(1, args.parallel), args.gpus, args.stop_on_error)
    log(f"queue finished: {len(units) - len(failed)} seed runs done, {len(failed)} failed")
    for name in failed:
        print(f"  failed: {name}")


if __name__ == "__main__":
    main()
