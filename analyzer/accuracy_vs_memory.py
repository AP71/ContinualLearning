"""Final class-incremental accuracy against extra memory, one point per method.

Memory is the estimate of analyzer/memory_model.py (state kept between tasks besides the 4.16 MB
model); the x axis is symlog (0 MB on the left, then a log scale). Each method shows its best run,
coloured by family; labels carry the total bit flips. FEATURED adds named variants of a method
(here full FeCAM, to show what the low-rank head saves). A run with flip test-time augmentation
is drawn hollow and joined to the same run without it, since it costs two backbone passes per
image. The dashed line is the Pareto front of the plotted points; JOINT runs are horizontal lines.
With --all the other runs of every method are added as faded points.

Writes analyzer/comparison_plots/accuracy_vs_memory.png and .svg.

Example:
    python -m analyzer.accuracy_vs_memory
    python -m analyzer.accuracy_vs_memory --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyzer.results_table import OUTPUT_DIR, collect_rows

LABELS = {
    "naive": "Naive", "Freezing": "Freezing", "Metaplasticity": "Metaplasticity", "CWR": "CWR*",
    "LWF": "LwF", "EWC": "EWC", "Replay": "Replay", "ER_ACE": "ER-ACE", "BLR": "Binary latent replay",
    "DER": "DER++", "AdapterEnsemble": "Adapter ensemble", "ATSLDA": "FeCAM low-rank",
}
FAMILIES = {
    "Regularization / isolation, no buffer": (("naive", "Freezing", "Metaplasticity", "CWR", "LWF", "EWC"), "#7f7f7f"),
    "Replay (images or latents)": (("Replay", "ER_ACE", "BLR", "DER"), "#1f77b4"),
    "Frozen backbone + statistical head": (("ATSLDA", "AdapterEnsemble"), "#d95f02"),
}
FEATURED = {"AdaptThenSLDA a1 fecam nb": "FeCAM (full covariance)"}
TTA_TOKEN = " tta"
X_TICKS = [0, 1, 10, 100, 1000, 3000]
LABEL_OFFSETS = [(7, 3, "left"), (7, -11, "left"), (-7, 3, "right"), (-7, -11, "right"),
                 (0, 9, "center"), (0, -17, "center"), (7, 14, "left"), (7, -22, "left"),
                 (-7, 14, "right"), (-7, -22, "right")]


def family_color(group: str) -> str:
    """Return the colour of the family a method belongs to."""
    for groups, color in FAMILIES.values():
        if group in groups:
            return color
    return "#000000"


def build_points(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split the table rows into run points and reference points that have accuracy and memory."""
    runs, references = [], []
    for row in rows:
        if not row.get("cil_final") or row.get("mem_mb") is None or not row.get("mem_mb"):
            if row["kind"] == "run" and row.get("cil_final"):
                print(f"[skip] no memory estimate: {row['group']}/{row.get('folder', row['run'])}")
            continue
        point = {
            "group": row["group"], "run": row["run"], "cil": row["cil_final"][0],
            "mem": row["mem_mb"][0], "flips": row["flips_m"][0] if row.get("flips_m") else 0.0,
            "best": bool(row.get("best")), "tta": TTA_TOKEN in f" {row['run']} ",
        }
        (runs if row["kind"] == "run" else references).append(point)
    return runs, references


def select_points(runs: list[dict]) -> list[dict]:
    """Return the plotted points: best non-TTA run per method, featured runs and TTA counterparts."""
    by_run = {p["run"]: p for p in runs}
    best: dict[str, dict] = {}
    for point in runs:
        if not point["tta"] and (point["group"] not in best or point["cil"] > best[point["group"]]["cil"]):
            best[point["group"]] = point
    chosen = [dict(p, label=LABELS.get(g, g)) for g, p in best.items()]
    chosen += [dict(by_run[run], label=label) for run, label in FEATURED.items() if run in by_run]
    for point in list(chosen):
        tta = by_run.get(point["run"].replace(" nb", " tta nb") if " nb" in point["run"] else point["run"] + " tta")
        if tta is not None:
            chosen.append(dict(tta, label=f"{point['label']} + flip TTA", base=point))
    return chosen


def _pareto(points: list[dict]) -> list[dict]:
    """Return the points on the Pareto front (no other point has less memory and higher accuracy)."""
    front, best = [], -1.0
    for point in sorted(points, key=lambda p: (p["mem"], -p["cil"])):
        if point["cil"] > best:
            front.append(point)
            best = point["cil"]
    return front


def _label_text(point: dict) -> str:
    """Return the label of a point, with its bit flips when it has any."""
    flips = point["flips"] or 0.0
    return point["label"] + (f"  ({flips:.1f} M flips)" if flips >= 0.05 else "")


def place_labels(ax, points: list[dict], obstacles: list) -> None:
    """Annotate the points, trying offsets in turn so that labels avoid each other, markers and obstacles."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    taken = [artist.get_window_extent(renderer) for artist in obstacles]
    for point in points:
        x, y = ax.transData.transform((point["mem"], point["cil"]))
        taken.append(Bbox.from_extents(x - 6, y - 6, x + 6, y + 6))
    axes_box = ax.get_window_extent(renderer)
    order = sorted(points, key=lambda p: -p["cil"])
    for point in order:
        best_text, best_overlap = None, None
        for dx, dy, ha in LABEL_OFFSETS:
            text = ax.annotate(_label_text(point), (point["mem"], point["cil"]), xytext=(dx, dy),
                               textcoords="offset points", ha=ha, fontsize=8.5, zorder=5,
                               color="#222222")
            box = text.get_window_extent(renderer).expanded(1.04, 1.15)
            inside = axes_box.contains(box.x0, box.y0) and axes_box.contains(box.x1, box.y1)
            overlap = sum(box.overlaps(other) for other in taken) + (0 if inside else 10)
            if best_overlap is None or overlap < best_overlap:
                if best_text is not None:
                    best_text.remove()
                best_text, best_overlap, best_box = text, overlap, box
            else:
                text.remove()
            if overlap == 0:
                break
        taken.append(best_box)


def plot(rows: list[dict], path: Path, show_all: bool = False) -> None:
    """Draw the accuracy-versus-memory scatter plot and save it as PNG and SVG."""
    runs, references = build_points(rows)
    points = select_points(runs)
    plotted = {p["run"] for p in points}

    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.set_xscale("symlog", linthresh=1.0, linscale=0.6)

    if show_all:
        for point in runs:
            if point["run"] not in plotted:
                ax.scatter(point["mem"], point["cil"], s=22, color=family_color(point["group"]),
                           alpha=0.22, edgecolor="none", zorder=2)

    front = _pareto([p for p in points if not p["tta"]])
    ax.step([p["mem"] for p in front], [p["cil"] for p in front], where="post", color="#999999",
            linestyle="--", linewidth=1.0, zorder=1)

    for point in points:
        color = family_color(point["group"])
        if point["tta"]:
            base = point["base"]
            ax.plot([base["mem"], point["mem"]], [base["cil"], point["cil"]], color=color,
                    linestyle=":", linewidth=1.2, zorder=2)
            ax.scatter(point["mem"], point["cil"], s=60, facecolor="white", edgecolor=color,
                       linewidth=1.6, zorder=4)
        else:
            ax.scatter(point["mem"], point["cil"], s=60, color=color, edgecolor="black",
                       linewidth=0.7, zorder=4)

    obstacles = []
    featured = [p for p in points if p["run"] in FEATURED]
    for point in featured:
        target = next((p for p in points if p["group"] == point["group"] and p is not point
                       and not p["tta"] and p["run"] not in FEATURED), None)
        if target is not None and target["mem"] < point["mem"]:
            ax.annotate("", (target["mem"] * 1.25, target["cil"]), xytext=(point["mem"] / 1.2, point["cil"]),
                        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.1, alpha=0.8), zorder=3)
            ratio = point["mem"] / target["mem"]
            obstacles.append(ax.text((point["mem"] * target["mem"]) ** 0.5, (point["cil"] + target["cil"]) / 2 - 3.5,
                                     f"{ratio:.0f}x less memory", ha="center", fontsize=8.5, color="#d95f02"))

    for point in references:
        name = point["run"].lower()
        if "joint" in name and "probe" not in name:
            init = "random init" if "random" in name else "ImageNet init"
            ax.axhline(point["cil"], color="black", linestyle=":", linewidth=0.9, zorder=1)
            obstacles.append(ax.text(0.005, point["cil"] + 0.6, f"JOINT, {init}: {point['cil']:.1f}%",
                                     transform=ax.get_yaxis_transform(), ha="left", fontsize=8.5, color="#333333"))

    ax.set_xticks(X_TICKS)
    ax.set_xticklabels([f"{t:g}" for t in X_TICKS])
    ax.set_xlim(-0.12, 6000)
    ax.set_ylim(0, 72)
    ax.set_xlabel("Extra memory besides the model (MB, symlog; the model itself takes 4.16 MB)")
    ax.set_ylabel("Final Class-IL accuracy (%)")
    ax.set_title("Split CIFAR-100, 10 tasks: accuracy vs extra memory (best run per method)")
    ax.grid(True, alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

    handles = [Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=color,
                      markeredgecolor="black", label=name) for name, (_, color) in FAMILIES.items()]
    handles += [Line2D([], [], marker="o", linestyle=":", markersize=8, markerfacecolor="white",
                       markeredgecolor="#555555", color="#555555", label="+ flip TTA (2 backbone passes)"),
                Line2D([], [], linestyle="--", color="#999999", label="Pareto front")]
    legend = ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.6, 0.03), frameon=True,
                       framealpha=0.95, fontsize=8.5, title="Labels: total bit flips, when any",
                       title_fontsize=8.5)
    obstacles.append(legend)

    place_labels(ax, points, obstacles)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    """Command-line entry point: write the plot."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="also draw every other run as a faded point")
    args = parser.parse_args()
    rows = collect_rows()
    if not rows:
        raise FileNotFoundError("No results found in cl/results")
    path = OUTPUT_DIR / "accuracy_vs_memory.png"
    plot(rows, path, show_all=args.all)
    print(f"  {path}\n  {path.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
