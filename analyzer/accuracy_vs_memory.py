"""Class-IL finale contro memoria aggiuntiva (e bit flip come dimensione dei punti).

Una dimensione per ogni run di cl/results; la memoria è la stima di analyzer/memory_model.py
(stato conservato tra i task oltre al modello, 4.16 MB). Asse x simlog: 0 MB a sinistra, poi scala log.
Le run migliori di ogni metodo sono piene ed etichettate, le altre sbiadite; la linea tratteggiata è la
frontiera di Pareto (a pari memoria, la Class-IL più alta). JOINT e linear probe sono linee orizzontali.

Scrive analyzer/comparison_plots/accuracy_vs_memory.png e .svg.

Esempio:
    python -m analyzer.accuracy_vs_memory
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyzer.results_table import OUTPUT_DIR, collect_rows  # noqa: E402

# Nome del gruppo di cl/results -> etichetta nel grafico
LABELS = {
    "naive": "Naive", "Freezing": "Freezing", "Metaplasticity": "Metaplasticity", "CWR": "CWR*",
    "LWF": "LwF", "EWC": "EWC", "Replay": "Replay", "ER_ACE": "ER-ACE", "BLR": "Binary latent replay",
    "DER": "DER++", "AdapterEnsemble": "Adapter ensemble", "ATSLDA": "AdaptThenSLDA",
}
FLIPS_SIZE = (45.0, 22.0)  # area del punto = base + scala * sqrt(flip in milioni)
X_TICKS = [0, 1, 10, 100, 1000, 3000]
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf",
           "#bcbd22", "#7f7f7f", "#0b3d91", "#b8860b"]


def _size(flips_m: float | None) -> float:
    base, scale = FLIPS_SIZE
    return base + scale * (flips_m or 0.0) ** 0.5


def _pareto(points: list[dict]) -> list[dict]:
    front, best = [], -1.0
    for point in sorted(points, key=lambda p: (p["mem"], -p["cil"])):
        if point["cil"] > best:
            front.append(point)
            best = point["cil"]
    return front


def build_points(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    runs, references = [], []
    for row in rows:
        if not row.get("cil_final") or not row.get("mem_mb"):
            if row["kind"] == "run" and row.get("cil_final"):
                print(f"[skip] senza stima di memoria: {row['group']}/{row['folder']}")
            continue
        point = {
            "group": row["group"], "run": row["run"], "cil": row["cil_final"][0],
            "mem": row["mem_mb"][0], "flips": row["flips_m"][0] if row.get("flips_m") else None,
            "best": bool(row.get("best")), "seeds": row["seeds"],
        }
        (runs if row["kind"] == "run" else references).append(point)
    return runs, references


def plot(rows: list[dict], path: Path) -> None:
    runs, references = build_points(rows)
    groups = sorted({p["group"] for p in runs})
    color = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(groups)}

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    ax.set_xscale("symlog", linthresh=1.0, linscale=0.6)

    for point in runs:
        ax.scatter(point["mem"], point["cil"], s=_size(point["flips"]), color=color[point["group"]],
                   alpha=0.95 if point["best"] else 0.28, edgecolor="black" if point["best"] else "none",
                   linewidth=0.8, zorder=3 if point["best"] else 2)

    front = _pareto(runs)
    ax.step([p["mem"] for p in front], [p["cil"] for p in front], where="post", color="black",
            linestyle="--", linewidth=1.1, alpha=0.7, zorder=1)

    seen_labels: dict[tuple[float, float], int] = {}
    for point in runs:
        if not point["best"]:
            continue
        key = (round(point["mem"], 1), round(point["cil"]))
        offset = seen_labels.get(key, 0)
        seen_labels[key] = offset + 1
        ax.annotate(LABELS.get(point["group"], point["group"]), (point["mem"], point["cil"]),
                    xytext=(8, 7 - 13 * offset), textcoords="offset points", fontsize=9, zorder=4)

    for point in references:
        if "joint" in point["run"].lower() and "probe" not in point["run"].lower():
            ax.axhline(point["cil"], color="black", linestyle=":", linewidth=1)
            ax.text(0.99, point["cil"] + 0.4, f"JOINT {point['cil']:.1f}", transform=ax.get_yaxis_transform(),
                    ha="right", fontsize=9)
        elif "slda" in point["run"].lower():
            ax.scatter(point["mem"], point["cil"], marker="X", s=70, color="#555555", zorder=3)
            ax.annotate("SLDA (backbone ImageNet)", (point["mem"], point["cil"]), xytext=(8, -12),
                        textcoords="offset points", fontsize=9, color="#555555")

    ax.set_xticks(X_TICKS)
    ax.set_xticklabels([f"{t:g}" for t in X_TICKS])
    ax.set_xlim(left=-0.1)
    ax.set_xlabel("Memoria aggiuntiva oltre al modello (MB, simlog; il modello pesa 4.16 MB)")
    ax.set_ylabel("Class-IL finale (%)")
    ax.set_title("Split CIFAR-100, 10 task: accuracy contro memoria (dimensione del punto = bit flip)")
    ax.grid(True, alpha=0.25)

    size_handles = [Line2D([], [], marker="o", linestyle="", color="#888888", markersize=_size(v) ** 0.5,
                           label=f"{v:g} M flip") for v in (0, 3, 13)]
    ax.legend(handles=size_handles, title="Bit flip", loc="upper left", frameon=False, labelspacing=1.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    rows = collect_rows()
    if not rows:
        raise FileNotFoundError("Nessun risultato in cl/results")
    path = OUTPUT_DIR / "accuracy_vs_memory.png"
    plot(rows, path)
    print(f"  {path}\n  {path.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
