"""Class clouds of the statistical head of an AdaptThenSLDA run, projected to two dimensions.

For the classes of a task, the Tukey-transformed features of the frozen backbone (cached by
offline_heads.py) are projected onto the two Fisher discriminant directions of those classes, the
plane where they are best separated. Each class shows its test images as points and two 2-sigma
ellipses of its training statistics:

- solid: the empirical covariance of the class, i.e. the real shape of its cloud;
- dashed: its low-rank approximation A^(1/2) (I + V diag(m) V^T) A^(1/2), with A the mean covariance
  of the first-task classes and the RANK largest positive corrections, as in the low-rank head.

The ellipses describe the clouds, not the exact metric of the head, which also adds shrinkage and
normalizes each matrix to a correlation matrix before inverting it. One panel per requested task:
by default the first task, on which the backbone was adapted, and the last one, never seen during
adaptation.

Writes <experiment>/class_clouds_seed<seed>.png and .svg.

Examples:
    python analyzer/class_clouds.py
    python analyzer/class_clouds.py --tasks 1 5 10 --seed 2023
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyzer.forgetting_analysis import DEFAULT_DATASET_PATH, seed_class_order
from analyzer.offline_heads import CLASSES_PER_TASK, DEFAULT_EXPERIMENT, Features, load_features

DEFAULT_TASKS = (1, 10)
RANK = 32
RIDGE = 1e-3
SIGMA = 2.0
MAX_POINTS = 60
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
           "#bcbd22", "#17becf"]


def covariance(z: torch.Tensor) -> torch.Tensor:
    """Return the unbiased covariance of the rows of z."""
    centered = z - z.mean(0)
    return centered.T @ centered / max(len(z) - 1, 1)


def lowrank_covariance(sigma: torch.Tensor, shared: torch.Tensor, rank: int) -> torch.Tensor:
    """Return A^(1/2) (I + V diag(m) V^T) A^(1/2) with the ``rank`` largest positive eigenvalues m of S sigma S - I."""
    values, vectors = torch.linalg.eigh(shared)
    root = (vectors * values.clamp_min(1e-12).sqrt()) @ vectors.T
    whiten = (vectors * values.clamp_min(1e-12).rsqrt()) @ vectors.T
    m, v = torch.linalg.eigh(whiten @ sigma @ whiten - torch.eye(len(sigma), dtype=sigma.dtype))
    top = m.topk(rank).indices
    v, m = v[:, top], m[top].clamp_min(0.0)
    return root @ (torch.eye(len(sigma), dtype=sigma.dtype) + (v * m) @ v.T) @ root


def fisher_directions(z: torch.Tensor, y: torch.Tensor, classes: list[int]) -> torch.Tensor:
    """Return the two Fisher discriminant directions [D, 2] of the given classes."""
    means = torch.stack([z[y == c].mean(0) for c in classes])
    within = sum(covariance(z[y == c]) for c in classes) / len(classes)
    within = within + RIDGE * within.diagonal().mean() * torch.eye(len(within), dtype=within.dtype)
    between = covariance(means)
    root_inv = torch.linalg.cholesky(torch.linalg.inv(within))
    values, vectors = torch.linalg.eigh(root_inv.T @ between @ root_inv)
    directions = root_inv @ vectors[:, -2:].flip(1)
    return directions / directions.norm(dim=0, keepdim=True)


def ellipse(center: np.ndarray, cov: np.ndarray, radius: float, steps: int = 120) -> np.ndarray:
    """Return the points of the ellipse (x - center)^T cov^-1 (x - center) = radius^2."""
    values, vectors = np.linalg.eigh(cov)
    angle = np.linspace(0, 2 * np.pi, steps)
    circle = np.stack([np.cos(angle), np.sin(angle)])
    return (vectors @ (np.sqrt(np.clip(values, 0, None))[:, None] * circle) * radius).T + center


def class_names(dataset_path: Path, class_order: list[int]) -> list[str]:
    """Return the CIFAR-100 names in the order of the run (renumbered label -> name)."""
    names = datasets.CIFAR100(dataset_path, train=False, download=False).classes
    return [names[original] for original in class_order]


def draw_task(ax, features: Features, task: int, shared: torch.Tensor, names: list[str], rng) -> None:
    """Draw the clouds of the classes of one task on ``ax``."""
    classes = list(range((task - 1) * CLASSES_PER_TASK, task * CLASSES_PER_TASK))
    z, y = features.train.double().cpu(), features.train_y.cpu()
    test_z, test_y = features.test.double().cpu(), features.test_y.cpu()
    directions = fisher_directions(z, y, classes)
    for color, c in zip(PALETTE, classes):
        points = (test_z[test_y == c] @ directions).numpy()
        keep = rng.choice(len(points), size=min(MAX_POINTS, len(points)), replace=False)
        ax.scatter(points[keep, 0], points[keep, 1], s=7, color=color, alpha=0.35, edgecolor="none")
        sigma = covariance(z[y == c])
        center = (z[y == c].mean(0) @ directions).numpy()
        full = (directions.T @ sigma @ directions).numpy()
        approx = (directions.T @ lowrank_covariance(sigma, shared, RANK) @ directions).numpy()
        ax.plot(*ellipse(center, full, SIGMA).T, color=color, linewidth=1.6)
        ax.plot(*ellipse(center, approx, SIGMA).T, color=color, linewidth=1.2, linestyle="--")
        ax.scatter(*center, s=30, color=color, edgecolor="black", linewidth=0.6, zorder=4)
        ax.annotate(names[c], center, xytext=(4, 4), textcoords="offset points", fontsize=8,
                    color=color, fontweight="bold", zorder=5)
    phase = "adaptation task" if task == 1 else "unseen during adaptation"
    ax.set_title(f"Task {task} ({phase})", fontsize=10)
    ax.set_xlabel("Fisher direction 1")
    ax.set_ylabel("Fisher direction 2")
    ax.grid(True, alpha=0.2)
    ax.set_aspect("equal", adjustable="datalim")


def plot(features: Features, tasks: list[int], names: list[str], path: Path, seed: int) -> None:
    """Draw one panel per task and save the figure as PNG and SVG."""
    z, y = features.train.double().cpu(), features.train_y.cpu()
    shared = torch.stack([covariance(z[y == c]) for c in range(CLASSES_PER_TASK)]).mean(0)
    shared = shared + RIDGE * shared.diagonal().mean() * torch.eye(len(shared), dtype=shared.dtype)
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks), 6), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        draw_task(ax, features, task, shared, names, rng)
    handles = [Line2D([], [], color="#444444", linewidth=1.6, label=f"empirical covariance ({SIGMA:g} sigma)"),
               Line2D([], [], color="#444444", linewidth=1.2, linestyle="--", label=f"low-rank approximation (rank {RANK})"),
               Line2D([], [], marker="o", linestyle="", color="#444444", alpha=0.5, markersize=4,
                      label=f"test images (up to {MAX_POINTS} per class)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"Class clouds of the frozen backbone (Tukey features), seed {seed}", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(path, dpi=170)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", type=Path, nargs="?", default=DEFAULT_EXPERIMENT, help="AdaptThenSLDA folder")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", type=int, nargs="+", default=list(DEFAULT_TASKS))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="CIFAR-100 folder")
    args = parser.parse_args()

    features = load_features(args.experiment, args.seed, args.dataset, torch.device("cpu"), refresh=False)
    names = class_names(args.dataset, seed_class_order(args.experiment, f"seed{args.seed}"))
    path = args.experiment / f"class_clouds_seed{args.seed}.png"
    plot(features, args.tasks, names, path, args.seed)
    print(f"  {path}\n  {path.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
