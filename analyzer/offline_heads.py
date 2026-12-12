"""Offline exploration of classifier heads on the frozen backbone of an AdaptThenSLDA run.

The backbone of AdaptThenSLDA is frozen after the first task, so the checkpoint after task 1 fixes
the features of every later task. For each seed this script loads that checkpoint, extracts once the
features of the train, validation and test splits (original and horizontally flipped images, cached
in the seed folder) and evaluates classifier heads on them without any new training run:

- probe / probe_std: joint linear probe on all 100 classes (raw or standardized features), epoch
  chosen on the validation split; the ceiling of linear heads on these features, not continual;
- shared: one regularized matrix shared by all classes (the SLDA-like end of RDA);
- fecam: FeCAM as in the training plugin; it must reproduce the accuracy of the run;
- fecam_flip / fecam_flip_tta: statistics also on the flipped images, then test scores averaged over
  each image and its flip (same hyperparameters as fecam, to isolate the effect);
- rda: per-class matrices blended towards their mean over the seen classes, (1 - g) A_c + g A_mean
  (regularized discriminant analysis, Friedman 1989);
- fecam_pca{k}: FeCAM in a k-dimensional PCA space fitted on the first task;
- fecam_lowrank{r} / fecam_lowrank{r}_pos: the matrix shared by the seen classes plus a rank-r
  correction per class, made in the space whitened by the shared matrix; the plain variant keeps the
  directions with the largest |eigenvalue|, the _pos variant only the largest positive ones;
- fecam_lowrank_sel / fecam_lowrank_sel_tta: rank and variant chosen on the first-task hold-out, the
  second with statistics on both views and test scores averaged over each image and its flip;
- fecam_lowrank{TTA_RANK}_pos_tta: the same flip averaging on the positive variant of fixed rank;
- fecam_lowrank{TTA_RANK}_pos_t1 / _t1_tta: shared matrix fixed on the classes of the first task, as
  in the training plugin. The other low-rank heads recompute it on all seen classes, which needs
  the full matrices of the old classes; with it fixed, a class is compressed once when it arrives
  and only the compressed form is kept, so the memory column is the real streaming cost.

All heads use Tukey-transformed features, except the probes (raw features, as the linear probe).
Every head is evaluated class-incrementally: after task t only the classes of tasks 1..t are known
and only their test images are scored. Hyperparameters (shrinkage, correlation normalization, g of
RDA, rank and variant of the low-rank head) are chosen on a hold-out of the first task only, with the same split and criterion as the
plugin. Memory is the fp32 state the head keeps to go on learning; MACs are the multiply-accumulate
operations per image on top of the backbone.

Results go to <experiment>/offline_heads.json and <experiment>/offline_heads.csv.

Examples:
    python analyzer/offline_heads.py
    python analyzer/offline_heads.py cl/results/ATSLDA/<experiment> --seeds 42 --refresh
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyzer.forgetting_analysis import DEFAULT_DATASET_PATH, build_model, load_checkpoint, seed_class_order
from avalanche_plugin.adapt_then_slda import EVAL_TRANSFORM, FECAM_SHRINK_GRID, fecam_covariance, tukey
from cl.results_layout import RESULTS_ROOT

DEFAULT_EXPERIMENT = RESULTS_ROOT / "ATSLDA" / "cifar100_avalanche_AdaptThenSLDA_checkpoint_resneta_3seeds_a1_fecam_nb"
SEEDS = (42, 2023, 3047)
CHECKPOINT = "after_task_01.h5"
CACHE_NAME = "offline_features.pt"
NUM_CLASSES = 100
NUM_TASKS = 10
CLASSES_PER_TASK = 10
VAL_PER_CLASS = 50
FEATURE_DIM = 1024
TUKEY_BETA = 0.5
HOLDOUT_FRACTION = 0.2
RDA_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
PCA_DIMS = (64, 128, 256)
LOW_RANKS = (2, 4, 8, 16, 32, 64)
TTA_RANK = 32
PROBE_EPOCHS = 60
PROBE_LR = 1e-3
PROBE_BATCH = 256
BATCH_SIZE = 500
BYTES_PER_FLOAT = 4

Scorer = Callable[[torch.Tensor], torch.Tensor]
Builder = Callable[[torch.Tensor, torch.Tensor, list[int]], Scorer]


@dataclass
class Features:
    """Tukey-transformed features of one seed, with labels renumbered by the class order.

    The training features are sorted by label (stable), so the classes seen after any task are a
    prefix; train_both holds the original and flipped views of every image, sorted the same way.
    """

    train: torch.Tensor
    train_y: torch.Tensor
    train_both: torch.Tensor
    train_both_y: torch.Tensor
    val: torch.Tensor
    val_y: torch.Tensor
    test: torch.Tensor
    test_flip: torch.Tensor
    test_y: torch.Tensor
    raw: dict[str, torch.Tensor] = field(default_factory=dict)


@dataclass
class Head:
    """A classifier head to evaluate class-incrementally."""

    name: str
    build: Builder
    per_class: bool
    memory_floats: float
    macs: float
    train_flip: bool = False
    test_flip: bool = False
    params: dict = field(default_factory=dict)


def split_indices(targets: np.ndarray, seed: int) -> tuple[list[int], list[int]]:
    """Return the train and validation indices of create_benchmark (450 / 50 images per class)."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    for c in range(NUM_CLASSES):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        val.extend(idx[:VAL_PER_CLASS].tolist())
        train.extend(idx[VAL_PER_CLASS:].tolist())
    return train, val


@torch.no_grad()
def extract(model: nn.Module, dataset, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the input of ``fc`` for every image and for its horizontal flip, with the labels."""
    captured: list[torch.Tensor] = []
    hook = model.fc.register_forward_pre_hook(lambda _m, inputs: captured.append(inputs[0].float().cpu()))
    model.eval()
    features, flipped, labels = [], [], []
    try:
        for images, targets in DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0):
            images = images.to(device)
            model(images)
            model(torch.flip(images, dims=[3]))
            flipped.append(captured.pop())
            features.append(captured.pop())
            labels.append(torch.as_tensor(targets).long())
    finally:
        hook.remove()
    return torch.cat(features), torch.cat(flipped), torch.cat(labels)


def load_features(experiment: Path, seed: int, dataset_path: Path, device: torch.device, refresh: bool) -> Features:
    """Extract (or reload from the cache) the features of the checkpoint after task 1 of one seed."""
    seed_dir = experiment / f"seed{seed}"
    cache = seed_dir / CACHE_NAME
    if cache.is_file() and not refresh:
        raw = torch.load(cache, map_location="cpu", weights_only=True)
    else:
        state = load_checkpoint(seed_dir / "checkpoints" / CHECKPOINT)
        model = build_model(state, device)
        model.load_state_dict(state, strict=True)
        train_set = datasets.CIFAR100(dataset_path, train=True, download=False, transform=EVAL_TRANSFORM)
        test_set = datasets.CIFAR100(dataset_path, train=False, download=False, transform=EVAL_TRANSFORM)
        train_idx, val_idx = split_indices(np.asarray(train_set.targets), seed)
        raw = {}
        for name, dataset in (("train", Subset(train_set, train_idx)), ("val", Subset(train_set, val_idx)),
                              ("test", test_set)):
            print(f"  extracting {name} features ({len(dataset)} images)")
            raw[name], raw[f"{name}_flip"], raw[f"{name}_y"] = extract(model, dataset, device)
        torch.save(raw, cache)
    mapping = torch.empty(NUM_CLASSES, dtype=torch.long)
    mapping[torch.tensor(seed_class_order(experiment, f"seed{seed}"))] = torch.arange(NUM_CLASSES)
    z = {key: tukey(value.double(), TUKEY_BETA).to(device) for key, value in raw.items() if not key.endswith("_y")}
    y = {key: mapping[value].to(device) for key, value in raw.items() if key.endswith("_y")}
    order = torch.sort(y["train_y"], stable=True).indices
    both_y = torch.cat([y["train_y"], y["train_y"]])
    both_order = torch.sort(both_y, stable=True).indices
    return Features(
        train=z["train"][order], train_y=y["train_y"][order],
        train_both=torch.cat([z["train"], z["train_flip"]])[both_order], train_both_y=both_y[both_order],
        val=z["val"], val_y=y["val_y"],
        test=z["test"], test_flip=z["test_flip"], test_y=y["test_y"],
        raw={"train": raw["train"].to(device)[order], "val": raw["val"].to(device), "test": raw["test"].to(device)},
    )


def class_statistics(z: torch.Tensor, y: torch.Tensor, classes: list[int], shrink: float,
                     norm_cov: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the means [C, D] and regularized covariance matrices [C, D, D] (stored in float32)."""
    means, matrices = [], []
    for c in classes:
        mu, sigma = fecam_covariance(z[y == c], shrink, norm_cov)
        means.append(mu)
        matrices.append(sigma.float())
    return torch.stack(means), torch.stack(matrices)


def invert(matrix: torch.Tensor) -> torch.Tensor:
    """Invert one symmetric positive definite matrix in float64 (pseudo-inverse as fallback)."""
    matrix = matrix.double()
    try:
        return torch.cholesky_inverse(torch.linalg.cholesky(matrix))
    except RuntimeError:
        return torch.linalg.pinv(matrix, hermitian=True)


def mahalanobis_scorer(means: torch.Tensor, precision: torch.Tensor) -> Scorer:
    """Return a scorer giving -1/2 (z - mu_c)^T P_c (z - mu_c) for every class."""
    means, precision = means.float(), precision.float()

    def score(z: torch.Tensor) -> torch.Tensor:
        """Score a batch of features against every class."""
        z = z.float()
        out = torch.empty(z.shape[0], means.shape[0], device=z.device)
        for c in range(means.shape[0]):
            diff = z - means[c]
            out[:, c] = -0.5 * ((diff @ precision[c]) * diff).sum(1)
        return out

    return score


def fecam_builder(shrink: float, norm_cov: bool, blend: float = 0.0) -> Builder:
    """FeCAM with per-class matrices blended towards their mean over the seen classes (RDA)."""

    def build(z: torch.Tensor, y: torch.Tensor, classes: list[int]) -> Scorer:
        """Fit the head on the training features of the given classes."""
        means, matrices = class_statistics(z, y, classes, shrink, norm_cov)
        shared = matrices.double().mean(0) if blend > 0 else None
        precision = torch.stack([
            invert(matrix.double() if shared is None else (1 - blend) * matrix.double() + blend * shared).float()
            for matrix in matrices
        ])
        return mahalanobis_scorer(means, precision)

    return build


def pca_builder(basis: torch.Tensor, center: torch.Tensor, shrink: float, norm_cov: bool) -> Builder:
    """FeCAM on the features projected onto a fixed PCA basis."""
    inner = fecam_builder(shrink, norm_cov)

    def build(z: torch.Tensor, y: torch.Tensor, classes: list[int]) -> Scorer:
        """Fit FeCAM on the projected training features and score projected features."""
        scorer = inner((z - center) @ basis, y, classes)
        return lambda x: scorer((x.double() - center) @ basis)

    return build


class Spectrum:
    """Whitened spectra of the class matrices for the last training set, shared by the low-rank heads.

    With A the mean matrix of the given classes and S = A^(-1/2), it keeps for every class the
    eigenpairs of S A_c S - I, so heads that differ only in rank or variant decompose once.
    """

    def __init__(self) -> None:
        """Start with an empty cache."""
        self.key: tuple | None = None
        self.source: torch.Tensor | None = None
        self.data: tuple[torch.Tensor, ...] | None = None

    def get(self, z: torch.Tensor, y: torch.Tensor, classes: list[int], shrink: float,
            norm_cov: bool, shared_classes: int | None = None) -> tuple[torch.Tensor, ...]:
        """Return (means, whitening matrix, eigenvalues [C, D], eigenvectors [C, D, D]) for z.

        The shared matrix is the mean over all given classes, or over the first ``shared_classes``.
        """
        key = (z.data_ptr(), tuple(z.shape), tuple(classes), shrink, norm_cov, shared_classes)
        if key != self.key:
            self.key, self.source, self.data = None, None, None
            means, matrices = class_statistics(z, y, classes, shrink, norm_cov)
            values, vectors = torch.linalg.eigh(matrices[:shared_classes].double().mean(0))
            whiten = (vectors * values.clamp_min(1e-12).rsqrt()) @ vectors.T
            identity = torch.eye(whiten.shape[0], dtype=whiten.dtype, device=whiten.device)
            eigenvalues = torch.empty(len(classes), whiten.shape[0], dtype=whiten.dtype, device=whiten.device)
            eigenvectors = torch.empty(len(classes), *whiten.shape, device=whiten.device)
            for i, matrix in enumerate(matrices):
                eigenvalues[i], v = torch.linalg.eigh(whiten @ matrix.double() @ whiten - identity)
                eigenvectors[i] = v.float()
            self.key, self.source, self.data = key, z, (means, whiten, eigenvalues, eigenvectors)
        return self.data


def lowrank_builder(spectrum: Spectrum, shrink: float, norm_cov: bool, rank: int, positive: bool,
                    shared_classes: int | None = None) -> Builder:
    """Shared matrix A plus a rank-r correction per class, made in the space whitened by A.

    Each class keeps r eigenpairs (v, m) of S A_c S - I, S = A^(-1/2): those with the largest |m|, or
    with ``positive`` the largest m (clamped at 0). Then A_c ~ A^(1/2) (I + V diag(m) V^T) A^(1/2),
    positive definite since m > -1, with inverse P0 - W diag(m / (1 + m)) W^T, W = S V.
    """

    def build(z: torch.Tensor, y: torch.Tensor, classes: list[int]) -> Scorer:
        """Pick the corrections of every class from the cached spectrum and return the scorer."""
        means, whiten, eigenvalues, eigenvectors = spectrum.get(z, y, classes, shrink, norm_cov, shared_classes)
        top = (eigenvalues if positive else eigenvalues.abs()).topk(rank, dim=1).indices
        m = eigenvalues.gather(1, top)
        m = m.clamp_min(0.0) if positive else m.clamp_min(-1 + 1e-6)
        v = eigenvectors.gather(2, top[:, None, :].expand(-1, eigenvectors.shape[1], -1)).double()
        w = whiten @ v
        coef = m / (1 + m)
        p0 = whiten @ whiten
        p0_means = means @ p0
        const = (p0_means * means).sum(1)
        wt_means = torch.einsum("cd,cdr->cr", means, w)
        p0f, wf, coef_f = p0.float(), w.float(), coef.float()
        means_f, const_f, wt_means_f = means.float(), const.float(), wt_means.float()

        def score(x: torch.Tensor) -> torch.Tensor:
            """Score a batch with d^T P0 d - sum_k coef_k (w_k^T d)^2, d = x - mu_c."""
            x = x.float()
            q = x @ p0f
            base = (q * x).sum(1, keepdim=True) - 2 * q @ means_f.T + const_f[None]
            proj = torch.einsum("nd,cdr->ncr", x, wf) - wt_means_f[None]
            return -0.5 * (base - (proj.pow(2) * coef_f[None]).sum(2))

        return score

    return build


def holdout_split(labels: torch.Tensor, fraction: float = HOLDOUT_FRACTION, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Split each class into fit and hold-out indices, as select_fecam_shrink in the plugin."""
    generator = torch.Generator().manual_seed(seed)
    fit, held = [], []
    for c in labels.unique().tolist():
        idx = (labels == c).nonzero().squeeze(1).cpu()
        idx = idx[torch.randperm(len(idx), generator=generator)]
        n_held = max(int(fraction * len(idx)), 1)
        held.append(idx[:n_held])
        fit.append(idx[n_held:])
    return torch.cat(fit).to(labels.device), torch.cat(held).to(labels.device)


def select(z: torch.Tensor, y: torch.Tensor, candidates: dict[str, Builder]) -> str:
    """Return the candidate with the lowest hold-out cross-entropy on the first task."""
    fit, held = holdout_split(y)
    z_fit, y_fit, z_held, y_held = z[fit], y[fit], z[held], y[held]
    classes = y.unique().tolist()
    losses = {}
    for name, build in candidates.items():
        scores = build(z_fit, y_fit, classes)(z_held)
        losses[name] = float(F.cross_entropy(scores.double(), y_held))
    return min(losses, key=losses.get)


def first_task(features: Features) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the training features and labels of the first task."""
    mask = features.train_y < CLASSES_PER_TASK
    return features.train[mask], features.train_y[mask]


def select_fecam(z: torch.Tensor, y: torch.Tensor) -> tuple[float, bool]:
    """Choose shrinkage and correlation normalization of FeCAM on the first-task hold-out."""
    grid = {(s, n): fecam_builder(s, n) for n in (True, False) for s in FECAM_SHRINK_GRID}
    by_name = {f"{s}|{n}": build for (s, n), build in grid.items()}
    shrink, norm = select(z, y, by_name).split("|")
    return float(shrink), norm == "True"


def build_heads(features: Features) -> list[Head]:
    """Choose the hyperparameters on the first task and return every head to evaluate."""
    z1, y1 = first_task(features)
    d, c = FEATURE_DIM, NUM_CLASSES
    shrink, norm = select_fecam(z1, y1)
    blend = float(select(z1, y1, {str(g): fecam_builder(shrink, norm, g) for g in RDA_GRID}))
    heads = [
        Head("shared", fecam_builder(shrink, norm, 1.0), False, d * d + c * d, c * d,
             params={"shrink": shrink, "norm_cov": norm}),
        Head("fecam", fecam_builder(shrink, norm), True, c * (d * d + d), c * d * d,
             params={"shrink": shrink, "norm_cov": norm}),
        Head("fecam_flip", fecam_builder(shrink, norm), True, c * (d * d + d), c * d * d, train_flip=True,
             params={"shrink": shrink, "norm_cov": norm}),
        Head("fecam_flip_tta", fecam_builder(shrink, norm), True, c * (d * d + d), 2 * c * d * d,
             train_flip=True, test_flip=True, params={"shrink": shrink, "norm_cov": norm}),
        Head("rda", fecam_builder(shrink, norm, blend), False, c * (d * d + d) + d * d, c * d * d,
             params={"shrink": shrink, "norm_cov": norm, "blend": blend}),
    ]
    center = z1.mean(0)
    _, vectors = torch.linalg.eigh(torch.cov((z1 - center).T))
    for k in PCA_DIMS:
        basis = vectors[:, -k:].flip(1)
        projected = (z1 - center) @ basis
        s_k, n_k = select_fecam(projected, y1)
        heads.append(Head(f"fecam_pca{k}", pca_builder(basis, center, s_k, n_k), True,
                          d * k + d + c * (k * k + k), d * k + c * k * k,
                          params={"shrink": s_k, "norm_cov": n_k}))
    spectrum = Spectrum()

    def lowrank_head(name: str, rank: int, positive: bool, tta: bool = False,
                     shared_classes: int | None = None) -> Head:
        """Return a low-rank head with its memory and MAC count."""
        return Head(name, lowrank_builder(spectrum, shrink, norm, rank, positive, shared_classes), False,
                    d * d + c * (d + d * rank + rank), (2 if tta else 1) * (d * d + c * (d * (rank + 1) + rank)),
                    train_flip=tta, test_flip=tta,
                    params={"shrink": shrink, "norm_cov": norm, "rank": rank, "positive": positive})

    for positive in (False, True):
        heads.extend(lowrank_head(f"fecam_lowrank{r}{'_pos' if positive else ''}", r, positive) for r in LOW_RANKS)
    candidates = {f"{r}|{p}": lowrank_builder(spectrum, shrink, norm, r, p) for p in (False, True) for r in LOW_RANKS}
    rank, positive = select(z1, y1, candidates).split("|")
    heads.append(lowrank_head("fecam_lowrank_sel", int(rank), positive == "True"))
    heads.append(lowrank_head("fecam_lowrank_sel_tta", int(rank), positive == "True", tta=True))
    heads.append(lowrank_head(f"fecam_lowrank{TTA_RANK}_pos_tta", TTA_RANK, True, tta=True))
    heads.append(lowrank_head(f"fecam_lowrank{TTA_RANK}_pos_t1", TTA_RANK, True, shared_classes=CLASSES_PER_TASK))
    heads.append(lowrank_head(f"fecam_lowrank{TTA_RANK}_pos_t1_tta", TTA_RANK, True, tta=True,
                              shared_classes=CLASSES_PER_TASK))
    return heads


def class_incremental(heads: list[Head], features: Features) -> dict[str, list[float]]:
    """Return the accuracy of every head after each task, scoring only the seen classes.

    Tasks are the outer loop, so consecutive low-rank heads reuse the same cached spectrum.
    """

    def scores_of(head: Head, scorer: Scorer, mask: torch.Tensor) -> torch.Tensor:
        """Score the selected test images, averaging with their flips when the head asks for it."""
        scores = scorer(features.test[mask])
        if head.test_flip:
            scores = 0.5 * (scores + scorer(features.test_flip[mask]))
        return scores

    def training_set(head: Head, seen: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the training features of the first ``seen`` classes (a prefix of the sorted set)."""
        z, y = (features.train_both, features.train_both_y) if head.train_flip else (features.train, features.train_y)
        n = int((y < seen).sum())
        return z[:n], y[:n]

    full_scores: dict[str, torch.Tensor] = {}
    accuracies: dict[str, list[float]] = {head.name: [] for head in heads}
    for task in range(1, NUM_TASKS + 1):
        seen = task * CLASSES_PER_TASK
        mask = features.test_y < seen
        for head in heads:
            if head.per_class:
                if head.name not in full_scores:
                    z, y = training_set(head, NUM_CLASSES)
                    full_scores[head.name] = scores_of(head, head.build(z, y, list(range(NUM_CLASSES))),
                                                       torch.ones_like(mask))
                scores = full_scores[head.name][mask, :seen]
            else:
                z, y = training_set(head, seen)
                scores = scores_of(head, head.build(z, y, list(range(seen))), mask)
            accuracies[head.name].append(float((scores.argmax(1) == features.test_y[mask]).float().mean()))
    return accuracies


def linear_probe(features: Features, standardize: bool, seed: int) -> float:
    """Train a joint linear probe on the raw features; return test accuracy at the best validation epoch."""
    torch.manual_seed(seed)
    train, val, test = features.raw["train"], features.raw["val"], features.raw["test"]
    if standardize:
        mean, std = train.mean(0), train.std(0).clamp_min(1e-6)
        train, val, test = (train - mean) / std, (val - mean) / std, (test - mean) / std
    layer = nn.Linear(train.shape[1], NUM_CLASSES).to(train.device)
    optimizer = torch.optim.Adam(layer.parameters(), lr=PROBE_LR)
    best_val, best_state = -1.0, None
    for _ in range(PROBE_EPOCHS):
        layer.train()
        for idx in torch.randperm(len(train), device=train.device).split(PROBE_BATCH):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(layer(train[idx]), features.train_y[idx]).backward()
            optimizer.step()
        layer.eval()
        with torch.no_grad():
            val_acc = float((layer(val).argmax(1) == features.val_y).float().mean())
        if val_acc > best_val:
            best_val, best_state = val_acc, copy.deepcopy(layer.state_dict())
    layer.load_state_dict(best_state)
    with torch.no_grad():
        return float((layer(test).argmax(1) == features.test_y).float().mean())


def run_reference(experiment: Path, seed: int) -> float | None:
    """Return the final class-incremental accuracy recorded by the run for one seed."""
    path = experiment / f"seed{seed}" / "results.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8")).get("standard_class_incremental_accuracy")
    return float(value) if value is not None else None


def evaluate_seed(experiment: Path, seed: int, dataset_path: Path, device: torch.device, refresh: bool) -> dict:
    """Evaluate every head on one seed and return {head: {final, avg_inc, memory_mb, mmacs, params}}."""
    print(f"\n=== seed {seed} ===")
    features = load_features(experiment, seed, dataset_path, device, refresh)
    results = {}
    heads = build_heads(features)
    per_head = class_incremental(heads, features)
    for head in heads:
        accuracies = per_head[head.name]
        results[head.name] = {
            "final": accuracies[-1],
            "avg_inc": float(np.mean(accuracies)),
            "per_task": accuracies,
            "memory_mb": head.memory_floats * BYTES_PER_FLOAT / 1e6,
            "mmacs": head.macs / 1e6,
            "params": head.params,
        }
        print(f"  {head.name:27s} final {100 * accuracies[-1]:6.2f}%  avg inc {100 * np.mean(accuracies):6.2f}%  {head.params}")
    for name, standardize in (("probe", False), ("probe_std", True)):
        accuracy = linear_probe(features, standardize, seed)
        results[name] = {
            "final": accuracy, "avg_inc": None, "per_task": None,
            "memory_mb": NUM_CLASSES * (FEATURE_DIM + 1) * BYTES_PER_FLOAT / 1e6,
            "mmacs": NUM_CLASSES * FEATURE_DIM / 1e6, "params": {"standardize": standardize},
        }
        print(f"  {name:27s} final {100 * accuracy:6.2f}%  (joint, not continual)")
    reference = run_reference(experiment, seed)
    if reference is not None:
        print(f"  check: fecam {100 * results['fecam']['final']:.2f}% vs run {100 * reference:.2f}%")
        results["fecam"]["run_reference"] = reference
    return results


def aggregate(per_seed: dict[str, dict]) -> dict[str, dict]:
    """Return mean and sample standard deviation across seeds for every head."""
    heads = next(iter(per_seed.values())).keys()
    summary = {}
    for head in heads:
        entry = {}
        for metric in ("final", "avg_inc"):
            values = [100 * run[head][metric] for run in per_seed.values() if run[head][metric] is not None]
            entry[metric] = {
                "mean": float(np.mean(values)) if values else None,
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0 if values else None,
            }
        first = next(iter(per_seed.values()))[head]
        entry["memory_mb"], entry["mmacs"] = first["memory_mb"], first["mmacs"]
        summary[head] = entry
    return summary


def write_outputs(experiment: Path, per_seed: dict[str, dict], summary: dict[str, dict]) -> None:
    """Write offline_heads.json and offline_heads.csv into the experiment folder."""
    (experiment / "offline_heads.json").write_text(
        json.dumps({"seeds": per_seed, "summary": summary}, indent=2), encoding="utf-8")
    with (experiment / "offline_heads.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(["Head", "Final Class-IL (%)", "std", "Avg. incremental Class-IL (%)", "std",
                         "Memory (MB)", "MMACs per image"])
        for head, entry in summary.items():
            writer.writerow([
                head,
                *(f"{entry[m][k]:.2f}" if entry[m][k] is not None else "" for m in ("final", "avg_inc") for k in ("mean", "std")),
                f"{entry['memory_mb']:.2f}", f"{entry['mmacs']:.2f}",
            ])


def print_summary(summary: dict[str, dict]) -> None:
    """Print the aggregated table."""
    print(f"\n{'Head':27s}{'Final CIL':>16s}{'Avg inc':>16s}{'Memory MB':>12s}{'MMACs':>10s}")
    for head, entry in summary.items():
        final, avg = entry["final"], entry["avg_inc"]
        avg_text = f"{avg['mean']:6.2f} ± {avg['std']:4.2f}" if avg["mean"] is not None else "-"
        print(f"{head:27s}{final['mean']:9.2f} ± {final['std']:4.2f}{avg_text:>16s}"
              f"{entry['memory_mb']:12.2f}{entry['mmacs']:10.2f}")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", type=Path, nargs="?", default=DEFAULT_EXPERIMENT, help="AdaptThenSLDA folder")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="CIFAR-100 folder")
    parser.add_argument("--refresh", action="store_true", help="extract the features again")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    per_seed = {str(seed): evaluate_seed(args.experiment, seed, args.dataset, device, args.refresh) for seed in args.seeds}
    summary = aggregate(per_seed)
    write_outputs(args.experiment, per_seed, summary)
    print_summary(summary)
    print(f"\nResults written to {args.experiment}")


if __name__ == "__main__":
    main()
