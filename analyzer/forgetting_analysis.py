"""Layer-wise forgetting analysis for Split CIFAR-100 experiments.

For every training task from task 2 onward, one layer at a time is restored to its state
after the previous task and all previously seen tasks are evaluated. Binary layers restore
only their effective bits sign(W - mean); the classifier restores its real-valued parameters
in three variants, to separate the two class-incremental effects:

- ``fc``: whole classifier;
- ``fc_old_rows``: only the rows of the previously seen classes (damage to old rows);
- ``fc_new_rows``: only the rows of the classes just trained (task confusion).

Groups of parameters are also restored together, to compare where forgetting lives:
``binary_all`` (the bits of every binary layer), ``non_binary_all`` (every real-valued parameter
outside the classifier) and its parts ``first_conv``, ``gains`` (binary-conv scale factors),
``learnable_bias`` and ``prelu``.

Each seed is evaluated with the class order stored in its results.json ("class_order"; natural
order when absent): task t holds the classes class_order[10t:10t+10], renumbered 10t..10t+9 as
during training.

Each restoration is evaluated with both protocols from a single forward pass: class-incremental
(argmax over all 100 logits) and task-incremental (argmax over the 10 logits of the task).

Example:
    python analyzer/forgetting_analysis.py cl/results/naive/<experiment>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Network.ReActNet_A_Qaw import Reactnet

SCHEMA_VERSION = 4
SEED_NAMES = ("seed42", "seed2023", "seed3047")
NUM_TASKS = 10
CLASSES_PER_TASK = 10
DEFAULT_DATASET_PATH = Path(r"F:/Dataset/CIFAR-100/")
EVAL_MODES = ("class_incremental", "task_incremental")
MODE_PREFIX = {"class_incremental": "CIL", "task_incremental": "TIL"}
CLASSIFIER_VARIANTS = ("fc", "fc_old_rows", "fc_new_rows")
CLASSIFIER_LABELS = {
    "fc": "Whole classifier (fc)",
    "fc_old_rows": "Old-class rows only",
    "fc_new_rows": "New-class rows only",
}
CLASSIFIER_COLORS = {"fc": "#d62728", "fc_old_rows": "#1f77b4", "fc_new_rows": "#2ca02c"}
PARAMETER_GROUPS = ("binary_all", "non_binary_all", "first_conv", "gains", "learnable_bias", "prelu")
GROUP_LABELS = {
    "binary_all": "All binary bits",
    "non_binary_all": "All non-binary parameters",
    "first_conv": "First convolution",
    "gains": "Binary-conv gains",
    "learnable_bias": "Learnable biases",
    "prelu": "PReLU slopes",
}
GROUP_COLORS = {
    "binary_all": "#1f77b4",
    "non_binary_all": "#ff7f0e",
    "first_conv": "#8c564b",
    "gains": "#9467bd",
    "learnable_bias": "#2ca02c",
    "prelu": "#e377c2",
}
METRIC_NAMES = ("baseline_accuracy", "recovered_accuracy", "recovered_gain")
LAYER_PATTERN = re.compile(
    r"^feature\.(\d+)\.(binary_3x3|binary_pw|binary_pw_down1|binary_pw_down2)\.weight$"
)
BLOCK_ORDER = {"binary_3x3": 0, "binary_pw": 1, "binary_pw_down1": 1, "binary_pw_down2": 2}


def build_model(state: dict[str, torch.Tensor], device: torch.device) -> nn.Module:
    """Build a Reactnet whose classifier matches the checkpoint.

    AdaptThenSLDA replaces ``fc`` with a RanPAC head (``fc.readout`` buffer) or a FeCAM head
    (``fc.means`` buffer, plus ``fc.whiten`` for the low-rank variant); the head is rebuilt before
    loading the state dict.
    """
    model = Reactnet(num_classes=100, imagenet=False)
    if "fc.readout" in state:
        from avalanche_plugin.adapt_then_slda import RanPACHead

        model.fc = RanPACHead(model.fc, state.get("fc.proj"), state["fc.readout"])
    elif "fc.means" in state:
        from avalanche_plugin.adapt_then_slda import FeCAMHead

        if "fc.whiten" in state:
            model.fc = FeCAMHead(model.fc, state["fc.means"].shape[1], "lowrank", rank=state["fc.basis"].shape[2])
        else:
            cov = "full" if state["fc.precision"].ndim == 3 else "diag"
            model.fc = FeCAMHead(model.fc, state["fc.means"].shape[1], cov)
    return model.to(device)


def load_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    """Load a checkpoint as a CPU state dict without the DataParallel ``module.`` prefix."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint {path} does not contain a state dict.")
    return {
        str(name).removeprefix("module."): value.detach().cpu()
        for name, value in checkpoint.items()
        if isinstance(value, torch.Tensor)
    }


class TaskSubset(Subset):
    """Subset whose labels are renumbered with mapping[original] = new."""

    def __init__(self, dataset: Dataset, indices: list[int], mapping: list[int]) -> None:
        """Keep the selected indices and the mapped label of each of them."""
        super().__init__(dataset, indices)
        self.mapping = mapping
        self.targets = [mapping[int(dataset.targets[i])] for i in indices]

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        """Return the image and its renumbered label."""
        image, label = self.dataset[self.indices[idx]]
        return image, self.mapping[int(label)]

    def __getitems__(self, indices: list[int]) -> list[tuple[Any, int]]:
        """Return a batch of items through __getitem__, so the labels are always renumbered."""
        return [self[idx] for idx in indices]


def seed_class_order(experiments_dir: str | Path, seed_name: str) -> list[int]:
    """Return the class order a seed was trained with (natural order for runs that lack it)."""
    path = Path(experiments_dir) / seed_name / "results.json"
    try:
        order = json.loads(path.read_text(encoding="utf-8")).get("class_order")
    except (OSError, json.JSONDecodeError):
        order = None
    num_classes = NUM_TASKS * CLASSES_PER_TASK
    return [int(c) for c in order] if order else list(range(num_classes))


def _task_datasets(dataset: Dataset, class_order: list[int]) -> list[TaskSubset]:
    """Split the CIFAR-100 test set into the 10 tasks of class_order, with renumbered labels."""
    if not hasattr(dataset, "targets"):
        raise TypeError("The CIFAR-100 dataset must expose a 'targets' attribute.")
    mapping = [0] * len(class_order)
    for new_id, original_id in enumerate(class_order):
        mapping[original_id] = new_id
    targets = np.asarray(dataset.targets)
    tasks = []
    for task_id in range(NUM_TASKS):
        classes = class_order[task_id * CLASSES_PER_TASK : (task_id + 1) * CLASSES_PER_TASK]
        tasks.append(TaskSubset(dataset, np.flatnonzero(np.isin(targets, classes)).tolist(), mapping))
    return tasks


def _evaluate_task(
    model: nn.Module,
    task_dataset: TaskSubset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> dict[str, float]:
    """Return class-incremental and task-incremental accuracy of one task from one forward pass."""
    loader = DataLoader(
        task_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    labels_in_task = sorted(set(task_dataset.targets))
    allowed_classes = torch.tensor(labels_in_task, device=device)
    was_training = model.training
    model.eval()
    correct_cil = correct_til = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            cil_predictions = logits.argmax(dim=1)
            til_predictions = allowed_classes[logits.index_select(1, allowed_classes).argmax(dim=1)]
            correct_cil += int((cil_predictions == labels).sum().item())
            correct_til += int((til_predictions == labels).sum().item())
            total += labels.numel()
    if was_training:
        model.train()
    return {
        "class_incremental": correct_cil / total if total else 0.0,
        "task_incremental": correct_til / total if total else 0.0,
    }


def _evaluate_old_tasks(
    model: nn.Module,
    task_datasets: list[TaskSubset],
    old_task_ids: range,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> dict[str, list[float]]:
    """Return the accuracy of every previously seen task, per evaluation protocol."""
    results = [
        _evaluate_task(model, task_datasets[old_id], device, batch_size, num_workers)
        for old_id in old_task_ids
    ]
    return {mode: [result[mode] for result in results] for mode in EVAL_MODES}


def _restoration_entry(baseline: list[float], accuracies: list[float], old_task_ids: range) -> dict[str, Any]:
    """Summarize one restoration: baseline and restored mean accuracy, their gap, per-task values."""
    baseline_mean = float(np.mean(baseline))
    restored = float(np.mean(accuracies))
    return {
        "baseline_accuracy": baseline_mean,
        "recovered_accuracy": restored,
        "recovered_gain": restored - baseline_mean,
        "old_task_accuracies": {
            str(old_id + 1): accuracy for old_id, accuracy in zip(old_task_ids, accuracies)
        },
    }


def _binary_layer_names(state_dict: dict[str, torch.Tensor]) -> list[str]:
    """Return the names of the binary convolution weights in a state dict."""
    return sorted(
        name
        for name, tensor in state_dict.items()
        if name.endswith(".weight")
        and tensor.is_floating_point()
        and any(token in name.lower() for token in ("binary", "bconv"))
    )


def _with_previous_bits(current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    """Return current latent weights carrying the previous effective bits sign(W - mean).

    The magnitudes |W_cur - mean_cur| are kept; positive and negative parts are rescaled so
    that the restored filter has zero mean around mean_cur, which makes
    sign(W_new - mean(W_new)) equal to the previous bits exactly.
    """
    cur = current.float()
    prev = previous.float()
    dims = tuple(range(1, cur.ndim))
    bits = torch.sign(prev - prev.mean(dim=dims, keepdim=True))
    bits[bits == 0] = 1.0
    mean_cur = cur.mean(dim=dims, keepdim=True)
    magnitude = (cur - mean_cur).abs() + 1e-12
    positive = bits > 0
    total = magnitude.sum(dim=dims, keepdim=True)
    sum_positive = (magnitude * positive).sum(dim=dims, keepdim=True).clamp_min(1e-12)
    sum_negative = (magnitude * ~positive).sum(dim=dims, keepdim=True).clamp_min(1e-12)
    centered = torch.where(
        positive,
        magnitude * total / (2 * sum_positive),
        -magnitude * total / (2 * sum_negative),
    )
    return (mean_cur + centered).to(current.dtype)


def _restore_binary_bits(
    current: dict[str, torch.Tensor],
    previous: dict[str, torch.Tensor],
    layer_names: str | list[str],
) -> dict[str, torch.Tensor]:
    """Restore the previous effective bits of one or more SWS binary convolutions."""
    restored = dict(current)
    for name in [layer_names] if isinstance(layer_names, str) else layer_names:
        restored[name] = _with_previous_bits(current[name], previous[name])
    return restored


def _parameter_groups(state: dict[str, torch.Tensor], binary_layers: list[str]) -> dict[str, list[str]]:
    """Return the real-valued parameter names of every non-binary group (classifier excluded).

    Groups with no parameters are omitted; parameters that fit no named group only count
    towards non_binary_all.
    """
    binary = set(binary_layers)
    groups: dict[str, list[str]] = {name: [] for name in PARAMETER_GROUPS if name != "binary_all"}
    for name, tensor in state.items():
        if name in binary or name.startswith("fc.") or not tensor.is_floating_point():
            continue
        groups["non_binary_all"].append(name)
        if name.startswith("feature.0."):
            groups["first_conv"].append(name)
        elif name.endswith(".gain"):
            groups["gains"].append(name)
        elif ".move" in name:
            groups["learnable_bias"].append(name)
        elif "prelu" in name:
            groups["prelu"].append(name)
    return {name: sorted(names) for name, names in groups.items() if names}


def _restore_parameters(
    current: dict[str, torch.Tensor],
    previous: dict[str, torch.Tensor],
    names: list[str],
) -> dict[str, torch.Tensor]:
    """Restore the given real-valued parameters to their previous values."""
    restored = dict(current)
    for name in names:
        restored[name] = previous[name].clone()
    return restored


def _restore_classifier(
    current: dict[str, torch.Tensor],
    previous: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Restore every classifier parameter (``fc.*``) to its previous value."""
    restored = {name: tensor.clone() for name, tensor in current.items()}
    classifier_names = [name for name in current if name.startswith("fc.") and name in previous]
    if not classifier_names:
        raise ValueError("The checkpoints do not contain the final classifier (fc).")
    for name in classifier_names:
        if current[name].shape != previous[name].shape:
            raise ValueError(f"Classifier shape changed for parameter {name}.")
        restored[name] = previous[name].clone()
    return restored


def _restore_classifier_rows(
    current: dict[str, torch.Tensor],
    previous: dict[str, torch.Tensor],
    class_ids: list[int],
) -> dict[str, torch.Tensor]:
    """Restore only the per-class classifier entries of ``class_ids``.

    The fixed RanPAC projection ``fc.proj`` is never touched; the RanPAC readout stores one
    column per class, every other per-class tensor one row per class.
    """
    if "fc.weight" not in current:
        raise ValueError("The checkpoints do not contain fc.weight.")
    restored = {name: tensor.clone() for name, tensor in current.items()}
    rows = torch.tensor(class_ids, dtype=torch.long)
    num_classes = current["fc.weight"].shape[0]
    touched = False
    for name, tensor in current.items():
        if not name.startswith("fc.") or name not in previous or name == "fc.proj":
            continue
        if name == "fc.readout":
            restored[name][:, rows] = previous[name][:, rows].clone()
            touched = True
        elif tensor.dim() >= 1 and tensor.shape[0] == num_classes:
            restored[name][rows] = previous[name][rows].clone()
            touched = True
    if not touched:
        raise ValueError("No per-class classifier parameters found in fc.")
    return restored


def _rounded(value: Any) -> Any:
    """Round every float of a nested structure to four decimals."""
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    if isinstance(value, float):
        return round(value, 4)
    return value


def _statistics(values: list[float]) -> dict[str, float]:
    """Return mean and population standard deviation of a non-empty sequence."""
    if not values:
        raise ValueError("Cannot calculate statistics for an empty sequence.")
    array = np.asarray(values, dtype=float)
    return {"mean": round(float(array.mean()), 4), "std": round(float(array.std(ddof=0)), 4)}


def _aggregate(per_seed: dict[str, Any], group: str, layers: list[str]) -> dict[str, Any]:
    """Aggregate one restoration group across seeds, per training task and overall."""
    per_task: dict[str, dict[str, dict[str, float]]] = {}
    all_values = {layer: {metric: [] for metric in METRIC_NAMES} for layer in layers}
    for task_id in range(2, NUM_TASKS + 1):
        task_key = str(task_id)
        per_task[task_key] = {}
        for layer in layers:
            per_task[task_key][layer] = {}
            for metric in METRIC_NAMES:
                values = [run[group][task_key][layer][metric] for run in per_seed.values()]
                per_task[task_key][layer][metric] = _statistics(values)
                all_values[layer][metric].extend(values)
    return {
        "per_training_task": per_task,
        "overall": {
            layer: {metric: _statistics(values) for metric, values in metric_values.items()}
            for layer, metric_values in all_values.items()
        },
    }


def _test_dataset(dataset_path: Path) -> Dataset:
    """Load the CIFAR-100 test set with the normalization used in training."""
    return datasets.CIFAR100(
        dataset_path,
        train=False,
        download=False,
        transform=transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        ),
    )


def missing_checkpoint_seeds(experiment_dir: str | Path) -> list[str]:
    """Return the seeds without the full set of per-task checkpoints (empty list: all present)."""
    experiment_dir = Path(experiment_dir)
    missing = []
    for seed in SEED_NAMES:
        checkpoints = experiment_dir / seed / "checkpoints"
        if not all((checkpoints / f"after_task_{t:02d}.h5").is_file() for t in range(1, NUM_TASKS + 1)):
            missing.append(seed)
    return missing


def is_outdated(json_path: str | Path) -> bool:
    """Return True if forgetting.json is unreadable or older than the current schema."""
    try:
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return True
    return int(payload.get("schema_version", 1)) < SCHEMA_VERSION


def analyze_forgetting(
    experiments_dir: str | Path,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    *,
    output_path: str | Path | None = None,
    batch_size: int = 256,
    num_workers: int = 0,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run the layer-wise restoration experiment on all seeds and write ``forgetting.json``."""
    experiments_dir = Path(experiments_dir)
    dataset_path = Path(dataset_path)
    output_path = Path(output_path) if output_path else experiments_dir / "forgetting.json"
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    missing = [name for name in SEED_NAMES if not (experiments_dir / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing seed directories in {experiments_dir}: {', '.join(missing)}")
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"CIFAR-100 dataset directory not found: {dataset_path}")

    test_dataset = _test_dataset(dataset_path)
    per_seed: dict[str, Any] = {}
    layer_names: list[str] | None = None
    group_names: list[str] | None = None
    class_orders: dict[str, list[int]] = {}

    progress = tqdm(
        total=len(SEED_NAMES) * (NUM_TASKS - 1),
        desc="Forgetting analysis",
        unit="task",
        dynamic_ncols=True,
    )
    for seed_name in SEED_NAMES:
        checkpoint_dir = experiments_dir / seed_name / "checkpoints"
        class_orders[seed_name] = seed_class_order(experiments_dir, seed_name)
        task_datasets = _task_datasets(test_dataset, class_orders[seed_name])
        per_seed[seed_name] = {
            mode: {"binary_layers": {}, "classifier": {}, "parameter_groups": {}} for mode in EVAL_MODES
        }
        for task_id in range(2, NUM_TASKS + 1):
            progress.set_postfix(seed=seed_name, task=f"{task_id}/{NUM_TASKS}")
            current_path = checkpoint_dir / f"after_task_{task_id:02d}.h5"
            previous_path = checkpoint_dir / f"after_task_{task_id - 1:02d}.h5"
            if not current_path.is_file() or not previous_path.is_file():
                raise FileNotFoundError(f"Missing checkpoints for {seed_name}, task {task_id}.")
            current = load_checkpoint(current_path)
            previous = load_checkpoint(previous_path)
            current_layers = _binary_layer_names(current)
            if layer_names is None:
                layer_names = current_layers
            elif current_layers != layer_names:
                raise ValueError("Binary layer names differ between checkpoints.")

            groups = {"binary_all": current_layers, **_parameter_groups(current, current_layers)}
            if group_names is None:
                group_names = list(groups)
            elif list(groups) != group_names:
                raise ValueError("Parameter groups differ between checkpoints.")

            model = build_model(current, device)
            model.load_state_dict(current, strict=True)
            old_task_ids = range(task_id - 1)
            task_key = str(task_id)

            def evaluate() -> dict[str, list[float]]:
                """Evaluate the current model state on every previously seen task."""
                return _evaluate_old_tasks(model, task_datasets, old_task_ids, device, batch_size, num_workers)

            def record(group: str, name: str, accuracies: dict[str, list[float]]) -> None:
                """Store the restoration result of one layer or classifier variant."""
                for mode in EVAL_MODES:
                    per_seed[seed_name][mode][group].setdefault(task_key, {})[name] = _restoration_entry(
                        baseline[mode], accuracies[mode], old_task_ids
                    )

            baseline = evaluate()
            for layer in current_layers:
                model.load_state_dict(_restore_binary_bits(current, previous, layer), strict=True)
                record("binary_layers", layer, evaluate())

            old_classes = list(range((task_id - 1) * CLASSES_PER_TASK))
            new_classes = list(range((task_id - 1) * CLASSES_PER_TASK, task_id * CLASSES_PER_TASK))
            classifier_states = {
                "fc": _restore_classifier(current, previous),
                "fc_old_rows": _restore_classifier_rows(current, previous, old_classes),
                "fc_new_rows": _restore_classifier_rows(current, previous, new_classes),
            }
            for variant, state in classifier_states.items():
                model.load_state_dict(state, strict=True)
                record("classifier", variant, evaluate())

            for group, names in groups.items():
                if group == "binary_all":
                    state = _restore_binary_bits(current, previous, names)
                else:
                    state = _restore_parameters(current, previous, names)
                model.load_state_dict(state, strict=True)
                record("parameter_groups", group, evaluate())
            progress.update()
    progress.close()

    if layer_names is None or group_names is None:
        raise ValueError(f"No checkpoints analyzed in {experiments_dir}.")
    result = {
        "schema_version": SCHEMA_VERSION,
        "protocol": "Restore one layer after each task from task 2 onward",
        "metric": {
            "class_incremental": "accuracy over all 100 logits, mean of previously seen tasks",
            "task_incremental": "accuracy over the 10 logits of each task, mean of previously seen tasks",
        },
        "standard_deviation": "population standard deviation across the three seeds",
        "class_orders": class_orders,
        "seeds": per_seed,
        "statistics": {
            mode: {
                "binary_layers": _aggregate(
                    {seed: run[mode] for seed, run in per_seed.items()}, "binary_layers", layer_names
                ),
                "classifier": _aggregate(
                    {seed: run[mode] for seed, run in per_seed.items()}, "classifier", list(CLASSIFIER_VARIANTS)
                ),
                "parameter_groups": _aggregate(
                    {seed: run[mode] for seed, run in per_seed.items()}, "parameter_groups", group_names
                ),
            }
            for mode in EVAL_MODES
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(_rounded(result), indent=2), encoding="utf-8")
    return result


def _network_order(layer_names: list[str]) -> list[str]:
    """Return binary layer names in Reactnet execution order."""
    parsed = []
    for name in layer_names:
        match = LAYER_PATTERN.fullmatch(name)
        if match is None:
            raise ValueError(f"Unrecognized binary layer name: {name}")
        parsed.append((int(match.group(1)), BLOCK_ORDER[match.group(2)], name))
    ordered = [name for _, _, name in sorted(parsed)]
    if len(ordered) != len(set(ordered)):
        raise ValueError("The JSON contains duplicate binary layer names.")
    return ordered


def _plot_layer_gain(overall: dict[str, Any], layer_names: list[str], path: Path) -> None:
    """Plot the mean recovered gain of every binary layer with its standard deviation."""
    gains = [overall[name]["recovered_gain"]["mean"] * 100 for name in layer_names]
    errors = [overall[name]["recovered_gain"]["std"] * 100 for name in layer_names]
    y = np.arange(len(layer_names))
    figure, axis = plt.subplots(figsize=(13, 8))
    axis.errorbar(gains, y, xerr=errors, fmt="o", color="#1f77b4", ecolor="#1f77b4", capsize=3)
    axis.axvline(0, color="black", linewidth=1)
    axis.set_yticks(y)
    axis.set_yticklabels(layer_names, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("Recovered accuracy (percentage points)")
    axis.grid(axis="x", linestyle="--", alpha=0.4)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def _plot_task_layer_heatmap(per_task: dict[str, Any], layer_names: list[str], task_ids: list[str], path: Path) -> None:
    """Plot the recovered gain of every binary layer for every training task."""
    matrix = np.asarray(
        [[per_task[task_id][layer]["recovered_gain"]["mean"] * 100 for layer in layer_names] for task_id in task_ids],
        dtype=float,
    )
    figure, axis = plt.subplots(figsize=(15, 5))
    image = axis.imshow(matrix, aspect="auto", cmap="RdBu_r")
    axis.set_xticks(np.arange(len(layer_names)))
    axis.set_xticklabels(layer_names, rotation=90, fontsize=7)
    axis.set_yticks(np.arange(len(task_ids)))
    axis.set_yticklabels([f"Task {task_id}" for task_id in task_ids])
    axis.set_xlabel("Restored binary layer")
    axis.set_ylabel("Task completed after training")
    figure.colorbar(image, ax=axis, label="Recovered accuracy (p.p.)")
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def _plot_variant_gain(
    lines: list[tuple[dict[str, Any], str, str, str, str]],
    task_ids: list[str],
    path: Path,
) -> None:
    """Plot the recovered gain per training task of several restorations.

    Each line is (per-task statistics, variant name, label, color, line style); variants
    missing from the statistics are skipped.
    """
    figure, axis = plt.subplots(figsize=(9, 5))
    x = np.arange(len(task_ids))
    for tasks, variant, label, color, linestyle in lines:
        if variant not in tasks.get(task_ids[0], {}):
            continue
        axis.errorbar(
            x,
            [tasks[t][variant]["recovered_gain"]["mean"] * 100 for t in task_ids],
            yerr=[tasks[t][variant]["recovered_gain"]["std"] * 100 for t in task_ids],
            marker="o",
            capsize=4,
            color=color,
            linestyle=linestyle,
            label=label,
        )
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xticks(x)
    axis.set_xticklabels([f"Task {task_id}" for task_id in task_ids])
    axis.set_xlabel("Task completed after training")
    axis.set_ylabel("Recovered accuracy (percentage points)")
    axis.grid(True, linestyle="--", alpha=0.4)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def _plot_mode(statistics: dict[str, Any], output_dir: Path, prefix: str) -> list[Path]:
    """Write the three forgetting plots of one evaluation protocol."""
    binary = statistics.get("binary_layers")
    classifier = statistics.get("classifier")
    if not isinstance(binary, dict) or not isinstance(classifier, dict):
        raise ValueError("The JSON must contain binary_layers and classifier statistics.")
    layer_names = _network_order(list(binary.get("overall", {})))
    if not layer_names:
        raise ValueError("No binary-layer statistics found in the JSON.")
    per_task = binary.get("per_training_task", {})
    task_ids = sorted(per_task, key=int)

    layer_plot = output_dir / f"{prefix}_forgetting_gain_by_layer.png"
    heatmap_plot = output_dir / f"{prefix}_forgetting_gain_task_layer.png"
    classifier_plot = output_dir / f"{prefix}_forgetting_gain_classifier.png"
    classifier_tasks = classifier.get("per_training_task", {})
    _plot_layer_gain(binary["overall"], layer_names, layer_plot)
    _plot_task_layer_heatmap(per_task, layer_names, task_ids, heatmap_plot)
    _plot_variant_gain(
        [(classifier_tasks, v, CLASSIFIER_LABELS[v], CLASSIFIER_COLORS[v], "-") for v in CLASSIFIER_VARIANTS],
        task_ids,
        classifier_plot,
    )
    plots = [layer_plot, heatmap_plot, classifier_plot]

    groups = statistics.get("parameter_groups")
    if isinstance(groups, dict):
        group_tasks = groups.get("per_training_task", {})
        group_plot = output_dir / f"{prefix}_forgetting_gain_parameter_groups.png"
        _plot_variant_gain(
            [(group_tasks, g, GROUP_LABELS[g], GROUP_COLORS[g], "-") for g in PARAMETER_GROUPS]
            + [(classifier_tasks, "fc", CLASSIFIER_LABELS["fc"], CLASSIFIER_COLORS["fc"], "--")],
            task_ids,
            group_plot,
        )
        plots.append(group_plot)
    return plots


def plot_forgetting_results(json_path: str | Path) -> list[Path]:
    """Create the forgetting plots next to a forgetting.json file.

    For each protocol (CIL and TIL) the plots are prefixed by the protocol: gain per binary
    layer, gain per layer and training task, classifier gain and, from schema 4, the gain of
    each parameter group compared with the whole classifier. A JSON from the first schema
    (TIL only) is plotted with the TIL prefix.
    """
    json_path = Path(json_path)
    if not json_path.is_file():
        raise FileNotFoundError(f"Forgetting JSON not found: {json_path}")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    statistics = payload.get("statistics")
    if not isinstance(statistics, dict):
        raise ValueError("The JSON does not contain a valid 'statistics' object.")
    if not any(mode in statistics for mode in EVAL_MODES):
        statistics = {"task_incremental": statistics}
    plots: list[Path] = []
    for mode in EVAL_MODES:
        if mode in statistics:
            plots.extend(_plot_mode(statistics[mode], json_path.parent, MODE_PREFIX[mode]))
    return plots


def main() -> None:
    """Command-line entry point: analyze one experiment folder and plot the result."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", type=Path, help="experiment folder containing seed42, seed2023, seed3047")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="CIFAR-100 folder")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--plot-only", action="store_true", help="only redraw plots from forgetting.json")
    args = parser.parse_args()

    json_path = args.experiment / "forgetting.json"
    if not args.plot_only:
        analyze_forgetting(
            args.experiment,
            args.dataset,
            output_path=json_path,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    plots = plot_forgetting_results(json_path)
    print(f"{len(plots)} plots written to {args.experiment}")


if __name__ == "__main__":
    main()
