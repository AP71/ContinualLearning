"""Estimate of the memory a method keeps between tasks besides the model (MB = 1e6 bytes).

This is not a measurement: it is derived from the cl/results group and the folder name, with
the sizes used in the code. Conventions:

- buffer images at 8 bits (3x32x32 = 3072 B), as IMAGE_REPLAY_BYTES in binary_latent_replay.py
  (Avalanche keeps them in RAM as float32, four times larger);
- DER buffer logits in fp32 (100 x 4 B), der_latent logits in fp16;
- parameters and statistics as in the code (float32 for the model, float64 for SLDA/RanPAC);
- the RanPAC projection (1024 x D float32) is not counted: it is regenerated from the seed.

The model itself (28.25M 1-bit weights + 157k fp32 parameters) takes 4.16 MB and is excluded.
Training also needs fp32 latent weights and Adam moments: not counted, since they are the same
for every method that trains the binary weights.
"""

from __future__ import annotations

import re

MB = 1e6
NUM_TASKS = 10
NUM_CLASSES = 100
FEATURE_DIM = 1024
MODEL_PARAMS = 28_410_148
BINARY_PARAMS = 28_253_000
MODEL_BYTES = 4.16e6
FC_PARAMS = 102_500
IMAGE_BYTES = 3 * 32 * 32
MEM_SIZE = 2000
BUFFER_BYTES = MEM_SIZE * IMAGE_BYTES
LOGIT_BYTES = NUM_CLASSES * 4
TASK_TRAIN_IMAGES = 4500
ADAPTER_PARAMS = 54_000
JOINT_DATASET_BYTES = 50_000 * IMAGE_BYTES


def _ridge_bytes(dim: int) -> int:
    """Return the bytes of a float64 Gram matrix (dim x dim) plus cross product (dim x classes)."""
    return 8 * dim * dim + 8 * dim * NUM_CLASSES


def _atslda(name: str) -> tuple[float, str]:
    """Return (MB, note) for an AdaptThenSLDA run, depending on its head and options."""
    match = re.search(r"_ranpac(\d+)", name)
    if match:
        dim = int(match.group(1))
        mb, note = _ridge_bytes(dim) / MB, f"RanPAC: G {dim}x{dim} float64 + cross statistics"
    elif match := re.search(r"_fecam_lowrank(\d+)", name):
        rank = int(match.group(1))
        mb = (FEATURE_DIM * FEATURE_DIM + NUM_CLASSES * (FEATURE_DIM * (rank + 1) + rank)) * 4 / MB
        note = f"FeCAM low-rank: shared whitening 1024x1024 + per-class mean and rank-{rank} correction (fp32)"
    elif "_fecam" in name:
        diagonal = "_diag" in name
        per_class = FEATURE_DIM if diagonal else FEATURE_DIM * FEATURE_DIM
        mb = NUM_CLASSES * (per_class + FEATURE_DIM) * 4 / MB
        note = f"FeCAM: per-class mean + {'variances' if diagonal else '1024x1024 precision'} (fp32)"
    elif "_ridge" in name:
        mb, note = _ridge_bytes(FEATURE_DIM) / MB, f"ridge on {FEATURE_DIM}-d features (float64)"
    else:
        mb = (8 * FEATURE_DIM * FEATURE_DIM + 8 * FEATURE_DIM * NUM_CLASSES) / MB
        note = f"SLDA: {FEATURE_DIM}x{FEATURE_DIM} covariance + class means (float64)"
    if "_dlin" in name:
        mb += TASK_TRAIN_IMAGES * FEATURE_DIM * 4 / MB
        note += "; + features of one task for drift compensation"
    if "_kd" in name:
        mb += MODEL_PARAMS * 4 / MB
        note += "; + teacher (model copy)"
    return mb, note


def estimate(group: str, folder: str) -> tuple[float, str] | None:
    """Return (MB, note) for a sequential run, or None if the method is not known."""
    name = folder.lower()
    if group in ("naive", "Freezing", "Metaplasticity"):
        return 0.0, "no state besides the model"
    if group == "CWR":
        return FC_PARAMS * 4 / MB, "consolidated copy of the fc head (fp32)"
    if group == "LWF":
        if "_bin" in name:
            return MODEL_BYTES / MB, "binary teacher (1-bit signs + real parameters)"
        return MODEL_PARAMS * 4 / MB, "copy of the previous model (fp32)"
    if group == "EWC":
        if "_bin" in name:
            return (BINARY_PARAMS * 4 + BINARY_PARAMS / 8) / MB, "bit importance (fp32) + stored signs (1 bit)"
        return 2 * NUM_TASKS * MODEL_PARAMS * 4 / MB, "10 parameter copies + 10 Fisher matrices (fp32, separate mode)"
    if group in ("Replay", "ER_ACE"):
        return BUFFER_BYTES / MB, f"{MEM_SIZE} 8-bit images"
    if group == "BLR":
        return BUFFER_BYTES / MB, "1-bit latent buffer (same budget as Replay)"
    if group == "DER":
        if "latent" in name:
            return BUFFER_BYTES / MB, "latent buffer + fp16 logits (same budget as Replay)"
        return MEM_SIZE * (IMAGE_BYTES + LOGIT_BYTES) / MB, f"{MEM_SIZE} 8-bit images + fp32 logits"
    if group == "AdapterEnsemble":
        match = re.search(r"_rp(\d+)", name)
        dim = int(match.group(1)) if match else 5000
        total = NUM_TASKS * _ridge_bytes(dim) + NUM_TASKS * ADAPTER_PARAMS * 4
        return total / MB, f"{NUM_TASKS} RanPAC heads (G {dim}x{dim} float64) + adapters"
    if group == "ATSLDA":
        return _atslda(name)
    return None


def estimate_reference(label: str) -> tuple[float, str] | None:
    """Return (MB, note) for a reference row (SLDA or JOINT), or None."""
    text = label.lower()
    if "slda" in text:
        return estimate("ATSLDA", "slda")
    if "joint" in text and "probe" not in text:
        return JOINT_DATASET_BYTES / MB, "whole training set (not continual learning)"
    return None
