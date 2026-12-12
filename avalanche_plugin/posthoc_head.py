"""Testa post-hoc calcolata sul buffer di replay, usata solo in valutazione (ER-ACE e simili).

La testa lineare allenata con gradiente favorisce le classi recenti: il backbone tiene (Task-IL
stabile), la calibrazione tra gruppi di classi no. A fine di ogni task il plugin estrae le feature
del buffer (ingresso di ``fc``, senza augmentation; in ER-ACE di Avalanche il buffer è bilanciato
per classe e contiene già le classi del task corrente) e ne ricava un classificatore generativo:

  head = "ncm"  media più vicina (distanza euclidea):  logit_c = μ_cᵀ z - ½ ‖μ_c‖²
  head = "lda"  LDA con covarianza within-class condivisa e shrinkage (come la testa SLDA):
                logit_c = μ_cᵀ Λ z - ½ μ_cᵀ Λ μ_c,  Λ = (Σ + γ·mean(diag Σ)·I)⁻¹

Con 2000 immagini si hanno 20 esempi per classe al task 10: abbastanza per medie e una covarianza
condivisa, non per una covarianza per classe (FeCAM). γ si sceglie a ogni task su un hold-out del
buffer (20% per classe, minima cross-entropy), poi la testa si ricalcola su tutto il buffer.

La testa sostituisce i logit di ``fc`` tramite un forward hook attivo solo con il modello in eval e
solo da fine task fino all'inizio del task successivo: il training (loss di ER-ACE, eventuale
fine-tuning bilanciato) e le valutazioni per epoca durante il task usano ``fc``; le matrici di
accuratezza di fine task e la confusion matrix usano la testa post-hoc. Non serve
memoria oltre al buffer: le statistiche si ricalcolano da zero a ogni task e la testa ha le stesse
dimensioni di ``fc``. Il checkpoint salva solo ``fc``: ricaricato senza plugin, il modello valuta
con la testa lineare.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from avalanche.core import SupervisedPlugin
from torch import nn

from avalanche_plugin.head_bias import buffer_features

HEADS = ("ncm", "lda")
SHRINK_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def ncm_head(feats: torch.Tensor, labels: torch.Tensor, classes: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pesi [C, D] e bias [C] della media più vicina."""
    means = torch.stack([feats[labels == c].mean(0) for c in classes])
    return means, -0.5 * means.pow(2).sum(1)


def lda_head(feats: torch.Tensor, labels: torch.Tensor, classes: list[int],
             shrink: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Pesi [C, D] e bias [C] dell'LDA con covarianza condivisa e shrinkage, in float64."""
    x = feats.double()
    means = torch.stack([x[labels == c].mean(0) for c in classes])
    centered = torch.cat([x[labels == c] - means[i] for i, c in enumerate(classes)])
    cov = centered.T @ centered / max(len(x) - len(classes), 1)
    cov = cov + shrink * cov.diagonal().mean() * torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)
    weights = torch.linalg.solve(cov, means.T).T
    return weights.float(), (-0.5 * (weights * means).sum(1)).float()


def select_shrink(feats: torch.Tensor, labels: torch.Tensor, classes: list[int],
                  val_fraction: float = 0.2, seed: int = 0) -> float:
    """γ dell'LDA con la minima cross-entropy su un hold-out per classe del buffer."""
    gen = torch.Generator().manual_seed(seed)
    fit, held = [], []
    for c in classes:
        idx = (labels == c).nonzero().squeeze(1).cpu()
        idx = idx[torch.randperm(len(idx), generator=gen)]
        n_held = max(int(val_fraction * len(idx)), 1)
        held.append(idx[:n_held])
        fit.append(idx[n_held:])
    fit, held = torch.cat(fit).to(labels.device), torch.cat(held).to(labels.device)
    target = torch.searchsorted(torch.tensor(classes, device=labels.device), labels[held])
    losses = {}
    for shrink in SHRINK_GRID:
        weights, bias = lda_head(feats[fit], labels[fit], classes, shrink)
        losses[shrink] = float(F.cross_entropy(feats[held] @ weights.T + bias, target))
    return min(losses, key=losses.get)


class PostHocHeadPlugin(SupervisedPlugin):
    def __init__(self, head: str = "lda", classifier_name: str = "fc", unseen_bias: float = -1e4):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"head deve essere uno di {HEADS}")
        self.head, self.classifier_name, self.unseen_bias = head, classifier_name, unseen_bias
        self.weight: torch.Tensor | None = None
        self.bias: torch.Tensor | None = None
        self._hooked = False

    def before_training_exp(self, strategy, *args, **kwargs):
        self.weight, self.bias = None, None  # durante il task le valutazioni per epoca usano fc

    def after_training_exp(self, strategy, *args, **kwargs):
        classifier = getattr(strategy.model, self.classifier_name)
        if not self._hooked:
            classifier.register_forward_hook(self._replace_logits)
            self._hooked = True
        feats, labels = buffer_features(strategy, classifier)
        classes = sorted(labels.unique().tolist())
        shrink = None
        if self.head == "lda":
            shrink = select_shrink(feats, labels, classes)
            weights, bias = lda_head(feats, labels, classes, shrink)
        else:
            weights, bias = ncm_head(feats, labels, classes)
        idx = torch.tensor(classes, device=weights.device)
        self.weight = torch.zeros(classifier.out_features, feats.shape[1], device=weights.device)
        self.bias = torch.full((classifier.out_features,), self.unseen_bias, device=weights.device)
        self.weight[idx], self.bias[idx] = weights, bias
        counts = torch.bincount(labels)[idx]
        task = strategy.experience.current_experience + 1
        print(f"[PostHoc] task {task}: testa {self.head} sul buffer, {len(classes)} classi, "
              f"{int(counts.min())}-{int(counts.max())} campioni per classe"
              + (f", shrink={shrink:g}" if shrink is not None else ""))

    def _replace_logits(self, module: nn.Module, inputs, output):
        """In valutazione i logit sono quelli della testa post-hoc."""
        if module.training or self.weight is None:
            return None
        return inputs[0].float() @ self.weight.T + self.bias


__all__ = ["PostHocHeadPlugin", "lda_head", "ncm_head"]
