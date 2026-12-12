"""Correzione del bias della testa verso le classi recenti, per i metodi con buffer (DER, ER-ACE).

In Class-IL la testa allenata con gradiente favorisce le classi dell'ultimo task: in DER++ il task
appena addestrato è ~88% e i vecchi ~47%, con il Task-IL stabile (~85%). Il backbone tiene, la
calibrazione tra gruppi di classi no. A fine di ogni task, dal secondo, il plugin corregge la sola
``fc`` (backbone e bit non cambiano):

  mode = "wa"  Weight Aligning (Zhao et al., 2020): le righe di fc delle classi del task appena
               finito vengono riscalate (pesi e bias) così che la loro norma media sia quella
               delle righe delle classi vecchie.
  mode = "bft" Balanced fine-tuning (EEIL, Castro et al. 2018): solo fc viene riallenata per
               ``bft_epochs`` epoche sul buffer, che in DER ed ER-ACE di Avalanche è già
               bilanciato per classe e contiene anche le classi del task corrente. Le feature del
               buffer (ingresso di fc, senza augmentation) si estraggono una volta sola, quindi
               costa pochi secondi.

La correzione è persistente (resta nei pesi e nei checkpoint) e parte dalla testa già corretta ai
task precedenti. Nota DER: Avalanche salva i logit del buffer nel suo _after_training_exp, prima
dei plugin, quindi i logit salvati sono quelli della testa non corretta; il termine MSE dei task
successivi tira la testa verso di loro e può ridurre in parte l'effetto.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from avalanche.core import SupervisedPlugin
from torch import nn
from torch.utils.data import DataLoader

MODES = ("wa", "bft")


@torch.no_grad()
def weight_align(head: nn.Linear, old: list[int], new: list[int]) -> float:
    """Riscala le righe (e i bias) delle classi ``new`` alla norma media di quelle ``old``."""
    norms = head.weight.norm(dim=1)
    gamma = norms[old].mean() / norms[new].mean().clamp_min(1e-12)
    head.weight[new] *= gamma
    if head.bias is not None:
        head.bias[new] *= gamma
    return float(gamma)


@torch.no_grad()
def buffer_features(strategy, head: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """Feature (ingresso di ``head``) ed etichette del buffer di replay, senza augmentation."""
    buffer = strategy.storage_policy.buffer
    buffer = buffer.eval() if hasattr(buffer, "eval") else buffer
    loader = DataLoader(buffer, batch_size=strategy.eval_mb_size, shuffle=False, num_workers=0)
    captured: list[torch.Tensor] = []
    hook = head.register_forward_pre_hook(lambda _m, inputs: captured.append(inputs[0].detach()))
    model = strategy.model
    was_training = model.training
    model.eval()
    feats, labels = [], []
    try:
        for batch in loader:
            model(batch[0].to(strategy.device))
            feats.append(captured.pop().float())
            labels.append(torch.as_tensor(batch[1]).long().to(strategy.device))
    finally:
        hook.remove()
        model.train(was_training)
    return torch.cat(feats), torch.cat(labels)


class HeadBiasPlugin(SupervisedPlugin):
    def __init__(
        self,
        mode: str = "wa",
        classifier_name: str = "fc",
        bft_epochs: int = 10,
        bft_lr: float = 1e-3,
        bft_batch_size: int = 128,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode deve essere uno di {MODES}")
        self.mode, self.classifier_name = mode, classifier_name
        self.bft_epochs, self.bft_lr, self.bft_batch_size = bft_epochs, bft_lr, bft_batch_size
        self.seen: list[int] = []
        self.current: list[int] = []

    def before_training_exp(self, strategy, *args, **kwargs):
        self.current = sorted(int(c) for c in strategy.experience.classes_in_this_experience)

    def after_training_exp(self, strategy, *args, **kwargs):
        old = [c for c in self.seen if c not in self.current]
        new = [c for c in self.current if c not in old]
        if old and new:
            head = getattr(strategy.model, self.classifier_name)
            task = strategy.experience.current_experience + 1
            if self.mode == "wa":
                gamma = weight_align(head, old, new)
                print(f"[HeadBias] task {task}: weight aligning, righe delle classi nuove x {gamma:.4f}")
            else:
                self._balanced_finetune(strategy, head, task)
        self.seen = sorted(set(self.seen) | set(self.current))

    def _balanced_finetune(self, strategy, head, task: int) -> None:
        feats, labels = buffer_features(strategy, head)
        counts = torch.bincount(labels).float()
        counts = counts[counts > 0]
        params = [p for p in (head.weight, head.bias) if p is not None]
        requires = [p.requires_grad for p in params]
        for p in params:
            p.requires_grad_(True)
        optimizer = torch.optim.Adam(params, lr=self.bft_lr)

        def accuracy() -> float:
            with torch.no_grad():
                return float((F.linear(feats, head.weight, head.bias).argmax(1) == labels).float().mean())

        before = accuracy()
        with torch.enable_grad():
            for _ in range(self.bft_epochs):
                perm = torch.randperm(len(labels), device=labels.device)
                for i in range(0, len(perm), self.bft_batch_size):
                    idx = perm[i:i + self.bft_batch_size]
                    loss = F.cross_entropy(F.linear(feats[idx], head.weight, head.bias), labels[idx])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
        for p, req in zip(params, requires):
            p.grad = None
            p.requires_grad_(req)
        print(f"[HeadBias] task {task}: balanced fine-tuning di fc su {len(labels)} campioni del buffer "
              f"({int(counts.min())}-{int(counts.max())} per classe), {self.bft_epochs} epoche, "
              f"accuratezza sul buffer {before:.3f} -> {accuracy():.3f}")


__all__ = ["HeadBiasPlugin", "buffer_features", "weight_align"]
