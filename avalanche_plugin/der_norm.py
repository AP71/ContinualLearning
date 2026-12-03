"""DER++ con loss sui logit indipendente dalla scala.

La strategia DER di Avalanche usa MSE sui logit grezzi: il termine ALPHA dipende dalla loro
grandezza, che in una rete binaria cambia da task a task (e con la norma dei filtri fissa dei
pesi binari non è stabile). Qui il termine sui logit salvati può essere:
  "mse"    MSE sui logit grezzi (identica a DER di Avalanche, riferimento)
  "zscore" MSE dopo aver standardizzato ogni campione sulle classi (media 0, std 1), sia per i
           logit attuali sia per quelli salvati: toglie scala e traslazione, resta la forma
  "kl"     KL(softmax(salvati / T) || softmax(attuali / T)) * T^2 (distillazione classica)
Il resto è DER++ di Avalanche (CE batch corrente su tutti i logit, CE con etichette sul buffer).
Il ciclo di training è copiato da avalanche.training.supervised.der.DER (Avalanche 0.6.0): la
loss è calcolata dentro training_epoch, quindi non si può cambiare con un plugin.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from avalanche.training.supervised.der import DER

LOGIT_LOSSES = ("mse", "zscore", "kl")


def _standardize(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return (z - z.mean(dim=1, keepdim=True)) / (z.std(dim=1, keepdim=True) + eps)


def logit_loss(current: torch.Tensor, stored: torch.Tensor, kind: str, temperature: float) -> torch.Tensor:
    if kind == "mse":
        return F.mse_loss(current, stored)
    if kind == "zscore":
        return F.mse_loss(_standardize(current), _standardize(stored))
    if kind == "kl":
        t = temperature
        return F.kl_div(
            F.log_softmax(current / t, dim=1), F.softmax(stored / t, dim=1), reduction="batchmean"
        ) * (t * t)
    raise ValueError(f"logit_loss deve essere uno di {LOGIT_LOSSES}, non {kind!r}")


class DERNorm(DER):
    def __init__(self, *args, logit_loss_kind: str = "zscore", temperature: float = 2.0, **kwargs):
        if logit_loss_kind not in LOGIT_LOSSES:
            raise ValueError(f"logit_loss_kind deve essere uno di {LOGIT_LOSSES}")
        super().__init__(*args, **kwargs)
        self.logit_loss_kind = logit_loss_kind
        self.temperature = temperature

    def training_epoch(self, **kwargs):
        for self.mbatch in self.dataloader:
            if self._stop_training:
                break

            self._unpack_minibatch()
            self._before_training_iteration(**kwargs)

            self.optimizer.zero_grad()
            self.loss = self._make_empty_loss()

            self._before_forward(**kwargs)
            self.mb_output = self.forward()
            self._after_forward(**kwargs)

            if self.replay_loader is not None:
                n = self.batch_size_mem
                self.loss += F.cross_entropy(self.mb_output[n:], self.mb_y[n:])
                self.loss += self.alpha * logit_loss(
                    self.mb_output[:n], self.batch_logits, self.logit_loss_kind, self.temperature
                )
                self.loss += self.beta * F.cross_entropy(self.mb_output[:n], self.mb_y[:n])
            else:
                self.loss += self.criterion()

            self._before_backward(**kwargs)
            self.backward()
            self._after_backward(**kwargs)

            self._before_update(**kwargs)
            self.optimizer_step()
            self._after_update(**kwargs)

            self._after_training_iteration(**kwargs)


__all__ = ["DERNorm", "logit_loss", "LOGIT_LOSSES"]
