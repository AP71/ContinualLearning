"""EWC per reti binarie: consolidamento dei bit, non dei pesi latenti.

L'EWC di Avalanche aggiunge  lambda * sum F (theta - theta*)^2  sui pesi latenti. In una rete
binaria il forward vede solo il segno del peso standardizzato z = (W - mean_filtro) / std_filtro
(HardBinaryScaledStdConv2d), quindi la penalità quadratica colpisce la cosa sbagliata: frena pesi
lontani da zero che possono muoversi senza effetto e quasi non vede quelli vicini al cambio di
segno. Qui si protegge il bit (il segno di z a fine task) dei soli pesi binari; i parametri reali
(gain, bias, RPReLU, fc) restano liberi.

Importanza Omega di ogni bit, calcolata a fine task su IMPORTANCE_BATCHES batch del task:
  "fisher": media di g^2, g = gradiente STE rispetto al peso latente (EWC classico);
  "flip":   media di |2 * g_b * w_b|, g_b = gradiente rispetto al peso binario effettivo w_b
            (gain * scala * segno): stima al primo ordine di quanto cambia la loss se il bit si
            inverte (w_b -> -w_b). Misura propria delle BNN, non serve la curvatura.
Omega è normalizzata per layer (media 1): la grandezza dei gradienti cambia molto tra layer per
la standardizzazione dei pesi, e un solo lambda deve valere per tutti. Tra i task:
Omega = decay * Omega_vecchia + Omega_nuova, poi di nuovo media 1 per layer.

Due modi di usarla:
  "meta":  modulazione dell'aggiornamento, come AdamMeta ma pesata dall'importanza: dopo il passo
           dell'ottimizzatore, la parte del passo che porta un peso verso il cambio di segno
           (rispetto al segno salvato) è moltiplicata per 1 / (1 + lambda * Omega). Il resto del
           passo è intatto. Indipendente dall'ottimizzatore (Adam non diluisce nulla).
  "hinge": penalità sulla loss  lambda * media_layer[ Omega * relu(margin - s* z) ], s* = segno
           salvato: nulla finché il peso resta dal lato giusto con margine (in unità di z),
           cresce solo vicino al cambio di segno e oltre.
Il primo task non ha vincoli. Memoria: Omega in fp32 (4 B per peso binario) + segni salvati
(1 bit per peso, qui tenuti come bool).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from avalanche.core import SupervisedPlugin
from torch import nn
from torch.utils.data import DataLoader

MODES = ("meta", "hinge")
IMPORTANCES = ("fisher", "flip")


def binary_convs(model: nn.Module) -> list[nn.Module]:
    return [m for m in model.modules() if m.__class__.__name__ == "HardBinaryScaledStdConv2d"]


def standardized(weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """z come nel forward di HardBinaryScaledStdConv2d (std non corretta, eps sommato)."""
    std, mean = torch.std_mean(weight, dim=(1, 2, 3), keepdim=True, unbiased=False)
    return (weight - mean) / (std + eps)


class BinaryEWCPlugin(SupervisedPlugin):
    def __init__(
        self,
        mode: str = "meta",
        importance: str = "flip",
        lam: float = 10.0,
        margin: float = 0.5,
        decay: float = 1.0,
        importance_batches: int = 100,
        eps: float = 1e-5,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode deve essere uno di {MODES}")
        if importance not in IMPORTANCES:
            raise ValueError(f"importance deve essere uno di {IMPORTANCES}")
        self.mode, self.importance, self.lam = mode, importance, lam
        self.margin, self.decay, self.importance_batches, self.eps = margin, decay, importance_batches, eps
        self.convs: list[nn.Module] = []
        self.omega: list[torch.Tensor] | None = None
        self.anchor: list[torch.Tensor] | None = None  # True = segno positivo di z a fine task
        self._before: list[torch.Tensor] | None = None
        self._pen_sum, self._pen_n = 0.0, 0
        self._slowed, self._moves = 0.0, 0

    # ---------------------------------------------------------------- training
    def before_training_exp(self, strategy, *args, **kwargs):
        self.convs = binary_convs(strategy.model)
        self._pen_sum, self._pen_n, self._slowed, self._moves = 0.0, 0, 0.0, 0

    def before_backward(self, strategy, *args, **kwargs):
        if self.mode != "hinge" or self.anchor is None:
            return
        penalty = 0.0
        for conv, omega, anchor in zip(self.convs, self.omega, self.anchor):
            z = standardized(conv.weight, self.eps)
            s = anchor.to(z.dtype) * 2 - 1
            penalty = penalty + (omega * F.relu(self.margin - s * z)).mean()
        penalty = penalty / len(self.convs)
        strategy.loss = strategy.loss + self.lam * penalty
        self._pen_sum += float(penalty.detach())
        self._pen_n += 1

    def before_update(self, strategy, *args, **kwargs):
        if self.mode == "meta" and self.anchor is not None:
            self._before = [conv.weight.detach().clone() for conv in self.convs]

    @torch.no_grad()
    def after_update(self, strategy, *args, **kwargs):
        if self._before is None:
            return
        for conv, before, omega, anchor in zip(self.convs, self._before, self.omega, self.anchor):
            delta = conv.weight - before
            centered = delta - delta.mean(dim=(1, 2, 3), keepdim=True)  # z dipende dal peso centrato
            s = anchor.to(delta.dtype) * 2 - 1
            toward_flip = s * centered < 0
            factor = 1.0 / (1.0 + self.lam * omega)
            conv.weight.copy_(before + torch.where(toward_flip, factor * delta, delta))
            self._slowed += float((toward_flip * (1 - factor)).mean())
            self._moves += 1
        self._before = None

    # ------------------------------------------------------------- fine task
    def _importance(self, strategy) -> list[torch.Tensor]:
        model, device = strategy.model, strategy.device
        dataset = strategy.experience.dataset
        dataset = dataset.eval() if hasattr(dataset, "eval") else dataset
        loader = DataLoader(dataset, batch_size=strategy.train_mb_size, shuffle=True, num_workers=0)
        acc = [torch.zeros_like(conv.weight) for conv in self.convs]
        cache: dict[int, torch.Tensor] = {}
        requires = [conv.weight.requires_grad for conv in self.convs]
        was_training = model.training
        model.eval()
        for conv in self.convs:
            conv.weight.requires_grad_(True)
        if self.importance == "flip":  # serve il gradiente rispetto al peso binario effettivo
            for i, conv in enumerate(self.convs):
                def forward(x, conv=conv, i=i):
                    weight = conv.get_weight()
                    weight.retain_grad()
                    cache[i] = weight
                    return F.conv2d(x, weight, stride=conv.stride, padding=conv.padding)
                conv.forward = forward
        batches = 0
        try:
            with torch.enable_grad():
                for batch in loader:
                    if batches >= self.importance_batches:
                        break
                    x, y = batch[0].to(device), batch[1].to(device)
                    model.zero_grad(set_to_none=True)
                    F.cross_entropy(model(x), y).backward()
                    for i, conv in enumerate(self.convs):
                        if self.importance == "fisher":
                            acc[i] += conv.weight.grad.pow(2)
                        else:
                            acc[i] += (2 * cache[i].grad * cache[i].detach()).abs()
                    batches += 1
        finally:
            for conv, req in zip(self.convs, requires):
                if "forward" in conv.__dict__:
                    del conv.forward
                conv.weight.requires_grad_(req)
            model.zero_grad(set_to_none=True)
            model.train(was_training)
        return [a / max(batches, 1) for a in acc]

    @staticmethod
    def _unit_mean(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
        return [t / t.mean().clamp_min(1e-12) for t in tensors]

    @torch.no_grad()
    def after_training_exp(self, strategy, *args, **kwargs):
        exp = strategy.experience.current_experience + 1
        if self._pen_n:
            print(f"[BinaryEWC] task {exp}: penalità hinge media {self._pen_sum / self._pen_n:.4f} (lambda {self.lam:g})")
        if self._moves:
            print(f"[BinaryEWC] task {exp}: frazione media del passo frenata {self._slowed / self._moves:.4f}")
        new = self._unit_mean(self._importance(strategy))
        if self.omega is None:
            self.omega = new
        else:
            self.omega = self._unit_mean([self.decay * old + n for old, n in zip(self.omega, new)])
        signs = [standardized(conv.weight, self.eps) >= 0 for conv in self.convs]
        if self.anchor is not None:
            changed = sum(int((a != s).sum()) for a, s in zip(self.anchor, signs))
            total = sum(s.numel() for s in signs)
            print(f"[BinaryEWC] task {exp}: bit cambiati rispetto al task precedente {changed} ({100 * changed / total:.2f}%)")
        self.anchor = signs
        print(f"[BinaryEWC] task {exp}: importanza '{self.importance}' aggiornata su {len(self.convs)} conv binarie")


__all__ = ["BinaryEWCPlugin", "binary_convs", "standardized"]
