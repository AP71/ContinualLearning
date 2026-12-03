"""LwF per reti binarie: teacher binario, distillazione su logit e/o feature, Weight Aligning.

Differenze dalla LwF di Avalanche:
- teacher binario: invece di una copia fp32 del modello (113 MB di pesi latenti), il teacher
  tiene di ogni conv binaria solo i segni del peso effettivo e un fattore per filtro
  (gain * scala), cioè ciò che il forward usa davvero, più i parametri reali: ~4 MB se i segni
  sono impacchettati a 1 bit (qui int8). Le uscite sono identiche a quelle della copia completa.
- distillazione dei logit (KL con temperatura sulle classi già viste, come Avalanche, senza T^2)
  con peso ALPHA, opzionalmente adattivo: ALPHA * sqrt(classi vecchie / classi nuove) (LUCIR),
  così il vincolo cresce con il numero di classi da ricordare;
- distillazione delle feature (ingresso di fc), distanza ||f - ft||^2 / ||ft||^2, peso FEATURE_WEIGHT:
  vincola il backbone anche dove i logit delle classi vecchie dicono poco sui dati nuovi;
- Weight Aligning (Zhao et al., 2020) a fine task: le righe di fc delle classi nuove vengono
  riscalate alla norma media di quelle vecchie, contro il bias verso le classi recenti che in
  Class-IL è il limite principale di LwF. Il teacher viene copiato dopo l'allineamento.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from avalanche.core import SupervisedPlugin
from torch import nn


class FrozenBinaryConv(nn.Module):
    """Conv binaria congelata: segni (int8, 1 bit in memoria compatta) e un fattore per filtro."""

    def __init__(self, conv: nn.Module):
        super().__init__()
        weight = conv.get_weight().detach()  # gain * scala * segno(z)
        self.register_buffer("sign", torch.sign(weight).to(torch.int8))
        self.register_buffer("alpha", weight.abs().amax(dim=(1, 2, 3), keepdim=True))
        self.stride, self.padding = conv.stride, conv.padding

    def forward(self, x):
        return F.conv2d(x, self.sign.to(x.dtype) * self.alpha, stride=self.stride, padding=self.padding)


def _replace_binary_convs(module: nn.Module) -> None:
    for name, child in module.named_children():
        if child.__class__.__name__ == "HardBinaryScaledStdConv2d":
            setattr(module, name, FrozenBinaryConv(child))
        else:
            _replace_binary_convs(child)


def make_binary_teacher(model: nn.Module) -> nn.Module:
    teacher = copy.deepcopy(model)
    for module in teacher.modules():  # niente hook ereditati dagli altri plugin
        module._forward_hooks.clear()
        module._forward_pre_hooks.clear()
    _replace_binary_convs(teacher)
    for param in teacher.parameters():
        param.requires_grad = False
    return teacher.eval()


class BinaryLwFPlugin(SupervisedPlugin):
    def __init__(
        self,
        alpha: float = 1.0,
        temperature: float = 2.0,
        adaptive_alpha: bool = False,
        feature_weight: float = 0.0,
        weight_aligning: bool = True,
        classifier_name: str = "fc",
        eps: float = 1e-8,
    ):
        super().__init__()
        self.alpha, self.temperature, self.adaptive_alpha = alpha, temperature, adaptive_alpha
        self.feature_weight, self.weight_aligning = feature_weight, weight_aligning
        self.classifier_name, self.eps = classifier_name, eps
        self.teacher: nn.Module | None = None
        self.seen: list[int] = []  # classi dei task precedenti
        self.current: list[int] = []
        self._feat = self._t_feat = None
        self._handle = None
        self._kd_sum = self._fd_sum = 0.0
        self._n = 0

    def _cap_student(self, module, inputs):
        if module.training:
            self._feat = inputs[0]

    def _cap_teacher(self, _module, inputs):
        self._t_feat = inputs[0]

    def _remove_hook(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def before_training_exp(self, strategy, *args, **kwargs):
        self.current = sorted(int(c) for c in strategy.experience.classes_in_this_experience)
        self._remove_hook()
        if self.feature_weight > 0:
            head = getattr(strategy.model, self.classifier_name)
            self._handle = head.register_forward_pre_hook(self._cap_student)
        self._kd_sum = self._fd_sum = 0.0
        self._n = 0

    def _alpha(self) -> float:
        if not self.adaptive_alpha:
            return self.alpha
        return self.alpha * (len(self.seen) / max(len(self.current), 1)) ** 0.5

    def before_backward(self, strategy, *args, **kwargs):
        if self.teacher is None:
            self._feat = None
            return
        with torch.no_grad():
            t_out = self.teacher(strategy.mb_x)
        loss = 0.0
        if self.alpha > 0 and self.seen:
            t = self.temperature
            out = strategy.mb_output
            kd = F.kl_div(F.log_softmax(out[:, self.seen] / t, dim=1),
                          F.softmax(t_out[:, self.seen] / t, dim=1), reduction="batchmean")
            loss = loss + self._alpha() * kd
            self._kd_sum += float(kd.detach())
        if self.feature_weight > 0 and self._feat is not None:
            f, ft = self._feat.float(), self._t_feat.float()
            fd = (((f - ft) ** 2).sum(1) / (ft ** 2).sum(1).clamp_min(self.eps)).mean()
            loss = loss + self.feature_weight * fd
            self._fd_sum += float(fd.detach())
        strategy.loss = strategy.loss + loss
        self._n += 1
        self._feat = None

    @torch.no_grad()
    def _align(self, strategy):
        head = getattr(strategy.model, self.classifier_name)
        norms = head.weight.norm(dim=1)
        gamma = norms[self.seen].mean() / norms[self.current].mean().clamp_min(1e-12)
        head.weight[self.current] *= gamma
        if head.bias is not None:
            head.bias[self.current] *= gamma
        print(f"[BinaryLwF] weight aligning: righe delle classi nuove scalate di {float(gamma):.4f}")

    def after_training_exp(self, strategy, *args, **kwargs):
        exp = strategy.experience.current_experience + 1
        self._remove_hook()
        if self._n:
            print(f"[BinaryLwF] task {exp}: KD logit media {self._kd_sum / self._n:.4f} (alpha {self._alpha():.3g}), "
                  f"distanza feature media {self._fd_sum / self._n:.4f}")
        if self.weight_aligning and self.seen:
            self._align(strategy)
        self.teacher = make_binary_teacher(strategy.model)
        if self.feature_weight > 0:
            getattr(self.teacher, self.classifier_name).register_forward_pre_hook(self._cap_teacher)
        self.seen = sorted(set(self.seen) | set(self.current))


__all__ = ["BinaryLwFPlugin", "FrozenBinaryConv", "make_binary_teacher"]
