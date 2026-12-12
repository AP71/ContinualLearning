"""Adatta il backbone una sola volta, poi lo congela e classifica con SLDA.

Schema (Hayes & Kanan, Deep SLDA 2020; Vorabbi et al. per le BNN):
  - task 1 (``adapt_tasks=1``): addestramento normale della rete sui dati del primo
    task, così il backbone ImageNet si adatta alle immagini 32x32 di CIFAR;
  - fine del task 1: tutti i parametri vengono congelati (nessun bit cambia più);
  - ogni task: le feature a 1024 dimensioni (input di ``fc``) dei dati del task,
    senza augmentation, aggiornano le medie per classe e la scatter within-class
    condivisa; il classificatore ``fc`` viene riscritto come LDA:
        w_c = Λ μ_c,   b_c = -1/2 μ_cᵀ Λ μ_c,   Λ = (Σ + γ·mean(diag Σ)·I)⁻¹
    Le classi non ancora viste ricevono bias molto negativo.
Dal task 2 in poi non c'è training a gradiente (``train_epochs = 0``): le statistiche
si accumulano in streaming, senza conservare dati dei task passati. Con
``adapt_tasks=0`` il backbone ImageNet resta congelato da subito (controllo: SLDA
sul backbone originale).

Adattamento continuo (``adapt_tasks > 1``, es. 10 = tutti i task): il backbone continua
ad allenarsi, quindi le statistiche delle classi vecchie diventano obsolete. Con
``drift_compensation="linear"`` vengono trasportate nel nuovo spazio delle feature:
prima e dopo il training del task si estraggono le feature degli stessi dati (quelli
del task corrente), si stima la mappa affine  f_new ≈ f_old·W + b  (ridge verso
l'identità) e si aggiornano  μ_c ← μ_c·W + b,  S ← Wᵀ·S·W.  Nessun dato dei task
passati viene conservato. ``drift_compensation="none"`` è l'ablazione (statistiche
vecchie lasciate come sono). Pensato per essere usato con un ottimizzatore che limita
il drift (metaplasticità, cl/methods/meta_slda.py).

Durante i task di training ``fc`` è la testa allenata con la loss; a fine task viene
salvata e sostituita dalla testa LDA (usata per valutazione e checkpoint), poi
ripristinata all'inizio del task successivo. Il plugin va messo per primo nella lista.

Testa alternativa ``head="ranpac"`` (RanPAC, McDonnell et al. NeurIPS 2023; con
``rp_dim=0`` è una semplice ridge regression): le feature f (1024) del backbone congelato
vengono proiettate in modo casuale e fisso, h = ReLU(f·W_rp) con W_rp ~ N(0,1) di
dimensione ``rp_dim`` (default 10000), e il classificatore è una regressione ridge sui
target one-hot, risolta in forma chiusa dalle sole statistiche cumulate
G = Σ hhᵀ e C = Σ h yᵀ:   W_o = (G + λI)⁻¹ C.   Nessun dato passato viene conservato e il
risultato non dipende dall'ordine dei task. λ = r·mean(diag G): r si sceglie sul primo
task con un hold-out (``ridge=None``) oppure si fissa a mano; con ``ridge_relative=False``
λ resta quello assoluto calcolato al primo task (come nel paper). ``fc`` viene sostituita
da ``RanPACHead`` (conserva weight/bias originali non usati; bias = -1e4 sulle classi non
viste). Richiede ``adapt_tasks <= 1`` (nessun trasporto delle statistiche).

Feature multi-livello (``feature_blocks=(8, 10, 12)``, solo RanPAC): prima della proiezione
casuale si concatenano le uscite (global average pooling) dei blocchi indicati e l'input di
``fc``; ogni livello è riscalato a RMS unitario per coordinata (scala fissata al task 1,
salvata nella testa). Il backbone e il numero di bit flip non cambiano.

Testa alternativa ``head="fecam"`` (FeCAM, Goswami et al. NeurIPS 2023): una gaussiana per
classe con covarianza propria (non condivisa come in SLDA), classificazione con la distanza di
Mahalanobis  logit_c = -1/2 (z - μ_c)ᵀ Σ_c⁻¹ (z - μ_c),  z = Tukey(f) = sign(f)·|f|^β (le feature
di ReActNet possono essere negative: potenza con segno). Ogni Σ_c viene da sola dalle feature del
task in cui c compare (backbone congelato: non cambia più), con shrinkage
Σ + γ1·V1·I + γ2·V2·(1 - I) (V1 = media della diagonale, V2 = media fuori diagonale) e, se
``fecam_norm_cov``, normalizzazione a matrice di correlazione. Con ``fecam_shrink=None`` γ1 si
sceglie sul primo task con un hold-out per classe (20%, minima cross-entropy dei logit FeCAM:
l'accuratezza su 10 classi va facilmente in parità), come r di RanPAC (con
``fecam_norm_cov=None`` anche la normalizzazione si sceglie così): con
~450 campioni per classe e 1024 dimensioni lo shrinkage è indispensabile ma il valore giusto
dipende dalle feature. ``fecam_cov="diag"`` tiene solo le
varianze (0.8 MB invece di ~420 MB per 100 classi). Richiede ``adapt_tasks <= 1``.

``fecam_cov="lowrank"``: covarianza condivisa più una correzione di rango ``fecam_rank`` per classe.
La matrice condivisa A è la media delle covarianze (regolarizzate) delle classi del task 1 e resta
fissa; con S = A^(-1/2), ogni classe tiene gli r autovettori di S Σ_c S - I con gli autovalori
positivi più grandi (gli autovalori negativi vengono soprattutto dalle direzioni in cui Σ_c è solo
shrinkage: 450 campioni in 1024 dimensioni), quindi Σ_c ≈ A^(1/2) (I + V diag(m) Vᵀ) A^(1/2) e
d_c = ‖S(z - μ_c)‖² - Σ_k m_k/(1+m_k) (v_kᵀ S(z - μ_c))².
Ogni classe viene compressa una volta, quando arriva, e si tengono solo S, le medie sbiancate, V e
m: 1024² + C·(1024·(r+1) + r) float32, 17.7 MB con r = 32 (contro ~420 MB della versione piena).

``flip_tta=True`` (solo FeCAM): le statistiche usano anche le immagini specchiate e in valutazione i
logit sono la media su immagine originale e specchiata (forward hook sul modello: due passate del
backbone per immagine). Shrink e normalizzazione si scelgono comunque sulle sole immagini originali,
così un'immagine e la sua copia specchiata non finiscono su lati diversi dell'hold-out.
Il checkpoint salva solo la testa: ricaricato senza il plugin, il modello valuta senza flip.

``StreamingLDA`` e le funzioni di questo modulo sono riusate dal binary latent replay
con testa SLDA (avalanche_plugin/binary_latent_replay.py).
"""
from __future__ import annotations

import copy
import functools
import logging

import torch
import torch.nn.functional as F
from avalanche.core import SupervisedPlugin
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from avalanche_plugin.utils import RemappedSubset

LOGGER = logging.getLogger("split_cifar100")

EVAL_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def _find_subset(dataset) -> Subset | None:
    """Trova il Subset PyTorch (SubsetWithTargets) dentro i wrapper di Avalanche."""
    if isinstance(dataset, Subset):
        return dataset
    for attr in ("_datasets", "datasets"):
        for child in getattr(dataset, attr, None) or []:
            found = _find_subset(child)
            if found is not None:
                return found
    return None


def _shrink(cov: torch.Tensor, gamma: float) -> torch.Tensor:
    eye = torch.eye(cov.shape[-1], dtype=cov.dtype)
    return cov + gamma * cov.diagonal().mean() * eye


def clean_experience_dataset(experience, eval_transform=EVAL_TRANSFORM, tag: str = "AdaptThenSLDA"):
    """Dati del task corrente senza augmentation (stesse immagini del training)."""
    subset = _find_subset(experience.dataset)
    if subset is None or eval_transform is None or not hasattr(subset.dataset, "transform"):
        print(f"[{tag}] ATTENZIONE: dataset senza augmentation non trovato, uso quello di training")
        return experience.dataset
    indices = experience.origin_stream.benchmark.train_exps_patterns_assignment[
        experience.current_experience
    ]
    base = copy.copy(subset.dataset)  # copia superficiale: cambia solo la transform
    base.transform = eval_transform
    mapping = getattr(experience.origin_stream.benchmark, "class_mapping", None) or list(range(100))
    clean = RemappedSubset(base, [subset.indices[i] for i in indices], mapping)
    expected = set(int(c) for c in experience.classes_in_this_experience)
    found = set(clean.targets)
    if found != expected:
        raise RuntimeError(f"classi del dataset pulito {sorted(found)} != {sorted(expected)}")
    return clean


def save_head(classifier: nn.Module) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in classifier.named_parameters()}


@torch.no_grad()
def restore_head(classifier: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Ripristino in place: i parametri restano gli stessi oggetti visti dall'ottimizzatore."""
    for name, param in classifier.named_parameters():
        param.copy_(state[name])


def fit_linear_drift(old: torch.Tensor, new: torch.Tensor, ridge: float):
    """Mappa affine  new ≈ old·W + b  con ridge verso l'identità (ridge relativo alla
    varianza media delle feature). Restituisce anche due diagnostiche:
    drift = ‖new − old‖ / ‖old‖,  residuo = ‖old·W + b − new‖ / ‖new − old‖."""
    mean_old, mean_new = old.mean(0), new.mean(0)
    x, y = old - mean_old, new - mean_new
    gram = x.T @ x
    eye = torch.eye(gram.shape[0], dtype=gram.dtype)
    lam = ridge * gram.diagonal().mean()
    weight = torch.linalg.solve(gram + lam * eye, x.T @ y + lam * eye)
    bias = mean_new - mean_old @ weight
    moved = (new - old).norm()
    drift = float(moved / old.norm().clamp_min(1e-12))
    residual = float((old @ weight + bias - new).norm() / moved.clamp_min(1e-12))
    return weight, bias, drift, residual


class StreamingLDA:
    """Medie per classe + scatter within-class condivisa, e scrittura della testa LDA."""

    def __init__(self):
        self.means: dict[int, torch.Tensor] = {}  # classe -> media (float64, cpu)
        self.counts: dict[int, int] = {}
        self.scatter: torch.Tensor | None = None  # somma delle scatter within-class

    def reset(self) -> None:
        self.means.clear()
        self.counts.clear()
        self.scatter = None

    def update(self, x: torch.Tensor, y: torch.Tensor) -> None:
        x = x.double().cpu()
        y = y.cpu()
        if self.scatter is None:
            self.scatter = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64)
        for c in y.unique().tolist():
            xc = x[y == c]
            mu = xc.mean(0)
            centered = xc - mu
            self.scatter += centered.T @ centered
            self.means[c] = mu
            self.counts[c] = xc.shape[0]

    def transport(self, weight: torch.Tensor, bias: torch.Tensor) -> None:
        """Porta le statistiche nel nuovo spazio delle feature:  f_new = f_old·W + b."""
        for c in self.means:
            self.means[c] = self.means[c] @ weight + bias
        if self.scatter is not None:
            self.scatter = weight.T @ self.scatter @ weight

    @torch.no_grad()
    def write(self, classifier: nn.Module, shrinkage: float, unseen_bias: float = -1e4) -> int:
        """Riscrive il classificatore come LDA; restituisce il numero di campioni usati."""
        classes = sorted(self.means)
        n_total = sum(self.counts.values())
        cov = self.scatter / max(n_total - len(classes), 1)
        mu = torch.stack([self.means[c] for c in classes])  # [C, D]
        weights = torch.linalg.solve(_shrink(cov, shrinkage), mu.T).T  # Λ μ_c (Λ simmetrica)
        bias = -0.5 * (weights * mu).sum(1)

        idx = torch.tensor(classes, device=classifier.weight.device)
        classifier.weight.data.zero_()
        classifier.bias.data.fill_(unseen_bias)
        classifier.weight.data[idx] = weights.to(classifier.weight)
        classifier.bias.data[idx] = bias.to(classifier.bias)
        return n_total


def pool_block(output: torch.Tensor) -> torch.Tensor:
    """Uscita di un blocco (B, C, H, W) -> (B, C) con global average pooling."""
    return output.float().mean(dim=(2, 3))


class RanPACHead(nn.Module):
    """Testa RanPAC: logits = ReLU(z·W_rp)·W_o + bias  (proj=None: logits = z·W_o + bias).

    z = x (input di fc, 1024) oppure, con ``blocks``, la concatenazione
    [pool(feature[b]) per b in blocks, x] riscalata da ``feat_scale``: le uscite dei blocchi
    vengono lette con forward hook sul modello (registrati qui, quindi la testa funziona da
    sola in valutazione).
    """

    def __init__(self, base: nn.Linear, proj: torch.Tensor | None, readout: torch.Tensor,
                 model: nn.Module | None = None, blocks: tuple[int, ...] = (),
                 feat_scale: torch.Tensor | None = None):
        super().__init__()
        # i parametri originali restano (inutilizzati, congelati): l'ottimizzatore di
        # Avalanche non si ritrova con una lista vuota
        self.weight = base.weight
        self.bias = base.bias
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.blocks = tuple(blocks)
        self.register_buffer("proj", proj)
        self.register_buffer("readout", readout)
        self.register_buffer("feat_scale", feat_scale)
        self._cap: dict[int, torch.Tensor] = {}
        if self.blocks:
            for b in self.blocks:  # hook = metodo legato: sopravvive a deepcopy del modello
                model.feature[b].register_forward_hook(functools.partial(self._capture, b))

    def _capture(self, block: int, _module, _inputs, output) -> None:
        self._cap[block] = pool_block(output)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.blocks:
            x = torch.cat([self._cap[b] for b in self.blocks] + [x.float()], dim=1) * self.feat_scale
        h = x if self.proj is None else torch.relu(x @ self.proj)
        return h @ self.readout + self.bias


def tukey(x: torch.Tensor, beta: float) -> torch.Tensor:
    """Trasformazione di Tukey con segno: sign(x)·|x|^beta (beta = 1: identità)."""
    return x if beta == 1 else torch.sign(x) * x.abs().pow(beta)


def fecam_covariance(x: torch.Tensor, shrink: float, norm_cov: bool, shrink_off: float = 0.0,
                     eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """Media e covarianza piena regolarizzata (prima dell'inversione) di una classe."""
    mu = x.mean(0)
    centered = x - mu
    dim = x.shape[1]
    sigma = centered.T @ centered / max(x.shape[0] - 1, 1)
    if shrink > 0 or shrink_off > 0:
        eye = torch.eye(dim, dtype=sigma.dtype, device=sigma.device)
        v1 = sigma.diagonal().mean()
        v2 = (sigma.sum() - sigma.diagonal().sum()) / (dim * (dim - 1))
        sigma = sigma + shrink * v1 * eye + shrink_off * v2 * (1 - eye)
    if norm_cov:
        sd = sigma.diagonal().clamp_min(eps).sqrt()
        sigma = sigma / (sd[:, None] * sd[None, :])
    return mu, sigma


def fecam_stats(x: torch.Tensor, cov: str, shrink: float, norm_cov: bool, shrink_off: float = 0.0,
                eps: float = 1e-8):
    """Media e precisione (inversa della covarianza regolarizzata) di una classe, in float64."""
    if cov == "diag":
        mu = x.mean(0)
        var = (x - mu).pow(2).sum(0) / max(x.shape[0] - 1, 1)
        var = var + shrink * var.mean()
        if norm_cov:  # matrice di correlazione diagonale = identità: distanza euclidea
            var = torch.ones_like(var)
        return mu, 1.0 / var.clamp_min(eps)
    mu, sigma = fecam_covariance(x, shrink, norm_cov, shrink_off, eps)
    try:
        precision = torch.cholesky_inverse(torch.linalg.cholesky(sigma))
    except RuntimeError:  # non definita positiva per errori numerici
        precision = torch.linalg.pinv(sigma, hermitian=True)
    return mu, precision


def fecam_distances(z: torch.Tensor, means: torch.Tensor, precision: torch.Tensor) -> torch.Tensor:
    """Distanze di Mahalanobis [B, C] (precision [C, D, D] oppure [C, D] per il caso diagonale)."""
    diff = z[:, None, :] - means[None]
    if precision.ndim == 3:
        return torch.einsum("bsd,sde,bse->bs", diff, precision, diff)
    return (diff.pow(2) * precision[None]).sum(-1)


FECAM_SHRINK_GRID = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)


def select_fecam_shrink(z: torch.Tensor, labels: torch.Tensor, cov: str, norm_cov: bool | None,
                        shrink_off: float, val_fraction: float = 0.2, seed: int = 0) -> tuple[float, bool]:
    """Sceglie gamma1 (e la normalizzazione, se None) sul primo task: statistiche sull'80% di ogni
    classe, minima cross-entropy dei logit -d/2 sul resto (l'accuratezza è solo stampata)."""
    gen = torch.Generator().manual_seed(seed)
    classes = labels.unique().tolist()
    tr_idx, val_idx = [], []
    for c in classes:
        idx = (labels == c).nonzero().squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=gen)]
        n_val = max(int(val_fraction * len(idx)), 1)
        val_idx.append(idx[:n_val])
        tr_idx.append(idx[n_val:])
    val_idx = torch.cat(val_idx)
    target = torch.tensor([classes.index(int(c)) for c in labels[val_idx]])
    best, best_loss = (None, None), float("inf")
    for norm in ([norm_cov] if norm_cov is not None else [True, False]):
        for shrink in FECAM_SHRINK_GRID:
            stats = [fecam_stats(z[idx], cov, shrink, norm, shrink_off) for idx in tr_idx]
            means = torch.stack([m for m, _ in stats])
            precision = torch.stack([p for _, p in stats])
            dist = fecam_distances(z[val_idx], means, precision)
            acc = float((dist.argmin(1) == target).double().mean())
            loss = float(F.cross_entropy(-0.5 * dist, target))
            print(f"[AdaptThenSLDA/FeCAM]   shrink={shrink:g} norm_cov={norm}  hold-out: CE {loss:.4f}, accuratezza {acc:.4f}")
            if loss < best_loss:
                best, best_loss = (shrink, norm), loss
    print(f"[AdaptThenSLDA/FeCAM] scelti sul primo task: shrink={best[0]:g}, norm_cov={best[1]}")
    return best


def lowrank_whitening(sigmas: list[torch.Tensor]) -> torch.Tensor:
    """S = A^(-1/2), con A la media delle covarianze date (float64)."""
    values, vectors = torch.linalg.eigh(torch.stack(sigmas).mean(0))
    return (vectors * values.clamp_min(1e-12).rsqrt()) @ vectors.T


def lowrank_correction(sigma: torch.Tensor, whiten: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gli r autovettori di S Σ S - I con autovalore positivo più grande e i coefficienti m/(1+m)."""
    identity = torch.eye(sigma.shape[0], dtype=sigma.dtype, device=sigma.device)
    values, vectors = torch.linalg.eigh(whiten @ sigma @ whiten - identity)
    top = values.topk(rank).indices
    m = values[top].clamp_min(0.0)
    return vectors[:, top], m / (1 + m)


class FeCAMHead(nn.Module):
    """Testa FeCAM: logit_c = -1/2 (z - μ_c)ᵀ P_c (z - μ_c) + bias_c,  z = Tukey(x).

    Con cov="lowrank" ``means`` contiene le medie sbiancate S μ_c e la distanza è calcolata nello
    spazio sbiancato u = S z (vedi la docstring del modulo).
    """

    def __init__(self, base: nn.Linear, dim: int, cov: str = "full", tukey_beta: float = 0.5, rank: int = 32):
        super().__init__()
        self.weight = base.weight  # inutilizzati, come in RanPACHead
        self.bias = base.bias
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.cov = cov
        self.tukey_beta = tukey_beta
        n = base.out_features
        self.register_buffer("means", torch.zeros(n, dim))
        if cov == "lowrank":
            self.register_buffer("whiten", torch.zeros(dim, dim))
            self.register_buffer("basis", torch.zeros(n, dim, rank))
            self.register_buffer("coef", torch.zeros(n, rank))
        else:
            self.register_buffer("precision", torch.zeros(n, dim, dim) if cov == "full" else torch.zeros(n, dim))
        self.register_buffer("seen", torch.zeros(n, dtype=torch.bool))

    def _lowrank_distances(self, z: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        u = z @ self.whiten
        means, basis, coef = self.means[idx], self.basis[idx], self.coef[idx]
        base = u.pow(2).sum(1, keepdim=True) - 2 * u @ means.T + means.pow(2).sum(1)[None]
        proj = torch.einsum("bd,cdr->bcr", u, basis) - torch.einsum("cd,cdr->cr", means, basis)[None]
        return base - (proj.pow(2) * coef[None]).sum(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = tukey(x.float(), self.tukey_beta)
        out = self.bias.expand(z.shape[0], -1).clone()
        idx = self.seen.nonzero().squeeze(1)
        if idx.numel():
            if self.cov == "lowrank":
                dist = self._lowrank_distances(z, idx)
            else:
                dist = fecam_distances(z, self.means[idx], self.precision[idx])
            out[:, idx] = out[:, idx] - 0.5 * dist
        return out


class StreamingRidge:
    """Regressione ridge in streaming su feature (random-)proiettate: statistiche G e C."""

    GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)  # r in lambda = r * mean(diag G)

    def __init__(self, in_dim: int, num_classes: int, rp_dim: int = 10000, seed: int = 0,
                 device="cpu", batch_size: int = 256, ridge_relative: bool = True):
        self.num_classes = num_classes
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.ridge_relative = ridge_relative
        if rp_dim > 0:
            gen = torch.Generator().manual_seed(seed)
            self.proj = torch.randn(in_dim, rp_dim, generator=gen).to(self.device)
        else:
            self.proj = None
        dim = rp_dim if rp_dim > 0 else in_dim
        self.gram = torch.zeros(dim, dim, dtype=torch.float64)
        self.cross = torch.zeros(dim, num_classes, dtype=torch.float64)
        self.seen: set[int] = set()
        self.ridge: float | None = None  # r scelto/fissato
        self.lam_abs: float | None = None

    def _expand(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float().to(self.device)
        return x if self.proj is None else torch.relu(x @ self.proj)

    @torch.no_grad()
    def _accumulate(self, features: torch.Tensor, labels: torch.Tensor):
        dim = self.gram.shape[0]
        g = torch.zeros(dim, dim, device=self.device)
        c = torch.zeros(dim, self.num_classes, device=self.device)
        for i in range(0, features.shape[0], self.batch_size):
            h = self._expand(features[i:i + self.batch_size])
            y = F.one_hot(labels[i:i + self.batch_size].to(self.device), self.num_classes).float()
            g += h.T @ h
            c += h.T @ y
        return g.double().cpu(), c.double().cpu()

    @staticmethod
    def _solve(gram: torch.Tensor, cross: torch.Tensor, lam: float) -> torch.Tensor:
        a = gram + lam * torch.eye(gram.shape[0], dtype=gram.dtype)
        try:
            return torch.cholesky_solve(cross, torch.linalg.cholesky(a))
        except RuntimeError:  # non definita positiva per errori numerici: fallback generico
            return torch.linalg.solve(a, cross)

    @torch.no_grad()
    def select_ridge(self, features: torch.Tensor, labels: torch.Tensor,
                     val_fraction: float = 0.2, seed: int = 0) -> float:
        """Sceglie r sul primo task: fit su (1-val) dei dati, MSE sui target one-hot del resto."""
        perm = torch.randperm(features.shape[0], generator=torch.Generator().manual_seed(seed))
        n_val = max(int(val_fraction * len(perm)), 1)
        val, tr = perm[:n_val], perm[n_val:]
        gram, cross = self._accumulate(features[tr], labels[tr])
        h_val = self._expand(features[val]).double().cpu()
        y_val = F.one_hot(labels[val], self.num_classes).double()
        base = float(gram.diagonal().mean())
        best, best_mse = None, float("inf")
        for r in self.GRID:
            mse = float(((h_val @ self._solve(gram, cross, r * base) - y_val) ** 2).mean())
            print(f"[AdaptThenSLDA/RanPAC]   r={r:g}  MSE hold-out = {mse:.6f}")
            if mse < best_mse:
                best, best_mse = r, mse
        print(f"[AdaptThenSLDA/RanPAC] r scelto sul primo task: {best:g}")
        return best

    def update(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        gram, cross = self._accumulate(features, labels)
        self.gram += gram
        self.cross += cross
        self.seen |= set(int(c) for c in labels.unique().tolist())

    @torch.no_grad()
    def write(self, head: RanPACHead, unseen_bias: float = -1e4) -> int:
        base = float(self.gram.diagonal().mean())
        if self.lam_abs is None:
            self.lam_abs = self.ridge * base
        lam = self.ridge * base if self.ridge_relative else self.lam_abs
        readout = self._solve(self.gram, self.cross, lam)
        head.readout.copy_(readout.to(head.readout))
        head.bias.fill_(unseen_bias)
        head.bias[torch.tensor(sorted(self.seen), device=head.bias.device)] = 0.0
        return len(self.seen)


class AdaptThenSLDAPlugin(SupervisedPlugin):
    def __init__(
        self,
        adapt_tasks: int = 1,
        shrinkage: float = 1e-2,
        classifier_name: str = "fc",
        eval_transform=EVAL_TRANSFORM,
        batch_size: int = 256,
        num_workers: int = 0,
        unseen_bias: float = -1e4,
        drift_compensation: str = "none",
        drift_ridge: float = 1e-2,
        head: str = "slda",
        rp_dim: int = 10000,
        ridge: float | None = None,
        ridge_relative: bool = True,
        rp_seed: int = 0,
        feature_blocks: tuple[int, ...] = (),
        fecam_cov: str = "full",
        fecam_tukey: float = 0.5,
        fecam_shrink: float | None = None,
        fecam_shrink_off: float = 0.0,
        fecam_norm_cov: bool | None = True,
        fecam_rank: int = 32,
        flip_tta: bool = False,
    ):
        super().__init__()
        if head not in ("slda", "ranpac", "fecam"):
            raise ValueError("head deve essere 'slda', 'ranpac' oppure 'fecam'")
        if head in ("ranpac", "fecam") and adapt_tasks > 1:
            raise ValueError(f"head='{head}' richiede adapt_tasks <= 1 (statistiche non trasportabili)")
        if fecam_cov not in ("full", "diag", "lowrank"):
            raise ValueError("fecam_cov deve essere 'full', 'diag' oppure 'lowrank'")
        if flip_tta and head != "fecam":
            raise ValueError("flip_tta è supportato solo con head='fecam'")
        self.fecam_rank = fecam_rank
        self.flip_tta = flip_tta
        self._tta_busy = False  # True durante l'estrazione delle feature e dentro l'hook
        self.fecam_cov = fecam_cov
        self.fecam_tukey = fecam_tukey
        self.fecam_shrink = fecam_shrink
        self.fecam_shrink_off = fecam_shrink_off
        self.fecam_norm_cov = fecam_norm_cov
        if adapt_tasks < 0:
            raise ValueError("adapt_tasks deve essere >= 0")
        if feature_blocks and head != "ranpac":
            raise ValueError("feature_blocks è supportato solo con head='ranpac'")
        if drift_compensation not in ("none", "linear"):
            raise ValueError("drift_compensation deve essere 'none' oppure 'linear'")
        if adapt_tasks > 1 and drift_compensation == "none":
            print("[AdaptThenSLDA] ATTENZIONE: adapt_tasks > 1 senza compensazione del drift, "
                  "le statistiche delle classi vecchie restano quelle del vecchio backbone")
        self.adapt_tasks = adapt_tasks
        self.shrinkage = shrinkage
        self.classifier_name = classifier_name
        self.eval_transform = eval_transform
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.unseen_bias = unseen_bias
        self.drift_compensation = drift_compensation
        self.drift_ridge = drift_ridge
        self.head = head
        self.rp_dim = rp_dim
        self.ridge = ridge
        self.ridge_relative = ridge_relative
        self.rp_seed = rp_seed
        self.feature_blocks = tuple(feature_blocks)
        self.feat_scale: torch.Tensor | None = None  # scala per coordinata, fissata al task 1
        self.readout: StreamingRidge | None = None
        self._part_dims: list[int] = []

        self.frozen = False
        self.lda = StreamingLDA()
        self.drift_log: list[dict[str, float]] = []  # una voce per task compensato
        self._train_head: dict[str, torch.Tensor] | None = None
        self._old_features: torch.Tensor | None = None

    # ------------------------------------------------------------------ hooks
    def before_training_exp(self, strategy, **kwargs):
        self._old_features = None
        if strategy.experience.current_experience >= self.adapt_tasks:
            self._freeze(strategy.model)
            strategy.train_epochs = 0  # nessun training a gradiente: solo statistiche
            return
        if self._train_head is not None:  # fc torna la testa allenata, non quella LDA
            restore_head(getattr(strategy.model, self.classifier_name), self._train_head)
        if self.drift_compensation != "none" and self.lda.means:
            # feature dei dati del task corrente con il backbone PRIMA del training
            self._old_features, _ = self._extract(strategy, self._clean_dataset(strategy.experience))

    def after_training_exp(self, strategy, **kwargs):
        task = strategy.experience.current_experience
        classifier = getattr(strategy.model, self.classifier_name)
        if task < self.adapt_tasks:
            self._train_head = save_head(classifier)
        if task + 1 >= self.adapt_tasks:
            self._freeze(strategy.model)  # dopo l'ultimo task di adattamento il backbone è definitivo
        dataset = self._clean_dataset(strategy.experience)
        features, labels = self._extract(strategy, dataset)
        if self._old_features is not None:
            weight, bias, drift, residual = fit_linear_drift(self._old_features, features, self.drift_ridge)
            self.lda.transport(weight, bias)
            self.drift_log.append({"task": task + 1, "drift": drift, "residual": residual})
            print(f"[AdaptThenSLDA] drift delle feature {drift * 100:.1f}%, residuo dopo la mappa "
                  f"lineare {residual * 100:.1f}% del drift: statistiche di {len(self.lda.means)} classi trasportate")
            self._old_features = None
        if self.head == "ranpac":
            self._update_ranpac(strategy, classifier, features, labels)
            return
        if self.head == "fecam":
            flipped = self._extract(strategy, dataset, flip=True)[0] if self.flip_tta else None
            self._update_fecam(strategy, classifier, features, labels, flipped)
            return
        self.lda.update(features, labels)
        n_total = self.lda.write(classifier, self.shrinkage, self.unseen_bias)
        print(f"[AdaptThenSLDA] testa SLDA: {len(self.lda.means)} classi, {n_total} campioni, "
              f"gamma={self.shrinkage:g}")

    def _update_ranpac(self, strategy, classifier, features, labels) -> None:
        if self.feature_blocks:
            if self.feat_scale is None:  # task 1: ogni livello a RMS unitario per coordinata
                self.feat_scale = self._block_scale(features, strategy.device)
            features = features * self.feat_scale.cpu().double()
        if self.readout is None:  # primo task: crea proiezione, sceglie r, sostituisce fc
            self.readout = StreamingRidge(
                features.shape[1], classifier.out_features, self.rp_dim, self.rp_seed,
                strategy.device, self.batch_size, self.ridge_relative)
            self.readout.ridge = self.ridge if self.ridge is not None else self.readout.select_ridge(
                features, labels, seed=self.rp_seed)
            dim = self.readout.gram.shape[0]
            head = RanPACHead(classifier, self.readout.proj,
                              torch.zeros(dim, classifier.out_features),
                              model=strategy.model, blocks=self.feature_blocks,
                              feat_scale=self.feat_scale).to(strategy.device)
            setattr(strategy.model, self.classifier_name, head)
            classifier = head
        self.readout.update(features, labels)
        n_classes = self.readout.write(classifier, self.unseen_bias)
        print(f"[AdaptThenSLDA] testa RanPAC: {n_classes} classi, rp_dim={self.rp_dim}, "
              f"r={self.readout.ridge:g}, dim feature={features.shape[1]}")

    @torch.no_grad()
    def _update_fecam(self, strategy, classifier, features, labels, flipped=None) -> None:
        if not isinstance(classifier, FeCAMHead):  # primo task: sostituisce fc
            head = FeCAMHead(classifier, features.shape[1], self.fecam_cov, self.fecam_tukey,
                             self.fecam_rank).to(strategy.device)
            setattr(strategy.model, self.classifier_name, head)
            classifier = head
            if self.flip_tta:
                strategy.model.register_forward_hook(self._flip_hook)
        z = tukey(features.double(), self.fecam_tukey)
        if self.fecam_shrink is None or self.fecam_norm_cov is None:  # primo task: scelta con hold-out
            grid_norm = self.fecam_norm_cov
            if self.fecam_shrink is not None:  # solo la normalizzazione da scegliere
                print("[AdaptThenSLDA/FeCAM] shrink fissato, scelgo solo norm_cov")
            select_cov = "full" if self.fecam_cov == "lowrank" else self.fecam_cov
            shrink, self.fecam_norm_cov = select_fecam_shrink(z, labels, select_cov, grid_norm,
                                                              self.fecam_shrink_off)
            if self.fecam_shrink is None:
                self.fecam_shrink = shrink
        if flipped is not None:  # statistiche su entrambe le viste (dopo la scelta dello shrink)
            z = torch.cat([z, tukey(flipped.double(), self.fecam_tukey)])
            labels = torch.cat([labels, labels])
        classes = labels.unique().tolist()
        if self.fecam_cov == "lowrank":
            self._update_lowrank(classifier, z, labels, classes)
        else:
            for c in classes:
                mu, precision = fecam_stats(z[labels == c], self.fecam_cov, self.fecam_shrink, self.fecam_norm_cov,
                                            self.fecam_shrink_off)
                classifier.means[c] = mu.to(classifier.means)
                classifier.precision[c] = precision.to(classifier.precision)
                classifier.seen[c] = True
        classifier.bias.data.fill_(self.unseen_bias)
        classifier.bias.data[classifier.seen] = 0.0
        print(f"[AdaptThenSLDA] testa FeCAM: {int(classifier.seen.sum())} classi, covarianza {self.fecam_cov}, "
              f"tukey={self.fecam_tukey:g}, shrink={self.fecam_shrink:g}/{self.fecam_shrink_off:g}, "
              f"norm_cov={self.fecam_norm_cov}" + (f", rango {self.fecam_rank}" if self.fecam_cov == "lowrank" else "")
              + (", flip TTA" if self.flip_tta else ""))

    def _update_lowrank(self, classifier: FeCAMHead, z: torch.Tensor, labels: torch.Tensor, classes: list[int]) -> None:
        """Comprime le classi nuove; al primo task fissa anche la matrice condivisa."""
        stats = {c: fecam_covariance(z[labels == c], self.fecam_shrink, self.fecam_norm_cov, self.fecam_shrink_off)
                 for c in classes}
        if not bool(classifier.seen.any()):
            classifier.whiten.copy_(lowrank_whitening([sigma for _, sigma in stats.values()]).to(classifier.whiten))
        whiten = classifier.whiten.double().cpu()
        for c, (mu, sigma) in stats.items():
            basis, coef = lowrank_correction(sigma, whiten, self.fecam_rank)
            classifier.means[c] = (whiten @ mu).to(classifier.means)
            classifier.basis[c] = basis.to(classifier.basis)
            classifier.coef[c] = coef.to(classifier.coef)
            classifier.seen[c] = True

    def _flip_hook(self, module: nn.Module, inputs, output):
        """In valutazione: media dei logit su immagine originale e specchiata."""
        if module.training or self._tta_busy:
            return None
        self._tta_busy = True
        try:
            flipped = module(inputs[0].flip(-1))
        finally:
            self._tta_busy = False
        return 0.5 * (output + flipped)

    def _block_scale(self, features: torch.Tensor, device) -> torch.Tensor:
        """Una scala per livello (1/RMS delle sue coordinate sul task 1), espansa per coordinata."""
        dims = self._part_dims
        scale = []
        start = 0
        for d in dims:
            rms = features[:, start:start + d].pow(2).mean().sqrt().clamp(min=1e-8)
            scale.append(torch.full((d,), 1.0 / float(rms)))
            start += d
        out = torch.cat(scale).float().to(device)
        print(f"[AdaptThenSLDA] feature multi-livello: blocchi {list(self.feature_blocks)} + fc, "
              f"dimensioni {dims}, scala RMS {[round(float(1 / sc[0]), 4) for sc in scale]}")
        return out

    # ---------------------------------------------------------------- helpers
    def _freeze(self, model: nn.Module) -> None:
        if self.frozen:
            return
        for param in model.parameters():
            param.requires_grad = False
        self.frozen = True
        print("[AdaptThenSLDA] backbone congelato: da qui in poi nessun bit cambia")

    def _clean_dataset(self, experience):
        return clean_experience_dataset(experience, self.eval_transform)

    @torch.no_grad()
    def _extract(self, strategy, dataset, flip: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Feature (input di fc, più eventuali blocchi) e etichette; con flip, delle immagini specchiate."""
        model = strategy.model
        classifier = getattr(model, self.classifier_name)
        captured: list[torch.Tensor] = []
        pooled: dict[int, torch.Tensor] = {}
        hooks = [classifier.register_forward_pre_hook(lambda _m, inputs: captured.append(inputs[0]))]
        for b in self.feature_blocks:
            hooks.append(model.feature[b].register_forward_hook(
                lambda _m, _i, out, b=b: pooled.__setitem__(b, pool_block(out))))
        was_training = model.training
        model.eval()
        self._tta_busy = True  # l'hook del flip non deve duplicare le feature catturate
        feats, labels = [], []
        try:
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
            for batch in loader:
                images = batch[0].to(strategy.device)
                model(images.flip(-1) if flip else images)
                parts = [pooled[b] for b in self.feature_blocks] + [captured.pop().float()]
                self._part_dims = [p.shape[1] for p in parts]
                feats.append(torch.cat(parts, dim=1).double().cpu())
                labels.append(torch.as_tensor(batch[1]).long().cpu())
        finally:
            for hook in hooks:
                hook.remove()
            model.train(was_training)
            self._tta_busy = False
        return torch.cat(feats), torch.cat(labels)
