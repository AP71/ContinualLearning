"""AdaptThenSLDA: adatta il backbone sul primo task, poi lo congela e usa una testa SLDA.
python -m cl.methods.adapt_then_slda

- Task 1: addestramento normale (tutta la rete, o solo feature[ADAPT_FROM_BLOCK:] + fc).
- Dal task 2: backbone congelato, nessuna epoca di training; la testa fc viene riscritta
  come LDA con medie per classe e covarianza condivisa accumulate in streaming
  (avalanche_plugin/adapt_then_slda.py). Nessun buffer di immagini.
Riferimenti Class-IL al task 10: SLDA sul backbone ImageNet congelato 51.9%,
linear probe joint 57.6%, JOINT su tutta la rete 67.4%.

HEAD = "ranpac": al posto di SLDA, testa RanPAC (proiezione casuale fissa + ReLU, poi
regressione ridge in forma chiusa su statistiche cumulate); RP_DIM = 0 dà la sola ridge
sulle feature. Stessa proprietà di SLDA: nessun buffer, nessun training dopo il task 1.
Richiede ADAPT_TASKS <= 1. Con RP_DIM = 10000 servono ~0.8 GB di RAM per la matrice G.

HEAD = "fecam": testa FeCAM (Goswami et al., 2023), una gaussiana per classe con covarianza propria e
distanza di Mahalanobis, sulle feature trasformate con Tukey (FECAM_TUKEY). FECAM_SHRINK regola lo
shrinkage delle covarianze (con 450 campioni per classe e 1024 dimensioni è necessario; None = scelto
sul primo task con un hold-out), FECAM_SHRINK_OFF quello fuori diagonale,
FECAM_NORM_COV le porta a matrici di correlazione (None = scelta con l'hold-out), FECAM_COV = "diag" tiene solo le varianze
(0.8 MB invece di ~420 MB), FECAM_COV = "lowrank" una matrice condivisa (fissata sul task 1) più una
correzione di rango FECAM_RANK per classe (17.7 MB con rango 32). Stessa proprietà di SLDA: nessun
buffer, nessun training dopo il task 1.
FLIP_TTA = True (solo FeCAM): statistiche anche sulle immagini specchiate e logit mediati su
immagine originale e specchiata in valutazione (due passate del backbone per immagine).
NONBINARY_ONLY = True: il task 1 non tocca i pesi binari (nessun bit flip, mai); False: si allena
tutta la rete (bit flip solo nei task di adattamento).
Suffisso cartella: ..._a<task>[_from<blocco>][_ranpac<dim>|_fecam[_diag|_lowrank<r>][_tta][_tk<b>][_sh<g>][_so<g>][_norm|_nonorm]][_nb][_dlin][_kd<peso>].
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from avalanche.training import Naive

from avalanche_plugin.adapt_then_slda import AdaptThenSLDAPlugin
from avalanche_plugin.binary_latent_replay import freeze_lower_layers
from avalanche_plugin.feature_distill import FeatureDistillationPlugin
from cl import train_knobs
from cl.avalanche_trainer_methods import adam, run_method
from optimizer.adam_meta import binary_weight_params

SEEDS = [3047]  # None = tutti (42, 2023, 3047); es. [42], poi [2023, 3047] per completare

ADAPT_TASKS = 1  # 1 = adatta sul task 1; 0 = nessun adattamento (controllo: SLDA sul backbone ImageNet)
ADAPT_FROM_BLOCK = 0  # 0 = adatta tutta la rete; es. 12 = solo feature[12:] + fc
NONBINARY_ONLY = True  # True: si allenano solo parametri non binari (zero bit flip); False: tutta la rete
HEAD = "fecam"  # "slda" | "ranpac" | "fecam" (ranpac e fecam richiedono ADAPT_TASKS <= 1)
RP_DIM = 5000  # RanPAC: dimensione della proiezione casuale (0 = ridge sulle sole feature)
FECAM_COV = "full"  # FeCAM: "full" (covarianza per classe) | "diag" (solo varianze) | "lowrank"
FECAM_RANK = 32  # FeCAM lowrank: rango della correzione per classe
FLIP_TTA = False  # FeCAM: statistiche e valutazione anche sull'immagine specchiata
FECAM_TUKEY = 0.5  # FeCAM: esponente della trasformazione di Tukey (1 = nessuna)
FECAM_SHRINK = None  # FeCAM: shrinkage della diagonale gamma1 (None = scelto sul task 1 con hold-out)
FECAM_SHRINK_OFF = 0.0  # FeCAM: shrinkage fuori diagonale gamma2
FECAM_NORM_COV = None  # FeCAM: covarianze normalizzate a correlazione (True/False; None = scelta con hold-out)
DRIFT = "none"  # "none" | "linear": trasporto delle statistiche SLDA (solo con ADAPT_TASKS > 1)
DISTILL_WEIGHT = 0.0  # > 0: distillazione delle feature (solo con ADAPT_TASKS > 1)
EPOCHS = 40  # epoche del task di adattamento (i milestone dello scheduler scalano)
LEARNING_RATE = 1e-3

SUFFIX = (
    f"_a{ADAPT_TASKS}"
    + (f"_from{ADAPT_FROM_BLOCK}" if ADAPT_TASKS and ADAPT_FROM_BLOCK else "")
    + ((f"_ranpac{RP_DIM}" if RP_DIM else "_ridge") if HEAD == "ranpac" else "")
    + (("_fecam" + ("_diag" if FECAM_COV == "diag" else "")
        + (f"_lowrank{FECAM_RANK}" if FECAM_COV == "lowrank" else "")
        + ("_tta" if FLIP_TTA else "")
        + (f"_tk{FECAM_TUKEY:g}" if FECAM_TUKEY != 0.5 else "")
        + (f"_sh{FECAM_SHRINK:g}" if FECAM_SHRINK is not None else "")
        + (f"_so{FECAM_SHRINK_OFF:g}" if FECAM_SHRINK_OFF else "")
        + ({True: "_norm", False: "_nonorm"}.get(FECAM_NORM_COV, ""))) if HEAD == "fecam" else "")
    + ("_nb" if NONBINARY_ONLY else "")
    + ("_dlin" if ADAPT_TASKS > 1 and DRIFT == "linear" else "")
    + (f"_kd{DISTILL_WEIGHT:g}" if ADAPT_TASKS > 1 and DISTILL_WEIGHT else "")
    + train_knobs.suffix(EPOCHS, LEARNING_RATE)
)


def build_optimizer(model, cfg):
    if ADAPT_FROM_BLOCK:
        freeze_lower_layers(model, ADAPT_FROM_BLOCK)
    if NONBINARY_ONLY:
        for param in binary_weight_params(model):
            param.requires_grad = False
    return adam(model, cfg)


def build_strategy(common_args, cfg):
    plugin = AdaptThenSLDAPlugin(
        adapt_tasks=ADAPT_TASKS,
        head=HEAD,
        rp_dim=RP_DIM,
        fecam_cov=FECAM_COV,
        fecam_tukey=FECAM_TUKEY,
        fecam_shrink=FECAM_SHRINK,
        fecam_shrink_off=FECAM_SHRINK_OFF,
        fecam_norm_cov=FECAM_NORM_COV,
        fecam_rank=FECAM_RANK,
        flip_tta=FLIP_TTA,
        drift_compensation=DRIFT if ADAPT_TASKS > 1 else "none",
        batch_size=cfg.batch_size,
        num_workers=cfg.workers,
    )
    plugins = [plugin]
    if ADAPT_TASKS > 1 and DISTILL_WEIGHT:
        plugins.append(FeatureDistillationPlugin(DISTILL_WEIGHT))
    common_args["plugins"] = plugins + common_args["plugins"]
    return Naive(**common_args)


if __name__ == "__main__":
    run_method("AdaptThenSLDA", build_optimizer, build_strategy,
               cfg=train_knobs.make_config(EPOCHS, LEARNING_RATE), suffix=SUFFIX, seeds=SEEDS)
