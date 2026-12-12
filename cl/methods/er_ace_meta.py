"""ER-ACE con l'ottimizzatore metaplastico al posto di Adam.
python -m cl.methods.er_ace_meta

Unisce i due risultati: ER-ACE (cl/methods/er_ace.py) porta il Class-IL a ~52% ma cambia
~45% dei bit, come naive; la regola metaplastica (optimizer/adam_meta.py) riduce i flip in
modo selettivo ma da sola resta a ~25%. Qui il buffer e la loss sono quelli di ER-ACE e
cambia solo l'ottimizzatore: la domanda è se l'accuratezza di ER-ACE regge con meno flip.

Non usa le protezioni del classificatore di Metaplasticity v3/v4: congelano le righe di fc
delle classi vecchie e mascherano i logit, mentre ER-ACE deve allenarle sul buffer.

L'ottimizzatore è quello della v4 (distanza standardizzata z, norma dei filtri fissa), con m in
unità di z. I risultati vanno in cl/results/ER_ACE, con suffisso _meta_m<m>.
HEAD_FIX corregge a fine task il bias della testa verso le classi recenti (avalanche_plugin/head_bias.py):
"wa" = Weight Aligning, "bft" = fine-tuning bilanciato della sola fc sul buffer (BFT_EPOCHS, BFT_LR).
M_PROFILE distribuisce la forza del consolidamento tra i blocchi con media M (optimizer/adam_meta.py,
block_meta_scale): "uniform" = M ovunque; "deep" = da 0 sul primo blocco binario a 2M sull'ultimo
(protegge i blocchi profondi, dove il forgetting tende a concentrarsi; Ramasesh et al., ICLR 2021);
"shallow" = l'opposto, come controllo.
POSTHOC_HEAD sostituisce in valutazione la testa lineare con una calcolata sul buffer
(avalanche_plugin/posthoc_head.py): "ncm" = media più vicina, "lda" = LDA con covarianza condivisa.
Suffisso: _meta_m<m>[_deep|_shallow][_wa|_bft[_e<epoche>][_lr<lr>]][_ncm|_lda].
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from avalanche.training import ER_ACE

from avalanche_plugin.head_bias import HeadBiasPlugin
from avalanche_plugin.posthoc_head import PostHocHeadPlugin

from cl.avalanche_trainer_methods import run_method
from optimizer.adam_meta import AdamMeta, binary_weight_params, block_meta_scale

SEEDS = [42] # None = tutti (42, 2023, 3047); es. [42], poi [2023, 3047] per completare

M = 12.0  # forza del consolidamento; più basso = più plasticità (0 = ER_ACE con Adam)
M_PROFILE = "uniform"  # "uniform" | "deep" | "shallow": distribuzione di M tra i blocchi (media M)
POSTHOC_HEAD = "none"  # "none" | "ncm" | "lda": testa calcolata sul buffer, usata in valutazione
HEAD_FIX = "bft"  # "none" | "wa" (Weight Aligning) | "bft" (fine-tuning bilanciato di fc sul buffer)
BFT_EPOCHS = 10  # solo "bft"
BFT_LR = 1e-3  # solo "bft"


def build_optimizer(model, cfg):
    return AdamMeta(
        model.parameters(),
        binary_weight_params(model),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        meta=M,
        standardized=True,
        renorm=True,
        meta_scale=block_meta_scale(model, M_PROFILE),
    )


def build_strategy(common_args, cfg):
    if HEAD_FIX != "none":
        plugin = HeadBiasPlugin(HEAD_FIX, bft_epochs=BFT_EPOCHS, bft_lr=BFT_LR)
        common_args["plugins"] = [plugin] + common_args["plugins"]
    if POSTHOC_HEAD != "none":
        common_args["plugins"] = [PostHocHeadPlugin(POSTHOC_HEAD)] + common_args["plugins"]
    return ER_ACE(
        mem_size=2000,  # come Replay ed ER_ACE
        batch_size_mem=cfg.batch_size,
        **common_args,
    )


if __name__ == "__main__":
    suffix = (
        "_meta_m" + f"{M:g}".replace(".", "")
        + (f"_{M_PROFILE}" if M_PROFILE != "uniform" else "")
        + (f"_{HEAD_FIX}" if HEAD_FIX != "none" else "")
        + (f"_e{BFT_EPOCHS}" if HEAD_FIX == "bft" and BFT_EPOCHS != 10 else "")
        + (f"_lr{BFT_LR:g}" if HEAD_FIX == "bft" and BFT_LR != 1e-3 else "")
        + (f"_{POSTHOC_HEAD}" if POSTHOC_HEAD != "none" else "")
    )
    run_method("ER_ACE", build_optimizer, build_strategy, suffix=suffix, seeds=SEEDS)
