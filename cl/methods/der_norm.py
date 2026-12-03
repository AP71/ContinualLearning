"""DER++ con loss sui logit indipendente dalla scala.
python -m cl.methods.der_norm

Come cl/methods/der.py, ma il termine ALPHA sui logit salvati non è la MSE sui logit grezzi
(avalanche_plugin/der_norm.py):
  LOGIT_LOSS = "zscore"  MSE sui logit standardizzati per campione (media 0, std 1)
  LOGIT_LOSS = "kl"      KL con temperatura TEMPERATURE (distillazione classica, scala T^2)
  LOGIT_LOSS = "mse"     riferimento, uguale a der.py
La loss normalizzata ha un'altra grandezza della MSE grezza: ALPHA va riprovato (vedi sotto).
META > 0 usa AdamMeta (metaplasticità standardizzata, come der_meta.py), 0 = Adam.
NONBINARY_ONLY = True: i pesi binari restano fermi (zero bit flip).
Suffisso cartella (gruppo DER): _<LOGIT_LOSS>[_t<T>]_a<ALPHA>_b<BETA>[_meta_m<M>][_nb].
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from avalanche_plugin.der_norm import DERNorm
from cl.avalanche_trainer_methods import adam, run_method
from optimizer.adam_meta import AdamMeta, binary_weight_params

SEEDS = [42]  # None = tutti (42, 2023, 3047); es. [42], poi [2023, 3047] per completare

LOGIT_LOSS = "kl"  # "zscore" | "kl" | "mse"
TEMPERATURE = 2.0  # solo per "kl"
NONBINARY_ONLY = False
ALPHA = 1.0  # peso del termine sui logit salvati (con zscore/kl la scala è diversa dalla MSE grezza)
BETA = 1.0  # peso della CE con etichette sul buffer
META = 0.0  # > 0: AdamMeta con questo M (12 = valore usato in der_meta)

SUFFIX = (
    f"_{LOGIT_LOSS}"
    + (f"_t{TEMPERATURE:g}" if LOGIT_LOSS == "kl" else "")
    + f"_a{ALPHA:g}_b{BETA:g}"
    + (f"_meta_m{META:g}".replace(".", "") if META > 0 else "")
    + ("_nb" if NONBINARY_ONLY else "")
)


def build_optimizer(model, cfg):
    if NONBINARY_ONLY:
        for param in binary_weight_params(model):
            param.requires_grad = False
    if META > 0:
        return AdamMeta(
            model.parameters(),
            binary_weight_params(model),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            meta=META,
            standardized=True,
            renorm=True,
        )
    return adam(model, cfg)


def build_strategy(common_args, cfg):
    return DERNorm(
        mem_size=2000,  # come Replay ed ER_ACE
        batch_size_mem=cfg.batch_size,
        alpha=ALPHA,
        beta=BETA,
        logit_loss_kind=LOGIT_LOSS,
        temperature=TEMPERATURE,
        **common_args,
    )


if __name__ == "__main__":
    run_method("DER", build_optimizer, build_strategy, suffix=SUFFIX, seeds=SEEDS)
