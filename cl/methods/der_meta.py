"""DER++ con l'ottimizzatore metaplastico al posto di Adam.
python -m cl.methods.der_meta

Come cl/methods/der.py (stesso buffer e stessa loss), cambia solo l'ottimizzatore: AdamMeta
(optimizer/adam_meta.py, versione standardizzata con norma dei filtri fissa) rende i bit
binari tanto più stabili quanto più il peso latente è cresciuto. Per DER++ puro i flip sono
~13M (circa metà dei bit); la domanda è quanta accuratezza regge con molti meno flip, come
ER_ACE meta (51.8% con 3M flip).
Suffisso cartella (gruppo DER): _a<ALPHA>_b<BETA>_meta_m<M>.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from avalanche.training import DER

from cl.avalanche_trainer_methods import run_method
from optimizer.adam_meta import AdamMeta, binary_weight_params

SEEDS = [2023]  # None = tutti (42, 2023, 3047); es. [42], poi [2023, 3047] per completare

ALPHA = 0.2  # peso della MSE sui logit salvati
BETA = 1.0  # peso della CE con etichette sul buffer
M = 3.0  # forza del consolidamento; più basso = più plasticità (0 = Adam)

SUFFIX = f"_a{ALPHA:g}_b{BETA:g}_meta_m" + f"{M:g}".replace(".", "")


def build_optimizer(model, cfg):
    return AdamMeta(
        model.parameters(),
        binary_weight_params(model),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        meta=M,
        standardized=True,
        renorm=True,
    )


def build_strategy(common_args, cfg):
    return DER(
        mem_size=2000,  # come Replay ed ER_ACE
        batch_size_mem=cfg.batch_size,
        alpha=ALPHA,
        beta=BETA,
        **common_args,
    )


if __name__ == "__main__":
    run_method("DER", build_optimizer, build_strategy, suffix=SUFFIX, seeds=SEEDS)
