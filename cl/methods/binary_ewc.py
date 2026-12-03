"""EWC per reti binarie (avalanche_plugin/binary_ewc.py): protegge i bit, non i pesi latenti.
python -m cl.methods.binary_ewc

MODE = "meta":  dopo ogni passo, la parte del passo che porta un peso binario verso il cambio di
                segno (rispetto al segno di fine task precedente) è moltiplicata per
                1 / (1 + LAMBDA * Omega). Come AdamMeta, ma il freno dipende dall'importanza del bit
                invece che dalla sua distanza dalla soglia.
MODE = "hinge": penalità LAMBDA * Omega * relu(MARGIN - s* z) sulla loss (z = peso standardizzato,
                s* = segno salvato): agisce solo vicino al cambio di segno e oltre.
IMPORTANCE = "flip": costo stimato dell'inversione del bit, |2 g_b w_b| (primo ordine);
             "fisher": g^2 sul peso latente (gradiente STE), come EWC.
Omega ha media 1 in ogni layer, quindi LAMBDA ha lo stesso significato in tutta la rete: va
comunque cercato (es. 1, 10, 100). DECAY < 1 dà più peso ai task recenti nell'accumulo.
Risultati nel gruppo EWC, suffisso _bin_<mode>_<importance>_l<LAMBDA>[_m<MARGIN>][_d<DECAY>].
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from avalanche.training import Naive

from avalanche_plugin.binary_ewc import BinaryEWCPlugin
from cl.avalanche_trainer_methods import adam, run_method

SEEDS = [42]  # None = tutti (42, 2023, 3047); es. [42], poi [2023, 3047] per completare

MODE = "meta"  # "meta" | "hinge"
IMPORTANCE = "flip"  # "flip" | "fisher"
LAMBDA = 10.0  # forza del consolidamento (meta: freno 1/(1+LAMBDA*Omega); hinge: peso della penalità)
MARGIN = 0.5  # solo hinge: margine dalla soglia, in unità di z (deviazioni standard del filtro)
DECAY = 1.0  # accumulo dell'importanza tra task: Omega = DECAY * Omega_vecchia + Omega_nuova
IMPORTANCE_BATCHES = 100  # batch del task usati per stimare l'importanza a fine task

SUFFIX = (
    f"_bin_{MODE}_{IMPORTANCE}_l{LAMBDA:g}"
    + (f"_m{MARGIN:g}" if MODE == "hinge" else "")
    + (f"_d{DECAY:g}" if DECAY != 1 else "")
)


def build_strategy(common_args, cfg):
    plugin = BinaryEWCPlugin(
        mode=MODE,
        importance=IMPORTANCE,
        lam=LAMBDA,
        margin=MARGIN,
        decay=DECAY,
        importance_batches=IMPORTANCE_BATCHES,
    )
    common_args["plugins"] = [plugin] + common_args["plugins"]
    return Naive(**common_args)


if __name__ == "__main__":
    run_method("EWC", adam, build_strategy, suffix=SUFFIX, seeds=SEEDS)
