"""LwF per reti binarie (avalanche_plugin/binary_lwf.py).
python -m cl.methods.binary_lwf

- teacher binario: segni + un fattore per filtro (~4 MB) invece della copia fp32 (113 MB);
  le uscite sono le stesse, cambia solo la memoria;
- ALPHA: distillazione dei logit sulle classi già viste (KL con TEMPERATURE, come Avalanche);
  ADAPTIVE_ALPHA = True: ALPHA * sqrt(classi vecchie / classi nuove), cresce con i task;
- FEATURE_WEIGHT > 0: distillazione anche delle feature (ingresso di fc);
- WEIGHT_ALIGNING: a fine task le righe di fc delle classi nuove vengono portate alla norma media
  di quelle vecchie (contro il bias verso le classi recenti).
Risultati nel gruppo LWF, suffisso _bin_kd<ALPHA>_t<T>[_adapt][_fd<W>][_wa].
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from avalanche.training import Naive

from avalanche_plugin.binary_lwf import BinaryLwFPlugin
from cl.avalanche_trainer_methods import adam, run_method

SEEDS = [42]  # None = tutti (42, 2023, 3047); es. [42], poi [2023, 3047] per completare

ALPHA = 1.0  # peso della distillazione dei logit (0 = off)
TEMPERATURE = 2.0
ADAPTIVE_ALPHA = True  # ALPHA * sqrt(classi vecchie / classi nuove)
FEATURE_WEIGHT = 1.0  # peso della distillazione delle feature (0 = off)
WEIGHT_ALIGNING = False  # riallinea le righe di fc delle classi nuove a fine task

SUFFIX = (
    f"_bin_kd{ALPHA:g}_t{TEMPERATURE:g}"
    + ("_adapt" if ADAPTIVE_ALPHA else "")
    + (f"_fd{FEATURE_WEIGHT:g}" if FEATURE_WEIGHT else "")
    + ("_wa" if WEIGHT_ALIGNING else "")
)


def build_strategy(common_args, cfg):
    plugin = BinaryLwFPlugin(
        alpha=ALPHA,
        temperature=TEMPERATURE,
        adaptive_alpha=ADAPTIVE_ALPHA,
        feature_weight=FEATURE_WEIGHT,
        weight_aligning=WEIGHT_ALIGNING,
    )
    common_args["plugins"] = [plugin] + common_args["plugins"]
    return Naive(**common_args)


if __name__ == "__main__":
    run_method("LwF", adam, build_strategy, suffix=SUFFIX, seeds=SEEDS)
