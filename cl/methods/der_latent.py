"""DER++ con buffer di latenti binari + logit, a parità di memoria con Replay.
python -m cl.methods.der_latent

Come cl/methods/der.py, ma il buffer salva le attivazioni a 1 bit all'uscita di feature[CUT_BLOCK-1]
invece delle immagini (avalanche_plugin/der_latent.py). A parità di 6.1 MB (le 2000 immagini di
Replay) il buffer contiene alcune volte più elementi, ognuno con i suoi logit salvati (LOGIT_BITS
per classe). I blocchi feature[0 .. CUT_BLOCK-1] sono congelati: da subito (ADAPT_TASKS = 0, i pesi
ImageNet non si adattano mai) oppure dopo il task 1 (ADAPT_TASKS = 1, come AdaptThenSLDA).
ADAPT_TASKS = 1: sul task 1 si allena la rete da feature[ADAPT_FROM_BLOCK] in su (0 = tutta), poi si
  congela sotto il cut e si riempie il buffer. ADAPT_BOTTLENECK = "ste": il collo di bottiglia a 1 bit
  è già attivo sul task 1 (gradiente straight-through), così la parte alta impara sull'ingresso che
  vedrà dopo; "none": ingresso reale sul task 1, collo di bottiglia dal task 2.
Augmentation dei latenti sul batch di replay: LATENT_HFLIP (flip orizzontale delle mappe),
  LATENT_SHIFT (traslazione fino a k celle), LATENT_BIT_NOISE (probabilità di invertire ogni bit).
  LATENT_AUG_CURRENT = True: la stessa augmentation va anche sui latenti del batch corrente (solo in
  training). Con False solo il buffer è aumentato e l'augmentation diventa un indizio "vecchio vs
  nuovo": le classi vecchie collassano (run _hflip_bnoise0.05 del 19/11, CIL 10.8%).
NONBINARY_ONLY = True: i pesi binari non si allenano mai (zero bit flip), nemmeno sul task 1.
Suffisso cartella (gruppo DER):
  _latent_c<CUT>[_adapt[_from<B>][_noste]]_a<ALPHA>_b<BETA>[_hflip][_shift<k>][_bnoise<p>][_bufonly][_nb].
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from avalanche.training import Naive

from avalanche_plugin.binary_latent_replay import IMAGE_REPLAY_BYTES, freeze_lower_layers
from avalanche_plugin.der_latent import DERLatentPlugin
from cl.avalanche_trainer_methods import adam, run_method
from optimizer.adam_meta import binary_weight_params

SEEDS = [42]  # None = tutti (42, 2023, 3047); es. [42], poi [2023, 3047] per completare

CUT_BLOCK = 12  # 12 -> latente 512x4x4 = 1 KB; 14 -> 512 B (solo fc addestrabile); 6 -> latente più grande
NONBINARY_ONLY = False
ALPHA = 0.2  # peso della MSE sui logit salvati
BETA = 1.0  # peso della CE con etichette sul buffer
LOGIT_BITS = 16  # precisione dei logit salvati (16 o 32): conta nel budget di memoria

ADAPT_TASKS = 1  # 0 = parte bassa congelata da subito (ImageNet); 1 = adatta sul task 1, poi congela
ADAPT_FROM_BLOCK = 10  # con ADAPT_TASKS = 1: blocchi sotto questo restano ImageNet (0 = adatta tutta la rete)
ADAPT_BOTTLENECK = "ste"  # "ste" | "none": collo di bottiglia a 1 bit già attivo sul task 1?

LATENT_HFLIP = False  # flip orizzontale delle mappe latenti (p = 0.5 per campione)
LATENT_SHIFT = 0  # traslazione massima in celle (0 = off; a cut 12 le mappe sono 4x4)
LATENT_BIT_NOISE = 0.0  # probabilità di invertire ogni bit del latente (0 = off)
LATENT_AUG_CURRENT = True  # augmentation anche sul batch corrente (False = solo buffer, sconsigliato)
_AUG = LATENT_HFLIP or LATENT_SHIFT > 0 or LATENT_BIT_NOISE > 0

SUFFIX = (
    f"_latent_c{CUT_BLOCK}"
    + (("_adapt" + (f"_from{ADAPT_FROM_BLOCK}" if ADAPT_FROM_BLOCK else "")
        + ("_noste" if ADAPT_BOTTLENECK == "none" else "")) if ADAPT_TASKS else "")
    + f"_a{ALPHA:g}_b{BETA:g}"
    + ("_hflip" if LATENT_HFLIP else "")
    + (f"_shift{LATENT_SHIFT}" if LATENT_SHIFT else "")
    + (f"_bnoise{LATENT_BIT_NOISE:g}" if LATENT_BIT_NOISE else "")
    + ("_bufonly" if _AUG and not LATENT_AUG_CURRENT else "")
    + ("_nb" if NONBINARY_ONLY else "")
)


def build_optimizer(model, cfg):
    if ADAPT_TASKS:
        if ADAPT_FROM_BLOCK > CUT_BLOCK:
            raise ValueError("ADAPT_FROM_BLOCK deve essere <= CUT_BLOCK")
        if ADAPT_FROM_BLOCK:
            freeze_lower_layers(model, ADAPT_FROM_BLOCK)  # il plugin congela fino al cut dopo il task 1
    else:
        freeze_lower_layers(model, CUT_BLOCK)
    if NONBINARY_ONLY:
        for param in binary_weight_params(model):
            param.requires_grad = False
    return adam(model, cfg)


def build_strategy(common_args, cfg):
    plugin = DERLatentPlugin(
        cut_block=CUT_BLOCK,
        memory_bytes=IMAGE_REPLAY_BYTES,  # stessa memoria di Replay con 2000 immagini
        alpha=ALPHA,
        beta=BETA,
        logit_bits=LOGIT_BITS,
        adapt_tasks=ADAPT_TASKS,
        adapt_bottleneck=ADAPT_BOTTLENECK,
        latent_hflip=LATENT_HFLIP,
        latent_shift=LATENT_SHIFT,
        latent_bit_noise=LATENT_BIT_NOISE,
        latent_aug_current=LATENT_AUG_CURRENT,
    )
    common_args["plugins"] = [plugin] + common_args["plugins"]
    return Naive(**common_args)


if __name__ == "__main__":
    run_method("DER", build_optimizer, build_strategy, suffix=SUFFIX, seeds=SEEDS)
