"""Jobs run by cl/run_queue.py: (method file in cl/methods, constants to override).

Every parameter that defines a configuration is written explicitly, so a later edit of the
method file does not silently change a job. CORE holds the configurations of the main tables,
ABLATIONS the variants; the queue runs them in this order.
"""

ATSLDA = {
    "ADAPT_TASKS": 1, "ADAPT_FROM_BLOCK": 0, "NONBINARY_ONLY": False, "HEAD": "slda", "RP_DIM": 5000,
    "FECAM_COV": "full", "FECAM_TUKEY": 0.5, "FECAM_SHRINK": None, "FECAM_SHRINK_OFF": 0.0,
    "FECAM_NORM_COV": None, "FECAM_RANK": 32, "FLIP_TTA": False, "DRIFT": "none", "DISTILL_WEIGHT": 0.0, "EPOCHS": 40, "LEARNING_RATE": 1e-3,
}
DER = {"NONBINARY_ONLY": False, "ALPHA": 0.2, "BETA": 1.0, "HEAD_FIX": "none", "BFT_EPOCHS": 10, "BFT_LR": 1e-3}
DER_NORM = {"LOGIT_LOSS": "kl", "TEMPERATURE": 2.0, "NONBINARY_ONLY": False, "ALPHA": 1.0, "BETA": 1.0, "META": 0.0}
DER_LATENT = {
    "CUT_BLOCK": 12, "NONBINARY_ONLY": False, "ALPHA": 0.2, "BETA": 1.0, "LOGIT_BITS": 16,
    "ADAPT_TASKS": 0, "ADAPT_FROM_BLOCK": 0, "ADAPT_BOTTLENECK": "ste", "LATENT_HFLIP": False,
    "LATENT_SHIFT": 0, "LATENT_BIT_NOISE": 0.0, "LATENT_AUG_CURRENT": True,
}
ER_ACE_META = {
    "M": 12.0, "M_PROFILE": "uniform", "HEAD_FIX": "none", "BFT_EPOCHS": 10, "BFT_LR": 1e-3, "POSTHOC_HEAD": "none",
}
BLR = {"CUT_BLOCK": 12, "LATENT_BITS": 1, "WEIGHT_ALIGNING": False, "BALANCED_FT_EPOCHS": 0, "BALANCED_FT_LR": 1e-4}
ADAPTER_ENSEMBLE = {"RP_DIM": 5000, "EPOCHS": 40, "LEARNING_RATE": 1e-3, "LABEL_SMOOTHING": 0.0}

CORE = [
    ("naive", {"INITIALIZATION": "checkpoint"}),
    ("naive", {"INITIALIZATION": "random"}),
    ("replay", {"MEM_SIZE": 2000}),
    ("er_ace", {"POSTHOC_HEAD": "none"}),
    ("er_ace_meta", ER_ACE_META),
    ("er_ace_meta", {**ER_ACE_META, "M": 6.0}),
    ("der", DER),
    ("der", {**DER, "HEAD_FIX": "bft"}),
    ("ewc", {"EWC_LAMBDA": 1e5}),
    ("lwf", {"ALPHA": 1.0, "TEMPERATURE": 2.0}),
    ("metaplasticity", {"VERSION": "v3", "M": 20.0}),
    ("cwr_star", {"ADAPT_FROM_BLOCK": 12, "ZERO_MEAN": True}),
    ("freezing_head", {}),
    ("adapt_then_slda", {**ATSLDA, "NONBINARY_ONLY": True, "HEAD": "fecam"}),
    ("adapter_ensemble", {**ADAPTER_ENSEMBLE, "LABEL_SMOOTHING": 0.1}),
]

ABLATIONS = [
    ("adapt_then_slda", {**ATSLDA, "ADAPT_TASKS": 0}),
    ("adapt_then_slda", ATSLDA),
    ("adapt_then_slda", {**ATSLDA, "NONBINARY_ONLY": True}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_FROM_BLOCK": 8}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_FROM_BLOCK": 10}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_FROM_BLOCK": 12}),
    ("adapt_then_slda", {**ATSLDA, "HEAD": "ranpac", "RP_DIM": 20000, "NONBINARY_ONLY": True}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_FROM_BLOCK": 10, "HEAD": "ranpac", "RP_DIM": 5000}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_FROM_BLOCK": 10, "HEAD": "ranpac", "RP_DIM": 10000}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_FROM_BLOCK": 10, "HEAD": "ranpac", "RP_DIM": 20000}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_FROM_BLOCK": 10, "HEAD": "ranpac", "RP_DIM": 5000, "NONBINARY_ONLY": True}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_FROM_BLOCK": 10, "HEAD": "ranpac", "RP_DIM": 20000, "NONBINARY_ONLY": True}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_FROM_BLOCK": 10, "HEAD": "fecam", "NONBINARY_ONLY": True}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_FROM_BLOCK": 10, "HEAD": "fecam", "FECAM_COV": "diag", "NONBINARY_ONLY": True}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_FROM_BLOCK": 10, "HEAD": "fecam", "FECAM_SHRINK": 4.0, "NONBINARY_ONLY": True}),
    ("adapt_then_slda", {**ATSLDA, "NONBINARY_ONLY": True, "HEAD": "fecam", "FECAM_COV": "lowrank"}),
    ("adapt_then_slda", {**ATSLDA, "NONBINARY_ONLY": True, "HEAD": "fecam", "FECAM_COV": "lowrank", "FLIP_TTA": True}),
    ("adapt_then_slda", {**ATSLDA, "NONBINARY_ONLY": True, "HEAD": "fecam", "FLIP_TTA": True}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_TASKS": 2, "NONBINARY_ONLY": True, "DRIFT": "linear", "DISTILL_WEIGHT": 1.0}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_TASKS": 3, "NONBINARY_ONLY": True, "DRIFT": "linear"}),
    ("adapt_then_slda", {**ATSLDA, "ADAPT_TASKS": 3, "NONBINARY_ONLY": True, "DRIFT": "linear", "DISTILL_WEIGHT": 1.0}),
    ("adapter_ensemble", ADAPTER_ENSEMBLE),
    ("binary_latent_replay", BLR),
    ("binary_latent_replay", {**BLR, "BALANCED_FT_EPOCHS": 10}),
    ("binary_latent_replay", {**BLR, "CUT_BLOCK": 14}),
    ("binary_latent_replay", {**BLR, "CUT_BLOCK": 14, "BALANCED_FT_EPOCHS": 10}),
    ("binary_latent_replay", {**BLR, "CUT_BLOCK": 14, "WEIGHT_ALIGNING": True}),
    ("cwr_star", {"ADAPT_FROM_BLOCK": 10, "ZERO_MEAN": False}),
    ("der", {**DER, "ALPHA": 0.1, "BETA": 0.5}),
    ("der", {**DER, "BETA": 2.0}),
    ("der", {**DER, "ALPHA": 0.5}),
    ("der", {**DER, "NONBINARY_ONLY": True}),
    ("der", {**DER, "HEAD_FIX": "wa"}),
    ("der_meta", {"ALPHA": 0.2, "BETA": 1.0, "M": 3.0}),
    ("der_meta", {"ALPHA": 0.2, "BETA": 1.0, "M": 12.0}),
    ("der_norm", DER_NORM),
    ("der_norm", {**DER_NORM, "LOGIT_LOSS": "zscore"}),
    ("der_latent", DER_LATENT),
    ("der_latent", {**DER_LATENT, "ADAPT_TASKS": 1}),
    ("der_latent", {**DER_LATENT, "ADAPT_TASKS": 1, "ADAPT_FROM_BLOCK": 10}),
    ("der_latent", {**DER_LATENT, "CUT_BLOCK": 6}),
    ("der_latent", {**DER_LATENT, "CUT_BLOCK": 6, "ADAPT_TASKS": 1}),
    ("er_ace_meta", {**ER_ACE_META, "M": 3.0}),
    ("er_ace_meta", {**ER_ACE_META, "HEAD_FIX": "bft"}),
    ("er_ace_meta", {**ER_ACE_META, "M": 6.0, "M_PROFILE": "deep"}),
    ("er_ace_meta", {**ER_ACE_META, "M": 6.0, "M_PROFILE": "shallow"}),
    ("er_ace_meta", {**ER_ACE_META, "M": 6.0, "POSTHOC_HEAD": "lda"}),
    ("er_ace", {"POSTHOC_HEAD": "lda"}),
    ("ewc", {"EWC_LAMBDA": 0.4}),
    ("binary_ewc", {"MODE": "meta", "IMPORTANCE": "flip", "LAMBDA": 10.0, "MARGIN": 0.5, "DECAY": 1.0,
                    "IMPORTANCE_BATCHES": 100}),
    ("binary_lwf", {"ALPHA": 1.0, "TEMPERATURE": 2.0, "ADAPTIVE_ALPHA": True, "FEATURE_WEIGHT": 1.0,
                    "WEIGHT_ALIGNING": False}),
    ("freezing", {}),
    ("metaplasticity", {"VERSION": "v1", "M": 1.5}),
    ("metaplasticity", {"VERSION": "v4", "M": 6.0}),
]

JOBS = CORE + ABLATIONS
