"""Stima della memoria che un metodo conserva tra un task e l'altro, oltre al modello (MB = 1e6 byte).

Non è una misura: è calcolata dal gruppo di cl/results e dal nome della cartella, con le dimensioni
del codice. Convenzioni:
  - immagini del buffer a 8 bit (3x32x32 = 3072 B), come IMAGE_REPLAY_BYTES in binary_latent_replay.py
    (Avalanche in RAM le tiene in float32, 4 volte tanto);
  - logit del buffer DER in fp32 (100 x 4 B), quelli di der_latent in fp16;
  - parametri e statistiche come nel codice (float32 per il modello, float64 per SLDA/RanPAC);
  - la proiezione di RanPAC (1024 x D float32) non è contata: si rigenera dal seed.
Il modello stesso (28.25M pesi a 1 bit + 157k parametri fp32) pesa 4.16 MB e non è incluso.
Il training richiede inoltre i pesi latenti fp32 e i momenti di Adam: non contati, valgono per
tutti i metodi che allenano i pesi binari.
"""
from __future__ import annotations

import re

MB = 1e6
NUM_TASKS = 10
NUM_CLASSES = 100
FEATURE_DIM = 1024  # ingresso di fc
MODEL_PARAMS = 28_410_148  # binari + reali
BINARY_PARAMS = 28_253_000  # pesi delle conv binarie (circa)
MODEL_BYTES = 4.16e6  # modello binario: pesi a 1 bit + parametri reali fp32
FC_PARAMS = 102_500
IMAGE_BYTES = 3 * 32 * 32
MEM_SIZE = 2000
BUFFER_BYTES = MEM_SIZE * IMAGE_BYTES  # 6.144 MB, anche budget dei buffer di latenti
LOGIT_BYTES = NUM_CLASSES * 4  # logit fp32 per campione (DER)
TASK_TRAIN_IMAGES = 4500  # 450 per classe x 10 classi (split di training)
ADAPTER_PARAMS = 54_000  # per task, AdapterEnsemble (approssimato)
JOINT_DATASET_BYTES = 50_000 * IMAGE_BYTES


def _ridge_bytes(dim: int) -> int:
    """Gram (dim x dim) + prodotto incrociato (dim x classi), float64."""
    return 8 * dim * dim + 8 * dim * NUM_CLASSES


def estimate(group: str, folder: str) -> tuple[float, str] | None:
    """(MB, nota) per una run sequenziale, oppure None se il metodo non è noto."""
    name = folder.lower()
    if group in ("naive", "Freezing", "Metaplasticity"):
        return 0.0, "nessuno stato oltre al modello"
    if group == "CWR":
        return FC_PARAMS * 4 / MB, "copia consolidata della testa fc (fp32)"
    if group == "LWF":
        if "_bin" in name:
            return MODEL_BYTES / MB, "teacher binario (segni a 1 bit + parametri reali)"
        return MODEL_PARAMS * 4 / MB, "copia del modello precedente (fp32)"
    if group == "EWC":
        if "_bin" in name:
            return (BINARY_PARAMS * 4 + BINARY_PARAMS / 8) / MB, "importanza dei bit (fp32) + segni salvati (1 bit)"
        return 2 * NUM_TASKS * MODEL_PARAMS * 4 / MB, "10 copie dei parametri + 10 Fisher (fp32, modalità separate)"
    if group in ("Replay", "ER_ACE"):
        return BUFFER_BYTES / MB, f"{MEM_SIZE} immagini a 8 bit"
    if group == "BLR":
        return BUFFER_BYTES / MB, "buffer di latenti a 1 bit (stesso budget di Replay)"
    if group == "DER":
        if "latent" in name:
            return BUFFER_BYTES / MB, "buffer di latenti + logit fp16 (stesso budget di Replay)"
        return (MEM_SIZE * (IMAGE_BYTES + LOGIT_BYTES)) / MB, f"{MEM_SIZE} immagini a 8 bit + logit fp32"
    if group == "AdapterEnsemble":
        match = re.search(r"_rp(\d+)", name)
        dim = int(match.group(1)) if match else 5000
        total = NUM_TASKS * _ridge_bytes(dim) + NUM_TASKS * ADAPTER_PARAMS * 4
        return total / MB, f"{NUM_TASKS} teste RanPAC (G {dim}x{dim} float64) + adapter"
    if group == "ATSLDA":
        match = re.search(r"_ranpac(\d+)", name)
        if match:
            dim = int(match.group(1))
            mb, note = _ridge_bytes(dim) / MB, f"RanPAC: G {dim}x{dim} float64 + statistiche incrociate"
        elif "_fecam" in name:
            per_class = FEATURE_DIM if "_diag" in name else FEATURE_DIM * FEATURE_DIM
            mb = NUM_CLASSES * (per_class + FEATURE_DIM) * 4 / MB
            note = f"FeCAM: media + {'varianze' if '_diag' in name else 'precisione 1024x1024'} per classe (fp32)"
        elif "_ridge" in name:
            mb, note = _ridge_bytes(FEATURE_DIM) / MB, f"ridge su feature {FEATURE_DIM}-d (float64)"
        else:
            mb = (8 * FEATURE_DIM * FEATURE_DIM + 8 * FEATURE_DIM * NUM_CLASSES) / MB
            note = f"SLDA: covarianza {FEATURE_DIM}x{FEATURE_DIM} + medie per classe (float64)"
        if "_dlin" in name:  # feature del task conservate per il trasporto lineare
            mb += TASK_TRAIN_IMAGES * FEATURE_DIM * 4 / MB
            note += "; + feature di un task per il drift"
        if "_kd" in name:  # teacher = copia del modello
            mb += MODEL_PARAMS * 4 / MB
            note += "; + teacher (copia del modello)"
        return mb, note
    return None


def estimate_reference(label: str) -> tuple[float, str] | None:
    text = label.lower()
    if "slda" in text:
        mb, note = estimate("ATSLDA", "slda")
        return mb, note
    if "joint" in text and "probe" not in text:
        return JOINT_DATASET_BYTES / MB, "intero training set (non è continual learning)"
    return None
