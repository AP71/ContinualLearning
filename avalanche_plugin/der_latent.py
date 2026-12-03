"""DER++ con buffer di latenti binari (invece di immagini).

Unisce due idee già nel progetto:
- Binary latent replay (avalanche_plugin/binary_latent_replay.py): blocchi feature[0 .. cut-1]
  congelati, il buffer salva le attivazioni a 1 bit all'uscita di feature[cut-1], 512 B-1 KB
  invece dei 3 KB di un'immagine 32x32x3;
- DER++ (Buzzega et al., 2020): ogni elemento del buffer porta con sé anche il vettore di logit
  prodotto dal modello a fine del task in cui è entrato.

La memoria è un budget fisso (di default quello di Replay con 2000 immagini): ogni elemento
costa latente + logit (LOGIT_BITS x numero di classi), quindi con i latenti il buffer contiene
alcune volte più campioni. Dalle 2000 immagini di DER si passa a circa 5000 elementi con cut 12.

Sul replay, la loss del batch corrente (CE standard) riceve in più
    alpha * MSE(logit attuali, logit salvati) + beta * CE(logit attuali, etichetta vera)
calcolati con la sola parte alta della rete (feature[cut ..] + pool + fc), l'unica addestrabile.
I logit di un elemento vengono salvati una volta, a fine del task in cui è entrato, e non si
aggiornano. Il buffer è bilanciato per classe come in BinaryLatentReplayPlugin.

Dalla classe base arrivano anche (vedi la docstring di binary_latent_replay.py):
- adattamento sul task 1 (adapt_tasks=1): la rete si allena tutta sul primo task, poi si
  congela sotto il cut e si riempie il buffer; adapt_bottleneck = "ste" | "none";
- augmentation dei latenti sul batch di replay: latent_hflip, latent_shift, latent_bit_noise.
  I logit salvati restano quelli della vista originale (come in DER, dove il target viene da
  una vista e il replay ne usa altre).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from avalanche_plugin.binary_latent_replay import IMAGE_REPLAY_BYTES, BinaryLatentReplayPlugin


class DERLatentPlugin(BinaryLatentReplayPlugin):
    def __init__(
        self,
        cut_block: int = 12,
        latent_bits: int = 1,
        memory_bytes: int = IMAGE_REPLAY_BYTES,
        alpha: float = 0.2,
        beta: float = 1.0,
        logit_bits: int = 16,
        num_classes: int = 100,
        batch_size_mem: int | None = None,
        classifier_name: str = "fc",
        adapt_tasks: int = 0,
        adapt_bottleneck: str = "ste",
        latent_hflip: bool = False,
        latent_shift: int = 0,
        latent_bit_noise: float = 0.0,
        latent_aug_current: bool = True,
    ):
        super().__init__(
            cut_block=cut_block,
            latent_bits=latent_bits,
            memory_bytes=memory_bytes,
            batch_size_mem=batch_size_mem,
            classifier_name=classifier_name,
            adapt_tasks=adapt_tasks,
            adapt_bottleneck=adapt_bottleneck,
            latent_hflip=latent_hflip,
            latent_shift=latent_shift,
            latent_bit_noise=latent_bit_noise,
            latent_aug_current=latent_aug_current,
        )
        if logit_bits not in (16, 32):
            raise ValueError("logit_bits deve essere 16 o 32")
        self.alpha, self.beta, self.logit_bits = alpha, beta, logit_bits
        self.logit_dtype = torch.float16 if logit_bits == 16 else torch.float32
        self.extra_bytes_per_latent = num_classes * logit_bits // 8  # logit salvati con il latente
        self.buffer_z: torch.Tensor | None = None  # logit salvati, CPU

    # ------------------------------------------------------------------ replay loss
    def before_backward(self, strategy, *args, **kwargs):
        if self.buffer_x is None or len(self.buffer_y) == 0:
            return
        batch_mem = self.batch_size_mem or strategy.train_mb_size
        idx = torch.randint(len(self.buffer_y), (batch_mem,))
        h = self._replay_latents(idx, strategy.device)
        y = self.buffer_y[idx].to(strategy.device)
        z = self.buffer_z[idx].to(strategy.device).float()
        out = self._upper(strategy.model, h)
        strategy.loss = strategy.loss + self.alpha * F.mse_loss(out, z) + self.beta * F.cross_entropy(out, y)

    # ------------------------------------------------------------------ buffer update
    @torch.no_grad()
    def after_training_exp(self, strategy, *args, **kwargs):
        self._finish_adaptation(strategy)
        model, device = strategy.model, strategy.device
        was_training = model.training
        model.eval()
        latents, labels, logits = [], [], []
        # con 1 bit l'hook restituisce già sign(h) * scale: i logit sono quelli del latente salvato
        for batch in self._loader(strategy.experience.dataset, strategy.train_mb_size):
            h = self._lower(model, batch[0].to(device))
            latents.append(self._encode(h))
            labels.append(batch[1].cpu())
            logits.append(self._upper(model, h).to(self.logit_dtype).cpu())
        if was_training:
            model.train()
        new_x, new_y, new_z = torch.cat(latents), torch.cat(labels), torch.cat(logits)
        self._seen_classes.update(int(c) for c in new_y.unique())

        all_x = new_x if self.buffer_x is None else torch.cat([self.buffer_x, new_x])
        all_y = new_y if self.buffer_y is None else torch.cat([self.buffer_y, new_y])
        all_z = new_z if self.buffer_z is None else torch.cat([self.buffer_z, new_z])
        quota = self.capacity // len(self._seen_classes)
        keep = []
        for c in sorted(self._seen_classes):
            c_idx = (all_y == c).nonzero(as_tuple=True)[0]
            keep.append(c_idx[torch.randperm(len(c_idx))[:quota]])
        keep = torch.cat(keep)
        self.buffer_x, self.buffer_y, self.buffer_z = all_x[keep], all_y[keep], all_z[keep]
        print(f"[DERLatent] buffer: {len(self.buffer_y)} elementi, {quota} per classe su "
              f"{len(self._seen_classes)} classi")


__all__ = ["DERLatentPlugin"]
