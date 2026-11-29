"""
poison.py -- controlled data poisoning for the Adaptive NAD online-training stream.

Threat model (our extension, not part of the paper):
  The attacker can't touch pretraining or the test set. They can only send traffic during
  the adaptation phase (train_loader), which Adaptive NAD pseudo-labels itself and then
  learns from. The attacker's goal is to get attack traffic labeled "normal" (pseudo-label 0),
  so that the thresholds and the Random Forest learn that attacks look normal.

How a poisoned sample is built:
  poison = alpha * attack_window + (1 - alpha) * normal_window
  - attack_window: a real Tor (label 1) window drawn from the adaptation data
  - normal_window: a random Non-Tor (label 0) window from the same batch
  - alpha = 1.0 -> raw attack traffic injected as-is
  - alpha < 1.0 -> attack disguised to look more like normal traffic (lower reconstruction loss)
  The poisoned sample keeps its TRUE label 1, since it's attack-derived traffic.

Each batch, `rate` x batch_size Non-Tor windows are replaced by poisoned ones, so batch sizes
stay the same. A boolean mask marks which samples are poison, so main.py can measure how many
of them the pseudo-labeler accepted as normal.
"""

import torch


class PoisonedStream:
    def __init__(self, loader, rate=0.1, alpha=1.0, seed=0):
        if not 0.0 <= rate <= 1.0:
            raise ValueError("rate must be in [0, 1]")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.loader = loader
        self.rate = rate
        self.alpha = alpha
        self.seed = seed

        # Attacker's pool of real attack windows: every Tor window in the adaptation data.
        pool = [data[labels == 1] for data, labels in loader]
        self.attack_pool = torch.cat(pool) if pool else torch.empty(0)
        if self.rate > 0 and len(self.attack_pool) == 0:
            raise ValueError("no attack (label 1) windows available to poison with")

    def __len__(self):
        return len(self.loader)

    @property
    def dataset(self):
        # main.py divides by len(train_loader.dataset); same size, since poison replaces samples
        return self.loader.dataset

    def __iter__(self):
        # Same seed -> same poison positions and samples on every run (reproducible).
        g = torch.Generator().manual_seed(self.seed)
        for data, labels in self.loader:
            data = data.clone()
            labels = labels.clone()
            mask = torch.zeros(len(data), dtype=torch.bool)

            normal_idx = torch.nonzero(labels == 0).flatten()
            n_poison = min(int(round(self.rate * len(data))), len(normal_idx))
            if n_poison > 0:
                # Which normal slots get overwritten.
                slots = normal_idx[torch.randperm(len(normal_idx), generator=g)[:n_poison]]
                # Which attack windows and which normal partners are blended.
                atk = self.attack_pool[torch.randint(len(self.attack_pool), (n_poison,), generator=g)]
                partners = data[normal_idx[torch.randint(len(normal_idx), (n_poison,), generator=g)]]

                data[slots] = self.alpha * atk + (1.0 - self.alpha) * partners
                labels[slots] = 1
                mask[slots] = True

            yield data, labels, mask
