"""
filter.py -- Step 3 defense: check samples before they can update the model.

LowLossFilter (--filter lowloss): blocks samples whose loss is suspiciously low
(below the q-th percentile of recent losses). Disguised poison looks "too normal",
so it lands there more often than real traffic. Blocked samples get label -1 (not learned from).

The --filter robust option lives in LossDatabase.py. Results: see README.md, Step 3.
"""

from collections import deque

import numpy as np

# Allowed values for main.py's --filter option.
FILTER_MODES = ("none", "lowloss", "robust", "both", "dynamic")


class LowLossFilter:
    def __init__(self, q=10.0, max_size=5000):
        # q: block samples below this percentile. Higher = stricter.
        if not 0 < q < 100:
            raise ValueError("q must be between 0 and 100")
        self.q = q
        # Recent losses that passed T1, INCLUDING blocked ones.
        # (Leaving blocked ones out made the cutoff creep up every batch.)
        self.reference = deque(maxlen=max_size)

    def seed(self, losses):
        """Start from the clean pretraining losses."""
        self.reference.extend(float(l) for l in losses)

    def observe(self, loss):
        """Record a sample that passed T1, blocked or not."""
        self.reference.append(float(loss))

    def cutoff(self):
        """Loss below which samples are blocked (None = nothing recorded yet)."""
        if not self.reference:
            return None
        return float(np.percentile(np.fromiter(self.reference, dtype=float), self.q))

    @staticmethod
    def rejects(loss, cut):
        """True if the loss is below the cutoff ("too normal" to trust)."""
        return cut is not None and float(loss) < cut
