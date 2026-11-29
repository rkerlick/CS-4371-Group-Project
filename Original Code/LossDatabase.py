"""
LossDatabase -- LOCAL RECONSTRUCTION, not the authors' code.

The published Adaptive-NAD repo imports `LossDatabase` but never shipped this file.
This version is rebuilt from the paper (arXiv 2410.22967, v6), Sections 3.2-3.3,
Algorithm 2 and Proposition 1, and from how main.py calls it:

  * Two fixed-size FIFO queues of reconstruction losses: up to 5000 normal and
    5000 abnormal values; old values drop out as new ones arrive (Sec. 3.2/3.3).
  * Losses are modelled as log-normal, parameters by MLE (Sec. 3.3, Theorem 1):
        mu    = mean(ln x)
        sigma = sqrt(mean((ln x - mu)^2))
  * Thresholds are percentiles of those fits (Proposition 1):
        T1 = exp(PhiInv(p_normal)   * sigma_n + mu_n)   high percentile of NORMAL losses
        T2 = exp(PhiInv(p_abnormal) * sigma_a + mu_a)   low percentile of ABNORMAL losses

ASSUMPTIONS (the paper gives no numbers for these -- record them in the audit log):
  * p_normal = 0.95 and p_abnormal = 0.05, taken from Sec. 4.1.4's "5th and 95th
    percentiles". Change them in the constructor to test sensitivity.
  * Despite its name, find_intersections() does NOT compute a distribution
    intersection; the paper describes percentiles, so that is what it returns.
  * If the fits overlap so that T2 < T1, T2 is raised to T1 (no "uncertain" band).
"""

from collections import deque
from statistics import NormalDist
import math

_EPS = 1e-12  # log-normal needs strictly positive values


def _to_float(loss):
    # main.py passes torch tensors that still carry autograd graphs; storing
    # them would keep every graph alive and leak memory, so keep plain floats.
    return float(loss.item()) if hasattr(loss, "item") else float(loss)


def _lognormal_percentile(values, p, robust=False):
    logs = [math.log(max(v, _EPS)) for v in values]
    n = len(logs)
    if robust:
        # Step 3 (--filter robust): median/MAD instead of mean/std, harder for poison to shift.
        # 1.4826 * MAD matches std on normal data. Didn't help in our runs (see README).
        logs_sorted = sorted(logs)
        mu = _median(logs_sorted)
        sigma = 1.4826 * _median(sorted(abs(x - mu) for x in logs))  # MAD scaled to match std
    else:
        mu = sum(logs) / n
        sigma = math.sqrt(sum((x - mu) ** 2 for x in logs) / n)
    if sigma == 0:
        return math.exp(mu)
    return math.exp(NormalDist().inv_cdf(p) * sigma + mu)


def _median(sorted_vals):
    # Middle value of a sorted list.
    n = len(sorted_vals)
    mid = n // 2
    return sorted_vals[mid] if n % 2 else (sorted_vals[mid - 1] + sorted_vals[mid]) / 2


class LossDatabase:
    def __init__(self, max_size=5000, p_normal=0.95, p_abnormal=0.05, robust=False):
        self.robust = robust  # Step 3: robust (median/MAD) fits instead of mean/std
        self.max_size = max_size
        self.p_normal = p_normal
        self.p_abnormal = p_abnormal
        self.normal_losses = deque(maxlen=max_size)
        self.abnormal_losses = deque(maxlen=max_size)
        self.time_loss = []  # per-batch log of T1/T2 and losses, filled by main.py

    def add_loss(self, loss, label):
        """label 0 = normal, 1 = abnormal."""
        value = _to_float(loss)
        if label == 0:
            self.normal_losses.append(value)
        else:
            self.abnormal_losses.append(value)

    def get_threshold_normal_losses(self):
        """T1 alone: high percentile of the normal-loss log-normal fit."""
        if not self.normal_losses:
            return float("inf")  # nothing seen yet: treat everything as normal
        return _lognormal_percentile(self.normal_losses, self.p_normal, self.robust)

    def find_intersections(self):
        """Return (T1, T2). Falls back to T2 = T1 if there are no abnormal losses."""
        t1 = self.get_threshold_normal_losses()
        if not self.abnormal_losses:
            return t1, t1
        t2 = _lognormal_percentile(self.abnormal_losses, self.p_abnormal, self.robust)
        return t1, max(t2, t1)
