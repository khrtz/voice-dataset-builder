"""Integrated loudness after ITU-R BS.1770-4 (mono), and gain to a target loudness under a peak cap.

K-weighting is designed for any sample rate from the analogue prototype that reproduces the 48 kHz coefficients
printed in BS.1770 (the same design as libebur128 and voice-finish). 400 ms blocks with 75 % overlap,
absolute gate -70 LUFS, relative gate -10 LU. Clips shorter than 400 ms use one block of their own length.
"""

from __future__ import annotations

import math

import numpy as np

ABSOLUTE_GATE_LUFS = -70.0
RELATIVE_GATE_LU = -10.0


def k_weighting(sr: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """(b, a) of the high-shelf stage and of the high-pass stage."""
    g, q, fc = 3.999843853973347, 0.7071752369554196, 1681.974450955533
    k = math.tan(math.pi * fc / sr)
    vh = 10 ** (g / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf_b = np.array([(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0])
    shelf_a = np.array([1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    q2, fc2 = 0.5003270373238773, 38.13547087602444
    k = math.tan(math.pi * fc2 / sr)
    a0 = 1 + k / q2 + k * k
    hp_b = np.array([1.0, -2.0, 1.0])
    hp_a = np.array([1.0, 2 * (k * k - 1) / a0, (1 - k / q2 + k * k) / a0])
    return (shelf_b, shelf_a), (hp_b, hp_a)


def integrated_loudness(x: np.ndarray, sr: int) -> float:
    """LUFS of a mono signal. ``-inf`` when nothing passes the gates (silence)."""
    from scipy.signal import lfilter

    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float("-inf")
    (b1, a1), (b2, a2) = k_weighting(sr)
    y = lfilter(b2, a2, lfilter(b1, a1, x))
    sub = max(1, int(round(0.1 * sr)))
    n_sub = len(y) // sub
    if n_sub == 0:
        z = float(np.mean(y * y))
        return -0.691 + 10 * math.log10(z) if z > 0 else float("-inf")
    p = (y[: n_sub * sub].reshape(n_sub, sub) ** 2).sum(axis=1)
    per = min(4, n_sub)
    c = np.concatenate([[0.0], np.cumsum(p)])
    blocks = (c[per:] - c[:-per]) / (per * sub)
    with np.errstate(divide="ignore"):
        lk = -0.691 + 10 * np.log10(blocks)
    keep = blocks[lk > ABSOLUTE_GATE_LUFS]
    if keep.size == 0:
        return float("-inf")
    gate = -0.691 + 10 * math.log10(float(keep.mean())) + RELATIVE_GATE_LU
    keep2 = keep[-0.691 + 10 * np.log10(keep) > gate]
    if keep2.size == 0:
        return float("-inf")
    return float(-0.691 + 10 * math.log10(float(keep2.mean())))


def normalize_gain_db(lufs: float, peak: float, target_lufs: float, peak_dbfs: float = -1.0) -> float:
    """Gain (dB) that brings ``lufs`` to ``target_lufs`` without the sample peak going over ``peak_dbfs``."""
    if not math.isfinite(lufs):
        return 0.0
    g = target_lufs - lufs
    if peak > 0:
        g = min(g, peak_dbfs - 20 * math.log10(peak))
    return float(g)
