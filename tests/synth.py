"""Synthetic test signals: a speech-like voiced signal with syllable envelopes, noise at a known SNR, clipping."""

from __future__ import annotations

import numpy as np


def voiced(seconds: float, sr: int, f0: float = 150.0, seed: int = 0, syllable_hz: float = 4.0,
           on: float = -0.3) -> np.ndarray:
    """Harmonic signal (f0 with vibrato, 30 harmonics with -6 dB/oct tilt) under a syllable-rate on/off envelope,
    plus short fricative-like noise bursts up to the Nyquist frequency. Peak 0.5. ``on``: the envelope is on
    while sin(2 pi syllable_hz t) > on (-0.3: 60 % of the time, -0.8: 80 %)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    f = f0 * (1 + 0.05 * np.sin(2 * np.pi * 3 * t))
    ph = 2 * np.pi * np.cumsum(f) / sr
    x = np.zeros(n)
    for k in range(1, 31):
        if k * f0 * 1.06 < sr / 2:
            x += np.sin(k * ph) / k
    env = (np.sin(2 * np.pi * syllable_hz * t) > on).astype(float)
    env = np.convolve(env, np.ones(int(0.01 * sr)) / int(0.01 * sr), mode="same")
    x = x * env
    fric = rng.standard_normal(n) * ((np.sin(2 * np.pi * 1.3 * t) > 0.8).astype(float)) * 0.3
    x = x + np.diff(fric, prepend=0.0)
    return (0.5 * x / np.max(np.abs(x))).astype(np.float32)


def add_noise(x: np.ndarray, snr_db: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = rng.standard_normal(len(x))
    ps = float(np.mean(x.astype(np.float64) ** 2))
    n *= np.sqrt(ps / (10 ** (snr_db / 10)) / np.mean(n ** 2))
    return (x + n).astype(np.float32)


def brickwall(x: np.ndarray, sr: int, cutoff: float) -> np.ndarray:
    """A steep linear-phase low-pass at ``cutoff`` Hz (like an MP3 encoder's or a resampler's)."""
    from scipy.signal import filtfilt, firwin

    h = firwin(1023, cutoff, fs=sr, window=("kaiser", 12.0))
    return filtfilt(h, [1.0], x).astype(np.float32)
