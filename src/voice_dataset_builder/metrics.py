"""Per-utterance signal measurements. numpy/scipy only, no model.

=====================  ==================================================================================
``duration``           seconds
``snr_db``             estimated signal-to-noise ratio (:func:`estimate_snr`)
``clip_ratio``         share of samples in flat runs at the peak (:func:`clip_ratio`)
``bandwidth_hz``       highest frequency with real content (:func:`effective_bandwidth`)
``silence_ratio``      share of 20 ms frames more than 40 dB under the loudest frame
``loudness_lufs``      BS.1770 integrated loudness
``peak_dbfs``          sample peak
=====================  ==================================================================================
"""

from __future__ import annotations

import math

import numpy as np

from .loudness import integrated_loudness

SNR_CAP_DB = 80.0
"""Reported SNR is clipped to this (digital silence between words gives an unbounded ratio)."""
_EXP_P10 = -math.log(0.9)
"""10th percentile of an exponential distribution with mean 1: the periodogram of stationary noise in one bin."""


def _frames_power(x: np.ndarray, sr: int, win_s: float = 0.032) -> tuple[np.ndarray, np.ndarray]:
    n = 1 << max(6, int(math.ceil(math.log2(win_s * sr))))
    hop = n // 2
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    k = 1 + (len(x) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(k)[:, None]
    w = np.hanning(n)
    spec = np.fft.rfft(x[idx] * w, axis=1)
    p = (spec.real ** 2 + spec.imag ** 2) / (w ** 2).sum()
    return p, np.fft.rfftfreq(n, 1.0 / sr)


def estimate_snr(x: np.ndarray, sr: int, fmin: float = 60.0, percentile: float = 10.0) -> float:
    """SNR in dB, from the clip alone.

    Per frequency bin, the noise power is the ``percentile``-th lowest frame power (32 ms frames, half overlap)
    divided by the same percentile of an exponential distribution (what a periodogram of stationary noise follows),
    so it is unbiased for stationary noise. Speech is sparse in time-frequency, so most bins have quiet frames even
    inside an utterance. Signal power is the mean power minus the noise. Bins below ``fmin`` are ignored.

    Works for stationary noise (hiss, hum, fans, steady background music). Short bursts of noise and reverberation
    are not measured. Capped at :data:`SNR_CAP_DB`.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or not np.any(x):
        return float("nan")
    p, f = _frames_power(x, sr)
    band = f >= fmin
    p = p[:, band]
    if p.shape[0] < 4:
        return float("nan")
    noise = np.percentile(p, percentile, axis=0) / (-math.log(1 - percentile / 100.0))
    total = p.mean(axis=0)
    sig = np.clip(total - noise, 0.0, None).sum()
    nz = noise.sum()
    if nz <= 0:
        return SNR_CAP_DB
    if sig <= 0:
        return -SNR_CAP_DB
    return float(np.clip(10 * math.log10(sig / nz), -SNR_CAP_DB, SNR_CAP_DB))


def clip_ratio(x: np.ndarray, sr: int, min_peak: float = 0.25, rel_level: float = 0.9999,
               min_run: int | None = None) -> float:
    """Share of samples that sit in flat runs at the clip's peak level.

    A sample counts when ``|x| >= rel_level * peak`` and it belongs to a run of at least ``min_run`` such samples
    of the same sign (default ``max(3, sr // 8000)``: a 100 Hz sine at 48 kHz stays within 0.01 % of its peak for
    about 2 samples, a clipped one for dozens). Catches digital clipping also after the level was lowered again.
    Clips whose peak is under ``min_peak`` are reported as 0 (at low levels 16-bit quantisation makes equal
    neighbours common). Clipping smeared by lossy coding or resampling is not flat and is not measured.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return 0.0
    peak = float(np.max(np.abs(x)))
    if peak < min_peak:
        return 0.0
    run = min_run if min_run is not None else max(3, sr // 8000)
    hi = np.abs(x) >= rel_level * peak
    sign = np.sign(x)
    idx = np.flatnonzero(hi)
    if idx.size == 0:
        return 0.0
    breaks = np.flatnonzero((np.diff(idx) != 1) | (np.diff(sign[idx]) != 0)) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [idx.size]])
    lengths = ends - starts
    return int(lengths[lengths >= run].sum()) / x.size


def effective_bandwidth(x: np.ndarray, sr: int, cliff_db: float = 30.0, smooth_hz: float = 100.0) -> float:
    """Frequency (Hz) of a steep cut-off in the long-term spectrum, or the Nyquist frequency when there is none.

    MP3 and AAC encoders at low bit rates, telephone lines and resampling from 8/16/22.05 kHz leave a cliff: the
    level falls by tens of dB within a few hundred Hz and stays down up to the Nyquist frequency. Natural speech
    and microphone noise roll off gradually. The long-term spectrum (Welch, ~43 ms segments, smoothed over
    ``smooth_hz``) is scanned for the frequency where the mean level of the 1.8 kHz below minus the highest level
    above (smoothed over 300 Hz) is largest; it is a cut-off when that difference is at least ``cliff_db``,
    and the reported frequency is where the level is 10 dB under the level below the cliff.
    A gradual roll-off (a gentle low-pass filter) is not detected.
    """
    from scipy.signal import welch

    x = np.asarray(x, dtype=np.float64)
    nyq = sr / 2
    if x.size < 256 or not np.any(x):
        return float("nan")
    nper = min(len(x), 1 << int(round(math.log2(0.043 * sr))))
    f, p = welch(x, sr, nperseg=nper)
    df = f[1] - f[0]
    db = 10 * np.log10(p + 1e-30)
    k = max(1, int(round(smooth_hz / df)))
    sm = _smooth(db, k)
    gap = max(1, int(round(200 / df)))
    below_w = max(2, int(round(1800 / df)))
    # level under a candidate: mean of the smoothed dB over the 1.8 kHz below it (200 Hz gap)
    c = np.concatenate([[0.0], np.cumsum(sm)])
    idx = np.arange(len(f))
    lo_a = np.clip(idx - gap - below_w, 0, None)
    lo_b = np.clip(idx - gap, 0, None)
    lo = (c[lo_b] - c[lo_a]) / np.maximum(lo_b - lo_a, 1)
    # level above: the highest point of a 300 Hz smoothing from 200 Hz above the candidate to the Nyquist frequency
    k2 = max(1, int(round(300 / df)))
    sm2 = _smooth(db, k2)
    suffix_max = np.maximum.accumulate(sm2[::-1])[::-1]
    hi = np.full(len(f), np.inf)
    hi[: len(f) - gap] = suffix_max[gap:]
    ok = (f >= 2000) & (f <= nyq - 300) & (lo_b - lo_a >= 2)
    d = np.where(ok, lo - hi, -np.inf)
    best_i = int(np.argmax(d))
    best, best_lo = float(d[best_i]), float(lo[best_i])
    if not np.isfinite(best) or best < cliff_db:
        return float(nyq)
    # the edge: the highest frequency below the scan point still within 10 dB of the level under the cliff
    edge = best_i
    while edge > 0 and sm[edge] < best_lo - 10.0:
        edge -= 1
    return float(f[edge])


def _smooth(v: np.ndarray, k: int) -> np.ndarray:
    """Moving average that does not pull the ends towards zero."""
    w = np.ones(k)
    return np.convolve(v, w, mode="same") / np.convolve(np.ones_like(v), w, mode="same")


def frame_db(x: np.ndarray, sr: int, frame_s: float = 0.02) -> np.ndarray:
    hop = max(1, int(round(frame_s * sr)))
    n = len(x) // hop
    if n == 0:
        return np.array([20 * math.log10(float(np.sqrt(np.mean(np.square(x)))) + 1e-12)])
    f = np.asarray(x[: n * hop], dtype=np.float64).reshape(n, hop)
    return 10 * np.log10((f ** 2).mean(axis=1) + 1e-24)


def silence_ratio(x: np.ndarray, sr: int, below_db: float = 40.0) -> float:
    """Share of 20 ms frames more than ``below_db`` under the loudest frame (pauses, leading/trailing silence)."""
    if len(x) == 0:
        return 1.0
    d = frame_db(x, sr)
    return float((d < d.max() - below_db).mean())


def signal_metrics(x: np.ndarray, sr: int, clip_source: tuple[np.ndarray, int] | None = None) -> dict[str, float]:
    """All signal measurements of one utterance.

    ``clip_source``: the same span from the original (unseparated) audio. Clipping is a property of the recording
    and source separation smooths it away, so it is measured there when given.
    """
    x = np.asarray(x, dtype=np.float32)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    cx, csr = clip_source if clip_source is not None else (x, sr)
    lufs = integrated_loudness(x, sr)
    return {
        "duration": round(len(x) / sr, 4),
        "snr_db": _r(estimate_snr(x, sr)),
        "clip_ratio": round(clip_ratio(cx, csr), 6),
        "bandwidth_hz": _r(effective_bandwidth(x, sr), 0),
        "silence_ratio": round(silence_ratio(x, sr), 4),
        "loudness_lufs": _r(lufs if math.isfinite(lufs) else -120.0),
        "peak_dbfs": _r(20 * math.log10(peak) if peak > 0 else -120.0),
    }


def _r(v: float, nd: int = 2) -> float:
    return float("nan") if v is None or not math.isfinite(v) else round(float(v), nd)


def speech_rate(text: str, seconds: float) -> float:
    """Characters per second, punctuation and spaces removed (NFKC, ja-whisper-guard's ``normalize``)."""
    from ja_whisper_guard import normalize

    if seconds <= 0:
        return float("nan")
    return round(len(normalize(text)) / seconds, 3)
