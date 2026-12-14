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


def _frames_power(x: np.ndarray, sr: int, win_s: float = 0.032, hop_div: int = 2) -> tuple[np.ndarray, np.ndarray]:
    n = 1 << max(6, int(math.ceil(math.log2(win_s * sr))))
    hop = max(1, n // hop_div)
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

    Per frequency bin, the noise power is the ``percentile``-th lowest frame power divided by the same percentile
    of an exponential distribution (what a periodogram of stationary noise follows), so it is unbiased for
    stationary noise. Speech is sparse in time-frequency, so most bins have quiet frames even inside an utterance.
    Signal power is the mean power minus the noise. Bins below ``fmin`` are ignored.

    Frames are short (about 10 ms: 512 samples at 44.1/48 kHz) with 75 % overlap, so that the short gaps between
    syllables of fluent speech still yield noise-only frames. With 32 ms half-overlapping frames a pause-less
    synthetic utterance without any noise read 9.6 dB; with these frames it reads about 40 dB.

    Works for stationary noise (hiss, hum, fans, steady background music). Short bursts of noise and reverberation
    are not measured. Capped at :data:`SNR_CAP_DB`.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or not np.any(x):
        return float("nan")
    p, f = _frames_power(x, sr, 0.010, 4)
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


def _drops(db: np.ndarray, f: np.ndarray, gap_hz: float, below_hz: float = 1800.0) -> tuple[np.ndarray, np.ndarray]:
    """For each frequency: the mean level over ``below_hz`` ending ``gap_hz`` under it, and that level minus the
    highest level from ``gap_hz`` over it up to the Nyquist frequency."""
    df = f[1] - f[0]
    sm = _smooth(db, max(1, int(round(100 / df))))
    gap = max(1, int(round(gap_hz / df)))
    width = max(2, int(round(below_hz / df)))
    c = np.concatenate([[0.0], np.cumsum(sm)])
    idx = np.arange(len(f))
    lo_a = np.clip(idx - gap - width, 0, None)
    lo_b = np.clip(idx - gap, 0, None)
    lo = (c[lo_b] - c[lo_a]) / np.maximum(lo_b - lo_a, 1)
    sm2 = _smooth(db, max(1, int(round(300 / df))))
    above = np.full(len(f), np.inf)
    above[: len(f) - gap] = np.maximum.accumulate(sm2[::-1])[::-1][gap:]
    valid = (lo_b - lo_a >= 2) & (idx + gap < len(f))
    return lo, np.where(valid, lo - above, -np.inf)


def _edge(db: np.ndarray, f: np.ndarray, i: int, level: float) -> float:
    """From bin ``i`` down to the highest frequency whose level is within 10 dB of ``level``."""
    sm = _smooth(db, max(1, int(round(100 / (f[1] - f[0])))))
    while i > 0 and sm[i] < level - 10.0:
        i -= 1
    return float(f[i])


def effective_bandwidth(x: np.ndarray, sr: int) -> float:
    """Frequency (Hz) of a cut-off in the spectrum, or the Nyquist frequency when there is none.

    Low-bit-rate MP3/AAC, telephone lines and resampling from 8/16/22.05 kHz remove everything above a cut-off,
    the recording's own noise floor included; natural speech and microphone noise roll off gradually and the noise
    floor goes on up to the Nyquist frequency. Spectra of 21 ms frames are scanned for a cliff: a frequency where
    "the mean level over 1.8 kHz ending some distance under it" minus "the highest level from the same distance over
    it up to the Nyquist frequency" is large. Two tests; the lower edge found is returned:

    - the noise floor (20th percentile of the frames per bin), 500 Hz either side, drops by 27 dB or more, that
      floor is at least 15 dB under the mean there (it is noise, not speech), and the loudest frames (99th
      percentile) drop by 20 dB or more too (no fricative ever goes over it). Finds encoders with a gentle slope
      (32 kbit/s MP3 rolls off over about 3 kHz).
    - the mean spectrum, 200 Hz either side, drops by 30 dB or more. Finds steep cuts without a noise floor
      (a lossy file of a noiseless source, decoded to 16 bit).

    The edge is where the level has fallen 10 dB under the level below the cliff. Values chosen on the dev split
    of the demo corpus: clean utterances had noise-floor drops of at most 14 dB, band-limited ones at least 32 dB.
    """
    x = np.asarray(x, dtype=np.float64)
    nyq = sr / 2
    if x.size < 256 or not np.any(x):
        return float("nan")
    p, f = _frames_power(x, sr, 0.021)
    if p.shape[0] < 3:
        return float("nan")
    mean_db = 10 * np.log10(p.mean(axis=0) + 1e-30)
    floor_db = 10 * np.log10(np.percentile(p, 20, axis=0) + 1e-30)
    hold_db = 10 * np.log10(np.percentile(p, 99, axis=0) + 1e-30)
    band = (f >= 2000) & (f <= nyq - 300)
    edges = [float(nyq)]
    lo, d = _drops(floor_db, f, 500.0)
    mlo, _ = _drops(mean_db, f, 500.0)
    _, dh = _drops(hold_db, f, 500.0)
    ok = band & (d >= 27.0) & (lo <= mlo - 15.0) & (dh >= 20.0)
    if ok.any():
        i = int(np.argmax(np.where(ok, d, -np.inf)))
        edges.append(_edge(floor_db, f, i, float(lo[i])))
    lo2, d2 = _drops(mean_db, f, 200.0)
    ok2 = band & (d2 >= 30.0)
    if ok2.any():
        i = int(np.argmax(np.where(ok2, d2, -np.inf)))
        edges.append(_edge(mean_db, f, i, float(lo2[i])))
    return min(edges)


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
