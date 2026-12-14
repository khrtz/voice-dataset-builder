"""Pick two clearly different candidate voices: ECAPA cosine similarity and median pitch of each pair."""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import soundfile as sf
from voicesieve import EcapaEmbedder
from voicesieve.audio import resample, to_mono

from voice_dataset_builder.metrics import effective_bandwidth, estimate_snr


def f0(x: np.ndarray, sr: int) -> float:
    """Median autocorrelation pitch of voiced 40 ms frames (rough)."""
    n = int(0.04 * sr)
    out = []
    for i in range(0, len(x) - n, n):
        fr = x[i: i + n] - x[i: i + n].mean()
        if np.sqrt(np.mean(fr ** 2)) < 0.02:
            continue
        ac = np.correlate(fr, fr, "full")[n - 1:]
        lo, hi = int(sr / 400), int(sr / 70)
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] > 0.4 * ac[0]:
            out.append(sr / k)
    return float(np.median(out)) if out else float("nan")


def main(d: str) -> None:
    files = sorted(Path(d).glob("cand_*.wav"))
    emb = EcapaEmbedder()
    xs = []
    for p in files:
        x, sr = sf.read(p, dtype="float32")
        x = to_mono(x)
        xs.append(resample(x, sr, 16000))
        print(f"{p.name} sr {sr} f0 {f0(x, sr):6.1f} Hz  snr {estimate_snr(x, sr):5.1f}  bw {effective_bandwidth(x, sr):7.0f}")
    e = emb.embed(xs)
    pairs = sorted(((float(e[i] @ e[j]), files[i].name, files[j].name) for i, j in combinations(range(len(files)), 2)))
    for s, a, b in pairs[:8]:
        print(f"{s:.3f} {a} {b}")


if __name__ == "__main__":
    main(sys.argv[1])
