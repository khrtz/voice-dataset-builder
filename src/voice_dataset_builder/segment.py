"""Cut a recording into utterances: speech regions (VAD) -> join short gaps -> split long ones -> pad.

Silero VAD and the valley splitting come from voicesieve. :class:`EnergyVAD` needs no model.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .config import SegmentConfig
from .metrics import frame_db

Span = tuple[float, float]
VAD = Callable[[np.ndarray, int], list[Span]]


class EnergyVAD:
    """Frames louder than ``threshold_db`` and within ``range_db`` of the loudest frame are speech.

    Good enough for quiet studio or synthetic recordings; use Silero for anything with background sound.
    """

    sample_rate = 16000

    def __init__(self, threshold_db: float = -45.0, range_db: float = 40.0, min_speech: float = 0.25,
                 min_silence: float = 0.2, frame: float = 0.02) -> None:
        self.threshold_db = threshold_db
        self.range_db = range_db
        self.min_speech = min_speech
        self.min_silence = min_silence
        self.frame = frame

    def __call__(self, wav: np.ndarray, sr: int) -> list[Span]:
        d = frame_db(wav, sr, self.frame)
        on = (d > self.threshold_db) & (d > d.max() - self.range_db)
        spans: list[list[float]] = []
        i = 0
        while i < len(on):
            if not on[i]:
                i += 1
                continue
            j = i
            while j < len(on) and on[j]:
                j += 1
            s, e = i * self.frame, j * self.frame
            if spans and s - spans[-1][1] < self.min_silence:
                spans[-1][1] = e
            else:
                spans.append([s, e])
            i = j
        return [(s, e) for s, e in spans if e - s >= self.min_speech]


def make_vad(cfg: SegmentConfig) -> VAD:
    if cfg.vad == "energy":
        return EnergyVAD(cfg.energy_threshold_db, min_speech=cfg.min_speech)
    from voicesieve import SileroVAD

    return SileroVAD(threshold=cfg.threshold, min_speech=cfg.min_speech, min_silence=0.1, pad=0.0)


def utterances(wav16: np.ndarray, regions: list[Span], cfg: SegmentConfig) -> list[Span]:
    """Speech regions -> utterance spans (seconds), padded without overlapping their neighbours."""
    from voicesieve.vad import merge_gaps, split_at_valleys

    sr = 16000
    total = len(wav16) / sr
    core: list[Span] = []
    for s, e in merge_gaps(sorted(regions), cfg.min_gap):
        core += split_at_valleys(wav16, sr, s, e, cfg.split_min, cfg.split_max)
    out: list[Span] = []
    for i, (s, e) in enumerate(core):
        lo = core[i - 1][1] if i > 0 else 0.0
        hi = core[i + 1][0] if i + 1 < len(core) else total
        a = max(s - cfg.pad, (lo + s) / 2 if i > 0 else 0.0)
        b = min(e + cfg.pad, (e + hi) / 2 if i + 1 < len(core) else total)
        out.append((round(max(0.0, a), 3), round(min(total, b), 3)))
    return out
