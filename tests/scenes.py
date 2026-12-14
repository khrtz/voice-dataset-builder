"""Small synthetic recordings with known problems, and a fake Whisper engine (no model)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from synth import add_noise, brickwall, voiced

SR = 44100
KANA = "きょうははれていてかぜがすこしつめたいのでうわぎをもってでかけます"


def utt(seconds: float, seed: int, f0: float = 150.0) -> np.ndarray:
    return voiced(seconds, SR, f0=f0, seed=seed, on=-0.8)


def recording(parts: list[np.ndarray], gap: float = 1.0) -> np.ndarray:
    sil = np.zeros(int(gap * SR), dtype=np.float32)
    out = [sil]
    for p in parts:
        out += [p, sil]
    return np.concatenate(out)


def write_scene(root: Path) -> dict[str, list[str]]:
    """Two recordings. Returns the expected label of each utterance, in order, per file."""
    root.mkdir(parents=True, exist_ok=True)
    a = [utt(2.5, 1), add_noise(utt(2.5, 2), 0.0, seed=5), np.clip(utt(2.5, 3) * 4, -0.5, 0.5), utt(2.2, 4)]
    sf.write(root / "a.wav", recording(a), SR, subtype="PCM_16")
    b = [utt(3.0, 6), brickwall(utt(3.0, 7), SR, 8000), utt(0.5, 8)]
    sf.write(root / "sub" / "b.wav" if (root / "sub").mkdir(exist_ok=True) is None else None, recording(b), SR,
             subtype="PCM_16")
    return {"a.wav": ["clean", "noise", "clip", "clean"], "sub/b.wav": ["clean", "band", "short"]}


class FakeEngine:
    """Returns one segment per clip: 7 characters per second of audio, confident."""

    name = "fake-engine"

    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, x: np.ndarray, offset: float = 0.0) -> list[dict]:
        self.calls += 1
        d = len(x) / 16000
        return [{"start": offset, "end": offset + d, "text": (KANA * 4)[: max(1, round(d * 7))],
                 "avg_logprob": -0.2, "no_speech_prob": 0.02}]
