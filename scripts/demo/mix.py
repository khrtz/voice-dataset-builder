"""Assemble long demo recordings from the TTS sentences, with known problems mixed into chosen utterances.

  python scripts/demo/mix.py --tts eval/data/tts --out eval/data/corpus

Writes ``<out>/{dev,test}/rec_NN.wav`` (48 kHz mono 16-bit), ``<out>/truth.json`` (every item with its kind,
time span, sentence and parameters) and ``<out>/enroll_target.wav`` (other sentences of the target voice, for
the speaker stage). Everything is seeded.

Kinds of items: ``clean`` (the target voice alone), ``noise`` (stationary noise at 0-10 dB SNR), ``music``
(synthetic background music at 0-8 dB speech-to-music ratio), ``clip`` (gain then hard clipping), ``band``
(an MP3 round trip at 32 kbit/s or a telephone-rate 8 kHz round trip, both with ffmpeg), ``other`` (another
voice alone), ``overlap`` (another voice starting inside the target's sentence), ``music_only`` (a music sting
without speech). A quiet pink-noise room tone (about -70 dBFS) runs under the whole recording; band-limited items are processed
after the tone is added, as if they came from another, lossy source.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter, resample_poly

SR = 48000
KINDS = {"clean": 18, "noise": 3, "music": 3, "clip": 3, "band": 3, "other": 3, "overlap": 3, "music_only": 1}
SPLITS = {"dev": 2, "test": 4}


def load(p: Path) -> np.ndarray:
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        x = resample_poly(x, SR, sr).astype(np.float32)
    nz = np.flatnonzero(np.abs(x) > 1e-3)  # trim the TTS's own leading/trailing silence
    if nz.size:
        x = x[max(0, nz[0] - 480): nz[-1] + 480]
    return x / (np.max(np.abs(x)) + 1e-9) * 0.5


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    # Paul Kellet's economy pink filter on white noise
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1, -2.494956002, 2.017265875, -0.522189400]
    y = lfilter(b, a, rng.standard_normal(n + 4800))[4800:]
    return (y / np.std(y)).astype(np.float32)


def noise(n: int, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    kind = rng.choice(["white", "pink", "fan"])
    if kind == "white":
        y = rng.standard_normal(n).astype(np.float32)
    elif kind == "pink":
        y = pink(n, rng)
    else:  # fan: low pink rumble with a 120 Hz hum and its harmonics
        t = np.arange(n) / SR
        y = lfilter([1.0], [1, -0.98], pink(n, rng)) * 0.3
        y = y + sum(np.sin(2 * np.pi * 120 * k * t + rng.uniform(0, 6)) / k for k in range(1, 5))
        y = (y / np.std(y)).astype(np.float32)
    return y, str(kind)


def music(n: int, rng: np.random.Generator) -> np.ndarray:
    """Synthetic background music: a chord pad, plucked notes and a soft kick, at a random tempo and key."""
    t = np.arange(n) / SR
    root = 110 * 2 ** (rng.integers(0, 12) / 12)
    beat = 60 / rng.uniform(84, 128)
    prog = [[0, 4, 7], [-3, 0, 4], [5, 9, 12], [7, 11, 14]]
    y = np.zeros(n)
    bar = 4 * beat
    for b in range(int(n / SR / bar) + 1):
        chord = prog[b % 4]
        s, e = int(b * bar * SR), min(n, int((b + 1) * bar * SR))
        if s >= n:
            break
        tt = t[s:e] - t[s]
        env = np.minimum(1, tt / 0.3) * np.exp(-tt / (bar * 1.5))
        for st in chord:
            f = root * 2 ** (st / 12)
            y[s:e] += 0.25 * env * (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt))
        for k in range(8):  # plucked eighth notes
            ps = s + int(k * beat / 2 * SR)
            if ps >= e:
                break
            f = root * 4 * 2 ** (chord[rng.integers(0, 3)] / 12)
            pt = t[ps:e] - t[ps]
            y[ps:e] += 0.35 * np.exp(-pt * 9) * np.sign(np.sin(2 * np.pi * f * pt)) * 0.5
        for k in range(4):  # kick
            ks = s + int(k * beat * SR)
            if ks >= e:
                break
            kt = t[ks:min(e, ks + int(0.25 * SR))] - t[ks]
            y[ks:ks + len(kt)] += 0.8 * np.exp(-kt * 18) * np.sin(2 * np.pi * (50 + 90 * np.exp(-kt * 30)) * kt)
    return (y / (np.std(y) + 1e-9)).astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


def ffmpeg_roundtrip(x: np.ndarray, args_enc: list[str], ext: str) -> np.ndarray:
    ff = shutil.which("ffmpeg")
    assert ff, "ffmpeg is needed"
    with tempfile.TemporaryDirectory() as d:
        src, enc, dec = Path(d) / "a.wav", Path(d) / f"b.{ext}", Path(d) / "c.wav"
        sf.write(src, x, SR, subtype="FLOAT")
        subprocess.run([ff, "-v", "error", "-y", "-i", str(src), *args_enc, str(enc)], check=True)
        subprocess.run([ff, "-v", "error", "-y", "-i", str(enc), "-ar", str(SR), "-ac", "1", str(dec)], check=True)
        y, _ = sf.read(dec, dtype="float32")
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y[: len(x)]


def fade(n: int, k: int = 2400) -> np.ndarray:
    w = np.ones(n, dtype=np.float32)
    k = min(k, n // 2)
    w[:k] = np.linspace(0, 1, k)
    w[n - k:] = np.linspace(1, 0, k)
    return w


def band_limit(x: np.ndarray, how: str) -> np.ndarray:
    if how.startswith("mp3"):
        return ffmpeg_roundtrip(x, ["-c:a", "libmp3lame", "-b:a", "32k"], "mp3")
    return resample_poly(resample_poly(x, 1, 6), 6, 1).astype(np.float32)[: len(x)]


def make_item(kind: str, rng: np.random.Generator, tgt: np.ndarray, oth: np.ndarray | None) -> tuple[np.ndarray, dict]:
    """Returns (audio of the item including 0.25 s margins for added sound, parameters)."""
    m = int(0.25 * SR)
    p: dict = {}
    if kind in ("clean", "clip", "band"):
        x = tgt.copy()
        if kind == "clip":
            g = float(rng.uniform(3.0, 6.0))
            x = np.clip(x * g, -1.0, 1.0)
            p = {"gain": round(g, 2), "clipped_share": round(float(np.mean(np.abs(x) >= 1.0)), 4)}
        elif kind == "band":  # applied in main() after the room tone, so the tone is band-limited too
            p = {"how": "mp3 32 kbit/s" if rng.random() < 0.5 else "8 kHz telephone rate"}
        return np.concatenate([np.zeros(m, np.float32), x, np.zeros(m, np.float32)]), p
    if kind == "other":
        assert oth is not None
        return np.concatenate([np.zeros(m, np.float32), oth, np.zeros(m, np.float32)]), {}
    if kind == "overlap":
        assert oth is not None
        at = int(len(tgt) * rng.uniform(0.25, 0.6))
        g = 10 ** (rng.uniform(-4, 0) / 20)
        n = max(len(tgt), at + len(oth))
        x = np.zeros(n, np.float32)
        x[: len(tgt)] += tgt
        x[at: at + len(oth)] += oth * g
        p = {"other_starts": round(at / SR, 2)}
        return np.concatenate([np.zeros(m, np.float32), x, np.zeros(m, np.float32)]), p
    if kind == "music_only":
        n = int(rng.uniform(1.0, 2.5) * SR)
        y = music(n, rng) * fade(n)
        return y / np.max(np.abs(y)) * 0.4, {"seconds": round(n / SR, 2)}
    # noise or music under the target
    x = np.concatenate([np.zeros(m, np.float32), tgt, np.zeros(m, np.float32)])
    if kind == "noise":
        bg, nk = noise(len(x), rng)
        snr = float(rng.uniform(0, 10))
        p = {"noise": nk}
    else:
        bg = music(len(x), rng)
        snr = float(rng.uniform(0, 8))
    bg = bg / rms(bg) * rms(tgt) / 10 ** (snr / 20) * fade(len(x))
    p["snr_db"] = round(snr, 2)
    return x + bg, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    tts, out = Path(a.tts), Path(a.out)
    meta = json.loads((tts / "lines.json").read_text(encoding="utf-8"))
    target = [m for m in meta if m["speaker"] == "target"]
    other = [m for m in meta if m["speaker"] == "other"]
    enroll = [m for m in meta if m["speaker"] == "enroll"]
    rng = np.random.default_rng(a.seed)
    out.mkdir(parents=True, exist_ok=True)
    gap = np.zeros(int(0.5 * SR), np.float32)
    sf.write(out / "enroll_target.wav", np.concatenate([np.concatenate([load(tts / m["file"]), gap]) for m in enroll]),
             SR, subtype="PCM_16")
    ti = oi = 0
    truth: dict = {}
    rec_no = 0
    for split, n_rec in SPLITS.items():
        (out / split).mkdir(exist_ok=True)
        for _ in range(n_rec):
            kinds = [k for k, c in KINDS.items() for _ in range(c)]
            rng.shuffle(kinds)
            parts, items, t, bands = [], [], 0.0, []
            for kind in kinds:
                g = np.zeros(int(rng.uniform(0.6, 1.4) * SR), np.float32)
                parts.append(g)
                t += len(g) / SR
                tm = om = None
                tgt = oth = None
                if kind in ("clean", "noise", "music", "clip", "band", "overlap"):
                    tm = target[ti]
                    ti += 1
                    tgt = load(tts / tm["file"])
                if kind in ("other", "overlap"):
                    om = other[oi]
                    oi += 1
                    oth = load(tts / om["file"]) * float(10 ** (rng.uniform(-3, 3) / 20))
                x, p = make_item(kind, rng, tgt, oth)
                m = 0.0 if kind == "music_only" else 0.25
                speech_end = t + m + (len(tgt) if tgt is not None else len(oth) if oth is not None else 0) / SR
                if kind == "overlap":
                    speech_end = t + (len(x) / SR) - m
                items.append({"kind": kind, "start": round(t + m, 3),
                              "end": round(speech_end if kind != "music_only" else t + len(x) / SR, 3),
                              "text": tm["text"] if tm else None, "other_text": om["text"] if om else None,
                              "voice": (om or {}).get("voice"), **p})
                parts.append(x.astype(np.float32))
                if kind == "band":
                    bands.append((int(round(t * SR)), int(round(t * SR)) + len(x), p["how"]))
                t += len(x) / SR
            parts.append(np.zeros(SR, np.float32))
            y = np.concatenate(parts)
            y = y + pink(len(y), rng) * 10 ** (-70 / 20)
            for a0, a1, how in bands:  # the band-limited items carry their own (band-limited) room tone
                y[a0:a1] = band_limit(y[a0:a1], how)
            y = np.clip(y, -1.0, 1.0)
            name = f"rec_{rec_no:02d}.wav"
            sf.write(out / split / name, y, SR, subtype="PCM_16")
            truth[f"{split}/{name}"] = items
            print(f"{split}/{name}: {len(y) / SR:.1f} s, {len(items)} items", flush=True)
            rec_no += 1
    (out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
