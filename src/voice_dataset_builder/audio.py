"""Audio input and output: decode anything with ffmpeg, keep the native sample rate, write 16-bit wav.

ffmpeg is used when it is on PATH; without it, soundfile reads wav/flac/ogg. No torchaudio.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from math import gcd
from pathlib import Path

import numpy as np

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


class AudioError(Exception):
    """A file could not be decoded as audio, or is empty."""


def probe_sample_rate(path: str | Path) -> int | None:
    """Sample rate of the first audio stream (ffprobe, then soundfile). None when unknown."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        r = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
             "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, creationflags=_NO_WINDOW)
        if r.returncode == 0 and r.stdout.strip().isdigit():
            return int(r.stdout.strip())
    try:
        import soundfile as sf

        return int(sf.info(str(path)).samplerate)
    except Exception:  # soundfile raises its own error types for unknown formats
        return None


def load(path: str | Path, sr: int | None = None, max_sr: int = 48000) -> tuple[np.ndarray, int]:
    """Decode to mono float32. ``sr=None`` keeps the file's rate (capped at ``max_sr``)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    target = sr
    if target is None:
        native = probe_sample_rate(p)
        target = min(native, max_sr) if native else max_sr
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(p), "-vn", "-ac", "1", "-ar", str(target),
               "-f", "f32le", "-"]
        r = subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW)
        if r.returncode != 0:
            raise AudioError(r.stderr.decode("utf-8", "replace").strip()[-500:] or "ffmpeg failed")
        x = np.frombuffer(r.stdout, dtype=np.float32).copy()
    else:
        try:
            import soundfile as sf

            data, file_sr = sf.read(str(p), dtype="float32", always_2d=True)
        except Exception as e:  # soundfile raises its own error types
            raise AudioError(f"{p.name}: {e} (install ffmpeg to read this format)") from e
        x = resample(data.mean(axis=1), int(file_sr), target)
    if x.size == 0:
        raise AudioError(f"{p.name}: no audio samples")
    return x, int(target)


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Polyphase resampling (scipy)."""
    x = np.asarray(x, dtype=np.float32)
    if sr_from == sr_to or x.size == 0:
        return x
    from scipy.signal import resample_poly

    g = gcd(int(sr_from), int(sr_to))
    return resample_poly(x, sr_to // g, sr_from // g).astype(np.float32)


def write_wav(path: str | Path, x: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    import soundfile as sf

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    sf.write(str(tmp), np.asarray(x, dtype=np.float32), sr, subtype=subtype, format="WAV")
    tmp.replace(p)


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a wav/flac written by this library (mono float32)."""
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), int(sr)


def file_key(path: Path, content: bool = False) -> str:
    """Cache key of an input file."""
    if content:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()[:16]
    st = path.stat()
    raw = f"{path.resolve().as_posix()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def list_inputs(root: str | Path, extensions: list[str] | tuple[str, ...], recursive: bool = True) -> list[Path]:
    """Audio files under ``root`` (or ``root`` itself if it is a file), sorted by relative path."""
    r = Path(root)
    if r.is_file():
        return [r]
    if not r.is_dir():
        raise FileNotFoundError(str(r))
    exts = {e.lower() for e in extensions}
    it = r.rglob("*") if recursive else r.glob("*")
    files = [p for p in it if p.is_file() and p.suffix.lower() in exts and not p.name.startswith(".")]
    return sorted(files, key=lambda p: p.relative_to(r).as_posix())
