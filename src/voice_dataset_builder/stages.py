"""The model-backed stages. Each loads its model once, processes every file that needs it, then frees it,
so only one large model is on the GPU at a time.

Every model import is lazy: the package works without torch for the model-free parts.
"""

from __future__ import annotations

import gc
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from .config import MosConfig, SeparateConfig, SpeakerConfig, TranscribeConfig

Span = tuple[float, float]


def seed_everything(seed: int) -> None:
    """Python, numpy, torch and CTranslate2 random generators (whichever are installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    try:
        import ctranslate2

        ctranslate2.set_random_seed(seed)
    except (ImportError, AttributeError):
        pass


def free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ---------------------------------------------------------------- separation


class Separator:
    """Demucs vocals (voicesieve.separate: only the vocals model of the htdemucs_ft bag, seeded shifts)."""

    sample_rate = 44100

    def __init__(self, cfg: SeparateConfig, seed: int = 0) -> None:
        from voicesieve.separate import VocalSeparator

        self.impl = VocalSeparator(cfg.model, device=cfg.device, shifts=1, seed=seed)
        self.sample_rate = self.impl.sample_rate

    def __call__(self, x: np.ndarray, sr: int) -> np.ndarray:
        return self.impl.vocals_mono(x, sr, self.sample_rate)

    def close(self) -> None:
        self.impl.close()


# ---------------------------------------------------------------- speaker


@dataclass
class SpeakerScores:
    similarity: list[float]
    window_min: list[float]
    info: dict[str, Any] = field(default_factory=dict)


class SpeakerScorer:
    """voicesieve: a profile from the reference recordings, then per utterance the similarity to the re-centred
    profile and the lowest 1.5 s window similarity (UtteranceConfig), with the utterances given as regions."""

    def __init__(self, cfg: SpeakerConfig, profile_cache: Path | None = None) -> None:
        from voicesieve import EcapaEmbedder, Profile, SileroVAD, enroll

        self.cfg = cfg
        self.embedder = EcapaEmbedder(device=cfg.device)
        if profile_cache is not None and profile_cache.exists():
            self.profile = Profile.load(profile_cache)
        else:
            self.profile = enroll([str(p) for p in cfg.references], embedder=self.embedder, vad=SileroVAD())
            if profile_cache is not None:
                profile_cache.parent.mkdir(parents=True, exist_ok=True)
                self.profile.save(profile_cache)

    def __call__(self, wav16: np.ndarray, spans: Sequence[Span]) -> SpeakerScores:
        from voicesieve import UtteranceConfig, extract_detailed

        if not spans:
            return SpeakerScores([], [])
        ucfg = UtteranceConfig(merge_gap=0.0, split_min=0.5, split_max=1e9, pad=0.0, min_length=0.0,
                               max_length=1e9, threshold=self.cfg.threshold,
                               window_min_threshold=self.cfg.window_threshold)
        ex = extract_detailed(wav16, 16000, self.profile, ucfg, embedder=self.embedder, regions=list(spans))
        by_start: dict[float, Any] = {}
        for s in ex.segments:
            by_start[round(s.start, 3)] = s
        for s, _reason in ex.rejected:
            by_start[round(s.start, 3)] = s
        sim, wmin = [], []
        for a, _b in spans:
            s = by_start.get(round(a, 3))
            sim.append(float(s.similarity) if s is not None else float("nan"))
            w = s.window_min if s is not None else None
            wmin.append(float(w) if w is not None else float("nan"))
        return SpeakerScores(sim, wmin, {"profile_threshold": float(self.profile.threshold)})

    def close(self) -> None:
        self.embedder.close()
        free_gpu()


# ---------------------------------------------------------------- transcription


class Engine(Protocol):
    name: str

    def transcribe(self, x: np.ndarray, offset: float = 0.0) -> list[Any]: ...


@dataclass
class Transcript:
    text: str
    raw_text: str
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float
    rejected: bool
    guard: list[str]
    """ja-whisper-guard reasons for the Whisper segments it removed."""

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "raw_text": self.raw_text, "avg_logprob": _r(self.avg_logprob),
                "no_speech_prob": _r(self.no_speech_prob), "compression_ratio": _r(self.compression_ratio),
                "asr_rejected": self.rejected, "asr_guard": self.guard}


def _r(v: float) -> float:
    return round(float(v), 4) if math.isfinite(v) else float("nan")


def guard_transcript(segments: Sequence[Any]) -> Transcript:
    """Whisper segments of one utterance -> text after ja-whisper-guard's per-segment checks, plus the decoder
    statistics weighted by segment duration."""
    from ja_whisper_guard import check_segment, to_segments

    segs = to_segments(segments)
    if not segs:
        return Transcript("", "", float("nan"), float("nan"), float("nan"), False, [])
    kept, guard = [], []
    for s in segs:
        k, drops = check_segment(s)
        guard += [d.reason for d in drops]
        if k is not None:
            kept.append(k)
    w = np.array([max(0.05, s.end - s.start) for s in segs])
    lp = float(np.average([s.avg_logprob for s in segs], weights=w))
    ns = float(np.average([s.no_speech_prob for s in segs], weights=w))
    cr = float(max(s.compression_ratio for s in segs))
    text = "".join(k.text for k in kept).strip()
    raw = "".join(s.text for s in segs).strip()
    return Transcript(text, raw, lp, ns, cr, rejected=not kept, guard=guard)


class Transcriber:
    """A ja-whisper-guard engine (faster-whisper or transformers) applied to each utterance clip at 16 kHz."""

    def __init__(self, cfg: TranscribeConfig, engine: Engine | None = None) -> None:
        if engine is None:
            from ja_whisper_guard import make_engine
            from ja_whisper_guard.engines import DecodeParams

            engine = make_engine(cfg.engine, model=cfg.model, device=cfg.device,
                                 params=DecodeParams(language=cfg.language, beam_size=cfg.beam_size))
        self.engine = engine

    @property
    def name(self) -> str:
        return str(getattr(self.engine, "name", "engine"))

    def __call__(self, clip16: np.ndarray) -> Transcript:
        return guard_transcript(self.engine.transcribe(np.ascontiguousarray(clip16, dtype=np.float32), offset=0.0))

    def close(self) -> None:
        del self.engine
        free_gpu()


def read_sidecar(audio_path: Path) -> str | None:
    """``<stem>.txt`` or ``<stem>.lab`` next to an audio file (UTF-8), if present."""
    for ext in (".txt", ".lab"):
        p = audio_path.with_suffix(ext)
        if p.is_file():
            return p.read_text(encoding="utf-8-sig").strip()
    return None


# ---------------------------------------------------------------- DNSMOS


DNSMOS_SR = 16000
DNSMOS_LEN = 9.01
# Calibration polynomials of DNSMOS P.835 (non-personalised), from Microsoft's dnsmos_local.py
_P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
_P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])


def default_dnsmos_dir() -> Path:
    return Path.home() / ".cache" / "voice-dataset-builder" / "dnsmos"


class Dnsmos:
    """DNSMOS P.835 (SIG, BAK, OVRL) with onnxruntime, following Microsoft's ``dnsmos_local.py``.

    The model file ``sig_bak_ovr.onnx`` is not downloaded automatically (see the README for where it is
    published and the note on its terms). Clips shorter than 9.01 s are repeated to that length; longer clips are
    scored in 9.01 s windows with a 1 s hop and averaged.
    """

    def __init__(self, cfg: MosConfig, session: Any = None) -> None:
        if session is None:
            import onnxruntime as ort

            d = Path(cfg.model_dir) if cfg.model_dir else default_dnsmos_dir()
            path = d / "sig_bak_ovr.onnx"
            if not path.is_file():
                raise FileNotFoundError(f"DNSMOS model not found: {path} (see README, 'DNSMOS')")
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.session = session

    def __call__(self, clip16: np.ndarray) -> dict[str, float]:
        n = int(DNSMOS_LEN * DNSMOS_SR)
        x = np.asarray(clip16, dtype=np.float32)
        if x.size == 0:
            return {"dnsmos_sig": float("nan"), "dnsmos_bak": float("nan"), "dnsmos_ovrl": float("nan")}
        while len(x) < n:
            x = np.concatenate([x, x])
        starts = list(range(0, len(x) - n + 1, DNSMOS_SR)) or [0]
        sig, bak, ovr = [], [], []
        for s in starts:
            out = self.session.run(None, {"input_1": x[s: s + n][None, :]})[0][0]
            sig.append(_P_SIG(out[0]))
            bak.append(_P_BAK(out[1]))
            ovr.append(_P_OVR(out[2]))
        return {"dnsmos_sig": round(float(np.mean(sig)), 3), "dnsmos_bak": round(float(np.mean(bak)), 3),
                "dnsmos_ovrl": round(float(np.mean(ovr)), 3)}

    def close(self) -> None:
        pass
