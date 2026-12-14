"""Build configuration: one TOML (or YAML) file declares the stages, thresholds and output formats.

Every tuning value is a named default below. The comment next to each value says where it comes from:
"measured" values come from the evaluation in the README ("Measured numbers") or from the libraries this one builds on
(voicesieve, ja-whisper-guard); "chosen" values are conventions with the reason given.

>>> cfg = BuildConfig()                      # all defaults
>>> cfg = load_config("vdb.toml")            # doctest: +SKIP
>>> cfg.quality.min_snr_db
20.0
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

AUDIO_EXTENSIONS: tuple[str, ...] = (
    ".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aif", ".aiff",
    ".mp4", ".mkv", ".webm", ".mov",
)
FORMATS: tuple[str, ...] = ("jsonl", "ljspeech", "hf", "sbv2", "gptsovits", "irodori")


@dataclass
class InputConfig:
    extensions: list[str] = field(default_factory=lambda: list(AUDIO_EXTENSIONS))
    """File extensions picked up from the input folder (recursively). Anything ffmpeg decodes works."""
    recursive: bool = True
    max_sample_rate: int = 48000
    """Decoded audio above this rate is resampled down (memory: one hour at 48 kHz mono float32 is 0.7 GB)."""
    hash_content: bool = False
    """Cache key of an input file: False = path + size + mtime (fast), True = SHA-1 of the bytes."""


@dataclass
class SeparateConfig:
    enabled: bool = False
    """Run Demucs (vocals only, via ``voicesieve.separate``) before everything else. Needs the ``[separate]`` extra."""
    model: str = "htdemucs_ft"
    device: str | None = None
    """None = cuda when available."""


@dataclass
class SegmentConfig:
    mode: str = "vad"
    """``vad``: cut each input into utterances. ``file``: every input file is one utterance (already-cut corpora)."""
    vad: str = "silero"
    """``silero`` (needs ``[models]``) or ``energy`` (no model; for clean studio recordings and tests)."""
    threshold: float = 0.5
    """Silero speech probability threshold (Silero's default)."""
    min_speech: float = 0.25
    min_gap: float = 0.3
    """Speech regions closer than this (seconds) are joined into one utterance (voicesieve UtteranceConfig.merge_gap)."""
    split_min: float = 1.5
    split_max: float = 15.0
    """Utterances longer than split_max are cut at the quietest point into split_min..split_max pieces
    (voicesieve; the original tool used 1.5-15 s)."""
    pad: float = 0.1
    """Seconds kept before and after each utterance (clamped so neighbours never overlap)."""
    energy_threshold_db: float = -45.0
    """Energy VAD: a 20 ms frame is speech when it is louder than this (dBFS) and within 40 dB of the loudest frame."""


@dataclass
class SpeakerConfig:
    references: list[str] = field(default_factory=list)
    """Recordings of only the target speaker (about one minute in total). Empty = no speaker stage."""
    device: str | None = None
    threshold: float = 0.45
    """Whole-utterance cosine similarity to the re-centred profile (voicesieve UtteranceConfig; measured there:
    target 0.474-0.870, other voices 0.005-0.386, with ECAPA)."""
    window_threshold: float = 0.25
    """Lowest 1.5 s window similarity inside the utterance (voicesieve; overlapped speech measured 0.079-0.193)."""


@dataclass
class TranscribeConfig:
    enabled: bool = True
    engine: str = "fw-large-v3-int8"
    """A ja-whisper-guard engine name (``fw-large-v3-int8``, ``fw-large-v3-fp16``, ``kotoba-v2-ct2-int8`` ...)."""
    model: str | None = None
    language: str = "ja"
    device: str = "cuda"
    sidecar: bool = True
    """Use ``<audio stem>.txt`` / ``.lab`` next to the input as the transcript when ``segment.mode = "file"``."""
    beam_size: int = 5


@dataclass
class MosConfig:
    enabled: bool = False
    """DNSMOS P.835 (ONNX, needs the ``[mos]`` extra and the model files; see the README for the licence note)."""
    model_dir: str | None = None
    """Folder with ``sig_bak_ovr.onnx``. None = ``~/.cache/voice-dataset-builder/dnsmos``."""


@dataclass
class QualityThresholds:
    """Per-utterance rules. An utterance is dropped for every rule it breaks; all reasons are reported.

    Set a value to ``None`` to disable that rule.
    """

    min_duration: float | None = 1.0
    """Seconds. Shorter clips carry little prosody and are often cut words (voicekit default)."""
    max_duration: float | None = 20.0
    """Seconds. Long clips blow up batch memory; most TTS recipes cap at 15-20 s (voicekit default)."""
    min_snr_db: float | None = 20.0
    """Estimated SNR (spectral percentile method, ``metrics.estimate_snr``). Chosen on the dev split of the
    synthetic evaluation (README, "Measured numbers"): utterances mixed with noise or music at 0-10 dB read at most
    10.8 dB, clean ones at least 37.0 dB; 20 dB keeps the margin on the noisy side."""
    max_clip_ratio: float | None = 0.001
    """Share of samples in flat runs at the peak (``metrics.clip_ratio``). voicekit's value."""
    min_bandwidth_ratio: float | None = 0.8
    """Effective bandwidth / Nyquist of the export sample rate. 0.8 at 44.1 kHz = 17.6 kHz: catches MP3-style
    16 kHz cut-offs and 8 kHz telephone audio; at 24 kHz export it asks for 9.6 kHz."""
    max_silence_ratio: float | None = 0.5
    """Share of 20 ms frames more than 40 dB below the loudest frame."""
    min_loudness_lufs: float | None = -45.0
    """Integrated loudness (BS.1770) before normalisation. Quieter clips are mostly noise after gain."""
    min_chars_per_sec: float | None = 1.5
    max_chars_per_sec: float | None = 14.0
    """Characters per second of speech (punctuation removed). Japanese values from voicekit: outside this range the
    transcript or the cut is usually wrong (Whisper hallucination, half the words missing). Adjust per language."""
    max_no_speech_prob: float | None = 0.6
    """Whisper no_speech_prob (ja-whisper-guard's no_speech threshold)."""
    min_avg_logprob: float | None = -1.0
    """Whisper avg_logprob (Whisper's own fallback threshold is -1.0)."""
    min_speaker_similarity: float | None = None
    """None = use ``speaker.threshold``."""
    min_window_similarity: float | None = None
    """None = use ``speaker.window_threshold``."""
    min_dnsmos_ovrl: float | None = 2.6
    """DNSMOS P.835 OVRL (only when ``mos.enabled``). Chosen on the dev split of the demo corpus: clean utterances
    2.64-3.36, utterances with noise or music mixed in 1.09-2.51. DNSMOS does not separate clipping, band limits or
    other voices from clean speech there (medians 2.87-3.04 against 3.05)."""


@dataclass
class ExportConfig:
    sample_rate: int = 44100
    """Output sample rate (mono, 16-bit PCM). 24000 and 44100 are the common choices."""
    loudness_lufs: float | None = -20.0
    """Target integrated loudness. None = keep the level. -20 LUFS leaves room for speech peaks (peak-to-loudness
    of read speech is usually 12-18 dB) under the peak cap without a limiter."""
    peak_dbfs: float = -1.0
    """The gain is lowered so that the sample peak stays at or below this (no limiter: the waveform is not altered)."""
    formats: list[str] = field(default_factory=lambda: ["jsonl", "ljspeech", "hf"])
    """Any of ``FORMATS``. ``irodori`` encodes DACVAE latents and needs ``irodori_tts`` installed."""
    speaker_name: str = "speaker"
    language: str = "ja"
    keep_rejected: bool = False
    """Also write the dropped clips to ``rejected/`` (to listen to what the rules removed)."""
    id_prefix: str = ""


@dataclass
class RunConfig:
    seed: int = 0
    cache_dir: str | None = None
    """None = ``<out>/.vdb-cache``. Shared between runs, so changing a threshold re-runs only judging and export."""
    report: bool = True


@dataclass
class BuildConfig:
    input: InputConfig = field(default_factory=InputConfig)
    separate: SeparateConfig = field(default_factory=SeparateConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    speaker: SpeakerConfig = field(default_factory=SpeakerConfig)
    transcribe: TranscribeConfig = field(default_factory=TranscribeConfig)
    mos: MosConfig = field(default_factory=MosConfig)
    quality: QualityThresholds = field(default_factory=QualityThresholds)
    export: ExportConfig = field(default_factory=ExportConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def validate(self) -> None:
        if self.segment.mode not in ("vad", "file"):
            raise ConfigError(f"segment.mode must be 'vad' or 'file', got {self.segment.mode!r}")
        if self.segment.vad not in ("silero", "energy"):
            raise ConfigError(f"segment.vad must be 'silero' or 'energy', got {self.segment.vad!r}")
        bad = [f for f in self.export.formats if f not in FORMATS]
        if bad:
            raise ConfigError(f"unknown export format(s) {bad}; known: {', '.join(FORMATS)}")
        if self.export.sample_rate < 8000:
            raise ConfigError("export.sample_rate must be at least 8000")
        if self.segment.split_min >= self.segment.split_max:
            raise ConfigError("segment.split_min must be smaller than segment.split_max")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def digest(self) -> str:
        """Short hash of the whole configuration (recorded in the outputs)."""
        return stable_hash(self.to_dict())


class ConfigError(ValueError):
    """The configuration file or an override is invalid."""


T = TypeVar("T")


def _from_dict(cls: type[T], data: dict[str, Any], where: str) -> T:
    known = {f.name: f for f in fields(cls)}  # type: ignore[arg-type]
    kw: dict[str, Any] = {}
    for k, v in data.items():
        if k not in known:
            raise ConfigError(f"unknown key {where}{k!r}; known: {', '.join(known)}")
        sub = _nested_type(cls, k)
        if sub is not None:
            if not isinstance(v, dict):
                raise ConfigError(f"{where}{k} must be a table")
            kw[k] = _from_dict(sub, v, f"{where}{k}.")
        else:
            kw[k] = v
    return cls(**kw)


def _nested_type(cls: type, name: str) -> type | None:
    default = {f.name: f for f in fields(cls)}[name]  # type: ignore[arg-type]
    if default.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
        val = default.default_factory()  # type: ignore[misc]
        if is_dataclass(val):
            return type(val)
    return None


def config_from_dict(data: dict[str, Any]) -> BuildConfig:
    cfg = _from_dict(BuildConfig, data, "")
    cfg.validate()
    return cfg


def load_config(path: str | Path) -> BuildConfig:
    """Read a ``.toml`` or ``.yaml``/``.yml`` file. Missing keys keep their defaults; unknown keys are an error."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ConfigError("YAML configs need PyYAML: pip install 'voice-dataset-builder[yaml]'") from e
        data = yaml.safe_load(text) or {}
    else:
        if sys.version_info >= (3, 11):
            import tomllib
        else:  # pragma: no cover
            import tomli as tomllib
        data = tomllib.loads(text)
    return config_from_dict(data)


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(type(v))


def dump_toml(cfg: BuildConfig) -> str:
    """The configuration as TOML (``None`` values are written as comments, since TOML has no null)."""
    lines: list[str] = []
    for top, val in cfg.to_dict().items():
        lines.append(f"[{top}]")
        for k, v in val.items():
            lines.append(f"# {k} = (none)" if v is None else f"{k} = {_toml_value(v)}")
        lines.append("")
    return "\n".join(lines)


def stable_hash(obj: Any, n: int = 12) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:n]


def set_override(cfg: BuildConfig, dotted: str, value: Any) -> None:
    """Apply ``section.key=value`` (used by the CLI's ``--set``)."""
    parts = dotted.split(".")
    if len(parts) != 2:
        raise ConfigError(f"--set expects section.key=value, got {dotted!r}")
    sec = getattr(cfg, parts[0], None)
    if sec is None or not is_dataclass(sec) or not hasattr(sec, parts[1]):
        raise ConfigError(f"unknown setting {dotted!r}")
    setattr(sec, parts[1], value)
