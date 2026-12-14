"""voice-dataset-builder: a folder of recordings -> a clean utterance dataset for TTS and voice training.

>>> from voice_dataset_builder import BuildConfig, build
>>> cfg = BuildConfig()
>>> cfg.speaker.references = ["me.wav"]                  # optional
>>> result = build("recordings/", "dataset/", cfg)        # doctest: +SKIP
>>> result.summary["kept_hours"], result.exit_code       # doctest: +SKIP
"""

from .config import (
    FORMATS,
    BuildConfig,
    ConfigError,
    ExportConfig,
    InputConfig,
    MosConfig,
    QualityThresholds,
    RunConfig,
    SegmentConfig,
    SeparateConfig,
    SpeakerConfig,
    TranscribeConfig,
    config_from_dict,
    dump_toml,
    load_config,
)
from .export import WRITERS, write_manifests
from .loudness import integrated_loudness, normalize_gain_db
from .metrics import clip_ratio, effective_bandwidth, estimate_snr, signal_metrics, silence_ratio, speech_rate
from .pipeline import BuildResult, StageError, build
from .quality import REASONS, judge
from .segment import EnergyVAD, utterances
from .stages import Transcript, guard_transcript

__version__ = "0.1.0"

__all__ = [
    "FORMATS", "REASONS", "WRITERS", "BuildConfig", "BuildResult", "ConfigError", "EnergyVAD", "ExportConfig",
    "InputConfig", "MosConfig", "QualityThresholds", "RunConfig", "SegmentConfig", "SeparateConfig",
    "SpeakerConfig", "StageError", "TranscribeConfig", "Transcript", "build", "clip_ratio", "config_from_dict",
    "dump_toml", "effective_bandwidth", "estimate_snr", "guard_transcript", "integrated_loudness", "judge",
    "load_config", "normalize_gain_db", "signal_metrics", "silence_ratio", "speech_rate", "utterances",
    "write_manifests",
]
