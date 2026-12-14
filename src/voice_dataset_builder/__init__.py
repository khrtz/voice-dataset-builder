"""voice-dataset-builder: a folder of recordings -> a clean utterance dataset for TTS and voice training."""

from .config import BuildConfig, ConfigError, QualityThresholds, load_config
from .loudness import integrated_loudness
from .metrics import clip_ratio, effective_bandwidth, estimate_snr, signal_metrics, silence_ratio
from .quality import REASONS, judge

__version__ = "0.1.0"

__all__ = [
    "BuildConfig", "ConfigError", "QualityThresholds", "REASONS", "clip_ratio", "effective_bandwidth",
    "estimate_snr", "integrated_loudness", "judge", "load_config", "signal_metrics", "silence_ratio",
]
