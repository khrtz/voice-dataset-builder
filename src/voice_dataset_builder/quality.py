"""Selection rules: an utterance's measurements -> the reasons to drop it (empty list = keep).

Each rule has a reason code. An utterance is checked against every rule and gets every reason that applies,
so the report can show which rules overlap.
"""

from __future__ import annotations

import math
from typing import Any

from .config import QualityThresholds

REASONS: dict[str, str] = {
    "too_short": "shorter than quality.min_duration",
    "too_long": "longer than quality.max_duration",
    "low_snr": "estimated SNR under quality.min_snr_db (noise, music)",
    "clipping": "clipped samples over quality.max_clip_ratio",
    "band_limited": "effective bandwidth under quality.min_bandwidth_ratio of the export Nyquist (MP3, telephone, low sample rate)",
    "too_much_silence": "silent frames over quality.max_silence_ratio",
    "too_quiet": "loudness under quality.min_loudness_lufs",
    "other_speaker": "similarity to the target speaker under speaker.threshold",
    "overlap": "a 1.5 s window under speaker.window_threshold (another voice inside the utterance)",
    "no_transcript": "transcription empty, or every Whisper segment rejected by ja-whisper-guard (hallucination, repetition, non-speech)",
    "no_speech": "Whisper no_speech_prob over quality.max_no_speech_prob",
    "low_asr_confidence": "Whisper avg_logprob under quality.min_avg_logprob",
    "speech_rate_low": "characters per second under quality.min_chars_per_sec",
    "speech_rate_high": "characters per second over quality.max_chars_per_sec",
    "low_mos": "DNSMOS OVRL under quality.min_dnsmos_ovrl",
    "failed": "a stage raised an error for this utterance",
}


def _lt(v: Any, t: float | None) -> bool:
    return t is not None and v is not None and isinstance(v, (int, float)) and math.isfinite(v) and v < t


def _gt(v: Any, t: float | None) -> bool:
    return t is not None and v is not None and isinstance(v, (int, float)) and math.isfinite(v) and v > t


def judge(m: dict[str, Any], q: QualityThresholds, *, export_sr: int, speaker_threshold: float = 0.45,
          window_threshold: float = 0.25) -> list[str]:
    """Reason codes for one utterance (see :data:`REASONS`). Missing measurements are not judged.

    ``m`` holds the keys produced by :func:`voice_dataset_builder.metrics.signal_metrics` plus, when those stages
    ran, ``speaker_similarity``, ``window_min_similarity``, ``text``, ``no_speech_prob``, ``avg_logprob``,
    ``chars_per_sec``, ``asr_rejected`` and ``dnsmos_ovrl``.
    """
    r: list[str] = []
    d = m.get("duration")
    if _lt(d, q.min_duration):
        r.append("too_short")
    if _gt(d, q.max_duration):
        r.append("too_long")
    snr = m.get("snr_db")
    if _lt(snr, q.min_snr_db) or (q.min_snr_db is not None and isinstance(snr, float) and math.isnan(snr)):
        r.append("low_snr")
    if _gt(m.get("clip_ratio"), q.max_clip_ratio):
        r.append("clipping")
    bw = m.get("bandwidth_hz")
    if q.min_bandwidth_ratio is not None and isinstance(bw, (int, float)) and math.isfinite(bw):
        if bw < q.min_bandwidth_ratio * export_sr / 2:
            r.append("band_limited")
    if _gt(m.get("silence_ratio"), q.max_silence_ratio):
        r.append("too_much_silence")
    if _lt(m.get("loudness_lufs"), q.min_loudness_lufs):
        r.append("too_quiet")
    st = q.min_speaker_similarity if q.min_speaker_similarity is not None else speaker_threshold
    wt = q.min_window_similarity if q.min_window_similarity is not None else window_threshold
    if "speaker_similarity" in m and _lt(m["speaker_similarity"], st):
        r.append("other_speaker")
    if "window_min_similarity" in m and _lt(m["window_min_similarity"], wt):
        r.append("overlap")
    if "text" in m:
        if m.get("asr_rejected") or not str(m.get("text") or "").strip():
            r.append("no_transcript")
        if _gt(m.get("no_speech_prob"), q.max_no_speech_prob):
            r.append("no_speech")
        if _lt(m.get("avg_logprob"), q.min_avg_logprob):
            r.append("low_asr_confidence")
        cps = m.get("chars_per_sec")
        if str(m.get("text") or "").strip():
            if _lt(cps, q.min_chars_per_sec):
                r.append("speech_rate_low")
            if _gt(cps, q.max_chars_per_sec):
                r.append("speech_rate_high")
    if _lt(m.get("dnsmos_ovrl"), q.min_dnsmos_ovrl):
        r.append("low_mos")
    if m.get("error"):
        r.append("failed")
    return r
