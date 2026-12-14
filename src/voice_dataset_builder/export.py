"""Manifests for training tools. Every writer takes the kept utterance records and the output folder.

=============  ==========================  ===========================================================================
format         file                        layout
=============  ==========================  ===========================================================================
``jsonl``      ``manifest.jsonl``          one JSON object per utterance: id, audio, text, duration, speaker, language,
                                           source, start, end and the quality measurements
``ljspeech``   ``metadata.csv``            ``id|text|text`` without a header, audio in ``wavs/<id>.wav`` (LJSpeech-1.1)
``hf``         ``metadata.jsonl``          Hugging Face ``audiofolder``: ``file_name``, ``text``, ``speaker``. Load with
                                           ``datasets.load_dataset("audiofolder", data_dir=out)``; this is also an input
                                           Irodori-TTS's ``prepare_manifest.py`` accepts (``--dataset <out>``)
``sbv2``       ``esd.list``                Style-Bert-VITS2: ``<id>.wav|speaker|JP|text``. Copy ``wavs/`` and ``esd.list``
                                           to ``Data/<model>/``; bare file names resolve under ``wavs/`` with its
                                           ``--correct_path`` option
``gptsovits``  ``gptsovits.list``          GPT-SoVITS: ``<absolute wav path>|speaker|ja|text``
``irodori``    ``irodori/manifest.jsonl``  Irodori-TTS training manifest with DACVAE latents (``text``, ``latent_path``,
                                           ``num_frames``, ``speaker_id``); needs ``irodori_tts`` installed and a GPU
=============  ==========================  ===========================================================================
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

Record = dict[str, Any]

SBV2_LANG = {"ja": "JP", "en": "EN", "zh": "ZH"}
GPTSOVITS_LANG = {"ja": "ja", "en": "en", "zh": "zh", "ko": "ko", "yue": "yue"}
MANIFEST_KEYS = ("snr_db", "clip_ratio", "bandwidth_hz", "silence_ratio", "loudness_lufs", "speaker_similarity",
                 "window_min_similarity", "avg_logprob", "no_speech_prob", "chars_per_sec", "dnsmos_ovrl", "gain_db")


def _clean(text: str) -> str:
    return " ".join(str(text).replace("|", " ").split())


def write_jsonl(records: Sequence[Record], out: Path, speaker: str, language: str) -> Path:
    p = out / "manifest.jsonl"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            row = {"id": r["id"], "audio": r["audio"], "text": r.get("text", ""), "duration": r["export_duration"],
                   "speaker": speaker, "language": language, "source": r["source"], "start": r["start"],
                   "end": r["end"]}
            row.update({k: r[k] for k in MANIFEST_KEYS if k in r})
            f.write(json.dumps(finite(row), ensure_ascii=False, allow_nan=False) + "\n")
    return p


def finite(obj: Any) -> Any:
    """NaN and infinities -> None, recursively (strict JSON)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    return obj


def write_ljspeech(records: Sequence[Record], out: Path, speaker: str, language: str) -> Path:
    p = out / "metadata.csv"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            t = _clean(r.get("text", ""))
            f.write(f"{r['id']}|{t}|{t}\n")
    return p


def write_hf(records: Sequence[Record], out: Path, speaker: str, language: str) -> Path:
    p = out / "metadata.jsonl"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps({"file_name": r["audio"], "text": r.get("text", ""), "speaker": speaker},
                               ensure_ascii=False) + "\n")
    return p


def write_sbv2(records: Sequence[Record], out: Path, speaker: str, language: str) -> Path:
    lang = SBV2_LANG.get(language)
    if lang is None:
        raise ValueError(f"Style-Bert-VITS2 supports {sorted(SBV2_LANG)}, not {language!r}")
    p = out / "esd.list"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(f"{Path(r['audio']).name}|{_clean(speaker)}|{lang}|{_clean(r.get('text', ''))}\n")
    return p


def write_gptsovits(records: Sequence[Record], out: Path, speaker: str, language: str) -> Path:
    lang = GPTSOVITS_LANG.get(language)
    if lang is None:
        raise ValueError(f"GPT-SoVITS supports {sorted(GPTSOVITS_LANG)}, not {language!r}")
    p = out / "gptsovits.list"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            path = (out / r["audio"]).resolve()
            f.write(f"{path}|{_clean(speaker)}|{lang}|{_clean(r.get('text', ''))}\n")
    return p


def write_irodori(records: Sequence[Record], out: Path, speaker: str, language: str,
                  codec_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim", device: str = "cuda") -> Path:
    """DACVAE latents and the training manifest, the way Irodori-TTS's ``prepare_manifest.py`` writes them
    (deterministic encode, -16 dB codec normalisation, ``irodori_tts.text_normalization.normalize_text``)."""
    import torch
    from irodori_tts.codec import DACVAECodec
    from irodori_tts.text_normalization import normalize_text

    from .audio import read_audio

    d = out / "irodori"
    lat_dir = d / "latents"
    lat_dir.mkdir(parents=True, exist_ok=True)
    codec = DACVAECodec.load(repo_id=codec_repo, device=device, deterministic_encode=True,
                             deterministic_decode=True, normalize_db=-16.0)
    p = d / "manifest.jsonl"
    try:
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            for r in records:
                text = normalize_text(r.get("text", "")).strip()
                if not text:
                    continue
                lp = lat_dir / f"{r['id']}.pt"
                if not lp.exists():
                    x, sr = read_audio(out / r["audio"])
                    with torch.inference_mode():
                        lat = codec.encode_waveform(torch.from_numpy(x)[None], sample_rate=sr)[0].cpu()
                    torch.save(lat, lp)
                else:
                    lat = torch.load(lp, map_location="cpu", weights_only=True)
                f.write(json.dumps({"text": text, "latent_path": f"latents/{lp.name}",
                                    "num_frames": int(lat.shape[0]), "speaker_id": f"vdb:{speaker}"},
                                   ensure_ascii=False) + "\n")
    finally:
        del codec
        from .stages import free_gpu

        free_gpu()
    return p


WRITERS: dict[str, Callable[..., Path]] = {
    "jsonl": write_jsonl,
    "ljspeech": write_ljspeech,
    "hf": write_hf,
    "sbv2": write_sbv2,
    "gptsovits": write_gptsovits,
    "irodori": write_irodori,
}


def write_manifests(records: Sequence[Record], out: Path, formats: Sequence[str], speaker: str,
                    language: str) -> dict[str, str]:
    """Write every requested format. Returns {format: path relative to ``out``}."""
    done: dict[str, str] = {}
    for fmt in formats:
        p = WRITERS[fmt](records, out, speaker, language)
        done[fmt] = p.relative_to(out).as_posix()
    return done
