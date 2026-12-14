import json
import math

import numpy as np
import pytest

from voice_dataset_builder import (
    BuildConfig, ConfigError, QualityThresholds, config_from_dict, dump_toml, guard_transcript, judge, load_config,
    utterances, write_manifests,
)
from voice_dataset_builder.config import set_override
from voice_dataset_builder.segment import EnergyVAD
from voice_dataset_builder.stages import Dnsmos


# ---------------------------------------------------------------- config

def test_toml_round_trip_and_partial_files(tmp_path):
    cfg = BuildConfig()
    cfg.export.formats = ["jsonl", "sbv2"]
    cfg.quality.min_snr_db = 20.0
    p = tmp_path / "vdb.toml"
    p.write_text(dump_toml(cfg), encoding="utf-8")
    back = load_config(p)
    assert back.to_dict() == cfg.to_dict()
    assert back.digest() == cfg.digest()
    p.write_text("[quality]\nmin_snr_db = 12\n", encoding="utf-8")
    part = load_config(p)
    assert part.quality.min_snr_db == 12 and part.export.sample_rate == 44100


def test_yaml_config(tmp_path):
    p = tmp_path / "vdb.yaml"
    p.write_text("export:\n  sample_rate: 24000\n  formats: [jsonl, gptsovits]\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.export.sample_rate == 24000 and cfg.export.formats == ["jsonl", "gptsovits"]


@pytest.mark.parametrize("data", [{"nope": {}}, {"quality": {"min_snr": 3}}, {"export": {"formats": ["x"]}},
                                  {"segment": {"mode": "words"}}, {"quality": 3}])
def test_bad_configs_are_rejected(data):
    with pytest.raises(ConfigError):
        config_from_dict(data)


def test_set_override():
    cfg = BuildConfig()
    set_override(cfg, "quality.min_snr_db", 25)
    assert cfg.quality.min_snr_db == 25
    with pytest.raises(ConfigError):
        set_override(cfg, "quality", 1)


# ---------------------------------------------------------------- rules

GOOD = {"duration": 3.0, "snr_db": 40.0, "clip_ratio": 0.0, "bandwidth_hz": 22050.0, "silence_ratio": 0.1,
        "loudness_lufs": -25.0}


def j(**kw):
    return judge({**GOOD, **kw}, QualityThresholds(), export_sr=44100)


def test_each_rule():
    assert j() == []
    assert j(duration=0.5) == ["too_short"]
    assert j(duration=25.0) == ["too_long"]
    assert j(snr_db=5.0) == ["low_snr"]
    assert j(snr_db=float("nan")) == ["low_snr"]
    assert j(clip_ratio=0.01) == ["clipping"]
    assert j(bandwidth_hz=16000.0) == ["band_limited"]
    assert judge({**GOOD, "bandwidth_hz": 16000.0}, QualityThresholds(), export_sr=24000) == []
    assert j(silence_ratio=0.7) == ["too_much_silence"]
    assert j(loudness_lufs=-60.0) == ["too_quiet"]
    assert j(speaker_similarity=0.3, window_min_similarity=0.5) == ["other_speaker"]
    assert j(speaker_similarity=0.6, window_min_similarity=0.1) == ["overlap"]
    assert j(text="", asr_rejected=True) == ["no_transcript"]
    assert j(text="こんにちは", no_speech_prob=0.9, avg_logprob=-0.3, chars_per_sec=5.0) == ["no_speech"]
    assert j(text="こんにちは", no_speech_prob=0.1, avg_logprob=-1.5, chars_per_sec=5.0) == ["low_asr_confidence"]
    assert j(text="こ", chars_per_sec=0.5) == ["speech_rate_low"]
    assert j(text="こんにちは", chars_per_sec=20.0) == ["speech_rate_high"]
    assert j(dnsmos_ovrl=2.0) == ["low_mos"]
    assert set(j(duration=0.5, snr_db=3.0)) == {"too_short", "low_snr"}


def test_disabled_rule_and_override_of_speaker_threshold():
    q = QualityThresholds(min_snr_db=None, min_speaker_similarity=0.2)
    assert judge({**GOOD, "snr_db": 1.0, "speaker_similarity": 0.3}, q, export_sr=44100) == []


# ---------------------------------------------------------------- segmentation

def test_energy_vad_and_padding_never_overlaps():
    sr = 16000
    x = np.zeros(sr * 6, dtype=np.float32)
    t = np.arange(sr) / sr
    for s in (0.5, 1.6, 4.0):  # the first two are 0.1 s apart
        x[int(s * sr): int(s * sr) + sr // 2] = 0.3 * np.sin(2 * np.pi * 200 * t[: sr // 2])
    vad = EnergyVAD(min_silence=0.05)
    regions = vad(x, sr)
    assert len(regions) == 3
    cfg = BuildConfig().segment
    cfg.min_gap = 0.05
    cfg.pad = 0.3
    spans = utterances(x, regions, cfg)
    assert len(spans) == 3
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert spans[0][0] == pytest.approx(0.2, abs=0.03)


# ---------------------------------------------------------------- transcripts

def test_guard_removes_hallucinated_closing_line():
    t = guard_transcript([{"start": 0, "end": 2, "text": "ご視聴ありがとうございました", "avg_logprob": -0.4,
                           "no_speech_prob": 0.7}])
    assert t.rejected and t.text == "" and t.guard == ["phrase"]
    ok = guard_transcript([{"start": 0, "end": 2, "text": "今日は晴れています。", "avg_logprob": -0.2,
                            "no_speech_prob": 0.01}])
    assert not ok.rejected and ok.text == "今日は晴れています。"
    assert guard_transcript([]).text == ""


def test_dnsmos_applies_the_calibration_polynomials():
    class Session:
        def __init__(self):
            self.shapes = []

        def run(self, _names, feeds):
            self.shapes.append(feeds["input_1"].shape)
            return [np.array([[3.0, 3.5, 2.8]], dtype=np.float32)]

    s = Session()
    m = Dnsmos(BuildConfig().mos, session=s)(np.ones(16000 * 2, dtype=np.float32) * 0.1)
    assert s.shapes and set(s.shapes) == {(1, 144160)}
    assert m["dnsmos_ovrl"] == pytest.approx(-0.06766283 * 2.8 ** 2 + 1.11546468 * 2.8 + 0.04602535, abs=1e-3)


# ---------------------------------------------------------------- manifests

def recs():
    return [{"id": "a_00001000", "audio": "wavs/a_00001000.wav", "text": "こんにちは|世界", "export_duration": 2.0,
             "source": "a.wav", "start": 1.0, "end": 3.0, "snr_db": float("nan"), "duration": 2.0}]


def test_manifest_formats(tmp_path):
    done = write_manifests(recs(), tmp_path, ["jsonl", "ljspeech", "hf", "sbv2", "gptsovits"], "spk", "ja")
    assert set(done) == {"jsonl", "ljspeech", "hf", "sbv2", "gptsovits"}
    row = json.loads((tmp_path / "manifest.jsonl").read_text(encoding="utf-8"))
    assert row["snr_db"] is None and row["audio"] == "wavs/a_00001000.wav"
    assert (tmp_path / "metadata.csv").read_text(encoding="utf-8") == "a_00001000|こんにちは 世界|こんにちは 世界\n"
    assert json.loads((tmp_path / "metadata.jsonl").read_text(encoding="utf-8")) == {
        "file_name": "wavs/a_00001000.wav", "text": "こんにちは|世界", "speaker": "spk"}
    assert (tmp_path / "esd.list").read_text(encoding="utf-8") == "a_00001000.wav|spk|JP|こんにちは 世界\n"
    line = (tmp_path / "gptsovits.list").read_text(encoding="utf-8").strip().split("|")
    assert line[1:] == ["spk", "ja", "こんにちは 世界"] and line[0].endswith("a_00001000.wav")
    assert (tmp_path / "wavs").resolve().as_posix() in line[0].replace("\\", "/")


def test_unsupported_language_for_sbv2(tmp_path):
    with pytest.raises(ValueError):
        write_manifests(recs(), tmp_path, ["sbv2"], "spk", "fr")


def test_nan_safe_json():
    from voice_dataset_builder.export import finite

    assert finite({"a": [1.0, float("inf"), {"b": float("nan")}]}) == {"a": [1.0, None, {"b": None}]}
    assert math.isnan(float("nan"))
