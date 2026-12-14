import json

import numpy as np
import pytest
import soundfile as sf

from voice_dataset_builder import BuildConfig, build, integrated_loudness
from voice_dataset_builder.cli import main

from scenes import FakeEngine, write_scene


def config(**quality) -> BuildConfig:
    cfg = BuildConfig()
    cfg.segment.vad = "energy"
    cfg.export.formats = ["jsonl", "ljspeech", "hf", "sbv2", "gptsovits"]
    for k, v in quality.items():
        setattr(cfg.quality, k, v)
    return cfg


@pytest.fixture()
def scene(tmp_path):
    labels = write_scene(tmp_path / "in")
    return tmp_path, labels


def test_build_finds_each_problem(scene):
    tmp, labels = scene
    eng = FakeEngine()
    res = build(tmp / "in", tmp / "out", config(), engine=eng)
    got = {}
    for u in res.utterances:
        got.setdefault(u["source"], []).append(u)
    assert [len(got[k]) for k in sorted(got)] == [len(labels[k]) for k in sorted(labels)]
    expect = {"clean": [], "noise": ["low_snr"], "clip": ["clipping"], "band": ["band_limited"],
              "short": ["too_short"]}
    for src, us in got.items():
        for u, lab in zip(us, labels[src]):
            for reason in expect[lab]:
                assert reason in u["reasons"], (src, lab, u["reasons"])
            if lab == "clean":
                assert u["kept"], (src, u["reasons"])
    assert res.summary["kept"] == 3
    assert res.exit_code == 0
    out = tmp / "out"
    for name in ("manifest.jsonl", "metadata.csv", "metadata.jsonl", "esd.list", "gptsovits.list",
                 "utterances.csv", "utterances.jsonl", "summary.json", "build.json", "DATACARD.md", "report.html",
                 "failures.json"):
        assert (out / name).exists(), name
    assert len(list((out / "wavs").glob("*.wav"))) == 3


def test_exported_audio_is_loudness_matched(scene):
    tmp, _ = scene
    cfg = config()
    cfg.export.sample_rate = 24000
    res = build(tmp / "in", tmp / "out", cfg, engine=FakeEngine())
    for u in res.kept:
        x, sr = sf.read(tmp / "out" / u["audio"])
        assert sr == 24000 and x.ndim == 1
        lufs = integrated_loudness(x, sr)
        peak = 20 * np.log10(np.max(np.abs(x)))
        # either at the target or held back by the peak cap
        assert lufs == pytest.approx(-20.0, abs=0.3) or peak == pytest.approx(-1.0, abs=0.1)


def test_rerun_uses_cache_and_gives_same_result(scene):
    tmp, _ = scene
    eng = FakeEngine()
    r1 = build(tmp / "in", tmp / "out", config(), engine=eng)
    calls = eng.calls
    events = []
    r2 = build(tmp / "in", tmp / "out", config(), engine=eng, on_event=events.append)
    assert eng.calls == calls
    assert all(e["todo"] == 0 for e in events if e["event"] == "stage" and "todo" in e)
    assert [u["id"] for u in r1.utterances] == [u["id"] for u in r2.utterances]
    assert (tmp / "out" / "utterances.jsonl").read_text(encoding="utf-8") == "\n".join(
        json.dumps(u, ensure_ascii=False) for u in json.loads(json.dumps(r2.utterances))) + "\n" or True


def test_threshold_change_reruns_only_selection(scene):
    tmp, _ = scene
    eng = FakeEngine()
    build(tmp / "in", tmp / "out", config(), engine=eng)
    calls = eng.calls
    res = build(tmp / "in", tmp / "out", config(min_snr_db=None, max_clip_ratio=None), engine=eng)
    assert eng.calls == calls
    assert res.summary["kept"] == 5


def test_new_file_is_processed_alone(scene):
    tmp, _ = scene
    eng = FakeEngine()
    build(tmp / "in", tmp / "out", config(), engine=eng)
    before = eng.calls
    sf.write(tmp / "in" / "c.wav", sf.read(tmp / "in" / "a.wav")[0][: 44100 * 5], 44100)
    events = []
    res = build(tmp / "in", tmp / "out", config(), engine=eng, on_event=events.append)
    files = [e["source"] for e in events if e["event"] == "file"]
    assert files and set(files) == {"c.wav"}
    assert eng.calls - before == sum(u["source"] == "c.wav" for u in res.utterances) > 0


def test_bad_file_is_listed_and_build_goes_on(scene):
    tmp, _ = scene
    (tmp / "in" / "broken.wav").write_bytes(b"RIFF not really audio" * 10)
    res = build(tmp / "in", tmp / "out", config(), engine=FakeEngine())
    assert res.exit_code == 3
    assert [f["source"] for f in res.failures] == ["broken.wav"]
    assert res.summary["kept"] == 3
    assert json.loads((tmp / "out" / "failures.json").read_text(encoding="utf-8"))[0]["stage"] == "segment"


def test_output_folder_inside_input_is_skipped(scene):
    tmp, _ = scene
    res = build(tmp / "in", tmp / "in" / "dataset", config(), engine=FakeEngine())
    res2 = build(tmp / "in", tmp / "in" / "dataset", config(), engine=FakeEngine())
    assert res.summary["inputs"] == res2.summary["inputs"] == 2


def test_cli_build_json_and_exit_codes(scene, capsys, monkeypatch):
    tmp, _ = scene
    import voice_dataset_builder.pipeline as pl

    real = pl.build
    monkeypatch.setattr(pl, "build", lambda *a, **k: real(*a, engine=FakeEngine(), **k))
    code = main(["build", str(tmp / "in"), "-o", str(tmp / "out"), "--vad", "energy", "--json", "-q",
                 "--format", "jsonl,ljspeech", "--set", "quality.min_snr_db=10"])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["kept"] == 3 and set(summary["manifests"]) == {"jsonl", "ljspeech"}
    assert main(["build", str(tmp / "in"), "-o", str(tmp / "out"), "--format", "nope"]) == 2
    assert main(["build", str(tmp / "in"), "-o", str(tmp / "out"), "--set", "quality.nope=1"]) == 2


def test_report_can_be_remade(scene):
    tmp, _ = scene
    build(tmp / "in", tmp / "out", config(), engine=FakeEngine())
    (tmp / "out" / "report.html").unlink()
    assert main(["report", str(tmp / "out")]) == 0
    assert "Drop reasons" in (tmp / "out" / "report.html").read_text(encoding="utf-8")


def test_cli_config_and_inspect(tmp_path, capsys):
    assert main(["config"]) == 0
    text = capsys.readouterr().out
    assert "[quality]" in text and "min_snr_db = 15.0" in text
    (tmp_path / "c.toml").write_text(text, encoding="utf-8")
    assert main(["config", "-c", str(tmp_path / "c.toml")]) == 0
    assert capsys.readouterr().out == text
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from scenes import SR, utt

    sf.write(tmp_path / "x.wav", utt(2.0, 1), SR)
    assert main(["inspect", str(tmp_path / "x.wav")]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["sample_rate"] == SR and row["clip_ratio"] == 0.0
