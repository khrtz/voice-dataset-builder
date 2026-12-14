"""End-to-end with the real models (Silero VAD, ECAPA, Whisper). Deselected by default: run with ``pytest -m model``.

Uses the demo corpus when it exists (``scripts/demo/``: TTS sentences, needs Irodori-TTS to make), else skips.
"""

from pathlib import Path

import pytest

from voice_dataset_builder import BuildConfig, build

CORPUS = Path(__file__).resolve().parents[1] / "eval" / "data" / "corpus"
pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def one_recording():
    rec = CORPUS / "dev" / "rec_00.wav"
    if not rec.exists():
        pytest.skip("demo corpus not built (scripts/demo/mix.py)")
    return rec


def test_full_pipeline_on_one_recording(one_recording, tmp_path):
    cfg = BuildConfig()
    cfg.speaker.references = [str(CORPUS / "enroll_target.wav")]
    res = build(one_recording, tmp_path / "out", cfg)
    assert res.exit_code == 0
    assert res.summary["kept"] > 5
    kept = res.kept
    assert all(u["text"] for u in kept)
    assert all(u["speaker_similarity"] >= 0.45 for u in kept)
    # second run: everything cached
    events = []
    build(one_recording, tmp_path / "out", cfg, on_event=events.append)
    assert not [e for e in events if e["event"] == "file"]
