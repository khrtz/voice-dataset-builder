"""Run the pipeline on a split of the demo corpus and score the selection against the known problems.

  python scripts/demo/evaluate.py --corpus eval/data/corpus --split dev --config eval/configs/default.toml \
      --out eval/out/dev_default --results eval/results/dev_default.json

Each utterance the pipeline cut is matched to the corpus item it overlaps most (``truth.json``). An utterance of
any kind other than ``clean`` should be dropped. Reported: precision and recall of "dropped", per kind the share
dropped and by which rules, the share of clean utterances kept, the purity of the kept set, the character error
rate of the kept transcripts against the script, and the estimated SNR of the noise and music items against the
SNR they were mixed at.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

from voice_dataset_builder import build, load_config
from voice_dataset_builder.export import finite

KINDS = ["clean", "noise", "music", "clip", "band", "other", "overlap", "music_only"]


def norm(s: str) -> str:
    from ja_whisper_guard import normalize

    return normalize(unicodedata.normalize("NFKC", s or ""))


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def score(utts: list[dict], truth: dict[str, list[dict]], split: str) -> dict:
    rows = []
    for u in utts:
        items = truth[f"{split}/{u['source']}"]
        best, ov = None, 0.0
        for it in items:
            o = overlap(u["start"], u["end"], it["start"] - 0.25, it["end"] + 0.25)
            if o > ov:
                best, ov = it, o
        kind = best["kind"] if best is not None and ov >= 0.3 * (u["end"] - u["start"]) else "none"
        row = {"source": u["source"], "start": u["start"], "end": u["end"], "kind": kind, "kept": u["kept"],
               "reasons": u["reasons"]}
        for k in ("snr_db", "clip_ratio", "bandwidth_hz", "silence_ratio", "loudness_lufs", "speaker_similarity",
                  "window_min_similarity", "avg_logprob", "no_speech_prob", "chars_per_sec", "text", "dnsmos_ovrl"):
            if k in u:
                row[k] = u[k]
        if best is not None:
            row["item"] = {k: best[k] for k in best if k not in ("other_text",)}
            row["covers_item"] = overlap(u["start"], u["end"], best["start"], best["end"]) / max(
                1e-6, best["end"] - best["start"])
        rows.append(row)
    bad = [r for r in rows if r["kind"] != "clean"]
    good = [r for r in rows if r["kind"] == "clean"]
    dropped = [r for r in rows if not r["kept"]]
    kept = [r for r in rows if r["kept"]]
    tp = sum(1 for r in bad if not r["kept"])

    def dur(rs):
        return sum(r["end"] - r["start"] for r in rs)

    by_kind = {}
    for k in KINDS + ["none"]:
        rs = [r for r in rows if r["kind"] == k]
        if not rs:
            continue
        reasons: dict[str, int] = {}
        for r in rs:
            for x in r["reasons"]:
                reasons[x] = reasons.get(x, 0) + 1
        by_kind[k] = {"segments": len(rs), "dropped": sum(1 for r in rs if not r["kept"]),
                      "dropped_share": round(sum(1 for r in rs if not r["kept"]) / len(rs), 3), "reasons": reasons}
    # transcripts of kept clean utterances that cover one whole sentence
    errs = chars = 0
    for r in kept:
        if r["kind"] == "clean" and r.get("covers_item", 0) >= 0.95 and r["item"].get("text"):
            ref, hyp = norm(r["item"]["text"]), norm(r.get("text", ""))
            errs += edit_distance(ref, hyp)
            chars += len(ref)
    clean_items = sum(1 for key, its in truth.items() if key.startswith(f"{split}/") for it in its
                      if it["kind"] == "clean")
    clean_items_kept = len({(r["source"], r["item"]["start"]) for r in kept if r["kind"] == "clean"})
    snr_pairs = [[r["item"]["snr_db"], r["snr_db"], r["kind"]] for r in rows
                 if r["kind"] in ("noise", "music") and "snr_db" in r.get("item", {}) and r.get("covers_item", 0) > 0.5]
    clean_snr = [r["snr_db"] for r in good if r.get("snr_db") is not None]
    return {
        "segments": len(rows), "degraded_segments": len(bad), "clean_segments": len(good),
        "drop_precision": round(tp / max(1, len(dropped)), 4),
        "drop_recall": round(tp / max(1, len(bad)), 4),
        "drop_precision_time": round(dur([r for r in bad if not r["kept"]]) / max(1e-9, dur(dropped)), 4),
        "drop_recall_time": round(dur([r for r in bad if not r["kept"]]) / max(1e-9, dur(bad)), 4),
        "clean_kept_share": round(sum(1 for r in good if r["kept"]) / max(1, len(good)), 4),
        "kept_purity": round(sum(1 for r in kept if r["kind"] == "clean") / max(1, len(kept)), 4),
        "clean_items": clean_items, "clean_items_kept": clean_items_kept,
        "cer_kept_clean": round(errs / max(1, chars), 4), "cer_chars": chars,
        "by_kind": by_kind, "snr_pairs": snr_pairs, "clean_snr": clean_snr, "rows": rows,
    }


def sweep(utts: list[dict], truth: dict, split: str, cfg) -> list[dict]:
    """Re-judge the same measurements with other speaker thresholds (no model runs again)."""
    from voice_dataset_builder import judge

    out = []
    grid = [("speaker", v) for v in np.round(np.arange(0.35, 0.701, 0.05), 2)] +            [("window", v) for v in np.round(np.arange(0.15, 0.501, 0.05), 2)]
    for which, v in grid:
        st = float(v) if which == "speaker" else cfg.speaker.threshold
        wt = float(v) if which == "window" else cfg.speaker.window_threshold
        us = []
        for u in utts:
            u2 = dict(u)
            u2["reasons"] = judge(u, cfg.quality, export_sr=cfg.export.sample_rate, speaker_threshold=st,
                                  window_threshold=wt)
            u2["kept"] = not u2["reasons"]
            us.append(u2)
        s = score(us, truth, split)
        out.append({"param": which, "value": float(v), **{k: s[k] for k in (
            "drop_precision", "drop_recall", "clean_kept_share", "kept_purity")},
                    "other_dropped": s["by_kind"].get("other", {}).get("dropped_share"),
                    "overlap_dropped": s["by_kind"].get("overlap", {}).get("dropped_share")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--no-speaker", action="store_true")
    ap.add_argument("--cache-dir", help="share the stage cache with another run (only the new stages run)")
    ap.add_argument("--rescore", action="store_true", help="only re-score an existing build (utterances.jsonl)")
    a = ap.parse_args()
    corpus = Path(a.corpus)
    cfg = load_config(a.config)
    if a.cache_dir:
        cfg.run.cache_dir = a.cache_dir
    if not a.no_speaker:
        cfg.speaker.references = [str(corpus / "enroll_target.wav")]
    truth = json.loads((corpus / "truth.json").read_text(encoding="utf-8"))
    t0 = time.time()
    if a.rescore:
        utts = [json.loads(ln) for ln in (Path(a.out) / "utterances.jsonl").read_text(encoding="utf-8").splitlines()]
        summary = json.loads((Path(a.out) / "summary.json").read_text(encoding="utf-8"))
        meta = json.loads((Path(a.out) / "build.json").read_text(encoding="utf-8"))
    else:
        res = build(corpus / a.split, a.out, cfg)
        utts, summary = res.utterances, res.summary
        meta = json.loads((Path(a.out) / "build.json").read_text(encoding="utf-8"))
    s = score(utts, truth, a.split)
    s["sweep"] = sweep(utts, truth, a.split, cfg)
    # level envelope of one recording, for the README's hero figure
    import soundfile as sf

    hero = sorted({u["source"] for u in utts})[0]
    x, sr = sf.read(corpus / a.split / hero, dtype="float32")
    hop = int(0.05 * sr)
    n = len(x) // hop
    env = 10 * np.log10((x[: n * hop].astype(np.float64).reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    s["hero_recording"] = hero
    s["envelopes"] = {hero: {"hop": 0.05, "rms_db": [round(float(v), 1) for v in env]}}
    s.update({"split": a.split, "config": Path(a.config).name, "speaker_stage": not a.no_speaker,
              "summary": summary, "timing_s": meta.get("timing_s"), "elapsed_s": round(time.time() - t0, 1),
              "versions": meta.get("versions"), "models": meta.get("models")})
    Path(a.results).parent.mkdir(parents=True, exist_ok=True)
    Path(a.results).write_text(json.dumps(finite(s), ensure_ascii=False, indent=1), encoding="utf-8")
    keys = ("segments", "degraded_segments", "drop_precision", "drop_recall", "clean_kept_share", "kept_purity",
            "cer_kept_clean")
    print(json.dumps({k: s[k] for k in keys}), file=sys.stderr)
    for k, v in s["by_kind"].items():
        print(f"  {k:11s} {v['dropped']:3d}/{v['segments']:3d} dropped  {v['reasons']}", file=sys.stderr)


if __name__ == "__main__":
    main()
