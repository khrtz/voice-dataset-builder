"""Make the README figures in docs/images/ from the evaluation results in eval/results/ (committed JSON).\n\n  python scripts/make_figures.py\n\nThe results come from scripts/demo/evaluate.py on the synthetic demo corpus (TTS voices with mixed-in problems).\n"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "docs" / "images"
RES = ROOT / "eval" / "results"
ACCENT = "#0a58ca"
GREY = "#8a8f98"
LIGHT = "#d5d8dd"
DARK = "#1c1f23"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white"})

KIND_LABEL = {"clean": "clean (should be kept)", "noise": "noise 0-10 dB", "music": "music 0-8 dB",
              "clip": "clipping", "band": "MP3 32k / 8 kHz", "other": "other voice", "overlap": "overlapping voice",
              "music_only": "music, no speech", "none": "no item"}


def load(name: str) -> dict:
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def box(ax, x, y, w, h, text, *, accent=False, dashed=False, size=13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", linewidth=1.6,
                                edgecolor=ACCENT if accent else "#555b63", facecolor="#eef3fc" if accent else "white",
                                linestyle="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=DARK, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#555b63", lw=1.4))


def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(15, 6.0))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6.0)
    ax.axis("off")
    top = [("ingest\nffmpeg, any format,\nnative sample rate", False),
           ("separate\nDemucs vocals\n(voicesieve)", True),
           ("segment\nSilero VAD, split\nat quiet points", False),
           ("speaker\nECAPA similarity,\nlowest window", True),
           ("transcribe\nWhisper with\nhallucination guard", False)]
    w, h, y, step = 2.6, 1.45, 3.9, 2.95
    for i, (t, dash) in enumerate(top):
        x = 0.2 + i * step
        box(ax, x, y, w, h, t, dashed=dash)
        if i:
            arrow(ax, x - (step - w), y + h / 2, x, y + h / 2)
    bottom = [("measure\nSNR, clipping, bandwidth,\nsilence, loudness, rate", True),
              ("judge\nnamed thresholds,\nevery reason kept", True),
              ("export\nmono wav, -20 LUFS,\npeak -1 dBFS", False),
              ("write\nmanifests, report,\ndata card, summary", False)]
    y2, w2, step2 = 1.25, 3.0, 3.45
    for i, (t, acc) in enumerate(bottom):
        x = 0.9 + i * step2
        box(ax, x, y2, w2, h, t, accent=acc)
        if i:
            arrow(ax, x - (step2 - w2), y2 + h / 2, x, y2 + h / 2)
    arrow(ax, 0.2 + 4 * step + w / 2, y, 0.9 + w2 / 2, y2 + h)
    ax.text(0.2, 5.65, "stage by stage over all input files; each result is cached per file (resume, add files, "
                       "change thresholds)", fontsize=13, color="#454b52")
    ax.text(0.2, 0.6, "dashed: optional (--separate, --speaker)    blue: no model; judging runs again whenever "
                      "a threshold changes", fontsize=12.5, color="#454b52")
    fig.savefig(OUT / "pipeline.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def hero(res: dict, rec: str) -> None:
    rows = [r for r in res["rows"] if r["source"] == rec]
    env = res.get("envelopes", {}).get(rec)
    end = max(r["end"] for r in rows) + 1
    fig = plt.figure(figsize=(14, 5.8))
    ax = fig.add_axes([0.13, 0.52, 0.58, 0.38])
    ax2 = fig.add_axes([0.13, 0.11, 0.58, 0.32], sharex=ax)
    if env:
        e = np.array(env["rms_db"])
        t = np.arange(len(e)) * env["hop"]
        ax.fill_between(t, -80, np.maximum(e, -80), color=LIGHT, linewidth=0)
    ax.set_ylim(-80, 0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title(f"input: {rec} ({end / 60:.1f} min, synthetic)", loc="left", fontsize=14)
    for r in rows:
        ax.axvspan(r["start"], r["end"], ymin=0.0, ymax=0.06, color=ACCENT if r["kept"] else GREY, lw=0)
    ax.tick_params(labelbottom=False)
    lanes = {}
    for r in rows:
        lab = "kept" if r["kept"] else r["reasons"][0]
        lanes.setdefault(lab, []).append(r)
    order = ["kept"] + sorted([k for k in lanes if k != "kept"], key=lambda k: -len(lanes[k]))
    for i, lab in enumerate(order):
        for r in lanes[lab]:
            ax2.add_patch(Rectangle((r["start"], i + 0.15), r["end"] - r["start"], 0.7,
                                    color=ACCENT if lab == "kept" else GREY, lw=0))
    ax2.set_yticks(np.arange(len(order)) + 0.5, order, fontsize=12)
    ax2.set_ylim(len(order), 0)
    ax2.set_xlim(0, end)
    ax2.set_xlabel("time (s)")
    ax2.set_title("utterances: kept, or dropped with the first reason", loc="left", fontsize=14)
    s = res["summary"]
    side = fig.add_axes([0.745, 0.11, 0.245, 0.79])
    side.axis("off")
    side.add_patch(Rectangle((0, 0), 1, 1, fill=False, edgecolor="#555b63", lw=1.4))
    lines = [("output (whole test split)", 14, DARK, "bold"),
             (f"{s['kept']} of {s['utterances']} utterances kept", 13, ACCENT, "bold"),
             (f"{s['kept_seconds'] / 60:.1f} of {s['total_seconds'] / 60:.1f} min", 13, DARK, "normal"),
             ("", 8, DARK, "normal"),
             ("utterances with a problem", 12, DARK, "normal"),
             (f"  mixed in, dropped: {res['drop_recall'] * 100:.0f} %", 12, DARK, "normal"),
             (f"clean utterances kept: {res['clean_kept_share'] * 100:.0f} %", 12, DARK, "normal"),
             ("", 8, DARK, "normal"),
             ("wavs/ (44.1 kHz, -20 LUFS)", 11.5, "#454b52", "normal"),
             ("manifest.jsonl, metadata.csv", 11.5, "#454b52", "normal"),
             ("esd.list, gptsovits.list", 11.5, "#454b52", "normal"),
             ("utterances.csv, report.html", 11.5, "#454b52", "normal"),
             ("DATACARD.md, summary.json", 11.5, "#454b52", "normal")]
    y = 0.94
    for text, size, color, weight in lines:
        side.text(0.06, y, text, fontsize=size, color=color, weight=weight, va="top")
        y -= 0.072 if size > 9 else 0.035
    fig.savefig(OUT / "hero.png", dpi=100)
    plt.close(fig)


def detection(res: dict, res_sep: dict | None) -> None:
    kinds = [k for k in ["noise", "music", "clip", "band", "other", "overlap", "music_only"] if k in res["by_kind"]]
    fig, ax = plt.subplots(figsize=(12, 5.4))
    y = np.arange(len(kinds) + 1)
    vals = [res["by_kind"][k]["dropped_share"] * 100 for k in kinds]
    clean = res["by_kind"]["clean"]
    vals.append((1 - clean["dropped_share"]) * 100)
    hgt = 0.38 if res_sep else 0.6
    ax.barh(y - (hgt / 2 if res_sep else 0), vals, height=hgt, color=[ACCENT] * len(kinds) + ["#3d7a3d"],
            label="default")
    if res_sep:
        vs = [res_sep["by_kind"][k]["dropped_share"] * 100 if k in res_sep["by_kind"] else None for k in kinds]
        vs.append((1 - res_sep["by_kind"]["clean"]["dropped_share"]) * 100)
        ax.barh(y + hgt / 2, [v or 0 for v in vs], height=hgt, color=LIGHT, label="with --separate")
        for yi, v in zip(y, vs):
            ax.text((v or 0) + 1, yi + hgt / 2, "no utterance cut" if v is None else f"{v:.0f}", va="center",
                    fontsize=11, color="#454b52")
    for yi, v in zip(y, vals):
        ax.text(v + 1, yi - (hgt / 2 if res_sep else 0), f"{v:.0f}", va="center", fontsize=12)
    labels = [f"{KIND_LABEL[k]}  (n={res['by_kind'][k]['segments']})" for k in kinds]
    labels.append(f"clean: kept  (n={clean['segments']})")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("% of utterances dropped (last row: % of clean utterances kept)")
    if res_sep:
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "detection.png", dpi=100)
    plt.close(fig)


def metrics(res: dict) -> None:
    from voice_dataset_builder.report import METRICS

    cfg = json.loads((RES / "config_used.json").read_text(encoding="utf-8")) if (RES / "config_used.json").exists() \
        else None
    from voice_dataset_builder.config import BuildConfig
    from voice_dataset_builder.report import threshold

    cfg = cfg or BuildConfig().to_dict()
    keys = ["snr_db", "bandwidth_hz", "clip_ratio", "speaker_similarity", "window_min_similarity", "chars_per_sec"]
    spec = {m[0]: m for m in METRICS}
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2))
    for ax, key in zip(axes.flat, keys):
        _k, label, scale, lo, hi = spec[key]
        clean = np.array([r[key] for r in res["rows"] if r["kind"] == "clean" and r.get(key) is not None]) * scale
        bad = np.array([r[key] for r in res["rows"] if r["kind"] != "clean" and r.get(key) is not None]) * scale
        allv = np.concatenate([clean, bad])
        a, b = np.percentile(allv, 0.5), np.percentile(allv, 99.5)
        if key == "clip_ratio":
            a, b = 0, max(1.0, b)
        bins = np.linspace(a, b, 31)
        ax.hist([np.clip(clean, a, b), np.clip(bad, a, b)], bins=bins, stacked=True, color=[ACCENT, LIGHT],
                label=["clean items", "items with a problem"], edgecolor="white", linewidth=0.4)
        for t in (threshold(cfg, lo, key), threshold(cfg, hi, key)):
            if t is not None:
                ax.axvline(t * scale, color=DARK, linestyle="--", lw=1.4)
        ax.set_title(label, loc="left", fontsize=13)
        ax.tick_params(labelsize=11)
    axes.flat[0].legend(frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "metrics.png", dpi=100)
    plt.close(fig)


def snr_cal(res: dict) -> None:
    p = np.array([[a, b] for a, b, _k in res["snr_pairs"]])
    kinds = [k for _a, _b, k in res["snr_pairs"]]
    fig, ax = plt.subplots(figsize=(7, 5.6))
    for k, c, m in (("noise", ACCENT, "o"), ("music", GREY, "s")):
        sel = np.array([x == k for x in kinds])
        if sel.any():
            ax.scatter(p[sel, 0], p[sel, 1], color=c, marker=m, s=46, label=f"{k} mixed in")
    lim = [min(-2, p.min() - 2), p.max() + 3]
    ax.plot(lim, lim, color=DARK, lw=1, ls=":")
    ax.set_xlabel("SNR it was mixed at (dB)")
    ax.set_ylabel("estimated SNR (dB)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "snr.png", dpi=100)
    plt.close(fig)


def sweep(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    defaults = {"speaker": 0.45, "window": 0.25}
    titles = {"speaker": "speaker.threshold (whole utterance)", "window": "speaker.window_threshold (lowest 1.5 s window)"}
    for ax, which in zip(axes, ("speaker", "window")):
        rows = [r for r in res["sweep"] if r["param"] == which]
        v = [r["value"] for r in rows]
        ax.plot(v, [r["drop_recall"] * 100 for r in rows], color=ACCENT, lw=2.4, marker="o",
                label="problem utterances dropped")
        ax.plot(v, [r["clean_kept_share"] * 100 for r in rows], color=DARK, lw=1.8, ls="--", marker="s",
                label="clean utterances kept")
        ax.plot(v, [(r["other_dropped"] or 0) * 100 for r in rows], color=GREY, lw=1.6, marker="^",
                label="other voice dropped")
        ax.plot(v, [(r["overlap_dropped"] or 0) * 100 for r in rows], color=GREY, lw=1.6, ls=":", marker="v",
                label="overlapping voice dropped")
        ax.axvline(defaults[which], color=LIGHT, lw=6, zorder=0)
        ax.set_title(titles[which], loc="left", fontsize=13)
        ax.set_xlabel("threshold (default shaded)")
    axes[0].set_ylabel("%")
    axes[0].set_ylim(0, 104)
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=12, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "sweep.png", dpi=100)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline()
    if not (RES / "test_default.json").exists():
        print("no eval/results/test_default.json: only the pipeline figure was made")
        return
    res = load("test_default")
    sep = load("test_separate") if (RES / "test_separate.json").exists() else None
    hero(res, res.get("hero_recording", sorted({r["source"] for r in res["rows"]})[0]))
    detection(res, sep)
    metrics(res)
    snr_cal(res)
    sweep(res)


if __name__ == "__main__":
    main()
