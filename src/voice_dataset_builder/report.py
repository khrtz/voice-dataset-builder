"""The data card (``DATACARD.md``) and the HTML report (``report.html``) of a built dataset.

Both are made from ``utterances.jsonl``, ``summary.json`` and ``build.json``, so ``vdb report <out>`` can redo them.
Figures need matplotlib (``[report]`` extra); without it the report has tables only.
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .quality import REASONS

ACCENT = "#0a58ca"
GREY = "#8a8f98"
LIGHT = "#d5d8dd"

# key, label, unit scale, (config section, low threshold key), (section, high threshold key)
METRICS: list[tuple[str, str, float, tuple[str, str] | None, tuple[str, str] | None]] = [
    ("duration", "duration (s)", 1.0, ("quality", "min_duration"), ("quality", "max_duration")),
    ("snr_db", "estimated SNR (dB)", 1.0, ("quality", "min_snr_db"), None),
    ("clip_ratio", "clipped samples (%)", 100.0, None, ("quality", "max_clip_ratio")),
    ("bandwidth_hz", "effective bandwidth (kHz)", 0.001, ("quality", "min_bandwidth_ratio"), None),
    ("silence_ratio", "silent frames (share)", 1.0, None, ("quality", "max_silence_ratio")),
    ("loudness_lufs", "loudness before export (LUFS)", 1.0, ("quality", "min_loudness_lufs"), None),
    ("chars_per_sec", "speech rate (characters/s)", 1.0, ("quality", "min_chars_per_sec"),
     ("quality", "max_chars_per_sec")),
    ("avg_logprob", "Whisper avg_logprob", 1.0, ("quality", "min_avg_logprob"), None),
    ("no_speech_prob", "Whisper no_speech_prob", 1.0, None, ("quality", "max_no_speech_prob")),
    ("speaker_similarity", "similarity to the target speaker", 1.0, ("speaker", "threshold"), None),
    ("window_min_similarity", "lowest window similarity", 1.0, ("speaker", "window_threshold"), None),
    ("dnsmos_ovrl", "DNSMOS OVRL", 1.0, ("quality", "min_dnsmos_ovrl"), None),
]


def _vals(recs: Sequence[dict[str, Any]], key: str, kept: bool | None = None) -> np.ndarray:
    out = []
    for r in recs:
        if kept is not None and r["kept"] != kept:
            continue
        v = r.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None and math.isfinite(v):
            out.append(float(v))
    return np.array(out)


def threshold(cfg: dict[str, Any], ref: tuple[str, str] | None, key: str) -> float | None:
    if ref is None:
        return None
    sec, name = ref
    v = cfg.get(sec, {}).get(name)
    if sec == "quality" and name == "min_speaker_similarity":
        v = v if v is not None else cfg["speaker"]["threshold"]
    if v is None:
        return None
    if key == "bandwidth_hz":
        return float(v) * cfg["export"]["sample_rate"] / 2
    if key == "speaker_similarity" and cfg["quality"].get("min_speaker_similarity") is not None:
        return float(cfg["quality"]["min_speaker_similarity"])
    if key == "window_min_similarity" and cfg["quality"].get("min_window_similarity") is not None:
        return float(cfg["quality"]["min_window_similarity"])
    return float(v)


def distribution(recs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Percentiles of each measurement over the kept utterances."""
    rows = []
    for key, label, _s, _lo, _hi in METRICS:
        v = _vals(recs, key, kept=True)
        if v.size == 0:
            continue
        p = np.percentile(v, [0, 5, 50, 95, 100])
        rows.append({"key": key, "label": label, "n": int(v.size), "min": p[0], "p5": p[1], "median": p[2],
                     "p95": p[3], "max": p[4]})
    return rows


def _fmt(v: float) -> str:
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.3g}"


def _style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#444444", "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white"})


def plot_histograms(recs: Sequence[dict[str, Any]], cfg: dict[str, Any], path: str | Path | None = None,
                    keys: Sequence[str] | None = None, ncols: int = 3) -> Any:
    """Histograms of each measurement, kept (accent) and dropped (grey) stacked, with the thresholds."""
    _style()
    import matplotlib.pyplot as plt

    specs = [m for m in METRICS if (keys is None or m[0] in keys) and _vals(recs, m[0]).size]
    if not specs:
        return None
    nrows = math.ceil(len(specs) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.0 * nrows), squeeze=False)
    for ax, (key, label, scale, lo, hi) in zip(axes.flat, specs):
        k, d = _vals(recs, key, True) * scale, _vals(recs, key, False) * scale
        allv = np.concatenate([k, d])
        lo_t, hi_t = threshold(cfg, lo, key), threshold(cfg, hi, key)
        a, b = float(np.percentile(allv, 0.5)), float(np.percentile(allv, 99.5))
        for t in (lo_t, hi_t):
            if t is not None:
                a, b = min(a, t * scale), max(b, t * scale)
        if b <= a:
            a, b = a - 0.5, b + 0.5
        pad = (b - a) * 0.05
        bins = np.linspace(a - pad, b + pad, 31)
        ax.hist([np.clip(k, bins[0], bins[-1]), np.clip(d, bins[0], bins[-1])], bins=bins, stacked=True,
                color=[ACCENT, LIGHT], label=["kept", "dropped"], edgecolor="white", linewidth=0.4)
        for t in (lo_t, hi_t):
            if t is not None:
                ax.axvline(t * scale, color="#222222", linestyle="--", linewidth=1.2)
        ax.set_title(label, fontsize=12, loc="left")
        ax.tick_params(labelsize=10)
    for ax in list(axes.flat)[len(specs):]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=100)
        plt.close(fig)
    return fig


def plot_reasons(summary: dict[str, Any], path: str | Path | None = None) -> Any:
    """Utterances per drop reason (all reasons, and the share where it was the only reason)."""
    _style()
    import matplotlib.pyplot as plt

    reasons = summary.get("drop_reasons", {})
    if not reasons:
        return None
    items = sorted(reasons.items(), key=lambda kv: kv[1])
    sole = summary.get("drop_reasons_sole", {})
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(items) + 1.2))
    y = np.arange(len(items))
    ax.barh(y, [v for _k, v in items], color=LIGHT, label="all utterances with this reason")
    ax.barh(y, [sole.get(k, 0) for k, _v in items], color=ACCENT, label="this was the only reason")
    ax.set_yticks(y, [k for k, _v in items])
    ax.set_xlabel("utterances")
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=100)
        plt.close(fig)
    return fig


def _img(fig: Any) -> str:
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _toml(cfg: dict[str, Any]) -> str:
    from .config import config_from_dict, dump_toml

    try:
        return dump_toml(config_from_dict(cfg))
    except Exception:  # an older build.json with keys this version does not know
        return json.dumps(cfg, indent=1, ensure_ascii=False)


def write_datacard(out: Path, recs: Sequence[dict[str, Any]], summary: dict[str, Any], meta: dict[str, Any]) -> Path:
    cfg = meta["config"]
    ec = cfg["export"]
    lines = [f"# Dataset card: {out.name}", "",
             f"Built by voice-dataset-builder {meta['versions'].get('voice-dataset-builder', '?')} "
             f"on {meta['finished'][:10]}. Configuration digest `{meta['config_digest']}`.", "",
             "## Contents", "",
             "| item | value |", "| --- | --- |",
             f"| utterances kept | {summary['kept']} of {summary['utterances']} |",
             f"| audio kept | {summary['kept_seconds'] / 3600:.3f} h ({summary['kept_seconds'] / 60:.1f} min) |",
             f"| audio measured | {summary['total_seconds'] / 3600:.3f} h |",
             f"| input files | {summary['inputs']} ({summary['inputs_failed']} failed) |",
             f"| format | {ec['sample_rate']} Hz mono 16-bit wav, loudness "
             f"{ec['loudness_lufs'] if ec['loudness_lufs'] is not None else 'unchanged'} LUFS, peak <= "
             f"{ec['peak_dbfs']} dBFS |",
             f"| speaker / language | {ec['speaker_name']} / {ec['language']} |",
             f"| manifests | {', '.join(f'`{v}`' for v in summary.get('manifests', {}).values())} |", ""]
    lines += ["## Measurements of the kept utterances", "",
              "| measurement | n | min | p5 | median | p95 | max |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for d in distribution(recs):
        lines.append(f"| {d['label']} | {d['n']} | {_fmt(d['min'])} | {_fmt(d['p5'])} | {_fmt(d['median'])} | "
                     f"{_fmt(d['p95'])} | {_fmt(d['max'])} |")
    lines += ["", "## Why utterances were dropped", "",
              "An utterance can have several reasons. \"Only reason\" counts the utterances that broke that rule alone.",
              "", "| reason | utterances | only reason | rule |", "| --- | ---: | ---: | --- |"]
    for k, v in sorted(summary.get("drop_reasons", {}).items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{k}` | {v} | {summary.get('drop_reasons_sole', {}).get(k, 0)} | {REASONS.get(k, '')} |")
    lines += ["", "## Sources", "", "| source | utterances | kept | kept minutes |", "| --- | ---: | ---: | ---: |"]
    for src, p in summary.get("per_source", {}).items():
        lines.append(f"| {src} | {p['utterances']} | {p['kept']} | {p['kept_seconds'] / 60:.1f} |")
    lines += ["", "## Software and models", "", "| component | version |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in meta.get("versions", {}).items()]
    lines += ["", "| stage | model |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in meta.get("models", {}).items()]
    lines += ["", "## Settings", "", "```toml", _toml(cfg).rstrip(), "```", ""]
    p = out / "DATACARD.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def write_report(out: Path, recs: Sequence[dict[str, Any]], summary: dict[str, Any], meta: dict[str, Any],
                 max_rows: int = 3000) -> Path:
    cfg = meta["config"]
    figs: list[tuple[str, str]] = []
    try:
        f = plot_reasons(summary)
        if f is not None:
            figs.append(("Drop reasons", _img(f)))
        f = plot_histograms(recs, cfg)
        if f is not None:
            figs.append(("Measurements and thresholds (dashed)", _img(f)))
    except ImportError:
        figs = []
    e = html.escape
    rows = []
    for r in list(recs)[:max_rows]:
        audio = f'<audio controls preload="none" src="{e(r["audio"])}"></audio>' if r.get("audio") else ""
        status = "kept" if r["kept"] else ", ".join(r["reasons"])
        rows.append(
            f"<tr class=\"{'k' if r['kept'] else 'd'}\"><td>{e(r['id'])}</td><td>{e(status)}</td>"
            f"<td>{r['duration']:.2f}</td><td>{_cell(r.get('snr_db'))}</td><td>{_cell(r.get('speaker_similarity'))}</td>"
            f"<td>{_cell(r.get('window_min_similarity'))}</td><td>{_cell(r.get('chars_per_sec'))}</td>"
            f"<td>{e(str(r.get('text', '')))}</td><td>{audio}</td></tr>")
    reason_rows = "".join(
        f"<tr><td><code>{e(k)}</code></td><td>{v}</td><td>{summary.get('drop_reasons_sole', {}).get(k, 0)}</td>"
        f"<td>{e(REASONS.get(k, ''))}</td></tr>"
        for k, v in sorted(summary.get("drop_reasons", {}).items(), key=lambda kv: -kv[1]))
    fig_html = "".join(f"<h2>{e(t)}</h2><img src=\"{src}\" alt=\"{e(t)}\">" for t, src in figs)
    more = f"<p>First {max_rows} of {len(recs)} utterances. All are in utterances.csv.</p>" if len(recs) > max_rows else ""
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{e(out.name)} - voice dataset report</title>
<style>
body{{font-family:"Segoe UI",Roboto,"Noto Sans JP","Noto Sans CJK JP",Arial,sans-serif;margin:24px;color:#1c1f23;max-width:1400px}}
h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:18px;margin:28px 0 8px;border-bottom:2px solid {ACCENT};padding-bottom:4px}}
table{{border-collapse:collapse;font-size:13px}} td,th{{border-bottom:1px solid #e3e5e8;padding:4px 8px;text-align:left;vertical-align:top}}
th{{background:#f3f4f6}} tr.d td:nth-child(2){{color:#8a1c1c}} .num{{font-size:28px;font-weight:700;color:{ACCENT}}}
.stats{{display:flex;gap:40px;margin:12px 0}} .stats div span{{display:block;font-size:12px;color:#5c636b}}
img{{max-width:100%}} audio{{height:28px;width:220px}} code{{font-size:12px}}
</style></head><body>
<h1>{e(out.name)}</h1>
<div>voice-dataset-builder {e(meta['versions'].get('voice-dataset-builder', '?'))}, {e(meta['finished'])}, config {e(meta['config_digest'])}</div>
<div class="stats">
<div><span>kept utterances</span><b class="num">{summary['kept']}</b> / {summary['utterances']}</div>
<div><span>kept audio</span><b class="num">{summary['kept_seconds'] / 60:.1f}</b> min</div>
<div><span>input files</span><b class="num">{summary['inputs']}</b> ({summary['inputs_failed']} failed)</div>
</div>
<h2>Drop reasons</h2>
<table><tr><th>reason</th><th>utterances</th><th>only reason</th><th>rule</th></tr>{reason_rows}</table>
{fig_html}
<h2>Utterances</h2>{more}
<table><tr><th>id</th><th>status</th><th>s</th><th>SNR dB</th><th>speaker</th><th>window min</th><th>chars/s</th><th>text</th><th>audio</th></tr>
{''.join(rows)}</table>
</body></html>
"""
    p = out / "report.html"
    p.write_text(doc, encoding="utf-8")
    return p


def _cell(v: Any) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:.2f}"
    return ""


def rerender(out: str | Path) -> tuple[Path, Path]:
    """Re-make DATACARD.md and report.html from the files of a finished build."""
    o = Path(out)
    recs = [json.loads(ln) for ln in (o / "utterances.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in recs:
        for k, v in list(r.items()):
            if v is None and k not in ("text",):
                r[k] = float("nan")
    summary = json.loads((o / "summary.json").read_text(encoding="utf-8"))
    meta = json.loads((o / "build.json").read_text(encoding="utf-8"))
    return write_datacard(o, recs, summary, meta), write_report(o, recs, summary, meta)
