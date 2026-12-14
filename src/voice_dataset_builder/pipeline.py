"""build(): input folder(s) -> utterances -> measurements -> selection -> export, manifests, report, data card.

Stages run stage by stage over all files (one model in memory at a time). Each stage's result for each input
file is cached under ``<cache>/<file key>/`` with a key made of the stage's settings and its inputs' keys, so:

- re-running with the same configuration does no model work,
- adding files processes only the new files,
- changing a threshold re-runs only selection and export,
- an interrupted run resumes from the last finished file of the last stage.

A file that fails in a stage is recorded in ``failures.json`` and skipped by the later stages; the build goes on.
"""

from __future__ import annotations

import copy
import csv
import dataclasses
import json
import logging
import math
import re
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from . import audio as _audio
from .config import BuildConfig, stable_hash
from .export import finite, write_manifests
from .loudness import integrated_loudness, normalize_gain_db
from .metrics import signal_metrics, speech_rate
from .quality import REASONS, judge
from .segment import VAD, make_vad, utterances

log = logging.getLogger("voice_dataset_builder")

CACHE_VERSION = 2
"""Bump when a cached file's meaning changes."""
METRICS_VERSION = 3
"""Bump when a signal measurement changes (only the measure stage runs again)."""
EXIT_OK, EXIT_FATAL, EXIT_CONFIG, EXIT_PARTIAL = 0, 1, 2, 3


class StageError(RuntimeError):
    """A stage could not start at all (a model or an extra is missing). The build stops."""


@dataclass
class Source:
    path: Path
    rel: str
    key: str
    dir: Path
    failed: str | None = None

    def json(self, name: str) -> Any | None:
        p = self.dir / name
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def put(self, name: str, obj: Any) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.dir / name
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(finite(obj), ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)


@dataclass
class BuildResult:
    out_dir: Path
    summary: dict[str, Any]
    utterances: list[dict[str, Any]]
    failures: list[dict[str, Any]] = field(default_factory=list)

    @property
    def kept(self) -> list[dict[str, Any]]:
        return [u for u in self.utterances if u["kept"]]

    @property
    def exit_code(self) -> int:
        """0: every input processed. 3: the dataset was written but some inputs failed."""
        return EXIT_PARTIAL if self.failures else EXIT_OK


class Events:
    """Progress events: logged for people, appended to ``events.jsonl`` for machines, passed to a callback."""

    def __init__(self, path: Path | None, callback: Callable[[dict[str, Any]], None] | None) -> None:
        self.path = path
        self.callback = callback
        self.t0 = time.time()

    def __call__(self, kind: str, msg: str = "", level: int = logging.INFO, **data: Any) -> None:
        e = {"t": round(time.time() - self.t0, 3), "event": kind, **data}
        if msg:
            log.log(level, msg)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(finite(e), ensure_ascii=False, default=str) + "\n")
        if self.callback is not None:
            self.callback(e)


def _slug(rel: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", Path(rel).with_suffix("").as_posix(), flags=re.UNICODE).strip("_")
    return s[-60:] or "audio"


def _versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str] = {"python": sys.version.split()[0]}
    for name in ("voice-dataset-builder", "voicesieve", "ja-whisper-guard", "numpy", "scipy", "soundfile", "torch",
                 "demucs", "speechbrain", "silero-vad", "faster-whisper", "ctranslate2", "transformers",
                 "onnxruntime"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    ff = shutil.which("ffmpeg")
    if ff:
        try:
            r = subprocess.run([ff, "-version"], capture_output=True, text=True, timeout=20,
                               creationflags=_audio._NO_WINDOW)
            out["ffmpeg"] = (r.stdout.splitlines() or [""])[0].replace("ffmpeg version ", "").split(" ")[0]
        except (OSError, subprocess.SubprocessError):
            pass
    return out


class _Run:
    def __init__(self, inputs: Sequence[Path], out: Path, cfg: BuildConfig, events: Events,
                 engine: Any = None, vad: VAD | None = None) -> None:
        self.inputs = inputs
        self.out = out
        self.cfg = cfg
        self.ev = events
        self.engine = engine
        self.vad = vad
        self.cache = Path(cfg.run.cache_dir) if cfg.run.cache_dir else out / ".vdb-cache"
        self.failures: list[dict[str, Any]] = []
        self.timing: dict[str, float] = {}
        self.models: dict[str, str] = {}
        c = cfg
        self.audio_tag = stable_hash({"v": CACHE_VERSION, "max_sr": c.input.max_sample_rate,
                                      "sep": c.separate.model if c.separate.enabled else None,
                                      "seed": c.run.seed if c.separate.enabled else None})
        seg = dataclasses.asdict(c.segment)
        self.seg_tag = stable_hash({"a": self.audio_tag, "seg": seg, "vad": self._vad_name()})
        ref_keys = [_audio.file_key(Path(p), True) for p in c.speaker.references]
        self.spk_tag = stable_hash({"s": self.seg_tag, "refs": ref_keys, "t": c.speaker.threshold,
                                    "w": c.speaker.window_threshold})
        self.profile_tag = stable_hash({"refs": ref_keys})
        tc = c.transcribe
        self.asr_tag = stable_hash({"s": self.seg_tag, "engine": tc.engine, "model": tc.model, "lang": tc.language,
                                    "beam": tc.beam_size, "sidecar": tc.sidecar, "seed": c.run.seed,
                                    "custom": getattr(self.engine, "name", None)})
        self.met_tag = stable_hash({"s": self.seg_tag, "v": METRICS_VERSION})
        self.mos_tag = stable_hash({"s": self.seg_tag, "v": CACHE_VERSION})

    def _vad_name(self) -> str:
        if self.vad is not None:
            return str(getattr(self.vad, "name", type(self.vad).__name__))
        return self.cfg.segment.vad

    # ------------------------------------------------------------ inputs

    def sources(self) -> list[Source]:
        out: list[Source] = []
        skip = [self.out.resolve(), self.cache.resolve()]
        multi = len(self.inputs) > 1
        for root in self.inputs:
            for p in _audio.list_inputs(root, self.cfg.input.extensions, self.cfg.input.recursive):
                rp = p.resolve()
                if any(rp.is_relative_to(s) for s in skip):
                    continue
                rel = p.name if root.is_file() else p.relative_to(root).as_posix()
                if multi:
                    rel = f"{root.name}/{rel}"
                key = _audio.file_key(p, self.cfg.input.hash_content)
                out.append(Source(p, rel, key, self.cache / key))
        return out

    def original(self, s: Source) -> tuple[np.ndarray, int]:
        return _audio.load(s.path, None, self.cfg.input.max_sample_rate)

    def export_audio(self, s: Source) -> tuple[np.ndarray, int]:
        if not self.cfg.separate.enabled:
            return self.original(s)
        meta = s.json(f"vocals-{self.audio_tag}.json")
        x, sr = _audio.read_audio(s.dir / f"vocals-{self.audio_tag}.flac")
        return x * float(meta["scale"]), sr

    # ------------------------------------------------------------ stage runner

    def stage(self, name: str, todo: list[Source], open_model: Callable[[], Any] | None,
              work: Callable[[Source, Any], None]) -> None:
        todo = [s for s in todo if not s.failed]
        t0 = time.time()
        if not todo:
            self.ev("stage", f"[{name}] cached", stage=name, todo=0)
            return
        self.ev("stage", f"[{name}] {len(todo)} file(s)", stage=name, todo=len(todo))
        model = None
        if open_model is not None:
            try:
                model = open_model()
            except Exception as e:
                raise StageError(f"{name}: could not start: {type(e).__name__}: {e}") from e
        try:
            for i, s in enumerate(todo):
                t1 = time.time()
                try:
                    work(s, model)
                    self.ev("file", f"[{name} {i + 1}/{len(todo)}] {s.rel} ({time.time() - t1:.1f} s)",
                            stage=name, i=i + 1, n=len(todo), source=s.rel, seconds=round(time.time() - t1, 2))
                except Exception as e:  # one bad file must not stop a long build
                    s.failed = name
                    err = f"{type(e).__name__}: {e}"
                    self.failures.append({"source": s.rel, "path": str(s.path), "stage": name, "error": err,
                                          "trace": traceback.format_exc(limit=3)})
                    self.ev("error", f"[{name} {i + 1}/{len(todo)}] {s.rel} failed: {err}", logging.WARNING,
                            stage=name, source=s.rel, error=err)
        finally:
            if model is not None and hasattr(model, "close"):
                model.close()
            self.timing[name] = round(self.timing.get(name, 0.0) + time.time() - t0, 2)

    # ------------------------------------------------------------ stages

    def run_separate(self, srcs: list[Source]) -> None:
        if not self.cfg.separate.enabled:
            return
        name = f"vocals-{self.audio_tag}"
        todo = [s for s in srcs if not (s.dir / f"{name}.flac").exists() or s.json(f"{name}.json") is None]

        def open_model() -> Any:
            from .stages import Separator, seed_everything

            seed_everything(self.cfg.run.seed)
            return Separator(self.cfg.separate, seed=self.cfg.run.seed)

        def work(s: Source, sep: Any) -> None:
            x, sr = self.original(s)
            v = sep(x, sr)
            scale = max(1.0, float(np.max(np.abs(v))) if v.size else 1.0)
            s.dir.mkdir(parents=True, exist_ok=True)
            import soundfile as sf

            tmp = s.dir / f"{name}.tmp.flac"
            sf.write(str(tmp), v / scale, sep.sample_rate, subtype="PCM_24", format="FLAC")
            tmp.replace(s.dir / f"{name}.flac")
            s.put(f"{name}.json", {"scale": scale, "sr": sep.sample_rate})

        self.models["separate"] = f"demucs:{self.cfg.separate.model} (vocals model only, seed {self.cfg.run.seed})"
        self.stage("separate", todo, open_model, work)

    def run_segment(self, srcs: list[Source]) -> None:
        name = f"segments-{self.seg_tag}.json"
        todo = [s for s in srcs if s.json(name) is None]
        sc = self.cfg.segment

        def open_model() -> Any:
            return self.vad if self.vad is not None else (make_vad(sc) if sc.mode == "vad" else None)

        def work(s: Source, vad: Any) -> None:
            x, sr = self.export_audio(s)
            dur = len(x) / sr
            if sc.mode == "file":
                spans = [(0.0, round(dur, 3))]
            else:
                x16 = _audio.resample(x, sr, 16000)
                spans = utterances(x16, vad(x16, 16000), sc)
            s.put(name, {"spans": spans, "duration": round(dur, 3), "sr": sr})

        if sc.mode == "vad":
            self.models["vad"] = self._vad_name() if self.vad is not None else (
                "silero-vad (via voicesieve)" if sc.vad == "silero" else "energy")
        self.stage("segment", todo, open_model if sc.mode == "vad" else None, work)

    def spans(self, s: Source) -> list[tuple[float, float]]:
        d = s.json(f"segments-{self.seg_tag}.json")
        return [(float(a), float(b)) for a, b in d["spans"]]

    def run_speaker(self, srcs: list[Source]) -> None:
        if not self.cfg.speaker.references:
            return
        name = f"speaker-{self.spk_tag}.json"
        todo = [s for s in srcs if not s.failed and s.json(name) is None]

        def open_model() -> Any:
            from .stages import SpeakerScorer, seed_everything

            seed_everything(self.cfg.run.seed)
            return SpeakerScorer(self.cfg.speaker, self.cache / "profiles" / f"{self.profile_tag}.json")

        def work(s: Source, scorer: Any) -> None:
            x, sr = self.export_audio(s)
            sc = scorer(_audio.resample(x, sr, 16000), self.spans(s))
            s.put(name, {"similarity": sc.similarity, "window_min": sc.window_min})

        self.models["speaker"] = "speechbrain/spkrec-ecapa-voxceleb (via voicesieve)"
        self.stage("speaker", todo, open_model, work)

    def run_transcribe(self, srcs: list[Source]) -> None:
        tc = self.cfg.transcribe
        if not tc.enabled:
            return
        name = f"asr-{self.asr_tag}.json"
        todo = [s for s in srcs if not s.failed and s.json(name) is None]
        from .stages import Transcript, read_sidecar

        if self.cfg.segment.mode == "file" and tc.sidecar:
            side = [s for s in todo if read_sidecar(s.path) is not None]
            for s in side:
                t = read_sidecar(s.path) or ""
                s.put(name, {"items": [Transcript(t, t, float("nan"), float("nan"), float("nan"), False,
                                                  []).to_dict()], "sidecar": True})
            todo = [s for s in todo if s not in side]

        def open_model() -> Any:
            from .stages import Transcriber, seed_everything

            seed_everything(self.cfg.run.seed)
            return Transcriber(tc, engine=self.engine)

        def work(s: Source, tr: Any) -> None:
            x, sr = self.export_audio(s)
            x16 = _audio.resample(x, sr, 16000)
            items = []
            for a, b in self.spans(s):
                items.append(tr(x16[int(a * 16000): int(b * 16000)]).to_dict())
            s.put(name, {"items": items})

        self.models["transcribe"] = (f"{getattr(self.engine, 'name', 'custom engine')}" if self.engine is not None
                                     else f"{tc.engine}{':' + tc.model if tc.model else ''} (ja-whisper-guard)")
        self.stage("transcribe", todo, open_model, work)

    def run_mos(self, srcs: list[Source]) -> None:
        if not self.cfg.mos.enabled:
            return
        name = f"mos-{self.mos_tag}.json"
        todo = [s for s in srcs if not s.failed and s.json(name) is None]

        def open_model() -> Any:
            from .stages import Dnsmos

            return Dnsmos(self.cfg.mos)

        def work(s: Source, mos: Any) -> None:
            x, sr = self.export_audio(s)
            x16 = _audio.resample(x, sr, 16000)
            s.put(name, {"items": [mos(x16[int(a * 16000): int(b * 16000)]) for a, b in self.spans(s)]})

        self.models["mos"] = "DNSMOS P.835 sig_bak_ovr.onnx"
        self.stage("mos", todo, open_model, work)

    def run_metrics(self, srcs: list[Source]) -> None:
        name = f"metrics-{self.met_tag}.json"
        todo = [s for s in srcs if not s.failed and s.json(name) is None]

        def work(s: Source, _m: Any) -> None:
            x, sr = self.export_audio(s)
            orig = self.original(s) if self.cfg.separate.enabled else None
            items = []
            for a, b in self.spans(s):
                clip = x[int(a * sr): int(b * sr)]
                cs = (orig[0][int(a * orig[1]): int(b * orig[1])], orig[1]) if orig is not None else None
                items.append(signal_metrics(clip, sr, clip_source=cs))
            s.put(name, {"items": items, "sr": sr})

        self.stage("metrics", todo, None, work)

    # ------------------------------------------------------------ records, selection, export

    def records(self, srcs: list[Source]) -> list[dict[str, Any]]:
        c = self.cfg
        recs: list[dict[str, Any]] = []
        seen: set[str] = set()
        for s in srcs:
            if s.failed:
                continue
            spans = self.spans(s)
            met = s.json(f"metrics-{self.met_tag}.json")["items"]
            spk = s.json(f"speaker-{self.spk_tag}.json") if c.speaker.references else None
            asr = s.json(f"asr-{self.asr_tag}.json") if c.transcribe.enabled else None
            mos = s.json(f"mos-{self.mos_tag}.json") if c.mos.enabled else None
            slug = _slug(s.rel)
            for i, (a, b) in enumerate(spans):
                uid = f"{c.export.id_prefix}{slug}_{int(round(a * 1000)):08d}"
                if uid in seen:
                    uid = f"{uid}_{s.key[:6]}"
                seen.add(uid)
                r: dict[str, Any] = {"id": uid, "source": s.rel, "source_key": s.key, "index": i,
                                     "start": a, "end": b}
                r.update(met[i])
                if spk is not None:
                    r["speaker_similarity"] = _round(spk["similarity"][i])
                    r["window_min_similarity"] = _round(spk["window_min"][i])
                if asr is not None:
                    r.update(asr["items"][i])
                    r["chars_per_sec"] = speech_rate(r.get("text") or "", r["duration"])
                if mos is not None:
                    r.update(mos["items"][i])
                r["reasons"] = judge(r, c.quality, export_sr=c.export.sample_rate,
                                     speaker_threshold=c.speaker.threshold,
                                     window_threshold=c.speaker.window_threshold)
                r["kept"] = not r["reasons"]
                recs.append(r)
        return recs

    def export(self, recs: list[dict[str, Any]], srcs: list[Source]) -> None:
        ec = self.cfg.export
        t0 = time.time()
        index_path = self.out / ".vdb-export.json"
        index: dict[str, dict[str, Any]] = (json.loads(index_path.read_text(encoding="utf-8"))
                                            if index_path.exists() else {})
        by_src: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            if r["kept"] or ec.keep_rejected:
                by_src.setdefault(r["source_key"], []).append(r)
        src_by_key = {s.key: s for s in srcs}
        tag_base = {"a": self.audio_tag, "sr": ec.sample_rate, "lufs": ec.loudness_lufs, "peak": ec.peak_dbfs}
        wanted: dict[str, set[str]] = {"wavs": set(), "rejected": set()}
        new_index: dict[str, dict[str, Any]] = {}
        n_written = 0
        for key, items in by_src.items():
            s = src_by_key[key]
            pending = []
            for r in items:
                sub = "wavs" if r["kept"] else "rejected"
                rel = f"{sub}/{r['id']}.wav"
                tag = stable_hash({**tag_base, "s": r["start"], "e": r["end"], "src": key})
                wanted[sub].add(f"{r['id']}.wav")
                r["audio"] = rel
                old = index.get(rel)
                if old is not None and old.get("tag") == tag and (self.out / rel).exists():
                    r["gain_db"], r["export_duration"] = old["gain_db"], old["export_duration"]
                    new_index[rel] = old
                    continue
                pending.append((r, rel, tag))
            if not pending:
                continue
            try:
                x, sr = self.export_audio(s)
            except Exception as e:
                self.failures.append({"source": s.rel, "path": str(s.path), "stage": "export",
                                      "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)})
                for r, _rel, _tag in pending:
                    r["kept"] = False
                    r["reasons"] = r["reasons"] + ["failed"]
                continue
            for r, rel, tag in pending:
                clip = _audio.resample(x[int(r["start"] * sr): int(r["end"] * sr)], sr, ec.sample_rate)
                peak = float(np.max(np.abs(clip))) if clip.size else 0.0
                if ec.loudness_lufs is not None:
                    g = normalize_gain_db(integrated_loudness(clip, ec.sample_rate), peak, ec.loudness_lufs,
                                          ec.peak_dbfs)
                else:
                    g = min(0.0, ec.peak_dbfs - 20 * math.log10(peak)) if peak > 0 else 0.0
                _audio.write_wav(self.out / rel, clip * (10 ** (g / 20)), ec.sample_rate)
                r["gain_db"] = round(g, 2)
                r["export_duration"] = round(len(clip) / ec.sample_rate, 4)
                new_index[rel] = {"tag": tag, "gain_db": r["gain_db"], "export_duration": r["export_duration"]}
                n_written += 1
        for sub, names in wanted.items():
            d = self.out / sub
            if d.is_dir():
                for f in d.glob("*.wav"):
                    if f.name not in names:
                        f.unlink()
        index_path.write_text(json.dumps(new_index, ensure_ascii=False), encoding="utf-8")
        self.timing["export"] = round(time.time() - t0, 2)
        self.ev("stage", f"[export] {n_written} wav written, {sum(len(v) for v in wanted.values()) - n_written} "
                         f"unchanged", stage="export", written=n_written)


def _round(v: Any, nd: int = 4) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return round(f, nd) if math.isfinite(f) else float("nan")


TABLE_COLUMNS = ("id", "kept", "reasons", "source", "start", "end", "duration", "snr_db", "clip_ratio",
                 "bandwidth_hz", "silence_ratio", "loudness_lufs", "peak_dbfs", "speaker_similarity",
                 "window_min_similarity", "text", "raw_text", "avg_logprob", "no_speech_prob", "chars_per_sec",
                 "asr_guard", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl", "gain_db", "audio")


def write_tables(recs: Sequence[dict[str, Any]], out: Path) -> None:
    """``utterances.jsonl`` (everything) and ``utterances.csv`` (the main columns), kept and dropped alike."""
    with open(out / "utterances.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(finite(r), ensure_ascii=False) + "\n")
    with open(out / "utterances.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(TABLE_COLUMNS)
        for r in recs:
            row = []
            for k in TABLE_COLUMNS:
                v = r.get(k, "")
                if isinstance(v, list):
                    v = ";".join(map(str, v))
                elif isinstance(v, float) and not math.isfinite(v):
                    v = ""
                row.append(v)
            w.writerow(row)


def summarize(recs: Sequence[dict[str, Any]], n_inputs: int, failures: Sequence[dict[str, Any]],
              cfg: BuildConfig) -> dict[str, Any]:
    kept = [r for r in recs if r["kept"]]
    reasons: dict[str, int] = {k: 0 for k in REASONS}
    only: dict[str, int] = {k: 0 for k in REASONS}
    for r in recs:
        for k in r["reasons"]:
            reasons[k] += 1
        if len(r["reasons"]) == 1:
            only[r["reasons"][0]] += 1
    per_source: dict[str, dict[str, Any]] = {}
    for r in recs:
        p = per_source.setdefault(r["source"], {"utterances": 0, "kept": 0, "kept_seconds": 0.0})
        p["utterances"] += 1
        if r["kept"]:
            p["kept"] += 1
            p["kept_seconds"] = round(p["kept_seconds"] + r.get("export_duration", r["duration"]), 2)
    return {
        "inputs": n_inputs,
        "inputs_failed": len({f["source"] for f in failures}),
        "utterances": len(recs),
        "kept": len(kept),
        "dropped": len(recs) - len(kept),
        "kept_seconds": round(sum(r.get("export_duration", r["duration"]) for r in kept), 2),
        "kept_hours": round(sum(r.get("export_duration", r["duration"]) for r in kept) / 3600, 4),
        "total_seconds": round(sum(r["duration"] for r in recs), 2),
        "drop_reasons": {k: v for k, v in reasons.items() if v},
        "drop_reasons_sole": {k: v for k, v in only.items() if v},
        "per_source": per_source,
        "sample_rate": cfg.export.sample_rate,
        "config_digest": cfg.digest(),
    }


def build(inputs: str | Path | Iterable[str | Path], out_dir: str | Path, config: BuildConfig | None = None, *,
          on_event: Callable[[dict[str, Any]], None] | None = None, engine: Any = None,
          vad: VAD | None = None) -> BuildResult:
    """Build a dataset from audio files under ``inputs`` (a folder, a file, or a list of them) into ``out_dir``.

    ``engine`` replaces the Whisper engine (any object with ``name`` and ``transcribe(x16k, offset) -> segments``);
    ``vad`` replaces the VAD (a function ``(wav16k, 16000) -> [(start, end), ...]``). Both are for custom models
    and tests. Raises :class:`StageError` when a stage cannot start; per-file errors go to ``result.failures``.
    """
    cfg = copy.deepcopy(config) if config is not None else BuildConfig()
    cfg.validate()
    roots = [Path(inputs)] if isinstance(inputs, (str, Path)) else [Path(p) for p in inputs]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    ev = Events(out / "events.jsonl", on_event)
    run = _Run(roots, out, cfg, ev, engine=engine, vad=vad)
    from .stages import seed_everything

    seed_everything(cfg.run.seed)
    srcs = run.sources()
    ev("start", f"{len(srcs)} input file(s) -> {out}", inputs=len(srcs), config_digest=cfg.digest())
    t0 = time.time()
    run.run_separate(srcs)
    run.run_segment(srcs)
    run.run_speaker(srcs)
    run.run_transcribe(srcs)
    run.run_mos(srcs)
    run.run_metrics(srcs)
    recs = run.records(srcs)
    run.export(recs, srcs)
    kept = [r for r in recs if r["kept"]]
    for r in kept:
        r.setdefault("export_duration", r["duration"])
    manifests = write_manifests(kept, out, cfg.export.formats, cfg.export.speaker_name, cfg.export.language)
    write_tables(recs, out)
    (out / "failures.json").write_text(json.dumps(run.failures, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = summarize(recs, len(srcs), run.failures, cfg)
    summary["manifests"] = manifests
    summary["exit_code"] = EXIT_PARTIAL if run.failures else EXIT_OK
    (out / "summary.json").write_text(json.dumps(finite(summary), ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {
        "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_s": round(time.time() - t0, 2), "timing_s": run.timing, "config": cfg.to_dict(),
        "config_digest": cfg.digest(), "versions": _versions(), "models": run.models,
        "inputs": [{"source": s.rel, "key": s.key, "failed": s.failed} for s in srcs],
        "cache_dir": str(run.cache),
    }
    (out / "build.json").write_text(json.dumps(finite(meta), ensure_ascii=False, indent=1), encoding="utf-8")
    if cfg.run.report:
        from .report import write_datacard, write_report

        write_datacard(out, recs, summary, meta)
        write_report(out, recs, summary, meta)
    ev("done", f"kept {summary['kept']}/{summary['utterances']} utterances, {summary['kept_seconds'] / 60:.1f} min; "
               f"{len(run.failures)} failure(s)", kept=summary["kept"], utterances=summary["utterances"],
       failures=len(run.failures))
    return BuildResult(out, summary, recs, run.failures)
