"""Command line: ``vdb build``, ``vdb report``, ``vdb config``, ``vdb inspect``.

Exit codes: 0 done, 1 a stage could not run (missing model or extra) or another fatal error, 2 bad arguments or
configuration, 3 the dataset was written but some input files failed (listed in ``failures.json``).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from .config import FORMATS, BuildConfig, ConfigError, dump_toml, load_config, set_override
from .export import finite


def _value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _config(args: argparse.Namespace) -> BuildConfig:
    cfg = load_config(args.config) if args.config else BuildConfig()
    if args.speaker:
        cfg.speaker.references = list(args.speaker)
    if args.separate:
        cfg.separate.enabled = True
    if args.format:
        cfg.export.formats = [f.strip() for f in args.format.split(",") if f.strip()]
    if args.sample_rate:
        cfg.export.sample_rate = args.sample_rate
    if args.vad:
        cfg.segment.vad = args.vad
    if args.no_transcribe:
        cfg.transcribe.enabled = False
    if args.cache_dir:
        cfg.run.cache_dir = args.cache_dir
    for item in args.set or []:
        if "=" not in item:
            raise ConfigError(f"--set expects section.key=value, got {item!r}")
        k, v = item.split("=", 1)
        set_override(cfg, k.strip(), _value(v.strip()))
    cfg.validate()
    return cfg


def _setup_logging(out: Path | None, quiet: bool) -> None:
    log = logging.getLogger("voice_dataset_builder")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    h = logging.StreamHandler(sys.stderr)
    h.setLevel(logging.WARNING if quiet else logging.INFO)
    h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    log.addHandler(h)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(out / "vdb.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(fh)


def cmd_build(args: argparse.Namespace) -> int:
    from .pipeline import StageError, build

    try:
        cfg = _config(args)
    except (ConfigError, OSError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    out = Path(args.out)
    _setup_logging(out, args.quiet)
    try:
        res = build(args.inputs, out, cfg)
    except StageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except FileNotFoundError as e:
        print(f"error: not found: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(finite(res.summary), ensure_ascii=False, indent=1))
    return res.exit_code


def cmd_report(args: argparse.Namespace) -> int:
    from .report import rerender

    card, rep = rerender(args.out)
    print(card)
    print(rep)
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    text = dump_toml(load_config(args.config) if args.config else BuildConfig())
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from . import audio
    from .metrics import signal_metrics

    for p in args.files:
        x, sr = audio.load(p, None, 48000)
        print(json.dumps({"file": p, "sample_rate": sr, **finite(signal_metrics(x, sr))}, ensure_ascii=False))
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vdb", description="Build a clean utterance dataset from recordings.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="recordings -> dataset")
    b.add_argument("inputs", nargs="+", help="input folder(s) or file(s)")
    b.add_argument("-o", "--out", required=True, help="output folder")
    b.add_argument("-c", "--config", help="TOML or YAML configuration (see `vdb config`)")
    b.add_argument("--speaker", nargs="+", metavar="REF", help="recordings of only the target speaker")
    b.add_argument("--separate", action="store_true", help="separate the voice from music first (Demucs)")
    b.add_argument("--format", help=f"comma-separated manifest formats: {','.join(FORMATS)}")
    b.add_argument("--sample-rate", type=int, help="output sample rate (24000, 44100, ...)")
    b.add_argument("--vad", choices=["silero", "energy"])
    b.add_argument("--no-transcribe", action="store_true")
    b.add_argument("--cache-dir")
    b.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE",
                   help="override one setting, e.g. --set quality.min_snr_db=20 (repeatable)")
    b.add_argument("--json", action="store_true", help="print summary.json to stdout at the end")
    b.add_argument("-q", "--quiet", action="store_true", help="only warnings on stderr")
    b.set_defaults(func=cmd_build)

    r = sub.add_parser("report", help="re-make report.html and DATACARD.md of a built dataset")
    r.add_argument("out")
    r.set_defaults(func=cmd_report)

    c = sub.add_parser("config", help="print the configuration (defaults, or a file with defaults filled in)")
    c.add_argument("-c", "--config")
    c.add_argument("-o", "--output")
    c.set_defaults(func=cmd_config)

    i = sub.add_parser("inspect", help="signal measurements of whole files, as JSON lines")
    i.add_argument("files", nargs="+")
    i.set_defaults(func=cmd_inspect)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return int(args.func(args))
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
