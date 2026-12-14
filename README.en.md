# voice-dataset-builder

A Python pipeline that turns a folder of recordings into a clean utterance dataset for text-to-speech and voice training.

[日本語](README.md) ・ English

> **Status: work in progress — phase 2 (pipeline and evaluation).** The API and the output layout may still change.

![license MIT](https://img.shields.io/badge/license-MIT-0a58ca?style=flat-square)
![python 3.10-3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-0a58ca?style=flat-square)
![typed](https://img.shields.io/badge/types-py.typed-8a8f98?style=flat-square)

![A long recording cut into utterances on a timeline, kept ones and dropped ones by reason, and a summary of the output dataset](docs/images/hero.png)

<sub>A real run on a synthetic test recording (a fictional script read by a TTS model, with noise, music, clipping, band limits and other voices mixed in on purpose). Top: the input level. Bottom: the utterances it was cut into (blue kept, grey dropped; the row is the first reason). Right: the summary of the whole four-recording test split. Rebuild with `scripts/make_figures.py`.</sub>

---

How close a trained voice comes to its source was decided more by how clean the training audio was than by the training method (in the author's tests, the same voice trained the same way reached a speaker similarity of 0.624-0.648 from music-separated audio and 0.727 from clean audio; see "Where the numbers come from"). This library turns that cleaning into one pipeline.

```
recordings ─▶ ingest ─▶ (separate) ─▶ cut into utterances ─▶ (speaker filter) ─▶ transcribe
                                                                                     │
   dataset ◀─ manifests, report, data card ◀─ export ◀─ select ◀─ measure ◀──────────┘
```

- Any format ffmpeg reads; measured at the file's own sample rate (measuring at 16 kHz would hide missing high frequencies).
- Every utterance gets up to 13 measurements and is judged by named thresholds. **Dropped utterances keep every reason that applied**, in a table.
- Each stage's result is cached per file. The same command again runs no model, new files are processed alone, and a threshold change re-runs only selection and export.
- Output: mono wav (44.1 kHz and -20 LUFS by default), manifests for training tools, an HTML report, a data card (`DATACARD.md`) and a machine-readable `summary.json`.

It builds on two libraries by the same author: [voicesieve](https://github.com/khrtz/voicesieve) (speaker decisions, Demucs separation) and [ja-whisper-guard](https://github.com/khrtz/ja-whisper-guard) (removing Whisper's made-up Japanese text).

## What it solves

| approach | problem |
| --- | --- |
| a script that runs VAD and then Whisper | noise, music, clipping, MP3 band limits and other voices go straight in; text Whisper invented over silence or breath stays |
| one overall score (for example DNSMOS) as a cut-off | no reason per clip, so nothing to tune by; band limits, other voices and transcript errors are not measured |
| listening to every clip | does not finish for tens of hours |
| **voice-dataset-builder** | a threshold and its basis per measurement, every reason kept, fast re-runs, additions and threshold changes |

## Install

Not on PyPI; install from GitHub. With ffmpeg on PATH any format can be read (without it: wav, flac, ogg).

```bash
pip install "voice-dataset-builder[models] @ git+https://github.com/khrtz/voice-dataset-builder"
```

| extra | adds | for |
| --- | --- | --- |
| none | numpy, scipy, soundfile, voicesieve, ja-whisper-guard (both without models) | measurements, selection, export, report (energy VAD; your own transcriber or text files next to the audio) |
| `[models]` | torch, silero-vad, speechbrain, faster-whisper | Silero VAD, ECAPA speaker verification, Whisper large-v3 |
| `[separate]` | torch, demucs | vocal separation (`--separate`) |
| `[mos]` | onnxruntime | DNSMOS P.835 (you place the model file; see "DNSMOS") |
| `[report]` | matplotlib | figures in the report |
| `[yaml]` | pyyaml | YAML configuration |
| `[all]` | all of the above | |

Model weights are downloaded on first use (Whisper: `Systran/faster-whisper-large-v3` on Hugging Face; ECAPA: `speechbrain/spkrec-ecapa-voxceleb`; Silero VAD ships in its pip package; Demucs via torch hub). A GPU is used when present.

## Usage

### Command line

```bash
# recordings -> dataset
vdb build recordings/ -o dataset/

# keep one person only (about a minute of them alone); separate the voice first when there is music
vdb build recordings/ -o dataset/ --speaker me_01.wav me_02.wav --separate

# output formats and sample rate
vdb build recordings/ -o dataset/ --format jsonl,ljspeech,sbv2,gptsovits --sample-rate 24000

# configuration file (write out the defaults, then edit) and a one-off override
vdb config > vdb.toml
vdb build recordings/ -o dataset/ -c vdb.toml --set quality.min_snr_db=20

# remake the report and data card / measurements of single files
vdb report dataset/
vdb inspect take_01.wav
```

### Configuration file

Stages, thresholds and output formats fit in one TOML (or YAML) file. Keys you leave out keep their defaults; unknown keys are an error. The full configuration used is written to `build.json` and `DATACARD.md`.

```toml
[segment]
split_max = 12.0          # longer utterances are split at a quiet point

[speaker]
references = ["refs/me_01.wav", "refs/me_02.wav"]

[quality]
min_snr_db = 20.0         # default 15
max_duration = 15.0
min_avg_logprob = -0.8    # a rule set to None (left out in TOML) is not applied

[export]
sample_rate = 24000
formats = ["jsonl", "sbv2", "gptsovits"]
speaker_name = "narrator"
```

### Python

```python
from voice_dataset_builder import BuildConfig, build, load_config

cfg = load_config("vdb.toml")          # or BuildConfig()
cfg.speaker.references = ["refs/me_01.wav"]
res = build("recordings/", "dataset/", cfg)

print(res.summary["kept"], res.summary["kept_hours"], res.summary["drop_reasons"])
for u in res.utterances:               # kept and dropped, with measurements and reasons
    if not u["kept"]:
        print(u["id"], u["reasons"], u.get("snr_db"), u.get("text"))
for f in res.failures:                 # unreadable files and the like (the build goes on)
    print(f["source"], f["stage"], f["error"])
```

The measurements and rules also work on their own:

```python
from voice_dataset_builder import QualityThresholds, judge, signal_metrics

m = signal_metrics(clip, 44100)        # duration, snr_db, clip_ratio, bandwidth_hz, silence_ratio, loudness_lufs, peak_dbfs
reasons = judge(m, QualityThresholds(), export_sr=44100)   # e.g. ["low_snr", "band_limited"]
```

To use another transcriber instead of Whisper, pass any object with `name` and `transcribe(x16k, offset) -> list of segments` as `build(..., engine=...)`. The VAD can be replaced with `vad=function(wav16k, 16000) -> [(start, end), ...]`. For corpora already cut one utterance per file, set `segment.mode = "file"`; a `<name>.txt` or `.lab` next to the audio is used as the transcript.

## Fitting it into a workflow

`vdb build` is meant to be called by other tools and agents.

- **Exit codes**: 0 = everything processed, 1 = a stage could not start (missing model or extra), 2 = bad arguments or configuration, 3 = the dataset was written but some inputs failed (`failures.json`)
- **`--json`**: prints the same content as `summary.json` at the end (counts, durations, drop reasons, per-file counts, manifest paths, configuration hash)
- **`events.jsonl`**: one JSON line per stage and file, failures included. Human-readable progress goes to stderr and `vdb.log`
- **Reproducible**: the random generators (Python, numpy, torch, CTranslate2, Demucs' shift) are seeded from `run.seed`; `build.json` records the full configuration, its hash, library and model versions and the ffmpeg version
- **Incremental**: the cache key is "input file (path, size, mtime; or a content hash with `input.hash_content = true`) x the stage's settings x the previous stage's key". Add recordings and run the same command: models run only for the new files
- **One bad file does not stop the build**: it is recorded in `failures.json` and the rest goes on

Recordings → dataset → training → evaluation with make (replace the training and evaluation commands with your tools'):

```make
DATA := build/dataset

$(DATA)/summary.json: vdb.toml $(wildcard recordings/*)
	vdb build recordings/ -o $(DATA) -c vdb.toml --json > build/summary.json; \
	  code=$$?; [ $$code -eq 0 ] || [ $$code -eq 3 ]   # tolerate some failed files

train: $(DATA)/summary.json
	python -c "import json,sys; s=json.load(open('$(DATA)/summary.json')); sys.exit(s['kept_hours'] < 0.5)"
	# e.g. Style-Bert-VITS2: put wavs/ and esd.list into Data/<model>/, then preprocess and train

eval: train
	# synthesise with the trained voice and measure speaker similarity etc.
```

The same with just:

```just
dataset:
    vdb build recordings/ -o build/dataset -c vdb.toml -q
report:
    vdb report build/dataset
```

On GitHub Actions, run it on a self-hosted runner with a GPU and keep the data card as an artifact:

```yaml
jobs:
  dataset:
    runs-on: [self-hosted, gpu]
    steps:
      - uses: actions/checkout@v4
      - run: pip install "voice-dataset-builder[models] @ git+https://github.com/khrtz/voice-dataset-builder"
      - run: vdb build recordings/ -o build/dataset -c vdb.toml --json -q > build/summary.json
      - uses: actions/upload-artifact@v4
        with:
          name: dataset-card
          path: |
            build/dataset/DATACARD.md
            build/dataset/report.html
            build/dataset/utterances.csv
            build/summary.json
```

## Output

```
dataset/
  wavs/<id>.wav          kept utterances (mono 16-bit, 44.1 kHz by default, -20 LUFS, peak <= -1 dBFS)
  rejected/<id>.wav      dropped utterances (with export.keep_rejected = true, for listening)
  manifest.jsonl         the main manifest (id, audio, text, duration, speaker, language, source file and times, measurements)
  metadata.csv           LJSpeech (id|text|text)
  metadata.jsonl         Hugging Face audiofolder (file_name, text, speaker)
  esd.list               Style-Bert-VITS2 (<id>.wav|speaker|JP|text)
  gptsovits.list         GPT-SoVITS (absolute path|speaker|ja|text)
  irodori/manifest.jsonl Irodori-TTS (DACVAE latents; in an environment with irodori_tts)
  utterances.csv/.jsonl  every utterance, kept or dropped, with all measurements and reasons
  report.html            distributions and thresholds, drop reasons, a table of utterances with audio
  DATACARD.md            counts, durations, distributions, exclusions, the configuration, versions
  summary.json           machine-readable summary (same as --json)
  build.json             full configuration, versions, models, time per stage, inputs
  failures.json          failed files with the stage and the error
  events.jsonl, vdb.log  progress
  .vdb-cache/            per-stage cache (move it with run.cache_dir)
```

Only manifest formats confirmed in each tool's own documentation and code are written.

| format | confirmed |
| --- | --- |
| `ljspeech` | LJSpeech-1.1 `metadata.csv` (three `|`-separated columns, no header, `wavs/<id>.wav`) |
| `hf` | Hugging Face datasets audiofolder (`file_name` in `metadata.jsonl`). Irodori-TTS's `prepare_manifest.py` reads it with `--dataset <output folder> --audio-column audio --text-column text --speaker-column speaker` |
| `sbv2` | the four columns Style-Bert-VITS2's `preprocess_text.py` reads (`utt|spk|language|text`), languages `JP`/`EN`/`ZH`; default file name `esd.list`, audio in `Data/<model>/wavs/`. The first column is a bare file name, resolved under `wavs/` with `--correct_path` |
| `gptsovits` | `vocal_path|speaker_name|language|text` from the GPT-SoVITS README, languages `zh`/`ja`/`en`/`ko`/`yue`. Absolute paths, as in the README's example (rebuild after moving the output) |
| `irodori` | the same content as Irodori-TTS's `prepare_manifest.py` writes (`text`, `latent_path`, `num_frames`, `speaker_id`; deterministic DACVAE encode, -16 dB normalisation, `normalize_text`) |

## Measurements and default thresholds

Measured per utterance and judged with the `[quality]` thresholds. Any threshold set to `None` is not applied.

| reason code | measurement | default | basis |
| --- | --- | --- | --- |
| `too_short` / `too_long` | duration | 1-20 s | the author's original tool. Short clips carry little prosody; long ones strain training batches |
| `low_snr` | estimated SNR | at least 15 dB | see "SNR estimate"; chosen on the dev split of the test corpus |
| `clipping` | share of samples in flat runs at the peak (measured on the unseparated audio) | at most 0.1 % | the original tool |
| `band_limited` | effective bandwidth (a cliff in the spectrum) | at least 0.8 x the export Nyquist frequency | 17.6 kHz at 44.1 kHz: drops MP3 cut-offs near 16 kHz, telephone 4 kHz and low sample rates. 9.6 kHz is enough for a 24 kHz export |
| `too_much_silence` | share of 20 ms frames 40 dB or more under the loudest | at most 50 % | cuts with too much padding |
| `too_quiet` | loudness (BS.1770, before normalisation) | at least -45 LUFS | raising it would mostly raise noise |
| `other_speaker` | similarity to the target voice (voicesieve, ECAPA) | at least 0.45 | measured in voicesieve (target 0.474-0.870, other voices 0.005-0.386) |
| `overlap` | lowest 1.5 s window similarity inside the utterance | at least 0.25 | measured in voicesieve (overlapped speech 0.079-0.193) |
| `no_transcript` | ja-whisper-guard rejected every segment, or empty | — | text invented over silence, breath or music; repetition loops |
| `no_speech` | Whisper no_speech_prob | at most 0.6 | the same value as ja-whisper-guard |
| `low_asr_confidence` | Whisper avg_logprob | at least -1.0 | Whisper's own fallback threshold |
| `speech_rate_low` / `_high` | characters per second, punctuation removed | 1.5-14 | the original tool's Japanese values; outside them the transcript or the cut is usually wrong. Change per language |
| `low_mos` | DNSMOS P.835 OVRL (with `mos.enabled`) | at least 3.0 | chosen |
| `failed` | an exception for this utterance | — | |

### SNR estimate

Per frequency bin, the 10th-percentile power of 32 ms frames is taken as the noise and divided by the 10th percentile of the exponential distribution that a periodogram of stationary noise follows, which removes the bias. Speech is sparse in time and frequency, so most bins have quiet frames even inside an utterance. The signal power is the mean power minus the noise.

- Measures stationary noise (hiss, hum, air conditioning, continuous music). Not bursts or reverberation.
- On synthetic signals with only about 20 % speech-free frames it reads 1-5 dB low (never optimistic; `tests/test_metrics.py`). The calibration on the test recordings is in the figure below.

### Bandwidth estimate

The long-term spectrum (Welch, about 43 ms) is smoothed over 100 Hz and scanned for the frequency where "the mean level of the 1.8 kHz below" minus "the highest level anywhere above" is largest. A difference of at least 30 dB is a cliff, and the bandwidth is where the level is 10 dB under the level below the cliff. Lossy-codec cut-offs drop by tens of dB within a few hundred Hz and stay down; natural speech and microphone noise roll off gradually.

## How it works

![The stages: ingest, separate (optional), segment, speaker (optional), transcribe, measure, judge, export, manifests and report](docs/images/pipeline.png)

1. **Ingest**: ffmpeg to mono at the file's own sample rate (capped at 48 kHz).
2. **Separate** (`--separate`): voicesieve's Demucs (only the vocals model of `htdemucs_ft`, seeded shift). Cached as 24-bit FLAC.
3. **Segment**: Silero VAD regions joined over gaps under 0.3 s, split at energy valleys into 1.5-15 s when longer than 15 s, padded by 0.1 s (stopping halfway to a neighbour).
4. **Speaker** (`--speaker`): a profile from the reference recordings (voicesieve `enroll`), then each utterance judged as one region with `UtteranceConfig`: the similarity after per-recording re-centring and the lowest 1.5 s window are recorded.
5. **Transcribe**: each utterance at 16 kHz through Whisper (large-v3 int8 by default); ja-whisper-guard's `check_segment` drops stock hallucinations, repetition, no-speech segments and the like. avg_logprob and no_speech_prob are averaged weighted by segment duration.
6. **Measure**: the measurements in the table, on the audio that will be exported (after separation if any) at its own sample rate. Clipping alone is measured on the unseparated audio (separation smooths the flat tops).
7. **Judge**: every rule, every reason kept.
8. **Export**: resampled to the export rate and brought to -20 LUFS, with the gain lowered if the peak would exceed -1 dBFS (no limiter).
9. **Manifests, tables, report, data card.**

Model stages (separation, VAD, speaker, transcription, DNSMOS) run over all files one stage at a time and release the model at the end of the stage, so two large models are never on the GPU together.

## Measured numbers

(in progress)

## Design decisions and what was tried and dropped

(in progress)

## Limitations and known issues

(in progress)

## Tests

```bash
pip install -e ".[dev]"
pytest                          # no models: measurements on synthetic signals, rules, manifests, caching and resume, failures, CLI
pytest -m model                 # through Silero, ECAPA and Whisper (needs a GPU and the weights)
python scripts/make_figures.py  # rebuild docs/images/ from eval/results/
```

## License

voice-dataset-builder is MIT licensed ([LICENSE](LICENSE)).

(table of dependencies and models in progress)
