# voice-dataset-builder

A Python pipeline that turns a folder of recordings into a clean utterance dataset for text-to-speech and voice training.

[日本語](README.md) ・ English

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
min_snr_db = 25.0         # default 20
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
| `low_snr` | estimated SNR | at least 20 dB | see "SNR estimate". On the dev split, utterances with noise or music read 10.8 dB at most and clean ones 37.0 dB at least; the margin is put on the noisy side |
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
| `low_mos` | DNSMOS P.835 OVRL (with `mos.enabled`) | at least 2.6 | dev split: clean 2.64-3.36, noise or music 1.09-2.51 |
| `failed` | an exception for this utterance | — | |

### SNR estimate

Per frequency bin, the 10th-percentile power of about 10 ms frames (75 % overlap) is taken as the noise and divided by the 10th percentile of the exponential distribution that a periodogram of stationary noise follows, which removes the bias. Speech is sparse in time and frequency, so most bins have quiet frames even inside an utterance. The signal power is the mean power minus the noise.

- Measures stationary noise (hiss, hum, air conditioning, continuous music). Not bursts or reverberation.
- On synthetic signals of known SNR (0-30 dB) it reads 2-4 dB low (never optimistic; `tests/test_metrics.py`). The calibration on the evaluation recordings is in "Measured numbers".

### Bandwidth estimate

Spectra of about 21 ms frames are scanned for a cliff: "the mean level over 1.8 kHz a little below" minus "the highest level from a little above up to the Nyquist frequency". Two tests; the lower edge found is the bandwidth (where the level is 10 dB under the level below the cliff):

- the noise floor (20th percentile of frame power per bin) drops by 27 dB or more across 500 Hz, that floor is at least 15 dB under the mean there (it is noise, not speech), and the loudest frames (99th percentile) drop by 20 dB or more too (not even a fricative goes above). Finds cuts that roll off over a few kHz, like low-bit-rate MP3.
- the mean spectrum drops by 30 dB or more across 200 Hz. Finds steep cuts in audio without a noise floor.

A natural recording's noise floor goes on up to the Nyquist frequency; MP3, telephone lines and low sample rates end it at the cut-off.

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

### Evaluation setup

Everything is synthetic. No real person's voice, stream or someone else's recording is used. The steps are in `scripts/demo/` and can be rerun (the audio itself is not in the repository).

| item | setup |
| --- | --- |
| voices | three voices from a local TTS (Irodori-TTS v4.1-Small), picked among the random voices it produces without a reference: one target (candidate 5) and two others (a similar female voice at ECAPA similarity 0.59 to the target, and a male voice at 0.20) |
| script | 288 fictional Japanese sentences written for this evaluation (`scripts/demo/lines.py`) |
| recordings | six recordings of about 3.7 min, 48 kHz mono 16-bit (dev 2, test 4). Each has 37 items: 18 clean utterances, 6 kinds of problem x 3, and one short music sting. A -70 dBFS pink-noise room tone runs under everything |
| problems | `noise`: white, pink or fan-like (with hum) noise at 0-10 dB SNR / `music`: synthetic background music at 0-8 dB / `clip`: gain of 3-6 then clipping at ±1 / `band`: a 32 kbit/s MP3 round trip or an 8 kHz round trip with ffmpeg / `other`: another voice alone / `overlap`: another voice starting 25-60 % into the sentence at 0 to -4 dB |
| ground truth | each utterance the pipeline cut is matched to the item it overlaps most; anything but `clean` should be dropped |
| thresholds | only three values were chosen on dev: `min_snr_db = 20`, the bandwidth detector's values and `min_dnsmos_ovrl = 2.6`. The speaker thresholds are voicesieve's (0.45 / 0.25). Everything below is the four test recordings |
| machine | the author's PC (RTX 3080 10 GB). Whisper large-v3 int8, ECAPA, Silero VAD 6.3 |

### Selection accuracy (test, default configuration)

| item | value |
| --- | --- |
| utterances cut | 257 (127 of them on items with a problem) |
| dropped utterances that really had a problem (precision) | **0.982** (0.995 weighted by time) |
| utterances with a problem that were dropped (recall) | **0.858** (0.836 by time) |
| clean utterances kept | **0.985** (128 of 130; the two dropped are sub-second pieces where the VAD split a sentence) |
| kept utterances that are clean | 0.877 |
| character error rate of kept transcripts (utterances covering a whole sentence, 331 characters) | 0.018 |
| audio kept | 6.0 min (of 10.9 min measured) |

![Share of utterances dropped per kind of problem, with and without separation](docs/images/detection.png)

| problem mixed in | dropped | main rule |
| --- | --- | --- |
| noise 0-10 dB | 23 / 23 | `low_snr` |
| music 0-8 dB | 21 / 21 | `low_snr` |
| clipping | 18 / 18 | `clipping` |
| MP3 32 kbit/s, 8 kHz | 20 / 23 | `band_limited` (the 3 missed are pieces of MP3 sentences the VAD split) |
| another voice alone | 15 / 21 | `other_speaker` (male 8 / 8, similar female 7 / 13) |
| another voice overlapping | 9 / 18 | `overlap` (male 9 / 11, similar female 0 / 7) |
| music only | 3 / 3 | `no_transcript`, `no_speech` |

**A similar voice gets through the default speaker thresholds about half the time.** The figure below re-judges the same measurements with other speaker thresholds (no model runs again, only selection). With these test voices, a whole-utterance threshold of 0.55 dropped every other-voice utterance and kept 97.7 % of the clean ones; a window threshold of 0.40 dropped 72 % of the overlaps and kept 98.5 % of the clean ones. TTS voices vary little within one speaker, and real recordings will likely give lower target similarities (a guess), so the defaults were not changed. Listen to the utterances near the threshold in `report.html` before choosing.

![Dropped problem utterances, kept clean utterances and so on as the speaker thresholds change](docs/images/sweep.png)

### Distributions

![Distributions of estimated SNR, bandwidth, clipping, speaker similarity, lowest window and speech rate on the test utterances, with the default thresholds](docs/images/metrics.png)

<sub>Blue: clean items; grey: items with a problem mixed in; dashed: default thresholds. The 257 test utterances.</sub>

On the 21 utterances with noise or music mixed in, the estimated SNR differed from the mixing SNR by 0.0 dB on average (-2.4 to +3.2 dB). Clean utterances read 38.5 dB or more (median 42 dB, set by the -70 dBFS room tone).

![SNR at mixing against estimated SNR](docs/images/snr.png)

### What vocal separation (`--separate`) changes

Running the same test split with Demucs first, 19 / 23 noise and 20 / 21 music utterances were kept. Their median estimated SNR after separation was 37.7 dB (noise) and 42.5 dB (music), and their median similarity to the target voice 0.70 and 0.77, a little below the clean utterances (0.80). Separation is off by default: in the author's original tests, running Demucs lowered the speaker similarity of the reference audio itself from 0.868 to 0.727. Use it when the only recordings you have are over music.

### DNSMOS (`[mos]`, optional)

On dev, DNSMOS P.835 OVRL was 2.64-3.36 for clean utterances and 1.09-2.51 for utterances with noise or music. With 2.6 as the threshold, test recall went from 0.858 to 0.874 and the share of clean utterances kept from 0.985 to 0.938. Clipped, band-limited and other-voice utterances had medians of 2.87-3.06, not separable from clean speech (3.09). On top of the SNR, bandwidth and speaker rules, DNSMOS added little here.

### Reproducibility and speed

- Building the test split twice from scratch, with separate output and cache folders, gave identical `utterances.jsonl` (every field), manifests and all 146 wav files byte for byte (`eval/results/determinism.json`).
- Time for the two dev recordings (7.4 min) on the first run: segmenting 11.7 s, speaker 5.2 s, transcription 83 s, measuring 2.7 s, export 1.3 s. With other jobs running on the same GPU, transcribing the four test recordings took 575 s. Speed was not benchmarked carefully.
- On later runs every model stage reads from the cache; the whole test split took about 40 s (with the measurements redone).

### Where the numbers come from

| numbers | source |
| --- | --- |
| "cleanliness more than training method" (speaker similarity 0.624-0.648 against 0.727; Demucs 0.868 → 0.727) | the author's original project notes (Irodori-TTS Speaker Inversion, tests with TTS-made voices) |
| speaker thresholds 0.45 and 0.25 and the ranges behind them | the [voicesieve](https://github.com/khrtz/voicesieve) README (tests of its original tool) |
| duration, clipping and speech-rate thresholds | defaults of the author's original tool |
| every other number in this section | running `scripts/demo/` in this repository (`eval/results/*.json`) |

## Design decisions and what was tried and dropped

- **Measure at the file's own sample rate.** At 16 kHz nothing above 8 kHz is visible and MP3 band limits cannot be seen. The rate is changed only at export.
- **Clipping is measured before separation.** Demucs smooths the flat tops away.
- **Every reason is kept.** With only the first rule that fired you cannot tell what loosening a threshold would let in. The report also counts "dropped for this reason alone".
- **One model stage at a time.** Running every stage per file would put Whisper, ECAPA and Demucs on the GPU together; each stage processes all files, then frees its model.
- **SNR from 10 ms frames with 75 % overlap.** The first version used 32 ms half-overlapping frames; a pause-less synthetic utterance without any noise read 9.6 dB and the CI test saw a clean utterance dropped as `low_snr`. Short frames find noise-only frames even in the short gaps between syllables; the same utterance now reads about 40 dB, and the dev separation (clean 37 dB and up, noise and music 10.8 dB and below) holds. Taking the 5th instead of the 10th percentile also fixed the pause-less case but read music utterances as high as 21.8 dB.
- **Bandwidth from a cliff in the noise floor, not in the mean spectrum.** The first version took "the highest frequency within 60 dB of the speech-band peak", which could not tell a cut from the natural high-frequency roll-off of speech. A cliff in the mean spectrum (30 dB) missed 32 kbit/s MP3, which rolls off over about 3 kHz; widening the cliff to 1 kHz then flagged half of the clean TTS utterances. The final test asks that the recording's noise floor (20th percentile of frame power) breaks off at a cliff and that even the loudest frames (99th percentile) stay down above it. On dev, clean utterances had floor drops of at most 14 dB and band-limited ones at least 32 dB.
- **Edge-corrected smoothing.** A moving average with zero padding raised the dB level near the Nyquist frequency and made the band above a cut look 70 dB louder (in a band holding only 16-bit quantisation noise).
- **voicesieve's utterance decision as is.** Utterances are passed as regions with settings that stop voicesieve from re-cutting them (`merge_gap=0`, unbounded `split_max`, `pad=0`); its per-recording re-centring is kept.
- **No limiter.** Export applies a gain for the loudness target and lowers it if the peak would pass -1 dBFS, so the waveform keeps its shape.
- **DNSMOS default 2.6.** It started as an unfounded 3.0, which dropped 33 % of the clean test utterances (median 3.09). Since this was noticed on test, the threshold was then chosen from the dev distribution alone, and the table above re-judges test with it.

## Limitations and known issues

- The evaluation is synthetic only. TTS voices are probably easier to tell apart than real recordings and vary less within one speaker (a guess). Not measured on real recordings.
- A similar-sounding voice gets through the default speaker thresholds about half the time (table above). Overlap is judged in 1.5 s windows, so short backchannels over the target are missed.
- The SNR estimate assumes stationary noise; bursts (a cough, a knock) and reverberation are not measured, and speech without gaps between syllables reads low.
- The bandwidth estimate relies on the noise floor breaking off; a recording that had broadband noise added after the band limit, or one with no noise floor at all, can hide a gentle cut-off.
- Clipping is counted as flat tops, so clipping smeared by MP3 and the like is not counted, and clips peaking under -12 dBFS are not measured.
- The speech-rate defaults are for Japanese; change them for other languages. ja-whisper-guard's stock-phrase filter is Japanese-specific too.
- The VAD also cuts at pauses inside sentences; pieces under one second are dropped as `too_short` (the two clean utterances dropped in test).
- Each input file is read into memory whole (0.7 GB per hour at 48 kHz). Split very long single recordings first.
- The cache key is path + size + mtime by default; moving the folder rebuilds everything (`input.hash_content = true` uses a content hash).
- Hugging Face models are not pinned to a revision; `build.json` records library versions and model names. Pass a local path as `transcribe.model` to pin one.
- GPU non-determinism may change results on another GPU or other library versions (two runs on the same machine matched).

## DNSMOS

Install `[mos]`, put `DNSMOS/DNSMOS/sig_bak_ovr.onnx` from Microsoft's [DNS-Challenge](https://github.com/microsoft/DNS-Challenge) into `~/.cache/voice-dataset-builder/dnsmos/` (or set `mos.model_dir`) and set `mos.enabled = true`. It is not downloaded automatically. The computation follows `dnsmos_local.py` from the same repository (16 kHz, 9.01 s windows, the P.835 calibration polynomials). That repository licenses code under MIT and documentation and other content under CC BY 4.0, and does not say which applies to the ONNX model files.

## Tests

```bash
pip install -e ".[dev]"
pytest                          # no models: measurements on synthetic signals, rules, manifests, caching and resume, failures, CLI
pytest -m model                 # through Silero, ECAPA and Whisper (needs a GPU, the weights and the scripts/demo corpus)
python scripts/make_figures.py  # rebuild docs/images/ from eval/results/
```

Rebuilding the evaluation (needs an environment with Irodori-TTS and a GPU):

```bash
python scripts/demo/synth_tts.py candidates --out eval/data/tts --seeds 0-11
python scripts/demo/pick_voices.py eval/data/tts
python scripts/demo/synth_tts.py lines --out eval/data/tts --target cand_05.wav --other cand_09.wav cand_00.wav
python scripts/demo/mix.py --tts eval/data/tts --out eval/data/corpus
python scripts/demo/evaluate.py --corpus eval/data/corpus --split test --config eval/configs/default.toml \
    --out eval/out/test_default --results eval/results/test_default.json
```

## License

voice-dataset-builder is MIT licensed ([LICENSE](LICENSE)). Model weights are not included in this repository. The licenses of the dependencies and models:

| component | license | used for |
| --- | --- | --- |
| numpy, scipy, soundfile | BSD-3-Clause | always |
| voicesieve, ja-whisper-guard | MIT | always |
| PyTorch | BSD-3-Clause | `[models]`, `[separate]` |
| Silero VAD (code and weights) | MIT | `[models]` |
| SpeechBrain / `speechbrain/spkrec-ecapa-voxceleb` | Apache-2.0 / Apache-2.0 | `[models]` (speaker) |
| faster-whisper / CTranslate2 | MIT / MIT | `[models]` (transcription) |
| Whisper large-v3 (`Systran/faster-whisper-large-v3`) | MIT | `[models]` (transcription) |
| Demucs (`htdemucs_ft`) | MIT | `[separate]` |
| onnxruntime | MIT | `[mos]` |
| DNSMOS P.835 | code MIT, other content CC BY 4.0, ONNX files not stated (see "DNSMOS") | `[mos]` |
| matplotlib | Matplotlib License (PSF-style) | `[report]` |
| PyYAML | MIT | `[yaml]` |
| ffmpeg | LGPL / GPL (depending on the build; only called as a command) | ingest |
| Irodori-TTS / `Aratako/Irodori-TTS-v4.1-Small` / `Aratako/Semantic-DACVAE-Japanese-32dim` | MIT / MIT (the model card has an Ethical Restrictions section) / MIT | only for making the evaluation audio (`scripts/demo/`) and the `irodori` export |
