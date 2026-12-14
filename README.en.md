# voice-dataset-builder

A Python pipeline that turns a folder of recordings into a clean utterance dataset for text-to-speech and voice training.

[日本語](README.md) ・ English

> **Status: work in progress — phase 1 (skeleton and metrics).** The API and the output layout may still change.

![license MIT](https://img.shields.io/badge/license-MIT-0a58ca?style=flat-square)
![python 3.10-3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-0a58ca?style=flat-square)
![typed](https://img.shields.io/badge/types-py.typed-8a8f98?style=flat-square)

How close a trained voice sounds to its source depends more on how clean the training audio is than on the training method. This library makes that cleaning one pipeline.

Ingest (ffmpeg) → optional vocal separation (Demucs) → cut into utterances (VAD) → optional speaker filtering (voicesieve) → transcription with hallucination removal (ja-whisper-guard) → per-utterance quality scoring and selection → loudness-matched export → training manifests, a report and a data card.

> **Do not train on anyone's voice without their permission.** Also follow the terms of the TTS model you train (for example the ethical restrictions in the Irodori-TTS model card).

## Install

```bash
pip install "voice-dataset-builder[models] @ git+https://github.com/khrtz/voice-dataset-builder"
```

(Usage, metrics, measured numbers and figures are in progress.)

## License

MIT ([LICENSE](LICENSE)).
