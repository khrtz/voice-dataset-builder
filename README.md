# voice-dataset-builder

録音のフォルダから、音声合成（TTS）や声の学習に使える「きれいな発話のデータセット」を作る Python のパイプライン。

日本語 ・ [English](README.en.md)

> **Status: work in progress — phase 1（骨組みと指標）。** API と出力の形はまだ変わります。

![license MIT](https://img.shields.io/badge/license-MIT-0a58ca?style=flat-square)
![python 3.10-3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-0a58ca?style=flat-square)
![typed](https://img.shields.io/badge/types-py.typed-8a8f98?style=flat-square)

声の似かたを決めるのは、学習の方法より学習に使う音声のきれいさです。このライブラリは、その「きれいさ」を作る工程を 1 本にします。

取り込み（ffmpeg）→ 声の分離（任意、Demucs）→ 発話に切る（VAD）→ 話者の絞り込み（任意、voicesieve）→ 文字起こしとでっち上げの除去（ja-whisper-guard）→ 発話ごとの品質の採点と選別 → 音量と形式をそろえて書き出し → 学習用の manifest、レポート、データカード。

> **本人の許可のない声で学習しないでください。** 使う音声合成モデルの利用条件（例: Irodori-TTS のモデルカードの倫理上の制限）にも従ってください。

## インストール

```bash
pip install "voice-dataset-builder[models] @ git+https://github.com/khrtz/voice-dataset-builder"
```

（使い方、指標、実測の数値、図は作業中です。）

## ライセンス

MIT（[LICENSE](LICENSE)）。
