# voice-dataset-builder

録音のフォルダから、音声合成（TTS）や声の学習に使える「きれいな発話のデータセット」を作る Python のパイプライン。

日本語 ・ [English](README.en.md)

> **Status: work in progress — phase 2（パイプラインと評価）。** API と出力の形はまだ変わることがあります。

![license MIT](https://img.shields.io/badge/license-MIT-0a58ca?style=flat-square)
![python 3.10-3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-0a58ca?style=flat-square)
![typed](https://img.shields.io/badge/types-py.typed-8a8f98?style=flat-square)

![長い録音を発話に切り、残した発話と落とした理由ごとの発話を時間軸に並べた図と、出力のデータセットの要約](docs/images/hero.png)

<sub>合成の試験用の録音（TTS で読み上げた架空の台本に、雑音・音楽・クリップ・帯域の欠け・別の声をわざと混ぜたもの）を実際に通した結果。上が入力の音量、下が切った発話（青が残した発話、灰が落とした発話。行は落とした最初の理由）。右は試験用の 4 本全体の要約。図は `scripts/make_figures.py` で作り直せる。</sub>

---

学習した声がどれだけ元の声に似るかは、学習の方法より、学習に使う音声のきれいさで決まりました（作者の試験で、同じ声を同じ方法で学習しても、BGM を分離した音声では話者類似度 0.624〜0.648、きれいな音声では 0.727。下の「数値の出典」）。
このライブラリは、その「きれいさ」を作る工程を 1 本にしたものです。

```
録音のフォルダ ─▶ 取り込み ─▶ (声の分離) ─▶ 発話に切る ─▶ (話者の絞り込み) ─▶ 文字起こし
                                                                                  │
   データセット ◀─ manifest・レポート・データカード ◀─ 書き出し ◀─ 選別 ◀─ 採点 ◀─┘
```

- 入力は ffmpeg が読める形式なら何でもよく、元の標本化周波数のまま測ります（16 kHz に落としてから測ると、帯域の欠けが見えなくなるため）。
- 発話ごとに 最大 13 の指標を測り、名前の付いた閾値で選別します。**落とした発話には、引っかかったすべての理由を付けて表に残します。**
- 段ごとの結果をファイルごとにキャッシュします。同じ設定で再実行するとモデルは動かず、ファイルを足すと新しいファイルだけを処理し、閾値を変えると選別と書き出しだけが走ります。
- 書き出しはモノラルの wav（既定 44.1 kHz、-20 LUFS にそろえる）と、学習ツールごとの manifest、HTML のレポート、データカード（`DATACARD.md`）、機械が読むための `summary.json` です。

部品として、同じ作者の [voicesieve](https://github.com/khrtz/voicesieve)（話者の区間の判定、Demucs の分離）と [ja-whisper-guard](https://github.com/khrtz/ja-whisper-guard)（日本語 Whisper のでっち上げの除去）を使います。

## 何が解けるのか

| 手段 | 困るところ |
| --- | --- |
| VAD で切って Whisper にかけるだけのスクリプト | 雑音・BGM・クリップ・MP3 由来の帯域の欠け・別の人の声が混じった発話がそのまま入る。Whisper が無音や息にでっち上げた文が残る |
| 1 つの総合スコア（例: DNSMOS）で足切り | なぜ落ちたかが分からず、閾値を直す手がかりがない。帯域の欠け、別の人の声、文字起こしの誤りは測っていない |
| 1 本ずつ聞いて選ぶ | 数十時間の録音では終わらない |
| **voice-dataset-builder** | 指標ごとに閾値と根拠があり、落とした理由がすべて残る。再実行・追加・閾値の変更が速い |

## インストール

PyPI には登録していません。GitHub から入れます。ffmpeg が PATH にあると、どの形式でも読めます（無ければ wav・flac・ogg だけ）。

```bash
pip install "voice-dataset-builder[models] @ git+https://github.com/khrtz/voice-dataset-builder"
```

| extra | 入るもの | 用途 |
| --- | --- | --- |
| なし | numpy, scipy, soundfile, voicesieve, ja-whisper-guard（どちらもモデルなし） | 指標の計算、選別、書き出し、レポート（VAD は音量式、文字起こしは自前のエンジンか横に置いたテキスト） |
| `[models]` | torch, silero-vad, speechbrain, faster-whisper | Silero VAD、ECAPA の話者照合、Whisper large-v3 |
| `[separate]` | torch, demucs | 声の分離（`--separate`） |
| `[mos]` | onnxruntime | DNSMOS P.835（モデルのファイルは自分で置く。下の「DNSMOS」） |
| `[report]` | matplotlib | レポートの図 |
| `[yaml]` | pyyaml | YAML の設定ファイル |
| `[all]` | 上の全部 | |

モデルの重みは初回に取得されます（Whisper は Hugging Face の `Systran/faster-whisper-large-v3`、ECAPA は `speechbrain/spkrec-ecapa-voxceleb`、Silero VAD は pip のパッケージに同梱、Demucs は torch hub）。GPU があれば使います。

## 使い方

### コマンド

```bash
# 録音のフォルダ -> データセット
vdb build recordings/ -o dataset/

# 目的の人だけを残す（その人だけが話している録音を 1 分ほど）。BGM の上の録音は声を分離してから
vdb build recordings/ -o dataset/ --speaker me_01.wav me_02.wav --separate

# 出力の形式と標本化周波数
vdb build recordings/ -o dataset/ --format jsonl,ljspeech,sbv2,gptsovits --sample-rate 24000

# 設定ファイル（既定値の一覧を書き出してから編集する）と、1 項目だけの上書き
vdb config > vdb.toml
vdb build recordings/ -o dataset/ -c vdb.toml --set quality.min_snr_db=20

# レポートとデータカードを作り直す / ファイル 1 本の指標を見る
vdb report dataset/
vdb inspect take_01.wav
```

### 設定ファイル

工程・閾値・出力形式は 1 つの TOML（または YAML）に書けます。書かなかった項目は既定値のまま、知らない項目はエラーです。使った設定は出力の `build.json` と `DATACARD.md` に全部残ります。

```toml
[segment]
split_max = 12.0          # これより長い発話は無音の谷で分ける

[speaker]
references = ["refs/me_01.wav", "refs/me_02.wav"]

[quality]
min_snr_db = 20.0         # 既定 15
max_duration = 15.0
min_avg_logprob = -0.8    # None にした項目（TOML では書かない）は判定しない

[export]
sample_rate = 24000
formats = ["jsonl", "sbv2", "gptsovits"]
speaker_name = "narrator"
```

### Python

```python
from voice_dataset_builder import BuildConfig, build, load_config

cfg = load_config("vdb.toml")          # または BuildConfig()
cfg.speaker.references = ["refs/me_01.wav"]
res = build("recordings/", "dataset/", cfg)

print(res.summary["kept"], res.summary["kept_hours"], res.summary["drop_reasons"])
for u in res.utterances:               # 残した発話も落とした発話も、指標と理由つき
    if not u["kept"]:
        print(u["id"], u["reasons"], u.get("snr_db"), u.get("text"))
for f in res.failures:                 # 読めなかったファイルなど（ビルドは止まらない）
    print(f["source"], f["stage"], f["error"])
```

指標と選別の規則は単独でも使えます。

```python
from voice_dataset_builder import QualityThresholds, judge, signal_metrics

m = signal_metrics(clip, 44100)        # duration, snr_db, clip_ratio, bandwidth_hz, silence_ratio, loudness_lufs, peak_dbfs
reasons = judge(m, QualityThresholds(), export_sr=44100)   # 例: ["low_snr", "band_limited"]
```

Whisper の代わりに別の文字起こしを使うときは、`name` と `transcribe(x16k, offset) -> セグメントの list` を持つものを `build(..., engine=...)` に渡します。VAD も `vad=関数(wav16k, 16000) -> [(開始, 終了), ...]` で差し替えられます。すでに 1 ファイル 1 発話に切ってあるコーパスは `segment.mode = "file"` にし、`<名前>.txt` か `.lab` を横に置けば、それを文字起こしとして使います。

## ワークフローへの組み込み

`vdb build` は、ほかの道具やエージェントから呼ばれることを前提にしています。

- **終了コード**: 0 = 全部処理した、1 = 段を始められない（モデルや extra が無い）、2 = 引数か設定の誤り、3 = データセットは書いたが一部の入力が失敗した（`failures.json`）
- **`--json`**: 終わりに `summary.json` と同じ内容を標準出力に出す（件数、時間、落とした理由の内訳、ファイルごとの件数、manifest の場所、設定のハッシュ）
- **`events.jsonl`**: 段とファイルごとの進捗と失敗を 1 行 1 JSON で追記する。人向けのログは標準エラーと `vdb.log`
- **再現**: 同じ設定・同じ入力なら同じ結果になるよう、乱数（Python、numpy、torch、CTranslate2、Demucs のずらし）を `run.seed` で固定し、設定の全体・設定のハッシュ・ライブラリとモデルの版・ffmpeg の版を `build.json` に残す
- **差分だけ処理**: キャッシュの鍵は「入力ファイル（パス・大きさ・更新時刻。`input.hash_content = true` なら中身のハッシュ）× その段の設定 × 前の段の鍵」。録音を足して同じコマンドを流すと、新しいファイルの分だけモデルが動く
- **失敗で止めない**: 1 本のファイルが壊れていても、そのファイルを `failures.json` に記録して残りを続ける

録音のフォルダ → データセット → 学習 → 評価、の流れを make で書く例です（学習と評価のコマンドは使うツールのものに置き換えてください）。

```make
DATA := build/dataset

$(DATA)/summary.json: vdb.toml $(wildcard recordings/*)
	vdb build recordings/ -o $(DATA) -c vdb.toml --json > build/summary.json; \
	  code=$$?; [ $$code -eq 0 ] || [ $$code -eq 3 ]   # 一部のファイルの失敗は許す

train: $(DATA)/summary.json
	python -c "import json,sys; s=json.load(open('$(DATA)/summary.json')); sys.exit(s['kept_hours'] < 0.5)"
	# 例: Style-Bert-VITS2 なら wavs/ と esd.list を Data/<モデル名>/ に置いて前処理と学習へ

eval: train
	# 学習した声で読み上げ、話者類似度などを測る
```

just なら同じことが次のように書けます。

```just
dataset:
    vdb build recordings/ -o build/dataset -c vdb.toml -q
report:
    vdb report build/dataset
```

GitHub Actions では、GPU のある self-hosted runner で動かし、データカードを成果物として残せます。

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

## 出力

```
dataset/
  wavs/<id>.wav          残した発話（モノラル 16 bit、既定 44.1 kHz、-20 LUFS、ピーク -1 dBFS 以下）
  rejected/<id>.wav      落とした発話（export.keep_rejected = true のとき。聞いて確かめる用）
  manifest.jsonl         既定の manifest（id, audio, text, duration, speaker, language, 元のファイルと時刻, 指標）
  metadata.csv           LJSpeech 形式（id|text|text）
  metadata.jsonl         Hugging Face の audiofolder 形式（file_name, text, speaker）
  esd.list               Style-Bert-VITS2（<id>.wav|話者|JP|text）
  gptsovits.list         GPT-SoVITS（絶対パス|話者|ja|text）
  irodori/manifest.jsonl Irodori-TTS（DACVAE の latent。irodori_tts を入れた環境で）
  utterances.csv/.jsonl  残した発話も落とした発話も、すべての指標と理由
  report.html            指標の分布と閾値、理由の内訳、発話ごとの表（音声つき）
  DATACARD.md            件数、時間、指標の分布、除外の内訳、使った設定、版
  summary.json           機械が読む要約（--json と同じ）
  build.json             設定の全体、版、モデル、段ごとの時間、入力の一覧
  failures.json          失敗したファイルと段とエラー
  events.jsonl, vdb.log  進捗
  .vdb-cache/            段ごとのキャッシュ（run.cache_dir で場所を変えられる）
```

manifest の形式は、各ツールの配布元の文書とコードで確かめたものだけです。

| 形式 | 確かめたこと |
| --- | --- |
| `ljspeech` | LJSpeech-1.1 の `metadata.csv`（`|` 区切り 3 列、見出しなし、`wavs/<id>.wav`） |
| `hf` | Hugging Face datasets の audiofolder（`metadata.jsonl` の `file_name`）。Irodori-TTS の `prepare_manifest.py` は `--dataset <出力のフォルダ> --audio-column audio --text-column text --speaker-column speaker` でこれを読める |
| `sbv2` | Style-Bert-VITS2 の `preprocess_text.py` が読む 4 列（`utt|spk|language|text`）、言語は `JP`/`EN`/`ZH`。既定のファイル名は `esd.list`、音声は `Data/<モデル名>/wavs/`。1 列目はファイル名だけなので、`--correct_path` で `wavs/` の下として解決させる |
| `gptsovits` | GPT-SoVITS の README の `vocal_path|speaker_name|language|text`、言語は `zh`/`ja`/`en`/`ko`/`yue`。パスは README の例に合わせて絶対パス（出力のフォルダを動かしたら作り直す） |
| `irodori` | Irodori-TTS の `prepare_manifest.py` と同じ中身（`text`, `latent_path`, `num_frames`, `speaker_id`、DACVAE の決定的な encode、-16 dB の正規化、`normalize_text`） |

## 指標と既定の閾値

発話ごとに測り、`[quality]` の閾値で選別します。どの閾値も `None` にすると判定しません。

| 理由のコード | 指標 | 既定 | 根拠 |
| --- | --- | --- | --- |
| `too_short` / `too_long` | 長さ | 1〜20 秒 | 作者の元のツールの値。短い発話は抑揚が乏しく、長い発話は学習のバッチを圧迫する |
| `low_snr` | 推定 SNR | 15 dB 以上 | 下の「SNR の推定」。試験の dev で決めた |
| `clipping` | ピークの平らな連続にある標本の割合（分離前の元の音で測る） | 0.1 % 以下 | 元のツールの値 |
| `band_limited` | 実効の帯域（スペクトルの崖） | 書き出しのナイキスト周波数の 0.8 倍以上 | 44.1 kHz なら 17.6 kHz。MP3 の 16 kHz 付近の切れ、電話の 4 kHz、低い標本化周波数を落とす。24 kHz に書き出すなら 9.6 kHz で足りる |
| `too_much_silence` | 最大の枠より 40 dB 以上小さい 20 ms 枠の割合 | 50 % 以下 | 余白が多すぎる切り方を落とす |
| `too_quiet` | ラウドネス（BS.1770、正規化の前） | -45 LUFS 以上 | 持ち上げると雑音ばかりになる |
| `other_speaker` | 目的の人の声との類似度（voicesieve、ECAPA） | 0.45 以上 | voicesieve の実測（目的の人 0.474〜0.870、ほかの声 0.005〜0.386） |
| `overlap` | 発話の中の 1.5 秒の窓の最小の類似度 | 0.25 以上 | voicesieve の実測（2 人が重なった発話は 0.079〜0.193） |
| `no_transcript` | ja-whisper-guard がすべてのセグメントを落とした、または空 | — | 無音・息・音楽へのでっち上げ、繰り返し |
| `no_speech` | Whisper の no_speech_prob | 0.6 以下 | ja-whisper-guard と同じ値 |
| `low_asr_confidence` | Whisper の avg_logprob | -1.0 以上 | Whisper 自身の fallback の閾値 |
| `speech_rate_low` / `_high` | 1 秒あたりの文字数（句読点を除く） | 1.5〜14 | 元のツールの日本語の値。外れると文字起こしか切り方が誤っていることが多い。言語ごとに変える |
| `low_mos` | DNSMOS P.835 OVRL（`mos.enabled` のとき） | 3.0 以上 | 選んだ値 |
| `failed` | その発話の処理で例外 | — | |

### SNR の推定

周波数の帯ごとに、32 ms の枠の電力の下から 10 % の値を雑音とみなし、定常な雑音の周期図が従う指数分布の 10 % 点で割って偏りを除きます。音声は時間と周波数の上でまばらなので、発話の途中でもほとんどの帯に静かな枠があります。信号の電力は平均の電力から雑音を引いた値です。

- 定常な雑音（ヒス、ハム、空調、鳴り続ける BGM）を測れます。突発的な音や残響は測れません。
- 合成の信号では、音声のない枠が 2 割ほどしかないため 1〜5 dB 低めに出ました（楽観的には出ない向きの偏り。`tests/test_metrics.py`）。試験の録音での較正は下の図。

### 帯域の推定

長時間のスペクトル（Welch、約 43 ms）を 100 Hz でならし、「下の 1.8 kHz の平均の水準」と「上のすべての最大の水準」の差が最も大きい周波数を探します。差が 30 dB 以上なら崖とみなし、水準が崖の下より 10 dB 落ちる点を帯域とします。MP3 などの切れは数百 Hz で数十 dB 落ちてそのまま下がり続けますが、自然な音声やマイクの雑音はなだらかに下がるので区別できます。

## しくみ

![工程の図。取り込み、分離（任意）、発話に切る、話者（任意）、文字起こし、採点、選別、書き出し、manifest とレポート](docs/images/pipeline.png)

1. **取り込み**: ffmpeg で元の標本化周波数のままモノラルにする（48 kHz を超えるものは 48 kHz に）。
2. **分離**（`--separate`）: voicesieve の Demucs（`htdemucs_ft` のうち vocals を受け持つ 1 モデルだけ、ずらしの乱数を固定）。結果は 24 bit の FLAC でキャッシュする。
3. **発話に切る**: Silero VAD の区間を 0.3 秒未満の間でつなぎ、15 秒を超えたら音量の谷で 1.5〜15 秒に分け、前後に 0.1 秒の余白を付ける（隣と重ならないように中点で止める）。
4. **話者**（`--speaker`）: 参照の録音からプロファイルを作り（voicesieve の `enroll`）、発話をそのまま区間として `UtteranceConfig` で判定する。録音ごとに重心を作り直したあとの類似度と、中の 1.5 秒の窓の最小を記録する。
5. **文字起こし**: 発話ごとに 16 kHz で Whisper（既定 large-v3 の int8）にかけ、ja-whisper-guard の `check_segment` で定型のでっち上げ・繰り返し・no_speech などのセグメントを落とす。decoder の avg_logprob と no_speech_prob は長さで重み付けして平均する。
6. **採点**: 上の表の指標を、書き出す音声（分離したなら分離後）の元の標本化周波数で測る。クリップだけは分離前の元の音で測る（分離するとクリップの平らな頭がならされるため）。
7. **選別**: すべての規則で判定し、引っかかった理由をすべて残す。
8. **書き出し**: 書き出しの標本化周波数に変換し、-20 LUFS にそろえる（ピークが -1 dBFS を超えるなら、そこで止まる利得にする。リミッターはかけない）。
9. **manifest・表・レポート・データカード**。

モデルを使う段（分離、VAD、話者、文字起こし、DNSMOS）は、すべてのファイルを 1 段ずつ処理し、段が終わるとモデルを解放します。GPU に大きなモデルが同時に 2 つ載ることはありません。

## 実測の数値

（作業中）

## 設計の判断と試して捨てたもの

（作業中）

## 制限・既知の課題

（作業中）

## テスト

```bash
pip install -e ".[dev]"
pytest                          # モデル不要。合成信号で指標、規則、manifest、キャッシュと再開、失敗の扱い、CLI
pytest -m model                 # Silero・ECAPA・Whisper を通す（GPU とモデルの重みが要る）
python scripts/make_figures.py  # docs/images/ の図を eval/results/ から作り直す
```

## ライセンス

voice-dataset-builder は MIT ライセンスです（[LICENSE](LICENSE)）。

（依存とモデルの表は作業中）
