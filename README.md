# voice-dataset-builder

録音のフォルダから、音声合成（TTS）や声の学習に使える「きれいな発話のデータセット」を作る Python のパイプライン。

日本語 ・ [English](README.en.md)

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
min_snr_db = 25.0         # 既定 20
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
| `low_snr` | 推定 SNR | 20 dB 以上 | 下の「SNR の推定」。評価の dev で、雑音・BGM を混ぜた発話は 10.8 dB 以下、きれいな発話は 37.0 dB 以上だった。余裕を雑音の側に寄せた |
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
| `low_mos` | DNSMOS P.835 OVRL（`mos.enabled` のとき） | 2.6 以上 | 評価の dev で、きれいな発話 2.64〜3.36、雑音・BGM 1.09〜2.51 |
| `failed` | その発話の処理で例外 | — | |

### SNR の推定

周波数の帯ごとに、約 10 ms の枠（75 % 重ねる）の電力の下から 10 % の値を雑音とみなし、定常な雑音の周期図が従う指数分布の 10 % 点で割って偏りを除きます。音声は時間と周波数の上でまばらなので、発話の途中でもほとんどの帯に静かな枠があります。信号の電力は平均の電力から雑音を引いた値です。

- 定常な雑音（ヒス、ハム、空調、鳴り続ける BGM）を測れます。突発的な音や残響は測れません。
- 既知の SNR（0〜30 dB）の合成信号では 2〜4 dB 低めに出ます（楽観的には出ない向きの偏り。`tests/test_metrics.py`）。評価の録音での較正は「実測の数値」の図。

### 帯域の推定

約 21 ms の枠のスペクトルから、「その周波数の少し下の 1.8 kHz の平均の水準」と「少し上からナイキスト周波数までの最大の水準」の差（崖）を探します。次の 2 つを調べ、見つかった低い方を帯域とします（崖の下の水準から 10 dB 落ちた点）。

- 雑音の床（帯ごとに枠の電力の下から 20 %）が 500 Hz の幅をおいて 27 dB 以上落ち、床がその帯の平均より 15 dB 以上低く（音声ではなく雑音である）、最も大きい枠（99 %）も 20 dB 以上落ちている（摩擦音すら上に出ない）。低いビットレートの MP3 のように数 kHz かけてなだらかに落ちる切れも見つかる。
- 平均のスペクトルが 200 Hz の幅で 30 dB 以上落ちている。雑音の床のない音を不可逆に圧縮したような、急な切れを見つける。

録音の雑音の床は、自然ならナイキスト周波数まで続き、MP3・電話・低い標本化周波数を通すと切れ目でなくなります。この違いを使っています。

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

### 評価の条件

すべて合成のデータです。実在の人の声、配信、他人の録音は使っていません。作り方は `scripts/demo/` にあり、同じ手順で作り直せます（音声そのものはリポジトリに入れていません）。

| 項目 | 内容 |
| --- | --- |
| 声 | ローカルの TTS（Irodori-TTS v4.1-Small）で作った 3 つの声。参照なしの生成で乱数ごとに出る声から選び、目的の声 1 つ（候補 5 番）と、ほかの声 2 つ（ECAPA の類似度が目的の声に 0.59 の似た女声と、0.20 の男声） |
| 台本 | この評価のために書いた架空の日本語の文 288 個（`scripts/demo/lines.py`） |
| 録音 | 48 kHz モノラル 16 bit、約 3.7 分の録音 6 本（dev 2 本、test 4 本）。1 本に 37 項目: きれいな発話 18、問題を混ぜた発話を 6 種類 × 3、音楽だけの短い断片 1。全体に -70 dBFS のピンクノイズ（部屋の音）を敷く |
| 混ぜた問題 | `noise`: 白・ピンク・換気扇風（ハム付き）の雑音を SNR 0〜10 dB で / `music`: 合成の BGM を 0〜8 dB で / `clip`: 3〜6 倍に上げて ±1 で切る / `band`: ffmpeg で 32 kbit/s の MP3 を通す、または 8 kHz を通す / `other`: ほかの声だけ / `overlap`: 発話の 25〜60 % の所から、ほかの声が 0〜-4 dB で重なる |
| 正解 | パイプラインが切った発話を、いちばん重なる項目に対応させる。`clean` 以外は落とすのが正解 |
| 閾値 | dev で決めたのは 3 つだけ: `min_snr_db = 20`、帯域の推定の値、`min_dnsmos_ovrl = 2.6`。話者の閾値は voicesieve の値（0.45 / 0.25）のまま。以下は test の 4 本の結果 |
| 機械 | 作者の PC（RTX 3080 10 GB）。Whisper large-v3 int8、ECAPA、Silero VAD 6.3 |

### 選別の精度（test、既定の設定）

| 項目 | 値 |
| --- | --- |
| 切った発話 | 257（うち問題を混ぜた項目に当たるもの 127） |
| 落とした発話のうち、本当に問題があった割合（適合率） | **0.982**（時間で重み付けすると 0.995） |
| 問題のある発話のうち、落とせた割合（再現率） | **0.858**（時間で 0.836） |
| きれいな発話のうち、残した割合 | **0.985**（130 のうち 128。落ちた 2 つは VAD が文を細かく切った 1 秒未満の断片） |
| 残した発話のうち、きれいな発話の割合 | 0.877 |
| 残した文の文字起こしの文字誤り率（文全体を覆う発話、331 文字） | 0.018 |
| 残した音声 | 6.0 分（測った 10.9 分のうち） |

![問題の種類ごとに、落とせた発話の割合。分離ありとの比較](docs/images/detection.png)

| 混ぜた問題 | 落とせた割合 | 主に効いた規則 |
| --- | --- | --- |
| 雑音 0〜10 dB | 23 / 23 | `low_snr` |
| BGM 0〜8 dB | 21 / 21 | `low_snr` |
| クリップ | 18 / 18 | `clipping` |
| MP3 32 kbit/s・8 kHz | 20 / 23 | `band_limited`（落とせなかった 3 つは MP3 の文が VAD で分かれた断片） |
| ほかの声だけ | 15 / 21 | `other_speaker`（男声 8 / 8、似た女声 7 / 13） |
| ほかの声が重なる | 9 / 18 | `overlap`（男声 9 / 11、似た女声 0 / 7） |
| 音楽だけ | 3 / 3 | `no_transcript`・`no_speech` |

**似た声は既定の話者の閾値では半分ほど残ります。** 下の図は、同じ測定値のまま話者の閾値だけを変えて選び直した結果です（モデルは動かさず、選別だけをやり直しています）。この試験の声では、全体の閾値を 0.55 にするとほかの声はすべて落ち、きれいな発話は 97.7 % 残りました。窓の閾値を 0.40 にすると、重なりの 72 % を落とし、きれいな発話は 98.5 % 残りました。ただし TTS の声は 1 人の中のばらつきが小さく、実際の録音では本人の類似度ももっと下がるはずなので（推測）、既定値は変えていません。`report.html` で閾値の近くの発話を聞いてから決めてください。

![話者の閾値と窓の閾値を変えたときの、問題のある発話を落とせた割合、きれいな発話を残した割合など](docs/images/sweep.png)

### 指標の分布

![test の発話の、推定 SNR、帯域、クリップ、話者の類似度、窓の最小、話速の分布と既定の閾値](docs/images/metrics.png)

<sub>青がきれいな項目、灰が問題を混ぜた項目、破線が既定の閾値。test の 257 発話。</sub>

推定 SNR は、雑音と BGM を混ぜた 21 発話で、混ぜたときの SNR との差が平均 0.0 dB、-2.4〜+3.2 dB でした。きれいな発話は 38.5 dB 以上（中央値 42 dB、部屋の音 -70 dBFS による）。

![混ぜたときの SNR と推定した SNR](docs/images/snr.png)

### 声の分離（`--separate`）で変わること

同じ test を Demucs で声を分離してから通すと、雑音の 19 / 23、BGM の 20 / 21 の発話が残りました。分離後の推定 SNR の中央値は 37.7 dB（雑音）、42.5 dB（BGM）、目的の声との類似度の中央値は 0.70（雑音）、0.77（BGM）で、きれいな発話（0.80）より少し低くなりました。分離は既定では使いません。作者の元の試験で、Demucs を通すと参照の音声そのものの話者類似度が 0.868 から 0.727 に下がったためです。BGM の上で話している録音しかないときに使ってください。

### DNSMOS（`[mos]`、任意）

DNSMOS P.835 の OVRL は、dev できれいな発話 2.64〜3.36、雑音・BGM を混ぜた発話 1.09〜2.51 でした。この間の 2.6 を閾値にすると、test では再現率が 0.858 → 0.874 に上がり、きれいな発話を残す割合は 0.985 → 0.938 に下がりました。クリップ・帯域・ほかの声の発話の中央値は 2.87〜3.06 で、きれいな発話（3.09）と分かれませんでした。SNR・帯域・話者の規則で落とせるものに、DNSMOS を足しても得るものは小さいという結果です。

### 再現性と速さ

- test を、出力とキャッシュを別にして 2 回ゼロから作ると、`utterances.jsonl` の全項目、manifest、146 個の wav がバイト単位で一致しました（`eval/results/determinism.json`）。
- 時間は、dev の 2 本（7.4 分）を初めて通したときで、発話に切る 11.7 秒、話者 5.2 秒、文字起こし 83 秒、採点 2.7 秒、書き出し 1.3 秒でした。同じ GPU でほかの処理が動いていたときは、test の 4 本の文字起こしに 575 秒かかりました。速さを詰めた測定はしていません。
- 2 回目以降は、モデルを使う段はすべてキャッシュから読み、test 全体で約 40 秒（採点を作り直したとき）でした。

### 数値の出典

| 数値 | 出典 |
| --- | --- |
| 「学習の方法より音声のきれいさ」（話者類似度 0.624〜0.648 と 0.727、Demucs で 0.868 → 0.727） | 作者の元のプロジェクトの記録（Irodori-TTS の Speaker Inversion、TTS で作った声の試験） |
| 話者の閾値 0.45・0.25 と、その根拠の範囲 | [voicesieve](https://github.com/khrtz/voicesieve) の README（元のツールの試験） |
| 長さ・クリップ・話速の閾値 | 作者の元のツールの既定値 |
| この節のそれ以外の数値 | このリポジトリの `scripts/demo/` を実行した結果（`eval/results/*.json`） |

## 設計の判断と試して捨てたもの

- **元の標本化周波数で測る。** 16 kHz に落としてから測ると 8 kHz より上が見えず、MP3 の帯域の欠けが分かりません。取り込みでは標本化周波数を変えず、書き出しのときにだけ変換します。
- **クリップは分離前の音で測る。** Demucs を通すとクリップの平らな頭がならされて見えなくなります。
- **落とした理由はすべて残す。** 最初に当たった 1 つだけにすると、閾値を緩めたときに何が残るかが分かりません。レポートには「その理由だけで落ちた数」も出します。
- **モデルは 1 段ずつ。** 1 ファイルずつ全段を回すと、Whisper と ECAPA と Demucs が同時に GPU に載ります。段ごとに全ファイルを処理してから解放します。
- **SNR の推定は 10 ms の枠を 75 % 重ねる。** 最初は 32 ms の枠を半分重ねていましたが、間のない合成の発話（雑音なし）が 9.6 dB と読まれ、CI のテストで「きれいな発話が `low_snr`」になりました。短い枠なら音節の間の短い隙間にも雑音だけの枠ができ、同じ発話が約 40 dB になりました。dev での分かれ方（きれいな 37 dB 以上、雑音・BGM 10.8 dB 以下）も保たれています。下からの割合を 5 % にする案は、間のない発話には効きましたが、BGM の発話を 21.8 dB と高く読みました。
- **帯域は平均のスペクトルではなく、雑音の床の崖で見る。** 最初は「話声の帯域の最大から 60 dB 以内の最も高い周波数」を使いましたが、自然な音声の高域の下がり方と区別できませんでした。次に平均のスペクトルの崖（30 dB）にしましたが、32 kbit/s の MP3 は約 3 kHz かけてなだらかに落ちるので見逃しました。崖の幅を 1 kHz に広げると、今度はきれいな TTS の発話の半分が「帯域が狭い」になりました。最後に、録音の雑音の床（枠ごとの電力の下から 20 %）が崖で途切れ、しかも最も大きい枠（99 %）も上に出ないことを条件にしました。dev では、きれいな発話の床の落差が 14 dB 以下、帯域を削った発話が 32 dB 以上に分かれました。
- **平滑化の端を補正する。** 移動平均を端でゼロ詰めすると、ナイキスト周波数の近くの水準が dB で持ち上がり、崖の上が 70 dB 明るく見えていました（16 bit の量子化雑音だけの帯で起きた）。
- **話者の判定は voicesieve の発話単位の判定をそのまま使う。** 発話を区間として渡し、voicesieve に切り直させない設定（`merge_gap=0`、`split_max` を無限大、`pad=0`）にしています。録音ごとの重心の作り直しも voicesieve のままです。
- **リミッターをかけない。** 書き出しはラウドネスに合わせた利得だけで、ピークが -1 dBFS を超えるなら利得を下げます。波形の形を変えないためです。
- **DNSMOS の既定の閾値は 2.6。** 最初は根拠なく 3.0 にしていて、test で通したときにきれいな発話の 33 % を落としました（中央値 3.09）。test を見てから気づいたので、閾値は dev の分布だけを見て 2.6 に決め直し、上の表はその値で test を選び直した結果です。

## 制限・既知の課題

- 評価はすべて合成データです。TTS の声どうしは実際の録音より分けやすく、1 人の中のばらつきも小さいと考えられます（推測）。実際の録音では測っていません。
- 似た声の人は、既定の話者の閾値では半分ほど残ります（上の表）。重なりの判定は 1.5 秒の窓の単位なので、短い相づちの重なりは見逃します。
- SNR の推定は定常な雑音を前提にしています。突発的な音（咳、物音）や残響は測りません。音節の間に隙間のない発話では低めに出ます。
- 帯域の推定は、雑音の床が崖で途切れることを使います。帯域を削ったあとに広い帯域の雑音が足された録音や、雑音の床がまったくない録音では、なだらかな切れを見逃します。
- クリップは平らな頭で数えるので、MP3 などで崩れたクリップは数えません。また、ピークが -12 dBFS 未満の発話では測りません。
- 話速（文字/秒）の既定値は日本語の値です。ほかの言語では変えてください。ja-whisper-guard の定型句のふるいも日本語向けです。
- VAD は文の途中の間でも切ります。1 秒未満の断片は `too_short` で落ちます（test では、きれいな発話の落ちた 2 つがこれ）。
- 入力の 1 ファイルを丸ごとメモリに読みます（48 kHz で 1 時間 0.7 GB）。何時間もある 1 本の録音は、先に分けてください。
- キャッシュの鍵は既定で「パス・大きさ・更新時刻」です。フォルダを動かすと作り直しになります（`input.hash_content = true` で中身のハッシュにできます）。
- Hugging Face のモデルは版を固定せずに取得します。`build.json` に記録するのはライブラリの版とモデルの名前です。固定したいときは `transcribe.model` にローカルのパスを渡してください。
- GPU の計算の非決定性で、別の GPU や別の版では結果が変わる可能性があります（同じ機械での 2 回は一致）。

## DNSMOS

`[mos]` を入れ、Microsoft の [DNS-Challenge](https://github.com/microsoft/DNS-Challenge) の `DNSMOS/DNSMOS/sig_bak_ovr.onnx` を `~/.cache/voice-dataset-builder/dnsmos/` に置き（または `mos.model_dir`）、`mos.enabled = true` にします。自動では取得しません。計算は同リポジトリの `dnsmos_local.py` に合わせています（16 kHz、9.01 秒の窓、P.835 の較正の多項式）。同リポジトリはコードを MIT、文書などを CC BY 4.0 としていますが、ONNX のモデルのファイルがどちらに当たるかは書かれていません。

## テスト

```bash
pip install -e ".[dev]"
pytest                          # モデル不要。合成信号で指標、規則、manifest、キャッシュと再開、失敗の扱い、CLI
pytest -m model                 # Silero・ECAPA・Whisper を通す（GPU とモデルの重み、scripts/demo のコーパスが要る）
python scripts/make_figures.py  # docs/images/ の図を eval/results/ から作り直す
```

評価を作り直す手順（Irodori-TTS の入った環境と GPU が要ります）:

```bash
python scripts/demo/synth_tts.py candidates --out eval/data/tts --seeds 0-11
python scripts/demo/pick_voices.py eval/data/tts
python scripts/demo/synth_tts.py lines --out eval/data/tts --target cand_05.wav --other cand_09.wav cand_00.wav
python scripts/demo/mix.py --tts eval/data/tts --out eval/data/corpus
python scripts/demo/evaluate.py --corpus eval/data/corpus --split test --config eval/configs/default.toml \
    --out eval/out/test_default --results eval/results/test_default.json
```

## ライセンス

voice-dataset-builder は MIT ライセンスです（[LICENSE](LICENSE)）。依存とモデルのライセンスは次のとおりです。モデルの重みはこのリポジトリに含めていません。

| もの | ライセンス | 使う場面 |
| --- | --- | --- |
| numpy, scipy, soundfile | BSD-3-Clause | 常に |
| voicesieve, ja-whisper-guard | MIT | 常に |
| PyTorch | BSD-3-Clause | `[models]`, `[separate]` |
| Silero VAD（コードと重み） | MIT | `[models]` |
| SpeechBrain / `speechbrain/spkrec-ecapa-voxceleb` | Apache-2.0 / Apache-2.0 | `[models]`（話者） |
| faster-whisper / CTranslate2 | MIT / MIT | `[models]`（文字起こし） |
| Whisper large-v3（`Systran/faster-whisper-large-v3`） | MIT | `[models]`（文字起こし） |
| Demucs（`htdemucs_ft`） | MIT | `[separate]` |
| onnxruntime | MIT | `[mos]` |
| DNSMOS P.835 | コード MIT、文書など CC BY 4.0、ONNX のファイルは記載なし（上の「DNSMOS」） | `[mos]` |
| matplotlib | Matplotlib License（PSF 型） | `[report]` |
| PyYAML | MIT | `[yaml]` |
| ffmpeg | LGPL / GPL（ビルドによる。コマンドとして呼ぶだけ） | 取り込み |
| Irodori-TTS / `Aratako/Irodori-TTS-v4.1-Small` / `Aratako/Semantic-DACVAE-Japanese-32dim` | MIT / MIT（モデルカードに Ethical Restrictions の節あり）/ MIT | 評価用の音声を作るときだけ（`scripts/demo/`、`irodori` 形式の書き出し） |
