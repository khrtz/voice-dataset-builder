"""Read the demo sentences aloud with Irodori-TTS (a local, MIT-licensed Japanese TTS) in synthetic voices.

Needs an environment with ``irodori_tts`` installed (https://github.com/Aratako/Irodori-TTS) and a GPU.

  # 1. candidate voices: Irodori without a reference picks a random voice per seed
  python scripts/demo/synth_tts.py candidates --out eval/data/tts --seeds 0-11
  # 2. pick two clearly different voices (scripts/demo/pick_voices.py), then read every sentence with them
  python scripts/demo/synth_tts.py lines --out eval/data/tts --target cand_05.wav --other cand_09.wav cand_00.wav

The voices are made by the model; they are not copies of any real person's voice.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from lines import lines  # noqa: E402

os.environ.setdefault("IRODORI_SDPA_CUDNN", "0")  # sentence lengths vary; avoid re-planning cuDNN attention
BASE_REPO = "Aratako/Irodori-TTS-v4.1-Small"
CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"
CHECK = "これは声の確かめのために読み上げている短い文章です。"
N_TARGET, N_OTHER, N_ENROLL = 230, 50, 8


def runtime():
    from huggingface_hub import hf_hub_download
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey

    ckpt = hf_hub_download(BASE_REPO, "model.safetensors")
    return InferenceRuntime.from_key(RuntimeKey(checkpoint=ckpt, model_device="cuda", codec_repo=CODEC_REPO,
                                                model_precision="fp32", codec_device="cuda",
                                                codec_precision="fp32"))


def say(rt, text: str, seed: int, ref: str | None) -> tuple[np.ndarray, int]:
    from irodori_tts.inference_runtime import SamplingRequest, resolve_cfg_scales

    t, c, s, _ = resolve_cfg_scales(cfg_guidance_mode="independent", cfg_scale_text=3.0, cfg_scale_caption=3.0,
                                    cfg_scale_speaker=5.0, cfg_scale=None, use_caption_condition=False,
                                    use_speaker_condition=ref is not None)
    req = SamplingRequest(text=text, ref_wavs=[ref] if ref else None, no_ref=ref is None, cfg_scale_text=t,
                          cfg_scale_caption=c, cfg_scale_speaker=s, seed=seed)
    res = rt.synthesize(req, log_fn=None)
    a = res.audio.detach().float().cpu().numpy()
    return (a[0] if a.ndim == 2 else a), int(res.sample_rate)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["candidates", "lines"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0-11")
    ap.add_argument("--target")
    ap.add_argument("--other", nargs="+", help="one or more voices; other sentences alternate between them")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rt = runtime()
    print(f"model loaded in {time.time() - t0:.1f} s", flush=True)
    if a.mode == "candidates":
        lo, hi = (int(v) for v in a.seeds.split("-"))
        for seed in range(lo, hi + 1):
            x, sr = say(rt, CHECK, seed, None)
            sf.write(out / f"cand_{seed:02d}.wav", x, sr, subtype="PCM_16")
            print(f"cand_{seed:02d}.wav {len(x) / sr:.2f} s", flush=True)
        return
    texts = lines(N_TARGET + N_OTHER + N_ENROLL, seed=0)
    jobs = ([("target", i, texts[i]) for i in range(N_TARGET)]
            + [("other", i, texts[N_TARGET + i]) for i in range(N_OTHER)]
            + [("enroll", i, texts[N_TARGET + N_OTHER + i]) for i in range(N_ENROLL)])
    meta = []
    for k, (who, i, text) in enumerate(jobs):
        d = out / who
        d.mkdir(exist_ok=True)
        p = d / f"{i:03d}.wav"
        ref = a.other[i % len(a.other)] if who == "other" else a.target
        if not p.exists():
            x, sr = say(rt, text, 1000 + k, str(out / ref))
            sf.write(p, x, sr, subtype="FLOAT")
        meta.append({"speaker": who, "voice": ref, "file": f"{who}/{p.name}", "text": text})
        if k % 20 == 0:
            print(f"{k + 1}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
    (out / "lines.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
