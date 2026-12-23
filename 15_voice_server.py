"""
Step 15 - Your own voice for text-to-speech (OronTTS copies it from one short recording).

Runs in its own environment, because its packages differ from the main .venv:

  pip install uv
  uv venv --python 3.12 .venv-voice
  uv pip install --python .venv-voice/bin/python git+https://github.com/SWivid/F5-TTS.git \
      git+https://github.com/btseee/oron-tts.git fastapi uvicorn soundfile

Put two private files in my_voice/ (not in git):
  my_voice/ref.wav   the 6-10 second recording (my_voice.wav from the Colab notebook)
  my_voice/ref.txt   exactly what is said in it

  .venv-voice/bin/python 15_voice_server.py --prepare   # make the demo sentences in advance
  .venv-voice/bin/python 15_voice_server.py             # start, then in a second terminal:
  VOICE_URL=http://127.0.0.1:8001 python 09_demo.py

Every sentence is saved in my_voice/cache/, so it plays at once the second time.
Use only your own voice, or one whose owner has agreed. Tell listeners that the voice is AI-generated.
"""
import argparse
import hashlib
import os
import threading

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from mn_text import DEMO_SENTENCES, voice_text

REF_WAV, REF_TXT, CACHE = "my_voice/ref.wav", "my_voice/ref.txt", "my_voice/cache"
SEED = int(os.getenv("VOICE_SEED", "0"))         # another number = another reading of the sentence
SPEED = float(os.getenv("VOICE_SPEED", "1.0"))   # 0.9 = slower
BEST_STEPS = 32
FAST_STEPS = int(os.getenv("VOICE_FAST_STEPS", "12"))  # F5-TTS has tuned schedules for 5, 6, 7, 10, 12 and 16
REPO = "btsee/oron-tts"

for path in (REF_WAV, REF_TXT):
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}. See the instructions at the top of 15_voice_server.py.")
ref_text = open(REF_TXT, encoding="utf-8").read().strip()
if not ref_text:
    raise SystemExit(f"{REF_TXT} is empty. Write exactly what is said in {REF_WAV}.")
os.makedirs(CACHE, exist_ok=True)
ref_id = hashlib.sha256(open(REF_WAV, "rb").read() + ref_text.encode()).hexdigest()

_model, _norm = None, None
_lock = threading.Lock()  # one sentence at a time


def load():
    """Load the model on first use, so saved sentences need no memory."""
    global _model, _norm
    if _model is None:
        from f5_tts.api import F5TTS
        from huggingface_hub import hf_hub_download
        from oron_tts.text import MongolianNormalizer
        _norm = MongolianNormalizer()
        # use_ema=False: the model's authors say the EMA weights speak non-words
        _model = F5TTS(model="F5TTS_v1_Base", ckpt_file=hf_hub_download(REPO, "model.safetensors"),
                       vocab_file=hf_hub_download(REPO, "vocab.txt"), use_ema=False)
    return _model, _norm


def cache_path(spoken: str, steps: int) -> str:
    extra = "" if steps == BEST_STEPS else f"|{steps}"
    key = hashlib.sha256(f"{ref_id}|{SEED}|{SPEED}|{spoken}{extra}".encode()).hexdigest()[:20]
    return f"{CACHE}/{key}.wav"


def synthesize(text: str, fast: bool = False) -> str:
    """Path of a wav with `text` in your voice. fast: about 2.5x quicker, may sound slightly less clean."""
    spoken = voice_text(text)
    best = cache_path(spoken, BEST_STEPS)
    if os.path.exists(best):  # already made in best quality: no reason to make a fast one
        return best
    steps = FAST_STEPS if fast else BEST_STEPS
    path = cache_path(spoken, steps)
    with _lock:
        if not os.path.exists(path):
            model, norm = load()
            wav, sr, _ = model.infer(ref_file=REF_WAV, ref_text=norm.normalize(ref_text, strict=True),
                                     gen_text=norm.normalize(spoken, strict=True), nfe_step=steps, cfg_strength=2.0,
                                     sway_sampling_coef=-1.0, speed=SPEED, seed=SEED)
            sf.write(path + ".tmp", wav, sr, format="WAV")
            os.replace(path + ".tmp", path)  # never leave a half-written file in the cache
    return path


app = FastAPI(title="My voice")


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    fast: bool = False


@app.post("/speak")
def speak(req: SpeakRequest):
    if not req.text.strip():
        raise HTTPException(400, "Empty text")
    try:
        return FileResponse(synthesize(req.text, req.fast), media_type="audio/wav")
    except ValueError as e:  # the normalizer refuses text it cannot read
        raise HTTPException(400, f"Cannot read this text: {e}")


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="make the demo sentences in advance, then stop")
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()
    if args.prepare:
        for s in DEMO_SENTENCES:
            print(synthesize(s), "|", voice_text(s), flush=True)
    else:
        def preload():  # so the first new sentence does not also wait for the model
            with _lock:
                load()
        threading.Thread(target=preload, daemon=True).start()
        uvicorn.run(app, host="127.0.0.1", port=args.port)  # this computer only
