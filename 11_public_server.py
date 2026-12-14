"""
Step 11 - Public server: web demo + REST API for other apps, in one process.

  PUBLIC=1 ASR_MODEL=Blgn94/whisper-small-mn-v3 API_KEYS=key1,key2 \
      uvicorn 11_public_server:app --host 127.0.0.1 --port 8000

  /            web demo (09_demo.py)
  /docs        interactive API documentation
  /api/health  GET   -> {"status": "ok", ...}
  /api/stt     POST  multipart "file" (wav/mp3/m4a/ogg/webm, max 60 s)  -> {"text", "normalized", "corrected"}
  /api/tts     POST  JSON {"text": "..."} (max 500 chars)                -> audio/wav

API calls need the header  X-API-Key: <key>  when API_KEYS is set (comma-separated).
The web demo at / stays open to everyone. See API_GUIDE.md for examples.
"""
import importlib
import io
import os
import tempfile
import threading
import time
from collections import defaultdict, deque

os.environ.setdefault("PUBLIC", "1")  # never show the private example recordings

import gradio as gr
import librosa
import soundfile as sf
import torch
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

demo_mod = importlib.import_module("09_demo")  # loads the models once; API and demo share them
from mn_text import normalize_text, tts_text

API_KEYS = {k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()}
MAX_AUDIO_SEC = float(os.getenv("MAX_AUDIO_SEC", "60"))
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "500"))
RATE_PER_MIN = int(os.getenv("RATE_PER_MIN", "20"))  # requests per minute per key (or per IP)

app = FastAPI(
    title="Mongolian Medical Speech API",
    description="Speech-to-text and text-to-speech for Mongolian (medical language). "
                "Internship prototype, not for clinical use.",
    version="1.0",
    docs_url="/docs", redoc_url=None,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                   allow_headers=["*"])

_hits = defaultdict(deque)
_lock = threading.Lock()
_model_lock = threading.Lock()  # one inference at a time keeps memory use flat on a small server


def check_access(request: Request, x_api_key: str | None = Header(default=None)):
    if API_KEYS and x_api_key not in API_KEYS:
        raise HTTPException(401, "Missing or wrong X-API-Key header")
    who = x_api_key or request.client.host
    now = time.time()
    with _lock:
        q = _hits[who]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_PER_MIN:
            raise HTTPException(429, f"Too many requests: limit is {RATE_PER_MIN} per minute")
        q.append(now)


class TTSRequest(BaseModel):
    text: str = Field(..., examples=["Өвчтөнд өдөрт 2 удаа 5 мг өгнө."])


@app.get("/api/health")
def health():
    return {"status": "ok", "asr_model": demo_mod.FT_MODEL, "tts_model": demo_mod.TTS_MODEL,
            "api_key_required": bool(API_KEYS)}


@app.post("/api/stt", dependencies=[Depends(check_access)])
async def stt(file: UploadFile = File(..., description="Audio file: wav, mp3, m4a, ogg or webm")):
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {MAX_UPLOAD_MB:g} MB)")
    suffix = os.path.splitext(file.filename or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix) as f:  # librosa needs a path for mp3/m4a/webm
        f.write(data)
        f.flush()
        try:
            audio, _ = librosa.load(f.name, sr=16000, mono=True)
        except Exception:
            raise HTTPException(400, "Could not read the audio file")
    if len(audio) == 0:
        raise HTTPException(400, "Empty audio")
    if len(audio) / 16000 > MAX_AUDIO_SEC:
        raise HTTPException(413, f"Audio too long (max {MAX_AUDIO_SEC:g} seconds)")
    with _model_lock:
        text, corrected = demo_mod.stt_ours(audio)
    return {"text": text, "normalized": normalize_text(text), "corrected": corrected}


@app.post("/api/tts", dependencies=[Depends(check_access)],
          responses={200: {"content": {"audio/wav": {}}}}, response_class=Response)
def tts(req: TTSRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "Empty text")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(413, f"Text too long (max {MAX_TEXT_CHARS} characters)")
    inputs = demo_mod.tts_tok(tts_text(text), return_tensors="pt")
    with _model_lock, torch.no_grad():
        wav = demo_mod.tts_model(**inputs).waveform[0].numpy()
    buf = io.BytesIO()
    sf.write(buf, wav, demo_mod.tts_model.config.sampling_rate, format="WAV")
    return Response(content=buf.getvalue(), media_type="audio/wav")


demo_mod.demo.queue(default_concurrency_limit=1)
app = gr.mount_gradio_app(app, demo_mod.demo, path="/")
