#!/bin/bash
# Double-click this file: starts the demo with your own voice (installs it the first time).
# Needs my_voice/ref.wav, a 6-10 second recording of you.
# Stop everything: press Ctrl+C in this window. Log: my_voice/setup.log
cd "$(dirname "$0")" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH" PYTHONUNBUFFERED=1 PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p my_voice
exec > >(tee my_voice/setup.log) 2>&1

stop() { echo; echo "STOPPED: $1"; echo "Tell Claude: 'it stopped'. The log is in my_voice/setup.log"; exit 1; }

echo "== 1/5 Getting the newest code"
source .venv/bin/activate || stop "the .venv folder is missing"
if ! git diff --quiet -- README.md; then git stash push -m "README before my voice" -- README.md || stop "git stash"; fi
git pull --ff-only origin main || stop "git pull"
[ -f 15_voice_server.py ] || stop "15_voice_server.py is missing"

echo "== 2/5 Installing the voice (first time: several minutes)"
if ! command -v ffmpeg >/dev/null; then
  command -v brew >/dev/null || stop "ffmpeg is not installed"
  brew install ffmpeg || stop "ffmpeg install"
fi
if [ ! -f .venv-voice/installed ]; then
  python -m pip install -q uv || stop "uv install"
  [ -x .venv-voice/bin/python ] || python -m uv venv --python 3.12 .venv-voice || stop "Python 3.12"
  python -m uv pip install --python .venv-voice/bin/python \
    git+https://github.com/SWivid/F5-TTS.git git+https://github.com/btseee/oron-tts.git \
    fastapi uvicorn soundfile || stop "package install"
  touch .venv-voice/installed
fi

echo "== 3/5 Your recording"
[ -f my_voice/ref.wav ] || stop "my_voice/ref.wav is missing"
if [ ! -s my_voice/ref.txt ]; then
  DEFAULT="Сайн байна уу, би таны эмчилгээний талаар тайлбарлаж өгье. Санаа зовох хэрэггүй, бүх зүйл сайн байна."
  afplay my_voice/ref.wav 2>/dev/null
  echo "Did you say exactly this in the recording?"
  echo "   $DEFAULT"
  echo "Yes: press Enter.   No: type exactly what you said, then press Enter."
  read -r SAID
  printf '%s\n' "${SAID:-$DEFAULT}" > my_voice/ref.txt
fi

echo "== 4/5 Making the demo sentences in your voice (first time downloads about 1.3 GB)"
pkill -f 09_demo.py; pkill -f 15_voice_server.py; sleep 2   # an old demo would keep the old voice
.venv-voice/bin/python 15_voice_server.py --prepare || stop "making the sentences"

echo "== 5/5 Starting"
.venv-voice/bin/python 15_voice_server.py &
VOICE=$!
trap 'kill $VOICE 2>/dev/null' EXIT
READY=
for _ in $(seq 60); do curl -s http://127.0.0.1:8001/health >/dev/null && READY=1 && break; sleep 1; done
[ -n "$READY" ] || stop "the voice server did not start"
( for _ in $(seq 180); do curl -s -o /dev/null http://127.0.0.1:7860 && open http://127.0.0.1:7860 && break; sleep 1; done ) &
echo "The browser opens by itself. Go to Listen and choose 'My voice (AI copy)'. Keep this window open."
VOICE_URL=http://127.0.0.1:8001 ASR_MODEL=outputs/whisper-small-mn-med-mac/final python 09_demo.py || stop "the demo"
