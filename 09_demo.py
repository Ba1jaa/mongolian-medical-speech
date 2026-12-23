"""
Step 9 - Demo for presentations: Mongolian medical speech-to-text and text-to-speech.

  python 09_demo.py                      # opens http://127.0.0.1:7860
  ASR_MODEL=outputs/whisper-small-mn/final python 09_demo.py
  PUBLIC=1 ASR_MODEL=Blgn94/whisper-small-mn-v3 python 09_demo.py   # public link, no private recordings

Tabs:
  1. Speech -> Text : record or upload audio; compares the original Whisper with the
                      fine-tuned model side by side.
  2. Text -> Speech : type Mongolian medical text, hear it in your own voice (15_voice_server.py),
                      or in the Meta MMS voice if your own is not set up.
  PUBLIC=1 ./start_demo.command   # public link that also uses your voice
  start_demo.command starts the voice server and this demo together.
  3. Results        : WER / CER table from results/*.log (made by 02_eval_asr.py).
"""
import glob
import io
import json
import os
import re
import urllib.error
import urllib.request

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import gradio as gr
import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel, pipeline

from asr_postprocess import correct_text, decode_kwargs
from mn_text import DEMO_SENTENCES, normalize_text, tts_text, tune_tts, voice_text

# PUBLIC=1: make a temporary public link (gradio.live) and hide the private example recordings.
PUBLIC = os.getenv("PUBLIC") == "1"
V3_MODEL = "outputs/whisper-small-mn-med-mac/final"  # best model, see REPORT.md 4.6
FT_MODEL = os.getenv("ASR_MODEL", V3_MODEL if os.path.isdir(V3_MODEL) else "outputs/whisper-base-mn/final")
# Our own fine-tunes: local outputs/ folders or the published Hub copy (Ba1jaa/whisper-small-mn-med).
FT_NAME = ("Fine-tuned model (ours)" if FT_MODEL.startswith("outputs/") or "-med" in FT_MODEL
           else "Mongolian-trained Whisper")
# Your own voice (15_voice_server.py) is the default when it is set up on this computer.
# This includes public links: anyone with the link can make it say anything, so share the link with care
# and stop the demo afterwards. VOICE_URL="" turns your voice off.
VOICE_URL = os.getenv(
    "VOICE_URL", "http://127.0.0.1:8001" if os.path.exists("my_voice/ref.wav") else "").rstrip("/")
MY_VOICE, MMS_VOICE = "My voice (AI copy)", "Meta MMS"
FAST, BEST = "Fast", "Best quality (slower)"
BASE_MODEL = os.getenv("BASE_MODEL", "openai/whisper-base")
TTS_MODEL = os.getenv("TTS_MODEL", "facebook/mms-tts-mon")
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

print("Device:", DEVICE)
print("Loading fine-tuned ASR:", FT_MODEL)
# Greedy + medical-term correction: medical_test WER 61.2% -> 50.7% (13_eval_improved.py).
GEN = decode_kwargs(int(os.getenv("BEAMS", "1")))
CORRECT = os.getenv("CORRECT", "1") == "1"
asr_ft = pipeline("automatic-speech-recognition", model=FT_MODEL, device=DEVICE,
                  chunk_length_s=30, generate_kwargs=GEN)
print("Loading original ASR:", BASE_MODEL)
asr_base = pipeline("automatic-speech-recognition", model=BASE_MODEL, device=DEVICE,
                    chunk_length_s=30, generate_kwargs=GEN)
print("Loading TTS:", TTS_MODEL)
tts_model = tune_tts(VitsModel.from_pretrained(TTS_MODEL).eval())
tts_tok = AutoTokenizer.from_pretrained(TTS_MODEL)


def stt_ours(audio):
    """Our model's transcript: (raw model text, spelling-corrected text)."""
    raw = asr_ft({"raw": audio.copy(), "sampling_rate": 16000})["text"].strip()  # pipeline mutates input
    return raw, (correct_text(raw) if CORRECT else raw)


def transcribe(audio_path, reference):
    if not audio_path:  # on a phone the recording may still be uploading right after Stop
        return "No audio yet. Record or upload, wait a second, then press Transcribe.", "", ""
    audio, _ = librosa.load(audio_path, sr=16000, mono=True)
    if PUBLIC:
        audio = audio[:16000 * int(os.getenv("MAX_AUDIO_SEC", "60"))]  # keep public server responsive
    inp = lambda: {"raw": audio.copy(), "sampling_rate": 16000}  # pipeline mutates its input
    _, ft = stt_ours(audio)
    base = asr_base(inp())["text"].strip()
    score = ""
    if reference and reference.strip():
        import jiwer
        ref = normalize_text(reference)
        rows = []
        for name, hyp in ((BASE_MODEL, base), (FT_NAME, ft)):
            h = normalize_text(hyp) or "∅"
            rows.append(f"| {name} | {100 * jiwer.wer(ref, h):.0f}% | {100 * jiwer.cer(ref, h):.0f}% |")
        score = "| Model | WER | CER |\n|---|---|---|\n" + "\n".join(rows)
    return ft, base, score


def my_voice(text, fast=True):
    """(sample rate, audio) from 15_voice_server.py."""
    req = urllib.request.Request(VOICE_URL + "/speak", json.dumps({"text": text, "fast": fast}).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            wav, sr = sf.read(io.BytesIO(r.read()), dtype="float32")
    except urllib.error.HTTPError as e:
        raise gr.Error(f"My voice: {e.read().decode(errors='replace')[:200]}")
    except OSError:
        return None  # not running
    return sr, wav


def speak(text, voice=MMS_VOICE, quality=FAST):
    if not text or not text.strip():
        return None, ""
    if VOICE_URL and voice == MY_VOICE:
        audio = my_voice(text, fast=quality == FAST)
        if audio:
            return audio, voice_text(text)
        gr.Warning("The voice server is not running, so this is the Meta MMS voice. Use start_demo.command.")
    if PUBLIC:
        text = text[:int(os.getenv("MAX_TEXT_CHARS", "500"))]
    norm = tts_text(text)
    inputs = tts_tok(norm, return_tensors="pt")
    with torch.no_grad():
        wav = tts_model(**inputs).waveform[0].numpy()
    return (tts_model.config.sampling_rate, wav.astype(np.float32)), normalize_text(text)


def results_table():
    rows = []
    for log in sorted(glob.glob("results/*.log")):
        txt = open(log, encoding="utf-8").read()
        m = re.search(r"Model: (\S+) \| split: (\S+) \| n=(\d+)\s+WER: ([\d.]+)%\s+CER: ([\d.]+)%", txt)
        if m:
            rows.append(f"| {m[1]} | {m[2]} | {m[3]} | {float(m[4]):.1f}% | {float(m[5]):.1f}% |")
    if not rows and os.path.exists("results_summary.md"):  # online Space: no logs, fixed table
        return open("results_summary.md", encoding="utf-8").read()
    if not rows:
        return "No results yet. Run `02_eval_asr.py ... --save results/<name>.csv > results/<name>.log`."
    return ("| Model | Test set | Sentences | WER ↓ | CER ↓ |\n|---|---|---|---|---|\n" + "\n".join(rows) +
            "\n\nWER above 100% means the model invented extra words (hallucination)."
            "\n\nValidation during training (whisper-base): WER 71.4% → 64.1%, CER 24.7% → 21.8% over 1000 steps.")


# Example recordings: medical sentences from the held-out medical_test split (local only).
EXAMPLES = []
meta = "my_data/metadata.csv"
if os.path.exists(meta) and not PUBLIC:
    import csv
    wanted = ["spk01_0034.wav", "spk01_0080.wav", "spk01_0003.wav", "spk01_0053.wav", "spk01_0039.wav"]
    texts = {r["path"]: r["text"] for r in csv.DictReader(open(meta, encoding="utf-8"))}
    for w in wanted:
        p = os.path.join("my_data/wavs", w)
        if os.path.exists(p):
            EXAMPLES.append([p, texts.get(w, "")])

TTS_EXAMPLES = [[s] for s in DEMO_SENTENCES]

# Name shown above our transcript (ASR_LABEL overrides it)
OUR_LABEL = os.getenv("ASR_LABEL", "Our model: Mongolian Medical Whisper" if FT_NAME.endswith("(ours)")
                      else f"{FT_NAME}: " + os.path.basename(FT_MODEL.rstrip("/")))


def short(model):
    """Model name without folders, e.g. outputs/whisper-small-mn-med-mac/final -> whisper-small-mn-med-mac."""
    return os.path.basename(model.rstrip("/").removesuffix("/final"))


with gr.Blocks(title="Mongolian Medical Speech",
               delete_cache=(3600, 3600) if PUBLIC else None) as demo:  # public: delete uploads hourly
    gr.Markdown("# 🩺 Mongolian Medical Speech AI\n"
                "Speech-to-text (fine-tuned Whisper) and text-to-speech for Mongolian medical language.")
    with gr.Tab("🎤 Speak"):  # short tab names: all three fit on a phone screen
        with gr.Row():
            with gr.Column():
                audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Record or upload")
                ref_in = gr.Textbox(label="Correct text (optional, to compute WER/CER)")
                btn = gr.Button("Transcribe", variant="primary")
            with gr.Column():
                ft_out = gr.Textbox(label=f"✅ {OUR_LABEL}", lines=3, buttons=["copy"])
                base_out = gr.Textbox(label=f"Original model: {short(BASE_MODEL)}", lines=3)
                score_out = gr.Markdown()
        btn.click(transcribe, [audio_in, ref_in], [ft_out, base_out, score_out])
        # Transcribe automatically when a recording stops or a file is uploaded (one tap fewer on phones)
        audio_in.stop_recording(transcribe, [audio_in, ref_in], [ft_out, base_out, score_out])
        audio_in.upload(transcribe, [audio_in, ref_in], [ft_out, base_out, score_out])
        if EXAMPLES:
            gr.Examples(EXAMPLES, [audio_in, ref_in], label="Medical test recordings (not used in training)")
    with gr.Tab("🔊 Listen"):
        txt_in = gr.Textbox(label="Mongolian text", lines=3, value=TTS_EXAMPLES[0][0])
        voice_in = gr.Radio([MY_VOICE, MMS_VOICE] if VOICE_URL else [MMS_VOICE], label="Voice",
                            value=MY_VOICE if VOICE_URL else MMS_VOICE, visible=bool(VOICE_URL))
        quality_in = gr.Radio([FAST, BEST], label="My voice: speed", value=FAST, visible=bool(VOICE_URL))
        speak_btn = gr.Button("Speak", variant="primary")
        tts_out = gr.Audio(label="Speech", type="numpy")
        norm_out = gr.Textbox(label="Normalized text (numbers and units written out)")
        speak_btn.click(speak, [txt_in, voice_in, quality_in], [tts_out, norm_out])
        gr.Examples(TTS_EXAMPLES, txt_in)
    with gr.Tab("📊 Results"):
        res_md = gr.Markdown(results_table())
        gr.Button("Refresh").click(results_table, None, res_md)

if __name__ == "__main__":
    demo.launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=int(os.getenv("PORT", "7860")),
                share=PUBLIC)
