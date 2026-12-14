"""
Step 14 - Automatic TTS check: speak each sentence with MMS-TTS, transcribe it back with a speech
recognizer and compare. Words that come back wrong are likely mispronounced (or hard to hear).

  python 14_eval_tts.py --n 80
  python 14_eval_tts.py --n 80 --asr outputs/whisper-small-mn-med/final

Writes results/tts_roundtrip.csv (sentence, TTS input, heard) and prints the most often missed words.
The recognizer makes its own mistakes, so compare settings with the same recognizer, and listen to the
worst sentences yourself.
"""
import argparse
import collections
import csv
import os
import random

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import jiwer
import librosa
import torch
from transformers import AutoTokenizer, VitsModel, pipeline

from mn_text import normalize_text, tts_text

ap = argparse.ArgumentParser()
ap.add_argument("--asr", default="Blgn94/whisper-small-mn-v3",
                help="judge; a model not trained on our sentences is the fairer choice")
ap.add_argument("--tts", default="facebook/mms-tts-mon")
ap.add_argument("--sentences", default="my_data/sentences.csv")
ap.add_argument("--n", type=int, default=80)
ap.add_argument("--save", default="results/tts_roundtrip.csv")
ap.add_argument("--rate", type=float, default=0.9, help="speaking_rate; below 1 = slower")
ap.add_argument("--noise", type=float, default=0.3, help="noise_scale; lower = steadier voice")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
rows = list(csv.DictReader(open(args.sentences, encoding="utf-8")))
random.Random(0).shuffle(rows)
rows = rows[:args.n]

tts = VitsModel.from_pretrained(args.tts).eval()
tok = AutoTokenizer.from_pretrained(args.tts)
tts.speaking_rate, tts.noise_scale = args.rate, args.noise
asr = pipeline("automatic-speech-recognition", model=args.asr, device=device,
               generate_kwargs={"language": "mongolian", "task": "transcribe", "max_new_tokens": 128})

refs, heard, out = [], [], []
for r in rows:
    inp = tts_text(r["text"])
    torch.manual_seed(0)  # VITS is random; same seed for every setting
    with torch.no_grad():
        wav = tts(**tok(inp, return_tensors="pt")).waveform[0].numpy()
    wav16 = librosa.resample(wav, orig_sr=tts.config.sampling_rate, target_sr=16000)
    hyp = normalize_text(asr({"raw": wav16, "sampling_rate": 16000})["text"]) or "∅"
    ref = normalize_text(r["text"])
    refs.append(ref)
    heard.append(hyp)
    out.append([r["category"], ref, inp, hyp, f"{100 * jiwer.cer(ref, hyp):.0f}"])

missed = collections.Counter()
for ref, hyp in zip(refs, heard):
    hw = set(hyp.split())
    missed.update(w for w in ref.split() if w not in hw)

print(f"TTS {args.tts} (rate {args.rate}, noise {args.noise}) judged by {args.asr}, n={len(refs)}")
print(f"WER {100 * jiwer.wer(refs, heard):.1f}%   CER {100 * jiwer.cer(refs, heard):.1f}%")
by_cat = collections.defaultdict(list)
for o, ref, hyp in zip(out, refs, heard):
    by_cat[o[0]].append((ref, hyp))
for c, pairs in sorted(by_cat.items()):
    print(f"  {c:14s} CER {100 * jiwer.cer([p[0] for p in pairs], [p[1] for p in pairs]):5.1f}%  (n={len(pairs)})")
print("Most often missed words:", ", ".join(f"{w} ({k})" for w, k in missed.most_common(25)))
print("Worst sentences:")
for o in sorted(out, key=lambda o: -float(o[4]))[:8]:
    print(f"  CER {o[4]}%  said: {o[1]}\n           heard: {o[3]}")
os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
with open(args.save, "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["category", "sentence", "tts_input", "heard", "cer"]] + out)
print("Saved", args.save)
