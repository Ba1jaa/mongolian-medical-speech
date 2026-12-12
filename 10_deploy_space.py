"""
Step 10 - Publish the demo (09_demo.py) as a free Hugging Face Space.

  hf auth login                                   # once, with a WRITE token
  python 10_deploy_space.py --asr_model Blgn94/whisper-small-mn-v3
  python 10_deploy_space.py --asr_model <you>/whisper-base-mn --upload_model outputs/whisper-base-mn/final

What gets uploaded: app.py (= 09_demo.py), mn_text.py, requirements.txt, README.md, and a
results table. NOT uploaded: any recording from my_data/ (the demo shows no example
recordings online; visitors record or upload their own).
--upload_model also publishes your fine-tuned model weights (no audio) as a model repo.
"""
import argparse
import glob
import os
import re
import shutil
import tempfile

from huggingface_hub import HfApi, whoami

ap = argparse.ArgumentParser()
ap.add_argument("--space", default="mongolian-medical-speech", help="Space name")
ap.add_argument("--asr_model", required=True, help="Hub model id the Space uses for speech-to-text")
ap.add_argument("--base_model", default="openai/whisper-base", help="original model shown for comparison")
ap.add_argument("--upload_model", default="", help="local model folder to publish as --asr_model first")
ap.add_argument("--private", action="store_true")
args = ap.parse_args()

user = whoami()["name"]
api = HfApi()
space_id = f"{user}/{args.space}"

if args.upload_model:
    api.create_repo(args.asr_model, repo_type="model", exist_ok=True, private=args.private)
    api.upload_folder(repo_id=args.asr_model, folder_path=args.upload_model,
                      ignore_patterns=["training_args.bin", "*.pt", "optimizer*", "rng_state*"])
    print("Model uploaded: https://huggingface.co/" + args.asr_model)

# Results table from local logs (summary lines only, no local paths)
rows = []
for log in sorted(glob.glob("results/*.log")):
    m = re.search(r"Model: (\S+) \| split: (\S+) \| n=(\d+)\s+WER: ([\d.]+)%\s+CER: ([\d.]+)%",
                  open(log, encoding="utf-8").read())
    if m:
        name = "fine-tuned whisper-base (ours)" if m[1].startswith("outputs/") else m[1]
        rows.append(f"| {name} | {m[2]} | {m[3]} | {float(m[4]):.1f}% | {float(m[5]):.1f}% |")
summary = ("| Model | Test set | Sentences | WER ↓ | CER ↓ |\n|---|---|---|---|---|\n" + "\n".join(rows) +
           "\n\nWER above 100% means the model invented extra words (hallucination)."
           "\n`test` = Google FLEURS Mongolian test sentences; `medical_test` = held-out medical recordings.")

readme = f"""---
title: Mongolian Medical Speech
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: apache-2.0
---

# Mongolian Medical Speech AI

Speech-to-text (Whisper, `{args.asr_model}`) and text-to-speech (Meta MMS, `facebook/mms-tts-mon`)
for Mongolian medical language. Internship prototype — not for clinical use.
"""

reqs = """torch
transformers==5.24.1
librosa
soundfile
jiwer
numpy
scipy
"""

with tempfile.TemporaryDirectory() as d:
    shutil.copy("09_demo.py", os.path.join(d, "app.py"))
    shutil.copy("mn_text.py", d)
    open(os.path.join(d, "requirements.txt"), "w").write(reqs)
    open(os.path.join(d, "README.md"), "w", encoding="utf-8").write(readme)
    open(os.path.join(d, "results_summary.md"), "w", encoding="utf-8").write(summary)
    api.create_repo(space_id, repo_type="space", space_sdk="gradio", exist_ok=True, private=args.private)
    api.add_space_variable(space_id, "ASR_MODEL", args.asr_model)
    api.add_space_variable(space_id, "BASE_MODEL", args.base_model)
    api.upload_folder(repo_id=space_id, repo_type="space", folder_path=d)

print("Space: https://huggingface.co/spaces/" + space_id)
print("First start takes ~5 minutes (installing packages, downloading models).")
