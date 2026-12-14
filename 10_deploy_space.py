"""
Step 10 - Publish the fine-tuned model on Hugging Face, and optionally host the demo + API as a Space.

Note (Dec 2026): Gradio/Docker Spaces need a Hugging Face PRO subscription; the free hosting
is deploy/oracle/. Publish only the model:  python 10_deploy_space.py --upload_model ... --model_only

  python 10_deploy_space.py --upload_model outputs/whisper-small-mn-med/final   # model + Space
  python 10_deploy_space.py                                                    # Space files only

Needs a WRITE token once:  .venv/bin/python -c "from huggingface_hub import login; login()"

What gets uploaded: the server code, the word list (lexicon/), requirements and README.
--upload_model also publishes the fine-tuned model weights (no audio) as a public model repo.
NOT uploaded: anything from my_data/ (no recordings; visitors record or upload their own).

Optional API keys: in the Space settings add a secret  API_KEYS = key1,key2
(without it the API is open to everyone, limited to RATE_PER_MIN requests per minute per IP).
"""
import argparse
import os
import shutil
import tempfile

from huggingface_hub import HfApi, whoami

ap = argparse.ArgumentParser()
ap.add_argument("--space", default="mongolian-medical-speech", help="Space name")
ap.add_argument("--asr_model", default="", help="Hub model id for speech-to-text (default <you>/whisper-small-mn-med)")
ap.add_argument("--base_model", default="Blgn94/whisper-small-mn-v3", help="original model shown for comparison")
ap.add_argument("--upload_model", default="", help="local model folder to publish as --asr_model first")
ap.add_argument("--private", action="store_true")
ap.add_argument("--model_only", action="store_true", help="publish the model, no Space")
args = ap.parse_args()

user = whoami()["name"]
api = HfApi()
space_id = f"{user}/{args.space}"
asr_model = args.asr_model or f"{user}/whisper-small-mn-med"

model_card = f"""---
language: mn
license: apache-2.0
base_model: {args.base_model}
pipeline_tag: automatic-speech-recognition
tags: [whisper, mongolian, medical]
---

# whisper-small-mn-med

Whisper-small for Mongolian, fine-tuned from `{args.base_model}` on Google FLEURS (Mongolian)
plus own recordings of Mongolian medical sentences (symptoms, drugs, doses). Internship prototype,
not for clinical use. Recordings are not published; only the model weights.

```python
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="{asr_model}")
print(asr("audio.wav")["text"])
```

Results, code and the spelling correction used in the demo:
https://github.com/Ba1jaa/mongolian-medical-speech · Demo and API: see the GitHub README
"""

if args.upload_model:
    api.create_repo(asr_model, repo_type="model", exist_ok=True, private=args.private)
    api.upload_folder(repo_id=asr_model, folder_path=args.upload_model,
                      ignore_patterns=["training_args.bin", "*.pt", "optimizer*", "rng_state*"])
    api.upload_file(path_or_fileobj=model_card.encode(), path_in_repo="README.md", repo_id=asr_model)
    print("Model uploaded: https://huggingface.co/" + asr_model)
if args.model_only:
    raise SystemExit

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

Speech-to-text (`{asr_model}` + medical spelling correction) and text-to-speech
(Meta MMS, `facebook/mms-tts-mon`) for Mongolian medical language. Internship prototype, not for clinical use.

- Web demo: this page
- REST API: `/api/stt`, `/api/tts`, docs at `/docs` (see API_GUIDE.md in the GitHub repo)

Code: https://github.com/Ba1jaa/mongolian-medical-speech
"""

app_py = '''import uvicorn

# Web demo at /, REST API at /api/..., docs at /docs (all from 11_public_server.py)
uvicorn.run("11_public_server:app", host="0.0.0.0", port=7860)
'''

reqs = """torch
transformers==5.24.1
librosa
soundfile
jiwer
numpy
scipy
rapidfuzz
fastapi
uvicorn
python-multipart
"""

# Results tab on the Space (no local logs there). Numbers from REPORT.md sections 4.2-4.5.
summary = """| Model (greedy + medical-term correction) | Test set | Sentences | WER ↓ | CER ↓ |
|---|---|---|---|---|
| Blgn94/whisper-small-mn-v3 | medical_test (held-out medical sentences) | 11 | 62.7% | 32.7% |
| **whisper-small-mn-med (ours)** | medical_test | 11 | **50.7%** | **22.6%** |
| Blgn94/whisper-small-mn-v3 | new speaker, never trained (spk02) | 64 | 49.4% | 20.2% |
| **whisper-small-mn-med (ours)** | new speaker, never trained (spk02) | 64 | **39.7%** | **16.1%** |
| whisper-small-mn-med (ours) | Google FLEURS test (general speech) | 50 | 16.2% | 6.0% |

Blgn94 on medical_test is without correction. TTS (MMS, rate 0.9, noise 0.3): round-trip WER 53.8% → 47.9%.
Small test sets: differences of a few percent are within noise."""

with tempfile.TemporaryDirectory() as d:
    open(os.path.join(d, "results_summary.md"), "w", encoding="utf-8").write(summary)
    for f in ("09_demo.py", "11_public_server.py", "mn_text.py", "asr_postprocess.py"):
        shutil.copy(f, d)
    os.makedirs(os.path.join(d, "lexicon"))
    for f in ("lexicon.txt", "medical_terms.txt"):
        shutil.copy(os.path.join("lexicon", f), os.path.join(d, "lexicon"))
    open(os.path.join(d, "app.py"), "w").write(app_py)
    open(os.path.join(d, "requirements.txt"), "w").write(reqs)
    open(os.path.join(d, "README.md"), "w", encoding="utf-8").write(readme)
    api.create_repo(space_id, repo_type="space", space_sdk="gradio", exist_ok=True, private=args.private)
    for k, v in {"ASR_MODEL": asr_model, "BASE_MODEL": args.base_model, "PUBLIC": "1"}.items():
        api.add_space_variable(space_id, k, v)
    api.upload_folder(repo_id=space_id, repo_type="space", folder_path=d)

print("Space: https://huggingface.co/spaces/" + space_id)
print("App:   https://" + space_id.lower().replace("/", "-").replace("_", "-") + ".hf.space")
print("First start takes ~5-10 minutes (installing packages, downloading models).")
