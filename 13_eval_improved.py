"""
Step 13 - Measure decoding / prompt / spelling-correction improvements (no retraining).

  python 13_eval_improved.py --model outputs/whisper-small-mn-med/final --split medical_test
  python 13_eval_improved.py --model outputs/whisper-small-mn-med/final --split test --max_samples 50
"""
import argparse
import csv
import json
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import jiwer
import torch
from datasets import load_from_disk
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from asr_postprocess import correct_text, decode_kwargs, prompt_ids
from mn_text import normalize_text

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", default="data/asr")
ap.add_argument("--split", default="medical_test")
ap.add_argument("--max_samples", type=int, default=0)
ap.add_argument("--save", default="")
ap.add_argument("--settings", default="greedy,beam5,beam5+prompt", help="comma-separated subset")
args = ap.parse_args()

ds = load_from_disk(args.data)[args.split]
if args.max_samples:
    ds = ds.select(range(min(args.max_samples, len(ds))))
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
proc = WhisperProcessor.from_pretrained(args.model)
model = WhisperForConditionalGeneration.from_pretrained(args.model).to(device).eval()
refs = [normalize_text(s) for s in ds["sentence"]]
prompt = prompt_ids(proc.tokenizer).to(device)


def run(beams, use_prompt):
    outs = []
    for ex in ds:
        feats = proc(ex["audio"]["array"], sampling_rate=16000, return_tensors="pt").input_features.to(device)
        kw = decode_kwargs(beams)
        if use_prompt:
            kw["prompt_ids"] = prompt
        with torch.no_grad():
            ids = model.generate(feats, **kw)
        text = proc.batch_decode(ids, skip_special_tokens=True)[0]
        if use_prompt and text.strip().startswith(proc.tokenizer.decode(prompt[1:]).strip()[:20]):
            text = text.strip()[len(proc.tokenizer.decode(prompt[1:]).strip()):]  # older versions echo the prompt
        outs.append(text)
    return outs


# Raw model outputs are cached, so changing only the corrector needs no new decoding.
cache_path = f"results/raw_{args.model.strip('/').replace('/', '_')}_{args.split}_{len(refs)}.json"
cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
if cache.get("_refs") != refs:  # other sentences or another order (e.g. rebuilt dataset): decode again
    cache = {"_refs": refs}
rows, table = [], []
for name, beams, use_prompt in [("greedy", 1, False), ("beam5", 5, False), ("beam5+prompt", 5, True)]:
    if name not in args.settings.split(","):
        continue
    if name not in cache:
        cache[name] = run(beams, use_prompt)
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    raw = cache[name]
    for fix in (False, True):
        hyps = [correct_text(r) if fix else normalize_text(r) for r in raw]
        hyps = [h or "∅" for h in hyps]
        label = name + ("+correct" if fix else "")
        wer, cer = jiwer.wer(refs, hyps), jiwer.cer(refs, hyps)
        table.append(f"| {label} | {100 * wer:.1f}% | {100 * cer:.1f}% |")
        print(table[-1], flush=True)
        rows += [[label, r, h] for r, h in zip(refs, hyps)]

print(f"\nModel: {args.model} | split: {args.split} | n={len(refs)}")
print("| Setting | WER | CER |\n|---|---|---|\n" + "\n".join(table))
if args.save:
    with open(args.save, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["setting", "reference", "hypothesis"]] + rows)
    print("Saved", args.save)
