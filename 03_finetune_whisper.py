"""
Step 3 - Fine-tune Whisper for Mongolian ASR.

Works on an NVIDIA GPU (CUDA), an Apple Silicon Mac (MPS) or CPU.

Free Colab/Kaggle T4 (16 GB):   --model openai/whisper-small  (defaults below work)
Bigger GPU (24 GB+):            --model openai/whisper-medium --batch 4 --accum 4
Mac with 8 GB memory (M1/M2):   see the "Local Mac" presets below

  python 03_finetune_whisper.py --data data/asr --out outputs/whisper-small-mn

Local Mac presets:
  # quick test that everything works (a few minutes)
  python 03_finetune_whisper.py --model openai/whisper-base --steps 50 --batch 2 --accum 1 \
      --eval_steps 50 --eval_samples 20 --out outputs/whisper-test
  # real local run, whisper-base (~5 GB memory, ~18 s per step on an M2 -> ~5 h)
  python 03_finetune_whisper.py --model openai/whisper-base --steps 1000 --batch 2 --accum 8 \
      --eval_steps 500 --eval_samples 100 --out outputs/whisper-base-mn
  # whisper-small on 8 GB, decoder only (recommended on a Mac): see train_mac.sh
  python 03_finetune_whisper.py --model Blgn94/whisper-small-mn-v3 --data data/asr_v2 --freeze_encoder \
      --steps 300 --batch 1 --accum 8 --lr 1e-5 --eval_steps 100 --eval_samples 30 --repeat_custom 5 --augment \
      --out outputs/whisper-small-mn-med-mac
  # whisper-small on 8 GB, full model: stalls (runs out of memory); use Colab instead
  python 03_finetune_whisper.py --model openai/whisper-small --steps 2000 --batch 1 --accum 16 \
      --eval_steps 500 --eval_samples 100 --out outputs/whisper-small-mn
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # run unsupported ops on CPU instead of crashing

import argparse
from dataclasses import dataclass
from typing import Any, Dict, List

import evaluate
import numpy as np
import torch
from datasets import Audio, concatenate_datasets, load_from_disk
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          WhisperFeatureExtractor, WhisperForConditionalGeneration,
                          WhisperProcessor, WhisperTokenizer)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="openai/whisper-small")
ap.add_argument("--data", default="data/asr")
ap.add_argument("--out", default="outputs/whisper-small-mn")
ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--warmup", type=int, default=-1, help="warmup steps; -1 = 10%% of --steps (max 500)")
ap.add_argument("--eval_steps", type=int, default=1000, help="evaluate and save a checkpoint every N steps")
ap.add_argument("--eval_samples", type=int, default=0, help="use only N validation examples (0 = all); smaller = faster")
ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --out")
ap.add_argument("--repeat_custom", type=int, default=1,
                help="repeat own recordings (spkNN_*.wav) N times in training, so medical words get more weight")
ap.add_argument("--augment", action="store_true",
                help="with --repeat_custom: the extra copies get random speed (0.9-1.1x), volume and noise, "
                     "so they are new examples instead of exact duplicates")
ap.add_argument("--freeze_encoder", action="store_true",
                help="train only the decoder (the 'writer'): about half the memory, fits whisper-small on an 8 GB Mac; "
                     "learns vocabulary and spelling, less about new voices")
ap.add_argument("--allow_cpu", action="store_true", help="train even without a GPU (very slow)")
args = ap.parse_args()

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print(f"Training on: {device}")

if device == "cpu" and not args.allow_cpu:
    raise SystemExit(
        "\nSTOP: no GPU found. Training on CPU would take days.\n"
        "  Colab: Runtime -> Change runtime type -> T4 GPU -> Save, then run the setup cells again.\n"
        "  (Add --allow_cpu to train on CPU anyway.)")

if not os.path.exists(os.path.join(args.data, "dataset_dict.json")):
    raise SystemExit(
        f"\nSTOP: dataset not found at {args.data}\n"
        "  Build it first:\n"
        f"    python 01_prepare_data.py --out \"{args.data}\" --custom_csv my_data/metadata.csv --custom_dir my_data/wavs\n"
        "  On Colab also check that Google Drive is mounted (section 1).")

fe = WhisperFeatureExtractor.from_pretrained(args.model)
tok = WhisperTokenizer.from_pretrained(args.model, language="mongolian", task="transcribe")
processor = WhisperProcessor.from_pretrained(args.model, language="mongolian", task="transcribe")

ds = load_from_disk(args.data)
train_ds = ds["train"]
eval_ds = ds["validation"]
if args.repeat_custom > 1:
    paths = [a["path"] or "" for a in train_ds.cast_column("audio", Audio(decode=False))["audio"]]
    own = [i for i, p in enumerate(paths) if os.path.basename(p).startswith("spk")]
    train_ds = train_ds.add_column("aug", [0] * len(train_ds))
    if own:
        extra = train_ds.select(own * (args.repeat_custom - 1))
        extra = extra.remove_columns("aug").add_column("aug", [int(args.augment)] * len(extra))
        train_ds = concatenate_datasets([train_ds, extra]).shuffle(seed=42)
    print(f"Own recordings: {len(own)} x {args.repeat_custom} -> train size {len(train_ds)}"
          f"{' (copies augmented)' if args.augment else ''}")
if args.eval_samples:
    eval_ds = eval_ds.shuffle(seed=42).select(range(min(args.eval_samples, len(eval_ds))))


def augment(x, rng):
    """Speed 0.9-1.1x (changes tempo and pitch, like a different speaker), volume, background noise."""
    speed = rng.uniform(0.9, 1.1)
    n = int(len(x) / speed)
    x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    x = x * rng.uniform(0.6, 1.4)
    snr_db = rng.uniform(15, 35)
    noise = rng.normal(0, 1, len(x)) * np.sqrt(np.mean(x ** 2) / 10 ** (snr_db / 10) + 1e-12)
    return np.clip(x + noise, -1, 1).astype(np.float32)


def prepare(batch, idx):
    a = batch["audio"]
    x = a["array"]
    if batch.get("aug"):
        x = augment(np.asarray(x, dtype=np.float32), np.random.default_rng(idx))
    batch["input_features"] = fe(x, sampling_rate=a["sampling_rate"]).input_features[0]
    batch["labels"] = tok(batch["sentence"]).input_ids
    return batch


# Only the splits used for training are converted (test splits are evaluated with 02_eval_asr.py).
train_ds = train_ds.map(prepare, with_indices=True, desc="features: train",
                        remove_columns=[c for c in train_ds.column_names if c in ("audio", "sentence", "aug")])
eval_ds = eval_ds.map(prepare, with_indices=True, remove_columns=["audio", "sentence"], desc="features: validation")


@dataclass
class Collator:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Any]]):
        inp = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(inp, return_tensors="pt")
        lab = [{"input_ids": f["labels"]} for f in features]
        lab_batch = self.processor.tokenizer.pad(lab, return_tensors="pt")
        labels = lab_batch["input_ids"].masked_fill(lab_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")


def compute_metrics(pred):
    pred_ids, label_ids = pred.predictions, pred.label_ids
    label_ids[label_ids == -100] = tok.pad_token_id
    pred_str = tok.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tok.batch_decode(label_ids, skip_special_tokens=True)
    return {"wer": 100 * wer_metric.compute(predictions=pred_str, references=label_str),
            "cer": 100 * cer_metric.compute(predictions=pred_str, references=label_str)}


model = WhisperForConditionalGeneration.from_pretrained(args.model)
model.generation_config.language = "mongolian"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None
model.config.use_cache = False  # needed with gradient checkpointing
if args.freeze_encoder:
    model.freeze_encoder()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Encoder frozen: training {n / 1e6:.0f}M of {model.num_parameters() / 1e6:.0f}M parameters")

warmup = args.warmup if args.warmup >= 0 else min(500, args.steps // 10)

targs = Seq2SeqTrainingArguments(
    output_dir=args.out,
    per_device_train_batch_size=args.batch,
    gradient_accumulation_steps=args.accum,
    learning_rate=args.lr,
    warmup_steps=warmup,
    max_steps=args.steps,
    gradient_checkpointing=True,
    fp16=(device == "cuda"),           # MPS and CPU train in fp32
    dataloader_pin_memory=(device == "cuda"),
    eval_strategy="steps",
    per_device_eval_batch_size=args.batch,
    predict_with_generate=True,
    generation_max_length=225,
    save_steps=args.eval_steps,
    eval_steps=args.eval_steps,
    logging_steps=min(25, args.eval_steps),
    report_to=["tensorboard"],
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    save_total_limit=2,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=targs,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    data_collator=Collator(processor, model.config.decoder_start_token_id),
    compute_metrics=compute_metrics,
    processing_class=processor.feature_extractor,
)

trainer.train(resume_from_checkpoint=True if args.resume else None)
trainer.save_model(f"{args.out}/final")
processor.save_pretrained(f"{args.out}/final")
print("Saved fine-tuned model to", f"{args.out}/final")
