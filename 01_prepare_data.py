"""
Step 1 - Build the ASR dataset (Common Voice + FLEURS + your own recordings).

Usage:
  huggingface-cli login            # needed for Common Voice (accept its terms on the HF page first)
  python 01_prepare_data.py --out data/asr
  python 01_prepare_data.py --out data/asr --custom_csv my_data/metadata.csv --custom_dir my_data/wavs

custom CSV format (UTF-8, header required):
  path,text
  rec_0001.wav,Өвчтөнд өдөрт хоёр удаа таван миллиграмм өгнө
"""
import argparse
import os

import pandas as pd
from datasets import (Audio, Dataset, DatasetDict, concatenate_datasets,
                      load_dataset)

from mn_text import normalize_text

SR = 16000
MIN_SEC, MAX_SEC = 1.0, 30.0


def to_common(ds, text_col):
    ds = ds.select_columns(["audio", text_col])
    if text_col != "sentence":
        ds = ds.rename_column(text_col, "sentence")
    return ds.cast_column("audio", Audio(sampling_rate=SR))


def load_fleurs():
    out = {}
    try:
        for split in ["train", "validation", "test"]:
            ds = load_dataset("google/fleurs", "mn_mn", split=split, trust_remote_code=True)
            out[split] = to_common(ds, "transcription")
        print("FLEURS loaded")
    except Exception as e:
        print("!! FLEURS skipped:", e)
    return out


def load_cv():
    out = {}
    try:
        for split in ["train", "validation", "test"]:
            ds = load_dataset("mozilla-foundation/common_voice_17_0", "mn", split=split,
                              trust_remote_code=True, token=True)
            out[split] = to_common(ds, "sentence")
        print("Common Voice loaded")
    except Exception as e:
        print("!! Common Voice skipped (log in + accept terms?):", e)
    return out


def load_custom(csv_path, wav_dir, test_files="my_data/medical_test_files.txt", test_speakers=("spk02",),
                strict=True):
    """Own recordings -> (train, medical_test, new_speaker_test).

    medical_test      the frozen 11 spk01 files (same as for the first models, so results compare)
    new_speaker_test  every recording of test_speakers: voices the model never hears in training
    train             everything else, minus recordings of a sentence that is in a test set
                      (other speakers read some of the same sentences; that would leak the answer)
    """
    df = pd.read_csv(csv_path)
    frozen = set()
    if test_files and os.path.exists(test_files):
        frozen = {l.strip() for l in open(test_files, encoding="utf-8") if l.strip() and not l.startswith("#")}
    spk = df["path"].str.split("_").str[0]
    is_med = df["path"].isin(frozen)
    is_new = spk.isin(test_speakers) & ~is_med
    # strict: a sentence in any test set is never trained on. Not strict: only medical_test sentences
    # are excluded, so new_speaker_test then measures a new voice on partly known sentences.
    test_text = set(df.loc[(is_med | is_new) if strict else is_med, "text"].map(normalize_text))
    leak = ~is_med & ~is_new & df["text"].map(normalize_text).isin(test_text)
    is_train = ~is_med & ~is_new & ~leak
    print(f"Own recordings: {is_train.sum()} train, {is_med.sum()} medical_test, {is_new.sum()} new_speaker_test "
          f"({', '.join(test_speakers)}), {leak.sum()} left out because their sentence is in a test set")

    def make(rows):
        ds = Dataset.from_dict({"audio": [os.path.join(wav_dir, p) for p in rows["path"]],
                                "sentence": rows["text"].astype(str).tolist()})
        return ds.cast_column("audio", Audio(sampling_rate=SR))

    return make(df[is_train]).shuffle(seed=42), make(df[is_med]), make(df[is_new])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/asr")
    ap.add_argument("--custom_csv")
    ap.add_argument("--custom_dir", default=".")
    ap.add_argument("--test_speakers", default="spk02", help="comma-separated; never used for training")
    ap.add_argument("--allow_sentence_overlap", action="store_true",
                    help="train on spk01 recordings of sentences that test speakers also read (more data, easier test)")
    args = ap.parse_args()

    sources = [load_fleurs(), load_cv()]
    splits = {}
    for split in ["train", "validation", "test"]:
        parts = [s[split] for s in sources if split in s]
        if parts:
            splits[split] = concatenate_datasets(parts)

    if args.custom_csv:
        tr, med, new = load_custom(args.custom_csv, args.custom_dir,
                                   test_speakers=tuple(x for x in args.test_speakers.split(",") if x),
                                   strict=not args.allow_sentence_overlap)
        splits["train"] = concatenate_datasets([splits["train"], tr]) if "train" in splits else tr
        splits["medical_test"] = med
        if len(new):
            splits["new_speaker_test"] = new

    assert "train" in splits, "No training data could be loaded!"
    dd = DatasetDict(splits)

    def norm(batch):
        batch["sentence"] = normalize_text(batch["sentence"])
        return batch

    def ok(ex):
        dur = len(ex["audio"]["array"]) / ex["audio"]["sampling_rate"]
        return MIN_SEC <= dur <= MAX_SEC and len(ex["sentence"]) > 0

    dd = dd.map(norm).filter(ok)
    for k, v in dd.items():
        print(k, len(v), "utterances")
    dd.save_to_disk(args.out)
    print("Saved to", args.out)


if __name__ == "__main__":
    main()
