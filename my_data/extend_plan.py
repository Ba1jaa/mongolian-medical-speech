"""Give a speaker more sentences: the ones in sentences.csv they have not read yet.

Existing rows and file names stay the same; new rows continue the numbering
(spk01_0118.wav, spk01_0119.wav, ...).

    python extend_plan.py --speaker spk01          # all remaining sentences
    python extend_plan.py --speaker spk01 --n 100  # only 100 more
"""
import argparse, csv, random

ap = argparse.ArgumentParser()
ap.add_argument("--speaker", required=True)
ap.add_argument("--n", type=int, default=0, help="0 = all remaining sentences")
ap.add_argument("--plan", default="recording_plan.csv")
ap.add_argument("--sentences", default="sentences.csv")
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()

plan = list(csv.DictReader(open(a.plan, encoding="utf-8")))
mine = [r for r in plan if r["speaker"] == a.speaker]
read = {r["sentence_id"] for r in mine}
todo = [r for r in csv.DictReader(open(a.sentences, encoding="utf-8")) if r["id"] not in read]
random.Random(a.seed).shuffle(todo)  # mix categories so every session covers all of them
if a.n:
    todo = todo[:a.n]

start = max((int(r["path"].split("_")[1].split(".")[0]) for r in mine), default=0)
new = [{"path": f"{a.speaker}_{start + k:04d}.wav", "text": r["text"], "speaker": a.speaker,
        "sentence_id": r["id"], "category": r["category"]} for k, r in enumerate(todo, 1)]

with open(a.plan, "a", newline="", encoding="utf-8") as f:
    csv.DictWriter(f, fieldnames=["path", "text", "speaker", "sentence_id", "category"]).writerows(new)
with open(f"speaker_sheets/{a.speaker}.txt", "a", encoding="utf-8") as g:
    g.write("\n".join(f"{r['path']}\t{r['text']}" for r in new) + ("\n" if new else ""))
print(f"{a.speaker}: +{len(new)} sentences ({len(mine)} -> {len(mine) + len(new)})")
