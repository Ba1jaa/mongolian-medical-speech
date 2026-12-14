"""
Step 12 - Build the word list used by the spelling corrector (asr_postprocess.py).

  python 12_build_lexicon.py

Sources: training sentences (data/asr train), my_data/sentences.txt and lexicon/medical_terms.txt.
Sentences of the medical_test split are left out, so the test stays fair.
"""
import collections
import os

from datasets import load_from_disk

from asr_postprocess import LEXICON_PATH, read_terms
from mn_text import normalize_text

ds = load_from_disk("data/asr")
test = {normalize_text(s) for s in ds["medical_test"]["sentence"]}
texts = [normalize_text(s) for s in ds["train"]["sentence"]]
if os.path.exists("my_data/sentences.txt"):
    texts += [normalize_text(s) for s in open("my_data/sentences.txt", encoding="utf-8") if s.strip()]
texts = [t for t in texts if t not in test]

count = collections.Counter(w for t in texts for w in t.split())
for w in read_terms():
    count[w] += 1000  # medical terms win ties against similar common words

os.makedirs(os.path.dirname(LEXICON_PATH), exist_ok=True)
with open(LEXICON_PATH, "w", encoding="utf-8") as f:
    for w, c in count.most_common():
        f.write(f"{w} {c}\n")
print(f"{len(count)} words -> {LEXICON_PATH} (left out {len(test)} test sentences)")
