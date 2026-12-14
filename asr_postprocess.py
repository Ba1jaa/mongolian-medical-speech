"""
Better Whisper output without retraining:

1. DECODE    greedy or beam search (decode_kwargs)          -> beam search did not help
2. PROMPT    medical words Whisper should expect (prompt_ids) -> did not help
3. CORRECT   fix medical terms that are misspelled or split (correct_text)
             -> medical_test WER 61.2% -> 50.7%, FLEURS 15.8% -> 16.2%  (13_eval_improved.py)

The word list (lexicon/lexicon.txt) is built by  python 12_build_lexicon.py
from the training sentences + my_data/sentences.txt + lexicon/medical_terms.txt.
Add your own words to lexicon/medical_terms.txt and rebuild.
"""
import os
import re
from functools import lru_cache

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from mn_text import normalize_text

HERE = os.path.dirname(os.path.abspath(__file__))
LEXICON_PATH = os.path.join(HERE, "lexicon", "lexicon.txt")
TERMS_PATH = os.path.join(HERE, "lexicon", "medical_terms.txt")

# Short on purpose: Whisper prompts are limited to ~220 tokens and Cyrillic uses many.
PROMPT_TEXT = ("Эмч өвчтөнд эм бичиж өгөв: парацетамол, ибупрофен, амоксициллин, метформин, "
               "миллиграмм, өдөрт хоёр удаа, хоолны дараа, халуурч, ханиалгаж, даралт, зүрх, судас.")

# Mongolian case endings, longest first. Lets "сальбутамолын" be fixed via "сальбутамол".
SUFFIXES = sorted([
    "ын", "ийн", "ны", "ний", "ы", "ий", "н", "ыг", "ийг", "г", "д", "т", "аас", "ээс", "оос", "өөс", "наас", "нээс",
    "аар", "ээр", "оор", "өөр", "гаар", "гээр", "тай", "тэй", "той", "ад", "эд", "од", "өд",
    "ууд", "үүд", "нууд", "нүүд", "ыхаа", "ийхаа", "аа", "ээ", "оо", "өө",
], key=len, reverse=True)

MIN_LEN = 4  # never "correct" short words; too risky


def decode_kwargs(beams: int = 1) -> dict:
    """Greedy (beams=1) is best for our model: beam search raised FLEURS WER 15.8% -> 21.0%."""
    kw = {"language": "mongolian", "task": "transcribe", "max_new_tokens": 128}
    if beams > 1:
        kw.update(num_beams=beams, no_repeat_ngram_size=4)
    return kw


def prompt_ids(processor_or_tokenizer, text: str = PROMPT_TEXT):
    """Token ids for Whisper's prompt; pass as generate(prompt_ids=...)."""
    return processor_or_tokenizer.get_prompt_ids(text, return_tensors="pt")


@lru_cache(maxsize=1)
def load_lexicon(path: str = LEXICON_PATH) -> dict:
    """word -> count. Medical terms carry a high count so they win ties."""
    lex = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            parts = line.split()
            if len(parts) == 2:
                lex[parts[0]] = int(parts[1])
    return lex


TERM_BONUS = 1000  # 12_build_lexicon.py adds this to medical terms


def _closest(word: str, lex: dict, terms: list):
    """(closest medical term, distance), or None. Only medical terms are targets: Mongolian has too
    many word endings for a general word list, so "fixing" everyday words breaks them
    (tested: FLEURS WER 15.8% -> 24.1%). Long drug names may be further off."""
    if len(word) < MIN_LEN:
        return None
    cutoff = 1 if len(word) < 8 else len(word) // 4
    hits = process.extract(word, terms, scorer=Levenshtein.distance, score_cutoff=cutoff, limit=5)
    if not hits:
        return None
    best = min(d for _, d, _ in hits)
    return max((w for w, d, _ in hits if d == best), key=lambda w: lex[w]), best


def _fix(word: str, lex: dict, terms: list):
    """Corrected word, the word itself if it is fine, or None if nothing close is known."""
    if word in lex:
        return word
    stems = [(word[:-len(s)], s) for s in SUFFIXES
             if word.endswith(s) and len(word) - len(s) >= MIN_LEN]
    if any(stem in lex for stem, _ in stems):  # known word + case ending: already fine
        return word
    # whole word, or misspelled stem + case ending; the closest match wins (ties: whole word)
    cands = [(m[1], 0, m[0]) for m in [_closest(word, lex, terms)] if m]
    cands += [(m[1], 1, m[0] + suf) for stem, suf in stems for m in [_closest(stem, lex, terms)] if m]
    return min(cands)[2] if cands else None


def correct_text(text: str, lex: dict = None) -> str:
    """Normalize; re-join medical terms Whisper split ("миль грамм"); fix misspelled ones."""
    lex = lex if lex is not None else load_lexicon()
    toks = normalize_text(text).split()
    if not lex:
        return " ".join(toks)
    terms = [w for w, c in lex.items() if c >= TERM_BONUS and len(w) >= MIN_LEN]
    out, i = [], 0
    while i < len(toks):
        for k in (3, 2):  # try joining pieces Whisper split apart
            parts = toks[i:i + k]
            joined = "".join(parts)
            if len(parts) < k or len(joined) < 7:
                continue
            fixed = _fix(joined, lex, terms)
            # pieces that are all real words are joined only into a medical term
            if fixed and (any(p not in lex for p in parts) or lex.get(fixed, 0) >= TERM_BONUS):
                    out.append(fixed)
                    i += k
                    break
        else:
            w = toks[i]
            out.append(w if len(w) < MIN_LEN else (_fix(w, lex, terms) or w))
            i += 1
    return " ".join(out)


def read_terms(path: str = TERMS_PATH) -> list:
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.split("#")[0].strip()
        if line:
            out += normalize_text(line).split()
    return out


if __name__ == "__main__":
    for s in ["сальбутамалын ингалятороор", "метформен тав зуу миль грамм", "дексаметазоны"]:
        print(s, "->", correct_text(s))
