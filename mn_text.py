"""
Mongolian (Cyrillic) text normalization for ASR training and TTS input.

- lowercases
- expands numbers to Mongolian words  (25 -> "хорин тав")
- expands common medical units        (5 мг -> "тав миллиграмм")
- removes punctuation / Latin characters

IMPORTANT: have a native Mongolian speaker review the number rules and the
abbreviation list below. Extend ABBREVIATIONS with your own medical terms.
"""
import re

ONES = ["", "нэг", "хоёр", "гурав", "дөрөв", "тав", "зургаа", "долоо", "найм", "ес"]
TENS_STAND = {1: "арав", 2: "хорь", 3: "гуч", 4: "дөч", 5: "тавь",
              6: "жар", 7: "дал", 8: "наян", 9: "ер"}
TENS_COMB = {1: "арван", 2: "хорин", 3: "гучин", 4: "дөчин", 5: "тавин",
             6: "жаран", 7: "далан", 8: "наян", 9: "ерэн"}

UNITS = {
    "мкг": "микрограмм", "мг": "миллиграмм", "мл": "миллилитр",
    "кг": "килограмм", "мм": "миллиметр", "см": "сантиметр",
    "г": "грамм", "л": "литр",
}

# Add your own medical abbreviations here (lowercase key -> spoken form)
ABBREVIATIONS = {
    "жишээ нь": "жишээ нь",
    "т.е": "тухайн нь",
    "мэс.": "мэс засал",
}


def _below_thousand(n: int, final: bool):
    parts = []
    h, r = divmod(n, 100)
    if h:
        parts.append(ONES[h])
        parts.append("зуу" if (r == 0 and final) else "зуун")
    t, o = divmod(r, 10)
    if t:
        parts.append(TENS_STAND[t] if (o == 0 and final) else TENS_COMB[t])
    if o:
        parts.append(ONES[o])
    return parts


def number_to_words(n: int) -> str:
    if n == 0:
        return "тэг"
    if n < 0:
        return "хасах " + number_to_words(-n)
    if n >= 10 ** 12:
        return " ".join(ONES[int(d)] or "тэг" for d in str(n))  # read digit by digit
    parts = []
    for unit, name in ((10 ** 9, "тэрбум"), (10 ** 6, "сая"), (10 ** 3, "мянга")):
        q, n = divmod(n, unit)
        if q:
            if not (q == 1 and unit == 1000):
                parts += _below_thousand(q, final=False)
            parts.append(name)
    if n:
        parts += _below_thousand(n, final=True)
    return " ".join(parts)


def _expand_decimal(m):
    whole, frac = m.group(1), m.group(2)
    return f"{number_to_words(int(whole))} таслал " + " ".join(
        number_to_words(int(d)) for d in frac)


def _expand_number(m):
    return number_to_words(int(m.group(0)))


def normalize_text(text: str, keep_punct: bool = False) -> str:
    t = text.lower().strip()

    for k, v in ABBREVIATIONS.items():
        t = t.replace(k, v)

    # percent, degrees
    t = re.sub(r"%", " хувь ", t)
    t = re.sub(r"°\s*c", " градус цельс ", t)

    # number + unit: "5 мг", "2.5мл"  -> expand unit first (keeps the number for later)
    unit_re = "|".join(sorted(UNITS, key=len, reverse=True))
    t = re.sub(rf"(\d+(?:[.,]\d+)?)\s*({unit_re})(?!\w)",
               lambda m: f"{m.group(1)} {UNITS[m.group(2)]}", t)

    # decimals, then integers
    t = re.sub(r"(\d+)[.,](\d+)", _expand_decimal, t)
    t = re.sub(r"\d+", _expand_number, t)

    if keep_punct:
        t = re.sub(r"[^а-яёөү\s.,?!-]", " ", t)
    else:
        t = re.sub(r"[^а-яёөү\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


if __name__ == "__main__":
    for s in ["Өдөрт 2 удаа 5 мг уух", "Тун: 2.5 мл", "123 өвчтөн", "2026 он", "20 хүн, 100 тун"]:
        print(s, "->", normalize_text(s))


# facebook/mms-tts-mon spells "ө" as the look-alike "ѳ" and has no "ш" in its
# vocabulary; without this, those letters are silently dropped from the speech.
TTS_CHAR_MAP = str.maketrans({"ө": "ѳ", "ш": "щ"})


def tts_text(text: str) -> str:
    """Normalize text and map letters to the MMS-TTS Mongolian vocabulary."""
    return normalize_text(text).translate(TTS_CHAR_MAP)


# Clearer MMS-TTS speech, chosen with 14_eval_tts.py (speech -> recognizer -> compare, 80 sentences):
# default (rate 1.0, noise 0.667) WER 53.8%  ->  rate 0.9, noise 0.3  WER 47.9%.
TTS_RATE = 0.9    # speaking_rate: 10% slower
TTS_NOISE = 0.3   # noise_scale: steadier, less "wobbly" voice


def tune_tts(model):
    """Apply the clearer speech settings to a transformers VitsModel."""
    model.speaking_rate, model.noise_scale = TTS_RATE, TTS_NOISE
    return model


# ---- Natural speech for the "my voice" TTS (15_voice_server.py) ----
# normalize_text() writes "5 мг" as "тав миллиграмм"; people say "таван миллиграмм". normalize_text() must stay
# as it is, because the ASR models were trained and scored with it, so speech has its own rules here.
# IMPORTANT: have a native speaker check these forms.
BEFORE_NOUN = {"гурав": "гурван", "дөрөв": "дөрвөн", "тав": "таван", "зургаа": "зургаан", "долоо": "долоон",
               "найм": "найман", "ес": "есөн", "арав": "арван", "хорь": "хорин", "гуч": "гучин", "дөч": "дөчин",
               "тавь": "тавин", "жар": "жаран", "дал": "далан", "ер": "ерэн", "зуу": "зуун", "мянга": "мянган"}
# After these words the number stands alone: "даралт ер байна"
NOT_NOUN = {"байна", "байсан", "болсон", "болно", "байв", "ба", "болон", "буюу"}


def _spoken_number(n: int, before_noun: bool) -> str:
    words = number_to_words(n).split()
    for i, w in enumerate(words[:-1]):  # "тав зуу" -> "таван зуу"
        if words[i + 1] in ("зуу", "зуун", "мянга", "сая", "тэрбум"):
            words[i] = BEFORE_NOUN.get(w, w)
    if before_noun:
        words[-1] = BEFORE_NOUN.get(words[-1], words[-1])
    return " ".join(words)


def voice_text(text: str) -> str:
    """Numbers and units as people say them; keeps capitals and punctuation, which give natural pauses."""
    t = re.sub(r"\s+", " ", text).strip()
    unit_re = "|".join(sorted(UNITS, key=len, reverse=True))
    t = re.sub(rf"(\d+(?:[.,]\d+)?)\s*({unit_re})(?![\w/])", lambda m: f"{m[1]} {UNITS[m[2]]}", t)
    t = re.sub(r"(\d)\s*%", r"\1 хувь", t)

    def number(m):
        following = re.match(r" ([^\W\d_]+)", t[m.end():])
        noun = bool(following) and following[1].lower() not in NOT_NOUN
        if m[2] is None:
            return _spoken_number(int(m[1]), noun)
        digits = [number_to_words(int(d)) for d in m[2]]
        if noun:
            digits[-1] = BEFORE_NOUN.get(digits[-1], digits[-1])
        return f"{_spoken_number(int(m[1]), False)} таслал {' '.join(digits)}"

    t = re.sub(r"(\d+)(?:[.,](\d+))?", number, t)
    return t[:1].upper() + t[1:]


# Example sentences of the demo; 15_voice_server.py --prepare makes them in advance.
DEMO_SENTENCES = [
    "Өвчтөнд өдөрт 2 удаа 5 мг өгнө.",
    "Метформин 500 мг өдөрт нэг удаа хоолны дараа ууна.",
    "Толгой өвдөөд гурван хоног болж байна.",
    "Даралтаа өдөр бүр хэмжиж, эмчдээ үзүүлээрэй.",
]
