"""Arabic text normalisation; each step is a standalone function so experiments can toggle it independently."""

import re
from pathlib import Path

DIACRITICS = re.compile(r"[ً-ْٰ]")
TATWEEL = re.compile(r"ـ")
ALEF_VARIANTS = re.compile(r"[آأإ]")
URL = re.compile(r"https?://\S+|www\.\S+")
LATIN_PUNCT = re.compile(r"[!-/:-@\[-`{-~]")
EMOJI = re.compile("[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff]")
DIGITS = re.compile(r"\d+")
REPEATED_LETTER = re.compile(r"([^\W\d_])\1{2,}", re.UNICODE)

STOPWORDS_PATH = Path(__file__).resolve().parent / "arabic_stopwords.txt"


def remove_diacritics(text):
    """Strip tashkeel: fatha, damma, kasra, sukun, shadda, tanween."""
    return DIACRITICS.sub("", text)


def remove_tatweel(text):
    """Strip the kashida (ـ) used to stretch letters."""
    return TATWEEL.sub("", text)


def normalize_alef(text):
    """أ إ آ -> ا, since they're usually interchangeable in casual writing."""
    return ALEF_VARIANTS.sub("ا", text)


def normalize_ya(text):
    """ى -> ي, often used interchangeably in Arabic script."""
    return text.replace("ى", "ي")


def normalize_ta_marbuta(text):
    """ة -> ه, commonly confused in informal writing."""
    return text.replace("ة", "ه")


def reduce_repeats(text):
    """Letters repeated 3+ times (e.g. رااااائع) collapse to 2, common in reviews."""
    return REPEATED_LETTER.sub(r"\1\1", text)


def count_emoji(text):
    """Count emoji in text, kept as a side signal since emoji carry sentiment."""
    return len(EMOJI.findall(text))


def remove_noise(text):
    """Strip URLs, digits, Latin punctuation, and emoji."""
    text = URL.sub(" ", text)
    text = EMOJI.sub(" ", text)
    text = DIGITS.sub(" ", text)
    text = LATIN_PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_stopwords(path=STOPWORDS_PATH):
    words = Path(path).read_text(encoding="utf-8").splitlines()
    return {w.strip() for w in words if w.strip()}


def remove_stopwords(text, stopwords=None):
    """Drop stopwords; negation words (لا لم لن ما ليس غير بدون) stay out of the list on purpose, since removing them flips meaning ("ما حبيتش" = didn't like it, vs liked it without "ما")."""
    stopwords = stopwords if stopwords is not None else load_stopwords()
    tokens = [t for t in text.split() if t not in stopwords]
    return " ".join(tokens)


def normalize(text, steps=None):
    """Apply a sequence of normalisation steps in order. Defaults to all except stopwords."""
    default_steps = [
        remove_diacritics,
        remove_tatweel,
        normalize_alef,
        normalize_ya,
        normalize_ta_marbuta,
        remove_noise,
        reduce_repeats,
    ]
    for step in steps or default_steps:
        text = step(text)
    return text
