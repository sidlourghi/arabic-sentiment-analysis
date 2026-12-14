import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.arabic import (
    count_emoji,
    normalize,
    normalize_alef,
    normalize_ta_marbuta,
    normalize_ya,
    reduce_repeats,
    remove_diacritics,
    remove_noise,
    remove_stopwords,
    remove_tatweel,
)


def test_remove_diacritics():
    assert remove_diacritics("أَهْلاً") == "أهلا"


def test_remove_tatweel():
    assert remove_tatweel("رائـــع") == "رائع"


def test_normalize_alef():
    assert normalize_alef("أحمد إبراهيم آمن") == "احمد ابراهيم امن"


def test_normalize_ya():
    assert normalize_ya("متى ترى") == "متي تري"


def test_normalize_ta_marbuta():
    assert normalize_ta_marbuta("مدرسة جميلة") == "مدرسه جميله"


def test_reduce_repeats():
    assert reduce_repeats("رااااائع") == "راائع"
    assert reduce_repeats("جميل") == "جميل"


def test_remove_noise_strips_urls_digits_latin_punct_emoji():
    text = "رائع جدا 123 http://example.com !!! 😊"
    cleaned = remove_noise(text)
    assert "http" not in cleaned
    assert "123" not in cleaned
    assert "!" not in cleaned
    assert "😊" not in cleaned
    assert "رائع" in cleaned


def test_count_emoji():
    assert count_emoji("رائع 😊🔥") == 2
    assert count_emoji("بدون ايموجي") == 0


def test_remove_stopwords_drops_common_words():
    result = remove_stopwords("هذا الفندق من افضل الفنادق", {"هذا", "من"})
    assert result == "الفندق افضل الفنادق"


def test_negation_words_survive_stopword_removal():
    from src.arabic import load_stopwords

    stopwords = load_stopwords()
    negations = ["لا", "لم", "لن", "ما", "ليس", "غير", "بدون"]
    for word in negations:
        assert word not in stopwords
    text = "ما حبيتش هذا الفندق لانه غير مريح"
    result = remove_stopwords(text, stopwords)
    assert "ما" in result.split()
    assert "غير" in result.split()


def test_normalize_full_pipeline():
    assert normalize("أَهْلاً") == "اهلا"
