"""Matplotlib helpers that render Arabic text correctly (reshaped + right-to-left)."""

import arabic_reshaper
from bidi.algorithm import get_display

_reshaper = arabic_reshaper.ArabicReshaper(configuration={"delete_harakat": False, "support_ligatures": True})


def ar(text):
    """Reshape and reorder Arabic text for correct display in matplotlib."""
    return get_display(_reshaper.reshape(str(text)))


def ar_labels(labels):
    """Apply ar() to a list of tick labels / legend labels / category names."""
    return [ar(label) for label in labels]
