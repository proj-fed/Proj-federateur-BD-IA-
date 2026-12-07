"""Question language detection (English / French).

The detected language selects the BM25 analyzer used for the query (English or French
stemming) and the language the answer is written in.
"""

from __future__ import annotations

import re

from langdetect import DetectorFactory, LangDetectException, detect_langs

DetectorFactory.seed = 0  # deterministic results

SUPPORTED = ("en", "fr")
DEFAULT = "en"
NAMES = {"en": "English", "fr": "French"}

_FR_ACCENTS = re.compile(r"[éèêëàâùûçôîïœ]", re.IGNORECASE)
_FR_HINTS = {
    "le",
    "la",
    "les",
    "des",
    "du",
    "un",
    "une",
    "que",
    "quoi",
    "est",
    "sont",
    "comment",
    "pour",
    "dans",
    "sur",
    "mon",
    "ma",
    "mes",
    "avec",
    "quel",
    "quelle",
    "quels",
    "signifie",
    "faut",
    "dois",
    "je",
    "il",
    "pourquoi",
    "voiture",
    "véhicule",
}
_EN_HINTS = {
    "the",
    "what",
    "how",
    "does",
    "do",
    "is",
    "my",
    "should",
    "when",
    "why",
    "which",
    "mean",
    "means",
    "i",
    "of",
    "a",
    "an",
    "to",
    "on",
}


def detect_language(text: str) -> str:
    """Return "en" or "fr". Short questions are decided by function words, then langdetect."""
    words = set(re.findall(r"[a-zà-ÿœ']+", (text or "").lower()))
    fr, en = len(words & _FR_HINTS), len(words & _EN_HINTS)
    if _FR_ACCENTS.search(text or "") and fr >= en:
        return "fr"
    if fr != en and max(fr, en) >= 2:
        return "fr" if fr > en else "en"
    try:
        for cand in detect_langs(text):
            if cand.lang in SUPPORTED and cand.prob >= 0.5:
                return cand.lang
    except LangDetectException:
        pass
    return "fr" if fr > en else DEFAULT


def resolve_language(text: str, requested: str = "auto") -> str:
    """An explicit "en" / "fr" from the caller wins; "auto" detects from the question."""
    if requested in SUPPORTED:
        return requested
    return detect_language(text)
