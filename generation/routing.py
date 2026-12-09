"""Deterministic date-intent router: date keyword AND EmpCo theme cue. Keyword lists are constants (tested)."""
from __future__ import annotations

import re
import unicodedata

DATE_KEYWORDS = {
    "EN": ["when", "apply", "application", "date", "deadline", "transposition", "enter into force"],
    "FR": ["quand", "appliquer", "application", "date", "delai", "transposition", "entree en vigueur"],
}
# EmpCo theme cues (accent-folded, lowercase). Judgement call: extend after seeing real questions.
EMPCO_CUES = {
    "EN": ["empco", "empowering consumers", "green transition", "greenwashing", "environmental claim",
           "sustainability label", "climate neutral", "carbon neutral", "premature obsolescence"],
    "FR": ["empco", "autonomisation des consommateurs", "transition ecologique", "ecoblanchiment",
           "greenwashing", "allegation environnementale", "label de durabilite", "neutre en carbone",
           "obsolescence precoce"],
}


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower().replace("’", "'"))
    return "".join(c for c in s if not unicodedata.combining(c))


def _hits(text: str, words: list[str]) -> list[str]:
    t = _fold(text)
    return [w for w in words if re.search(r"\b" + re.escape(w), t)]  # word-start match


def date_keywords_found(q: str, lang: str) -> list[str]:
    return _hits(q, DATE_KEYWORDS[lang])


def empco_cues_found(q: str, lang: str) -> list[str]:
    return _hits(q, EMPCO_CUES[lang])


def is_date_intent(q: str, lang: str) -> bool:
    return bool(date_keywords_found(q, lang)) and bool(empco_cues_found(q, lang))
