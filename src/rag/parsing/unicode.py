from __future__ import annotations

import unicodedata
from dataclasses import dataclass

ZWNJ = "\u200c"
ARABIC_PRESENTATION_RANGES = ((0xFB50, 0xFDFF), (0xFE70, 0xFEFF))


@dataclass(frozen=True, slots=True)
class NormalizedText:
    text: str
    warnings: tuple[str, ...]


def _is_presentation_form(character: str) -> bool:
    value = ord(character)
    return any(start <= value <= end for start, end in ARABIC_PRESENTATION_RANGES)


def _has_suspicious_combining_mark(text: str) -> bool:
    valid_hamza_carriers = set("اأإآوؤيىیئهۀةە")
    for index, character in enumerate(text):
        if not unicodedata.category(character).startswith("M"):
            continue
        previous = text[index - 1] if index else ""
        if not previous or previous.isspace() or unicodedata.category(previous)[0] in {
            "P",
            "Z",
        }:
            return True
        normalized_previous = unicodedata.normalize("NFKC", previous)
        if character == "\u0654" and normalized_previous[-1] not in valid_hamza_carriers:
            return True
    return False


def _has_unverified_rtl_numeric_order(text: str) -> bool:
    for line in text.splitlines():
        has_rtl = any(unicodedata.bidirectional(char) in {"R", "AL"} for char in line)
        if has_rtl and any(char.isdigit() for char in line):
            return True
    return False


def _has_suspicious_leading_punctuation(text: str) -> bool:
    for line in text.splitlines():
        stripped = line.lstrip()
        if not stripped or unicodedata.category(stripped[0])[0] != "P":
            continue
        if any(unicodedata.bidirectional(char) in {"R", "AL"} for char in stripped):
            return True
    return False


def normalize_extracted_text(raw_text: str) -> NormalizedText:
    """Apply compatibility normalization without attempting bidi reconstruction."""

    canonical_newlines = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    zwnj_count = canonical_newlines.count(ZWNJ)
    normalized = ZWNJ.join(
        unicodedata.normalize("NFKC", part) for part in canonical_newlines.split(ZWNJ)
    )
    warnings: list[str] = []
    if any(_is_presentation_form(char) for char in canonical_newlines):
        warnings.append("arabic_presentation_forms_normalized")
    if normalized.count(ZWNJ) != zwnj_count:
        raise AssertionError("controlled normalization must preserve ZWNJ")
    if _has_suspicious_combining_mark(normalized):
        warnings.append("suspicious_combining_mark")
    if _has_unverified_rtl_numeric_order(normalized):
        warnings.append("mixed_rtl_numeric_order_unverified")
    if _has_suspicious_leading_punctuation(normalized):
        warnings.append("rtl_leading_punctuation_suspicious")
    return NormalizedText(text=normalized, warnings=tuple(warnings))
