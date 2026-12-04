"""Versioned lexical encoding for Qdrant's sparse IDF index."""

import hashlib
import re
import unicodedata
from collections import Counter

from qdrant_client import models

ANALYZER = "fa_bm25_v1"
MAX_TEXT = 100_000
MAX_TOKENS = 4096
MAX_TOKEN_LENGTH = 128
_TOKEN = re.compile(r"[^\W_]+(?:[._-][^\W_]+)*(?:\+\+|#)?", re.UNICODE)
_TRANSLATION = str.maketrans(
    "يىك۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "ییک01234567890123456789"
)


def tokens(text: str) -> list[str]:
    if len(text) > MAX_TEXT:
        raise ValueError("Lexical input exceeds character limit")
    text = unicodedata.normalize("NFKC", text).casefold().translate(_TRANSLATION)
    text = "".join(
        char for char in text
        if char not in "\u200c\u0640" and not (
            unicodedata.category(char).startswith("M")
            and "ARABIC" in unicodedata.name(char, "")
        )
    )
    result = []
    for match in _TOKEN.finditer(text):
        if len(result) >= MAX_TOKENS:
            break
        if match.end() - match.start() <= MAX_TOKEN_LENGTH:
            result.append(match.group())
    return result


def token_id(token: str) -> int:
    digest = hashlib.blake2s(token.encode(), digest_size=4, person=b"ragfa001").digest()
    return 1 + int.from_bytes(digest, "big") % (2**32 - 1)


def encode(text: str, *, document: bool = True) -> models.SparseVector:
    terms = tokens(text)
    counts = Counter(map(token_id, terms))
    if not counts:
        # Reserve index zero for tokenless documents. Queries never emit it.
        return models.SparseVector(indices=[0], values=[1.0]) if document else models.SparseVector(indices=[], values=[])
    indices = sorted(counts)
    if document:
        norm = 1.2 * (0.25 + 0.75 * len(terms) / 128)
        values = [2.2 * counts[i] / (counts[i] + norm) for i in indices]
    else:
        values = [1.0] * len(indices)
    return models.SparseVector(indices=indices, values=values)
