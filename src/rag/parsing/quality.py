"""Content-free quality signals. Warnings are not proof of semantic corruption."""
import unicodedata
from typing import Literal
from pydantic import BaseModel, ConfigDict


class QualityIssue(BaseModel):
    model_config = ConfigDict(frozen=True)
    code: str
    severity: Literal['warning', 'error'] = 'warning'


def assess(text: str, minimum: int = 16) -> tuple[QualityIssue, ...]:
    issues = []
    if not text.strip():
        issues.append(QualityIssue(code='empty_page', severity='error'))
    elif sum(c.isalnum() for c in text) < minimum:
        issues.append(QualityIssue(code='nearly_empty_page'))
    invalid = sum(c == '\ufffd' or unicodedata.category(c) in {'Cs', 'Cn'} for c in text)
    if any(unicodedata.category(c) == 'Co' for c in text):
        issues.append(QualityIssue(code='private_use_mapping_review'))
    if invalid:
        issues.append(QualityIssue(code='unmapped_or_replacement_characters', severity='error'))
    if invalid >= 2:
        issues.append(QualityIssue(code='repeated_unmapped_characters', severity='error'))
    if any(unicodedata.bidirectional(c) in {'R', 'AL'} for c in text) and any(c.isascii() and c.isalnum() for c in text):
        issues.append(QualityIssue(code='mixed_direction_identifier_review'))
    return tuple(issues)
