from __future__ import annotations

import re
import unicodedata

from benchmarks.pdf_parsers.models import Extraction

ZWNJ = "\u200c"
REPLACEMENT_CHARACTER = "\ufffd"
PERSIAN_LETTERS = set("پچژگکی")
ARABIC_SCRIPT_RANGES = (
    (0x0600, 0x06FF),
    (0x0750, 0x077F),
    (0x08A0, 0x08FF),
)
ARABIC_PRESENTATION_RANGES = ((0xFB50, 0xFDFF), (0xFE70, 0xFEFF))


def _in_ranges(character: str, ranges: tuple[tuple[int, int], ...]) -> bool:
    codepoint = ord(character)
    return any(start <= codepoint <= end for start, end in ranges)


def _has_direction(text: str, direction: str) -> bool:
    return any(unicodedata.bidirectional(character) in direction for character in text)


def automatic_metrics(extraction: Extraction) -> dict[str, int | float | bool | None]:
    text = extraction.text
    lines = [line for line in text.splitlines() if line.strip()]
    arabic_chars = sum(_in_ranges(char, ARABIC_SCRIPT_RANGES) for char in text)
    presentation_forms = sum(
        _in_ranges(char, ARABIC_PRESENTATION_RANGES) for char in text
    )
    mixed_lines = sum(
        _has_direction(line, "ALR") and _has_direction(line, "L") for line in lines
    )
    page_numbers = {page.page_number for page in extraction.pages}
    provenanced_block_count = sum(len(page.blocks) for page in extraction.pages)
    block_count = provenanced_block_count + extraction.unprovenanced_block_count
    blocks_with_pages = sum(
        block.page_number > 0 for page in extraction.pages for block in page.blocks
    )
    heading_count = sum(
        block.kind in {"heading", "title", "section_header"}
        for page in extraction.pages
        for block in page.blocks
    )
    paragraph_count = sum(
        block.kind in {"text", "paragraph"}
        for page in extraction.pages
        for block in page.blocks
    )
    table_count = sum(len(page.tables) for page in extraction.pages)
    return {
        "character_count": len(text),
        "non_whitespace_character_count": len(re.sub(r"\s", "", text)),
        "arabic_script_character_count": arabic_chars,
        "distinct_persian_specific_letters": len(PERSIAN_LETTERS.intersection(text)),
        "replacement_character_count": text.count(REPLACEMENT_CHARACTER),
        "arabic_presentation_form_count": presentation_forms,
        "zwnj_count": text.count(ZWNJ),
        "mixed_rtl_ltr_line_count": mixed_lines,
        "nonempty_line_count": len(lines),
        "page_count": len(extraction.pages),
        "pages_with_text": sum(bool(page.text.strip()) for page in extraction.pages),
        "unique_page_number_count": len(page_numbers),
        "block_count": block_count,
        "unprovenanced_block_count": extraction.unprovenanced_block_count,
        "blocks_with_page_provenance": blocks_with_pages,
        "page_provenance_coverage": (
            blocks_with_pages / block_count if block_count else None
        ),
        "heading_block_count": heading_count,
        "paragraph_block_count": paragraph_count,
        "table_count": table_count,
        "near_empty": len(re.sub(r"\s", "", text)) < 20,
    }


HUMAN_INSPECTION_ITEMS = (
    "Persian characters match the rendered PDF; note substitutions such as ی/ي and ک/ك.",
    "RTL paragraphs and mixed Persian/English identifiers appear in the intended reading order.",
    "Headings are distinguished from body paragraphs and hierarchy is plausible.",
    "Paragraph boundaries and multi-column reading order match the rendered pages.",
    "Tables preserve row/column order, merged cells, headers, and Persian cell direction.",
    "ZWNJ appears at the same semantic word boundaries as the rendered/source text.",
    "Every extracted passage can be assigned to the correct one-based PDF page.",
)
