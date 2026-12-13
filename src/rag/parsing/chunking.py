from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Protocol

from rag.parsing.config import ParsingSettings
from rag.parsing.exceptions import OversizedDocumentError
from rag.parsing.models import BlockKind, Chunk, ParsedBlock, ParsedDocument

_TOKEN_PATTERN = re.compile(r"[\w\u200c]+|[^\w\s]", re.UNICODE)
_STRUCTURAL_KINDS = {"table", "code"}


class Tokenizer(Protocol):
    def spans(self, text: str) -> list[tuple[int, int]]: ...

    def count(self, text: str) -> int: ...


class RegexTokenizer:
    """Deterministic provider-neutral tokenizer used for chunk-size budgeting."""

    def spans(self, text: str) -> list[tuple[int, int]]:
        return [match.span() for match in _TOKEN_PATTERN.finditer(text)]

    def count(self, text: str) -> int:
        return len(self.spans(text))


@dataclass(frozen=True, slots=True)
class _Piece:
    text: str
    block_indices: tuple[int, ...]
    block_kinds: tuple[BlockKind, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _Payload:
    text: str
    block_indices: tuple[int, ...]
    block_kinds: tuple[BlockKind, ...]
    warnings: tuple[str, ...]


def _split_text(
    text: str,
    limit: int,
    tokenizer: Tokenizer,
    *,
    max_pieces: int,
) -> list[str]:
    spans = tokenizer.spans(text)
    if len(spans) <= limit:
        return [text]

    separators = ("\n\n", "\n", ". ", "؟ ", "! ", "، ", " ")
    pieces: list[str] = []
    token_start = 0
    character_start = 0
    while token_start < len(spans):
        token_end = min(token_start + limit, len(spans))
        if token_end == len(spans):
            character_end = len(text)
        else:
            character_end = spans[token_end][0]

        minimum_token = min(token_start + max(1, limit // 2), token_end) - 1
        minimum_break = spans[minimum_token][1]
        preferred_end = character_end
        for separator in separators:
            position = text.rfind(separator, minimum_break, character_end)
            if position >= minimum_break:
                preferred_end = position + len(separator)
                break

        consumed = token_start
        while consumed < len(spans) and spans[consumed][0] < preferred_end:
            consumed += 1
        if consumed <= token_start:
            consumed = token_end
            preferred_end = character_end
        piece = text[character_start:preferred_end]
        if piece and tokenizer.count(piece):
            pieces.append(piece)
            if len(pieces) > max_pieces:
                raise OversizedDocumentError("emitted chunk")
        character_start = preferred_end
        token_start = consumed
    if character_start < len(text):
        remainder = text[character_start:]
        if remainder and tokenizer.count(remainder):
            pieces.append(remainder)
            if len(pieces) > max_pieces:
                raise OversizedDocumentError("emitted chunk")
    return pieces


def _tail_tokens(text: str, count: int, tokenizer: Tokenizer) -> str:
    if count <= 0:
        return ""
    spans = tokenizer.spans(text)
    if not spans:
        return ""
    selected = spans[-count:]
    return text[selected[0][0] :].strip()


def _merge_values[T](left: tuple[T, ...], right: tuple[T, ...]) -> tuple[T, ...]:
    return tuple(dict.fromkeys((*left, *right)))


class StructureAwareChunker:
    def __init__(
        self,
        settings: ParsingSettings,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.settings = settings
        self.tokenizer = tokenizer or RegexTokenizer()

    def _block_pieces(self, block: ParsedBlock) -> list[_Piece]:
        count = self.tokenizer.count(block.text)
        target = self.settings.chunk_max_tokens - self.settings.chunk_overlap_tokens
        if count <= target or (
            block.kind in _STRUCTURAL_KINDS
            and count <= self.settings.chunk_max_tokens
        ):
            return [_Piece(block.text, (block.index,), (block.kind,), block.warnings)]
        warnings = block.warnings
        if block.kind in _STRUCTURAL_KINDS:
            warnings = _merge_values(warnings, ("oversized_structural_block_split",))
        return [
            _Piece(text, (block.index,), (block.kind,), warnings)
            for text in _split_text(
                block.text,
                target,
                self.tokenizer,
                max_pieces=self.settings.chunk_max_chunks,
            )
            if text
        ]

    def _group_blocks(
        self, document: ParsedDocument
    ) -> list[tuple[tuple[str, ...], tuple[int, ...], list[ParsedBlock]]]:
        groups: list[tuple[tuple[str, ...], tuple[int, ...], list[ParsedBlock]]] = []
        for block in document.blocks:
            pages = (block.page_number,) if block.page_number is not None else ()
            key = (block.heading_path, pages)
            if groups and groups[-1][0:2] == key:
                groups[-1][2].append(block)
            else:
                groups.append((block.heading_path, pages, [block]))
        return groups

    def _payloads(self, blocks: list[ParsedBlock]) -> list[_Payload]:
        payloads: list[_Payload] = []
        current: _Payload | None = None
        pieces = (
            piece for block in blocks for piece in self._block_pieces(block)
        )
        for piece in pieces:
            if current is None:
                current = _Payload(
                    piece.text, piece.block_indices, piece.block_kinds, piece.warnings
                )
                continue
            candidate = f"{current.text}\n\n{piece.text}"
            contains_structure = bool(
                _STRUCTURAL_KINDS.intersection(current.block_kinds)
                or _STRUCTURAL_KINDS.intersection(piece.block_kinds)
            )
            payload_limit = (
                self.settings.chunk_max_tokens
                if contains_structure
                else self.settings.chunk_max_tokens
                - self.settings.chunk_overlap_tokens
            )
            if self.tokenizer.count(candidate) <= payload_limit:
                current = _Payload(
                    candidate,
                    _merge_values(current.block_indices, piece.block_indices),
                    _merge_values(current.block_kinds, piece.block_kinds),
                    _merge_values(current.warnings, piece.warnings),
                )
            else:
                payloads.append(current)
                if len(payloads) >= self.settings.chunk_max_chunks:
                    raise OversizedDocumentError("emitted chunk")
                current = _Payload(
                    piece.text, piece.block_indices, piece.block_kinds, piece.warnings
                )
        if current is not None:
            payloads.append(current)
            if len(payloads) > self.settings.chunk_max_chunks:
                raise OversizedDocumentError("emitted chunk")
        return payloads

    def chunk(self, document: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        for heading_path, page_numbers, blocks in self._group_blocks(document):
            payloads = self._payloads(blocks)
            previous: _Payload | None = None
            for payload in payloads:
                text = payload.text
                indices = payload.block_indices
                kinds = payload.block_kinds
                warnings = payload.warnings
                if previous is not None and self.settings.chunk_overlap_tokens:
                    crosses_structural_boundary = bool(
                        _STRUCTURAL_KINDS.intersection(previous.block_kinds)
                        or _STRUCTURAL_KINDS.intersection(payload.block_kinds)
                    )
                    if crosses_structural_boundary:
                        warnings = _merge_values(
                            warnings, ("overlap_omitted_for_structural_boundary",)
                        )
                    else:
                        available = (
                            self.settings.chunk_max_tokens - self.tokenizer.count(text)
                        )
                        overlap_count = min(
                            self.settings.chunk_overlap_tokens,
                            max(0, available),
                            self.tokenizer.count(previous.text),
                        )
                        overlap = _tail_tokens(
                            previous.text, overlap_count, self.tokenizer
                        )
                        if overlap:
                            text = f"{overlap}\n\n{text}"
                            indices = _merge_values(previous.block_indices, indices)
                            kinds = _merge_values(previous.block_kinds, kinds)
                        if overlap_count < self.settings.chunk_overlap_tokens:
                            warnings = _merge_values(
                                warnings, ("overlap_reduced_to_fit",)
                            )

                ordinal = len(chunks)
                if ordinal >= self.settings.chunk_max_chunks:
                    raise OversizedDocumentError("emitted chunk")
                identifier_payload = {
                    "schema": 1,
                    "document_id": str(document.document_id),
                    "source_version": document.source_version,
                    "ordinal": ordinal,
                    "text": text,
                    "heading_path": heading_path,
                    "page_numbers": page_numbers,
                    "block_indices": indices,
                }
                chunk_id = hashlib.sha256(
                    json.dumps(
                        identifier_payload,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest()
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        document_id=document.document_id,
                        ordinal=ordinal,
                        text=text,
                        token_count=self.tokenizer.count(text),
                        heading_path=heading_path,
                        page_numbers=page_numbers,
                        block_indices=indices,
                        block_kinds=kinds,
                        extraction_sources=tuple(dict.fromkeys(document.blocks[i].extraction_source for i in indices)),
                        warnings=warnings,
                    )
                )
                previous = payload
        return chunks
