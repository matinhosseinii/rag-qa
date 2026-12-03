from __future__ import annotations

import hashlib
from typing import Any
from uuid import UUID

from markdown_it import MarkdownIt

from rag.parsing.config import ParsingSettings
from rag.parsing.exceptions import (
    EmptyDocumentError,
    MalformedDocumentError,
    OversizedDocumentError,
)
from rag.parsing.models import ParsedBlock, ParsedDocument


def _inline_text(token: Any) -> str:
    if not token.children:
        return str(token.content).strip()
    parts: list[str] = []
    for child in token.children:
        if child.type in {"text", "code_inline", "html_inline"}:
            parts.append(str(child.content))
        elif child.type in {"softbreak", "hardbreak"}:
            parts.append("\n")
        elif child.type == "image":
            parts.append(str(child.content))
    return "".join(parts).strip()


def _source_slice(lines: list[str], token: Any, fallback: str = "") -> str:
    if token.map and len(token.map) == 2:
        return "".join(lines[token.map[0] : token.map[1]])
    return fallback


def _container_end(tokens: list[Any], start: int) -> int:
    opening = tokens[start].type
    closing = opening.removesuffix("_open") + "_close"
    depth = 0
    for index in range(start, len(tokens)):
        if tokens[index].type == opening:
            depth += 1
        elif tokens[index].type == closing:
            depth -= 1
            if depth == 0:
                return index
    raise MalformedDocumentError("Markdown AST contains an unclosed container")


class MarkdownParser:
    """Parse untrusted Markdown into retrieval-safe structural blocks."""

    def __init__(self, settings: ParsingSettings) -> None:
        self.settings = settings
        self._parser = MarkdownIt(
            "commonmark",
            {
                "html": False,
                "linkify": False,
                "typographer": False,
            },
        ).enable("table")

    def parse(
        self,
        document_id: UUID,
        content: str,
        *,
        source_version: str | None = None,
    ) -> ParsedDocument:
        if len(content) > self.settings.markdown_max_chars:
            raise OversizedDocumentError("Markdown character")
        if not content.strip():
            raise EmptyDocumentError()
        try:
            tokens = self._parser.parse(content)
        except Exception as exc:
            raise MalformedDocumentError("Markdown could not be parsed") from exc
        if len(tokens) > self.settings.markdown_max_ast_tokens:
            raise OversizedDocumentError("Markdown AST token")
        if max((int(token.level) for token in tokens), default=0) > (
            self.settings.markdown_max_nesting_depth
        ):
            raise OversizedDocumentError("Markdown nesting depth")

        lines = content.splitlines(keepends=True)
        headings: list[tuple[int, str]] = []
        blocks: list[ParsedBlock] = []

        def append_block(block: ParsedBlock) -> None:
            if len(blocks) >= self.settings.parsed_max_blocks:
                raise OversizedDocumentError("parsed block")
            blocks.append(block)

        index = 0
        while index < len(tokens):
            token = tokens[index]
            if token.type == "heading_open":
                level = int(str(token.tag).removeprefix("h"))
                inline = tokens[index + 1] if index + 1 < len(tokens) else token
                title = _inline_text(inline)
                if not title:
                    raise MalformedDocumentError("Markdown headings must not be empty")
                headings = [item for item in headings if item[0] < level]
                headings.append((level, title))
                raw = _source_slice(lines, token, title)
                append_block(
                    ParsedBlock(
                        index=len(blocks),
                        kind="heading",
                        text=title,
                        raw_text=raw,
                        heading_path=tuple(value for _, value in headings),
                    )
                )
                index += 3
                continue

            if token.type in {"bullet_list_open", "ordered_list_open", "table_open"}:
                end = _container_end(tokens, index)
                raw = _source_slice(lines, token)
                if not raw:
                    raw = "\n".join(
                        _inline_text(item)
                        for item in tokens[index : end + 1]
                        if item.type == "inline"
                    ).strip()
                if raw:
                    append_block(
                        ParsedBlock(
                            index=len(blocks),
                            kind="table" if token.type == "table_open" else "list",
                            text=raw,
                            raw_text=raw,
                            heading_path=tuple(value for _, value in headings),
                        )
                    )
                index = end + 1
                continue

            if token.type in {"fence", "code_block"}:
                raw = _source_slice(lines, token, str(token.content))
                if raw:
                    append_block(
                        ParsedBlock(
                            index=len(blocks),
                            kind="code",
                            text=raw,
                            raw_text=raw,
                            heading_path=tuple(value for _, value in headings),
                            language=str(token.info).strip() or None,
                        )
                    )
                index += 1
                continue

            if token.type == "paragraph_open":
                inline = tokens[index + 1] if index + 1 < len(tokens) else token
                text = _inline_text(inline)
                if text:
                    raw = _source_slice(lines, token, str(inline.content))
                    append_block(
                        ParsedBlock(
                            index=len(blocks),
                            kind="paragraph",
                            text=text,
                            raw_text=raw or text,
                            heading_path=tuple(value for _, value in headings),
                        )
                    )
                index += 3
                continue
            index += 1

        if not blocks:
            raise EmptyDocumentError()
        return ParsedDocument(
            document_id=document_id,
            media_type="text/markdown",
            content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            blocks=tuple(blocks),
            source_version=source_version,
        )
