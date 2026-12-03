from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from rag.mock_kb.client import MockKBClient
from rag.mock_kb.models import AttachmentMetadata, DocumentKey

DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


class FixtureClient(Protocol):
    def iter_document_pages(
        self, *, cursor: str | None = None, limit: int = 100
    ) -> AsyncIterator: ...

    async def get_document_content(self, document: DocumentKey) -> str | bytes: ...


@dataclass(frozen=True, slots=True)
class ExportSummary:
    downloaded: int = 0
    skipped_existing: int = 0
    skipped_duplicate: int = 0


async def export_pdf_fixtures(
    client: FixtureClient,
    *,
    output_dir: Path = DEFAULT_FIXTURES_DIR,
    overwrite: bool = False,
    limit: int = 100,
) -> ExportSummary:
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped_existing = 0
    skipped_duplicate = 0
    seen: set[object] = set()

    async for page in client.iter_document_pages(limit=limit):
        for item in page.items:
            if not isinstance(item, AttachmentMetadata):
                continue
            media_type = item.content_type.partition(";")[0].strip().lower()
            if media_type != "application/pdf":
                continue
            if item.id in seen:
                skipped_duplicate += 1
                continue
            seen.add(item.id)

            destination = output_dir / f"{item.id}.pdf"
            if destination.is_symlink():
                raise ValueError(f"Refusing to write through symlink: {destination}")
            if destination.exists() and not overwrite:
                skipped_existing += 1
                continue

            content = await client.get_document_content(
                DocumentKey(type=item.type, id=item.id)
            )
            if not isinstance(content, bytes):
                raise TypeError("Mock KB returned non-binary attachment content")

            mode = "wb" if overwrite else "xb"
            with destination.open(mode) as stream:
                stream.write(content)
            downloaded += 1

    return ExportSummary(
        downloaded=downloaded,
        skipped_existing=skipped_existing,
        skipped_duplicate=skipped_duplicate,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export authorized Mock KB PDF attachments as local benchmark fixtures."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing UUID-named fixtures. Disabled by default.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        choices=range(1, 101),
        metavar="1-100",
        help="Mock KB document enumeration page size.",
    )
    return parser


async def _async_main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    async with MockKBClient() as client:
        summary = await export_pdf_fixtures(
            client,
            overwrite=args.overwrite,
            limit=args.limit,
        )
    print(
        "PDF fixture export complete: "
        f"downloaded={summary.downloaded}, "
        f"skipped_existing={summary.skipped_existing}, "
        f"skipped_duplicate={summary.skipped_duplicate}"
    )
    print(f"Fixture directory: {DEFAULT_FIXTURES_DIR}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_async_main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
