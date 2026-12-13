"""Authenticated Mock KB integration boundary with a lazy client export."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag.mock_kb.client import MockKBClient

__all__ = ["MockKBClient"]


def __getattr__(name: str):
    if name == "MockKBClient":
        from rag.mock_kb.client import MockKBClient

        return MockKBClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
