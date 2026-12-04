from uuid import UUID
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rag.config import Settings
from rag.qdrant import QdrantIndexError, VersionedQdrantIndex, deterministic_point_id


def test_point_ids_are_deterministic_and_generation_scoped() -> None:
    generation = UUID("11111111-1111-1111-1111-111111111111")
    other = UUID("22222222-2222-2222-2222-222222222222")
    assert deterministic_point_id(generation, "a" * 64) == deterministic_point_id(generation, "a" * 64)
    assert deterministic_point_id(generation, "a" * 64) != deterministic_point_id(other, "a" * 64)
    assert deterministic_point_id(generation, "a" * 64) != deterministic_point_id(generation, "b" * 64)


@pytest.mark.anyio
async def test_verification_rejects_missing_or_unexpected_point_identity() -> None:
    generation = UUID("11111111-1111-1111-1111-111111111111")
    expected_chunk = "a" * 64
    client = Mock()
    client.count.return_value = SimpleNamespace(count=1)
    client.scroll.return_value = ([SimpleNamespace(
        id=deterministic_point_id(generation, "b" * 64),
        payload={"generation_id": str(generation), "embedding_fingerprint": "f" * 64, "chunk_id": "b" * 64},
    )], None)
    configured = Settings(_env_file=None, postgres_host="db", postgres_database="rag", postgres_user="rag", postgres_password="secret")
    index = VersionedQdrantIndex(client, configured)
    index.collection_name = configured.qdrant_collection + "_" + "f" * 64
    with pytest.raises(QdrantIndexError, match="verification"):
        await index.verify_generation(generation, [expected_chunk], "f" * 64)


@pytest.mark.anyio
async def test_verification_rejects_matching_count_with_mismatched_payload() -> None:
    generation = UUID("11111111-1111-1111-1111-111111111111")
    chunk = "a" * 64
    client = Mock()
    client.count.return_value = SimpleNamespace(count=1)
    client.scroll.return_value = ([SimpleNamespace(
        id=deterministic_point_id(generation, chunk),
        payload={"generation_id": str(generation), "embedding_fingerprint": "wrong", "chunk_id": chunk},
    )], None)
    configured = Settings(_env_file=None, postgres_host="db", postgres_database="rag", postgres_user="rag", postgres_password="secret")
    index = VersionedQdrantIndex(client, configured)
    index.collection_name = configured.qdrant_collection + "_" + "f" * 64
    with pytest.raises(QdrantIndexError, match="payload"):
        await index.verify_generation(generation, [chunk], "f" * 64)
