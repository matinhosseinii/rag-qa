from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from qdrant_client import models

from rag.config import Settings
from rag.qdrant import VersionedQdrantIndex, create_qdrant_client


def test_qdrant_client_uses_configured_connection_values() -> None:
    settings = Settings(
        _env_file=None,
        postgres_host="db",
        postgres_database="rag",
        postgres_user="rag",
        postgres_password="secret",
        qdrant_url="http://vectors.internal:6333",
        qdrant_api_key="api-secret",
        qdrant_timeout_seconds=2.5,
    )
    client = Mock()

    with patch("rag.qdrant.QdrantClient", return_value=client) as client_class:
        assert create_qdrant_client(settings) is client

    client_class.assert_called_once_with(
        url="http://vectors.internal:6333",
        api_key="api-secret",
        timeout=2.5,
    )


@pytest.mark.anyio
async def test_collection_initialization_uses_named_dense_vector_api() -> None:
    settings = Settings(
        _env_file=None,
        postgres_host="db",
        postgres_database="rag",
        postgres_user="rag",
        postgres_password="secret",
        embedding_dimensions=2048,
    )
    client = Mock()
    client.collection_exists.return_value = False
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors={
                    VersionedQdrantIndex.DENSE_VECTOR: SimpleNamespace(
                        size=2048,
                        distance=models.Distance.COSINE,
                    )
                }
            )
        )
    )
    index = VersionedQdrantIndex(client, settings)

    await index.ensure_collection("f" * 64)

    expected_collection = settings.qdrant_collection + "_" + "f" * 64
    client.collection_exists.assert_called_once_with(expected_collection)
    create_call = client.create_collection.call_args.kwargs
    assert create_call["collection_name"] == expected_collection
    dense = create_call["vectors_config"][VersionedQdrantIndex.DENSE_VECTOR]
    assert dense.size == 2048
    assert dense.distance == models.Distance.COSINE
    assert client.create_payload_index.call_count == 4
