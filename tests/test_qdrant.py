from unittest.mock import Mock, patch

from rag.config import Settings
from rag.qdrant import create_qdrant_client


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
