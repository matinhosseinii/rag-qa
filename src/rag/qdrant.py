from qdrant_client import QdrantClient

from rag.config import Settings, get_settings


def create_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    configured = settings or get_settings()
    return QdrantClient(
        url=configured.qdrant_url,
        api_key=configured.qdrant_api_key,
        timeout=configured.qdrant_timeout_seconds,
    )

