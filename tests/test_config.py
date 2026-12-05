import pytest
from pydantic import ValidationError

from rag.config import Settings


REQUIRED_DATABASE_SETTINGS = {
    "postgres_host": "db.internal",
    "postgres_database": "rag",
    "postgres_user": "rag_user",
    "postgres_password": "p%40:ss/word",
}


def test_settings_read_prefixed_environment(monkeypatch) -> None:
    monkeypatch.setenv("RAG_ENVIRONMENT", "test")
    monkeypatch.setenv("RAG_QDRANT_URL", "http://qdrant.test:6333")
    monkeypatch.setenv("RAG_MOCK_KB_BASE_URL", "https://mock-kb.test")

    settings = Settings(_env_file=None)

    assert settings.environment == "test"
    assert settings.qdrant_url == "http://qdrant.test:6333"


def test_database_url_safely_encodes_special_characters() -> None:
    settings = Settings(_env_file=None, **REQUIRED_DATABASE_SETTINGS)

    assert settings.database_url.password == "p%40:ss/word"
    assert (
        settings.database_url.render_as_string(hide_password=False)
        == "postgresql+psycopg://rag_user:p%2540%3Ass%2Fword@db.internal:5432/rag"
    )


def test_blank_qdrant_api_key_is_normalized_to_none() -> None:
    settings = Settings(
        _env_file=None, qdrant_api_key="   ", **REQUIRED_DATABASE_SETTINGS
    )

    assert settings.qdrant_api_key is None


def test_database_configuration_is_required(monkeypatch) -> None:
    for name in (
        "RAG_POSTGRES_HOST",
        "RAG_POSTGRES_DATABASE",
        "RAG_POSTGRES_USER",
        "RAG_POSTGRES_PASSWORD",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_mock_kb_and_identity_secrets_are_required(monkeypatch) -> None:
    for name in (
        "RAG_MOCK_KB_BASE_URL",
        "RAG_MOCK_KB_SERVICE_TOKEN",
        "RAG_IDENTITY_JWT_SECRET",
        "RAG_IDENTITY_JWT_ISSUER",
        "RAG_IDENTITY_JWT_AUDIENCE",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_mock_kb_http_requires_explicit_development_opt_in() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            environment="production",
            mock_kb_base_url="http://mock-kb.internal",
            mock_kb_allow_insecure_http=True,
            **REQUIRED_DATABASE_SETTINGS,
        )


def test_weak_service_token_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            mock_kb_service_token="too-short",
            **REQUIRED_DATABASE_SETTINGS,
        )


@pytest.mark.parametrize("timeout", [0, -1])
def test_invalid_qdrant_timeout_is_rejected(timeout: float) -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            qdrant_timeout_seconds=timeout,
            **REQUIRED_DATABASE_SETTINGS,
        )


def test_openrouter_requires_https() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            embedding_provider="openrouter",
            openrouter_base_url="http://openrouter.test/api/v1/",
            **REQUIRED_DATABASE_SETTINGS,
        )


def test_ingestion_reliability_defaults_are_bounded() -> None:
    settings = Settings(_env_file=None, **REQUIRED_DATABASE_SETTINGS)

    assert settings.parsing_pdf_memory_limit_bytes == 1024 * 1024 * 1024
    assert settings.embedding_rate_limit_max_retries == 0
    assert settings.embedding_rate_limit_max_cumulative_wait_seconds == 120
    assert settings.embedding_min_request_interval_seconds == 0
    assert settings.ingestion_wakeup_poll_seconds <= settings.ingestion_poll_seconds
    assert settings.ingestion_transient_max_retries == 1
    assert settings.mock_kb_webhook_max_body_bytes == 4096


def test_webhook_secret_rotation_accepts_comma_separated_keys(monkeypatch) -> None:
    monkeypatch.setenv(
        "RAG_MOCK_KB_WEBHOOK_SIGNING_SECRETS",
        "a" * 32 + "," + "b" * 32,
    )
    configured = Settings(_env_file=None, **REQUIRED_DATABASE_SETTINGS)
    assert [
        secret.get_secret_value()
        for secret in configured.mock_kb_webhook_signing_secrets
    ] == ["a" * 32, "b" * 32]


def test_rate_limit_backoff_configuration_is_validated() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            embedding_rate_limit_base_delay_seconds=10,
            embedding_rate_limit_max_delay_seconds=5,
            **REQUIRED_DATABASE_SETTINGS,
        )



def test_local_defaults_need_no_external_credentials(monkeypatch):
    monkeypatch.delenv("RAG_OPENROUTER_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert settings.openrouter_api_key is None
    assert settings.embedding_provider == settings.generation_provider == "ollama"
    assert settings.embedding_model == "qwen3-embedding:0.6b"
    assert settings.embedding_dimensions == 1024 and settings.embedding_batch_size == 2
    assert settings.embedding_model_max_input_tokens == 4096
    assert settings.generation_model == "qwen3:4b-instruct-2507-q4_K_M"
    assert settings.generation_max_output_tokens == 512


@pytest.mark.parametrize("values", [
    {"ollama_base_url": "http://user:secret@ollama:11434"},
    {"ollama_base_url": "http://ollama:11434/api"},
    {"embedding_dimensions": 2048},
    {"ollama_num_ctx": 1024, "generation_max_output_tokens": 1000},
    {"generation_require_zdr": True},
])
def test_incompatible_local_configuration_is_rejected(values):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


def test_external_provider_requires_explicit_credentials(monkeypatch):
    monkeypatch.delenv("RAG_OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="API key"):
        Settings(_env_file=None, generation_provider="openrouter")
