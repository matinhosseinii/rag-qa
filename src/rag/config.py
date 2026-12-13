import json
from functools import lru_cache
from typing import Annotated, Literal

from pathlib import Path
from pydantic import AnyHttpUrl, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_settings.sources import NoDecode
from sqlalchemy import URL


class Settings(BaseSettings):
    parsing_ocr_enabled: bool = False
    parsing_ocr_provider: str = "none"
    parsing_ocr_bina_model_dir: Path | None = Field(default=None, repr=False)
    parsing_ocr_cpu_threads: int = Field(default=1, ge=1, le=8)
    parsing_ocr_languages: tuple[str, ...] = ("fas", "eng")
    parsing_ocr_timeout_seconds: float = Field(default=10, gt=0, le=60)
    parsing_ocr_memory_limit_bytes: int = Field(default=1024 * 1024 * 1024, ge=64 * 1024 * 1024)
    parsing_ocr_max_pages: int = Field(default=5, ge=1, le=100)
    parsing_ocr_max_pixels: int = Field(default=4_000_000, ge=1, le=20_000_000)
    parsing_quality_min_alnum: int = Field(default=16, ge=1)
    parsing_pdf_max_bytes: int = Field(default=25 * 1024 * 1024, ge=1)
    parsing_pdf_max_pages: int = Field(default=500, ge=1)
    parsing_pdf_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    parsing_pdf_memory_limit_bytes: int = Field(
        default=1024 * 1024 * 1024, ge=64 * 1024 * 1024
    )
    parsing_pdf_max_serialized_result_bytes: int = Field(
        default=64 * 1024 * 1024, ge=1024
    )
    parsing_extracted_text_max_chars: int = Field(default=5_000_000, ge=1)
    parsing_markdown_max_chars: int = Field(default=5_000_000, ge=1)
    parsing_markdown_max_ast_tokens: int = Field(default=100_000, ge=1)
    parsing_markdown_max_nesting_depth: int = Field(default=32, ge=1, le=256)
    parsing_parsed_max_blocks: int = Field(default=20_000, ge=1)
    parsing_chunk_max_tokens: int = Field(default=512, ge=16)
    parsing_chunk_overlap_tokens: int = Field(default=64, ge=0)
    parsing_chunk_max_chunks: int = Field(default=20_000, ge=1)

    @property
    def parsing(self):
        from rag.parsing.config import ParsingSettings

        return ParsingSettings(
            ocr_enabled=self.parsing_ocr_enabled,
            ocr_provider=self.parsing_ocr_provider,
            ocr_bina_model_dir=self.parsing_ocr_bina_model_dir,
            ocr_cpu_threads=self.parsing_ocr_cpu_threads,
            ocr_languages=self.parsing_ocr_languages,
            ocr_timeout_seconds=self.parsing_ocr_timeout_seconds,
            ocr_memory_limit_bytes=self.parsing_ocr_memory_limit_bytes,
            ocr_max_pages=self.parsing_ocr_max_pages,
            ocr_max_pixels=self.parsing_ocr_max_pixels,
            quality_min_alnum=self.parsing_quality_min_alnum,
            pdf_max_bytes=self.parsing_pdf_max_bytes,
            pdf_max_pages=self.parsing_pdf_max_pages,
            pdf_timeout_seconds=self.parsing_pdf_timeout_seconds,
            pdf_memory_limit_bytes=self.parsing_pdf_memory_limit_bytes,
            pdf_max_serialized_result_bytes=(
                self.parsing_pdf_max_serialized_result_bytes
            ),
            extracted_text_max_chars=self.parsing_extracted_text_max_chars,
            markdown_max_chars=self.parsing_markdown_max_chars,
            markdown_max_ast_tokens=self.parsing_markdown_max_ast_tokens,
            markdown_max_nesting_depth=self.parsing_markdown_max_nesting_depth,
            parsed_max_blocks=self.parsing_parsed_max_blocks,
            chunk_max_tokens=self.parsing_chunk_max_tokens,
            chunk_overlap_tokens=self.parsing_chunk_overlap_tokens,
            chunk_max_chunks=self.parsing_chunk_max_chunks,
        )
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="RAG_",
        extra="ignore",
    )

    app_name: str = "Secure Confluence RAG"
    environment: str = "development"
    log_level: str = "INFO"
    postgres_host: str
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_database: str
    postgres_user: str
    postgres_password: SecretStr
    database_connect_timeout_seconds: int = Field(default=5, ge=1)
    database_echo: bool = False
    database_pool_pre_ping: bool = True
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_timeout_seconds: float = Field(default=5.0, gt=0)
    qdrant_collection: str = Field(default="rag_chunks", pattern=r"^[A-Za-z0-9_-]+$")
    qdrant_upsert_batch_size: int = Field(default=64, ge=1, le=1000)
    embedding_provider: Literal["ollama", "openrouter"] = "ollama"
    embedding_model: str = Field(
        default="qwen3-embedding:0.6b", min_length=1
    )
    embedding_response_model: str | None = None
    embedding_dimensions: int = Field(default=1024, ge=1)
    embedding_distance: Literal["cosine"] = "cosine"
    embedding_model_max_input_tokens: int = Field(default=4096, ge=1)
    embedding_max_input_characters: int = Field(default=16_000, ge=1)
    embedding_max_batch_characters: int = Field(default=64_000, ge=1)
    embedding_max_request_bytes: int = Field(default=262_144, ge=1)
    embedding_max_response_bytes: int = Field(default=8 * 1024 * 1024, ge=1)
    embedding_batch_size: int = Field(default=2, ge=1, le=256)
    embedding_document_prefix: str = ""
    embedding_query_prefix: str = ""
    embedding_connect_timeout_seconds: float = Field(default=5.0, gt=0)
    embedding_read_timeout_seconds: float = Field(default=90.0, gt=0)
    embedding_write_timeout_seconds: float = Field(default=10.0, gt=0)
    embedding_pool_timeout_seconds: float = Field(default=5.0, gt=0)
    embedding_request_deadline_seconds: float = Field(default=120.0, gt=0)
    embedding_rate_limit_max_retries: int = Field(default=0, ge=0, le=20)
    embedding_rate_limit_base_delay_seconds: float = Field(default=1.0, gt=0)
    embedding_rate_limit_max_delay_seconds: float = Field(default=30.0, gt=0)
    embedding_rate_limit_max_cumulative_wait_seconds: float = Field(
        default=120.0, ge=0
    )
    embedding_rate_limit_jitter_ratio: float = Field(default=0.25, ge=0, le=1)
    embedding_min_request_interval_seconds: float = Field(default=0.0, ge=0)
    openrouter_base_url: AnyHttpUrl = "https://openrouter.ai/api/v1/"
    openrouter_api_key: SecretStr | None = Field(default=None, min_length=20)
    ollama_base_url: AnyHttpUrl = "http://ollama:11434"
    ollama_num_ctx: int = Field(default=4096, ge=1024, le=32768)
    ollama_num_thread: int = Field(default=4, ge=1, le=64)
    ollama_keep_alive_seconds: int = Field(default=0, ge=0, le=300)
    generation_temperature: float = Field(default=0.1, ge=0, le=2)
    generation_context_reserve_tokens: int = Field(default=256, ge=128)

    ingestion_document_page_size: int = Field(default=100, ge=1, le=100)
    ingestion_change_page_size: int = Field(default=500, ge=1, le=500)
    ingestion_poll_seconds: float = Field(default=30.0, gt=0)
    ingestion_wakeup_poll_seconds: float = Field(default=1.0, gt=0, le=30)
    ingestion_transient_max_retries: int = Field(default=1, ge=0, le=20)
    ingestion_retry_base_seconds: float = Field(default=1.0, gt=0)
    ingestion_retry_max_seconds: float = Field(default=30.0, gt=0)
    ingestion_cleanup_obsolete_generations: bool = True
    search_default_mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    search_default_top_k: int = Field(default=5, ge=1, le=20)
    search_max_top_k: int = Field(default=20, ge=1, le=20)
    search_max_query_length: int = Field(default=2000, ge=1, le=2000)
    search_dense_candidates: int = Field(default=50, ge=1, le=200)
    search_sparse_candidates: int = Field(default=50, ge=1, le=200)
    search_rrf_constant: int = Field(default=60, ge=1, le=1000)
    search_deadline_seconds: float = Field(default=150, gt=0, le=600)
    search_permission_batch_size: int = Field(default=100, ge=1, le=100)
    generation_provider: Literal["ollama", "openrouter"] = "ollama"
    generation_model: str = Field(default="qwen3:4b-instruct-2507-q4_K_M", min_length=1)
    generation_response_model: str | None = None
    generation_connect_timeout_seconds: float = Field(default=15, ge=15, le=120)
    generation_read_timeout_seconds: float = Field(default=240, gt=0, le=600)
    generation_write_timeout_seconds: float = Field(default=15, gt=0, le=120)
    generation_pool_timeout_seconds: float = Field(default=5, gt=0, le=120)
    generation_request_deadline_seconds: float = Field(default=270, gt=0, le=600)
    qa_deadline_seconds: float = Field(default=420, gt=0, le=1200)
    qa_final_check_reserve_seconds: float = Field(default=15, gt=0, le=60)
    generation_max_context_chunks: int = Field(default=5, ge=1, le=5)
    generation_max_context_characters: int = Field(default=12000, ge=1, le=12000)
    generation_max_output_tokens: int = Field(default=512, ge=1, le=2000)
    generation_max_response_bytes: int = Field(default=65536, ge=1024, le=262144)
    generation_malformed_max_retries: int = Field(default=1, ge=0, le=1)
    generation_rate_limit_max_retries: int = Field(default=0, ge=0, le=3)
    generation_rate_limit_max_wait_seconds: float = Field(default=5, ge=0, le=30)
    generation_require_zdr: bool = False
    conversation_retention_days: int = Field(default=30, ge=1, le=365)
    mock_kb_base_url: AnyHttpUrl
    mock_kb_service_token: SecretStr = Field(min_length=32)
    mock_kb_allow_insecure_http: bool = False
    mock_kb_connect_timeout_seconds: float = Field(default=5.0, gt=0)
    mock_kb_read_timeout_seconds: float = Field(default=15.0, gt=0)
    mock_kb_write_timeout_seconds: float = Field(default=5.0, gt=0)
    mock_kb_pool_timeout_seconds: float = Field(default=5.0, gt=0)
    mock_kb_request_deadline_seconds: float = Field(default=30.0, gt=0)
    mock_kb_max_json_bytes: int = Field(default=2 * 1024 * 1024, ge=1)
    mock_kb_max_markdown_bytes: int = Field(default=5 * 1024 * 1024, ge=1)
    mock_kb_max_pdf_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    mock_kb_webhook_signing_secrets: Annotated[list[SecretStr], NoDecode] = Field(
        min_length=1
    )
    mock_kb_webhook_max_body_bytes: int = Field(default=4096, ge=128, le=65536)
    mock_kb_webhook_timestamp_skew_seconds: int = Field(default=300, ge=1, le=3600)
    mock_kb_webhook_delivery_retention_seconds: int = Field(
        default=7 * 24 * 60 * 60, ge=300
    )
    mock_kb_webhook_max_delivery_records: int = Field(default=10000, ge=100)
    identity_jwt_secret: SecretStr = Field(min_length=32)
    identity_jwt_issuer: str = Field(min_length=1)
    identity_jwt_audience: str = Field(min_length=1)
    identity_jwt_algorithm: Literal["HS256"] = "HS256"
    identity_jwt_leeway_seconds: int = Field(default=5, ge=0, le=60)
    identity_jwt_max_lifetime_seconds: int = Field(default=60, ge=1, le=60)

    @field_validator("qdrant_api_key", mode="before")
    @classmethod
    def blank_api_key_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("mock_kb_webhook_signing_secrets", mode="before")
    @classmethod
    def parse_webhook_secrets(cls, value: object) -> object:
        # pydantic-settings normally expects JSON for complex values. Accept a
        # comma-separated value as an operator-friendly rotation format too.
        if isinstance(value, str):
            if value.lstrip().startswith("["):
                return json.loads(value)
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @model_validator(mode="after")
    def require_secure_mock_kb_transport(self) -> "Settings":
        if self.qa_final_check_reserve_seconds >= self.qa_deadline_seconds:
            raise ValueError("QA authorization reserve must be below the QA deadline")
        if self.search_default_top_k > self.search_max_top_k:
            raise ValueError("Search default top-K exceeds maximum")
        if self.search_max_top_k > min(self.search_dense_candidates, self.search_sparse_candidates):
            raise ValueError("Search candidate limits must cover maximum top-K")
        if self.mock_kb_base_url.scheme == "http" and not (
            self.environment == "development" and self.mock_kb_allow_insecure_http
        ):
            raise ValueError(
                "Mock KB HTTP requires development environment and explicit opt-in"
            )
        if "openrouter" in (self.embedding_provider, self.generation_provider):
            if self.openrouter_base_url.scheme != "https":
                raise ValueError("OpenRouter requires HTTPS")
            if self.openrouter_api_key is None:
                raise ValueError("Explicit OpenRouter selection requires an API key")
        url = self.ollama_base_url
        if url.username or url.password or url.query or url.fragment or url.path not in (None, "/"):
            raise ValueError("Ollama URL must be an origin without credentials")
        if self.embedding_provider == "ollama" and self.embedding_model == "qwen3-embedding:0.6b" and self.embedding_dimensions != 1024:
            raise ValueError("qwen3-embedding:0.6b requires 1024 dimensions")
        if self.generation_provider == "ollama":
            if self.generation_max_output_tokens + self.generation_context_reserve_tokens >= self.ollama_num_ctx:
                raise ValueError("Generation output and reserve must fit the context window")
            if self.generation_require_zdr:
                raise ValueError("ZDR routing is an OpenRouter-only setting")
        if self.embedding_max_batch_characters < self.embedding_max_input_characters:
            raise ValueError(
                "embedding batch character limit cannot be smaller than input limit"
            )
        if (
            self.embedding_rate_limit_max_delay_seconds
            < self.embedding_rate_limit_base_delay_seconds
        ):
            raise ValueError(
                "embedding rate-limit maximum delay cannot be smaller than base delay"
            )
        if self.ingestion_retry_max_seconds < self.ingestion_retry_base_seconds:
            raise ValueError("ingestion retry maximum cannot be smaller than base")
        if any(len(secret.get_secret_value()) < 32 for secret in self.mock_kb_webhook_signing_secrets):
            raise ValueError("webhook signing secrets must contain at least 32 characters")
        return self

    @property
    def database_url(self) -> URL:
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_database,
        )

    @field_validator("parsing_ocr_bina_model_dir")
    @classmethod
    def validate_bina_model_dir(cls, value: Path | None) -> Path | None:
        if value is not None and not value.is_absolute():
            raise ValueError("Bina model directory must be absolute")
        return value

@lru_cache
def get_settings() -> Settings:
    return Settings()

