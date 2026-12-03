from functools import lru_cache
from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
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

    @model_validator(mode="after")
    def require_secure_mock_kb_transport(self) -> "Settings":
        if self.mock_kb_base_url.scheme == "http" and not (
            self.environment == "development" and self.mock_kb_allow_insecure_http
        ):
            raise ValueError(
                "Mock KB HTTP requires development environment and explicit opt-in"
            )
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


@lru_cache
def get_settings() -> Settings:
    return Settings()

