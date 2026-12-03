import os

import pytest
from sqlalchemy import create_engine, text

from rag.config import Settings
from rag.db import create_database_engine, create_session_factory


DATABASE_SETTINGS = {
    "postgres_host": "db.internal",
    "postgres_database": "rag",
    "postgres_user": "rag_user",
    "postgres_password": "secret",
}


def test_create_database_engine_uses_configured_postgres_url() -> None:
    engine = create_database_engine(Settings(_env_file=None, **DATABASE_SETTINGS))
    try:
        assert engine.url.drivername == "postgresql+psycopg"
        assert engine.url.host == "db.internal"
        assert engine.url.database == "rag"
        assert engine.url.username == "rag_user"
        assert engine.url.password == "secret"
    finally:
        engine.dispose()


def test_database_session_can_execute_query() -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    session_factory = create_session_factory(engine)

    with session_factory() as session:
        assert session.scalar(text("SELECT 1")) == 1


def test_configured_postgres_database_connectivity() -> None:
    database_url = os.getenv("RAG_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("RAG_TEST_DATABASE_URL is not configured")

    engine = create_engine(database_url, connect_args={"connect_timeout": 5})
    try:
        with engine.connect() as connection:
            assert connection.scalar(text("SELECT 1")) == 1
    finally:
        engine.dispose()

