from collections.abc import Iterator

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from rag.config import Settings, get_settings


class Base(DeclarativeBase):
    """Base class reserved for future persistence models."""


def create_database_engine(settings: Settings | None = None) -> Engine:
    configured = settings or get_settings()
    return create_engine(
        configured.database_url,
        echo=configured.database_echo,
        pool_pre_ping=configured.database_pool_pre_ping,
        connect_args={
            "connect_timeout": configured.database_connect_timeout_seconds,
            "options": (
                "-c statement_timeout="
                f"{configured.database_connect_timeout_seconds * 1000}"
            ),
        },
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


engine = create_database_engine()
SessionLocal = create_session_factory(engine)


def get_db_session() -> Iterator[Session]:
    with SessionLocal() as session:
        yield session

