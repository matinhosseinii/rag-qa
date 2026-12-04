from datetime import UTC, datetime

from sqlalchemy import update
from sqlalchemy.orm import Session

from rag.index_models import CollectionRoute
from rag.lexical import ANALYZER

LEGACY = "dense_v1"
HYBRID = "hybrid_v1"


class RoutingError(Exception):
    pass


def collection_name(base: str, fingerprint: str, layout: str) -> str:
    if layout == LEGACY:
        return f"{base}_{fingerprint}"
    if layout == HYBRID:
        return f"{base}_{HYBRID}_{ANALYZER}_{fingerprint}"
    raise RoutingError("Unknown vector layout")


def load_route(session: Session, base: str, fingerprint: str) -> CollectionRoute:
    route = session.get(CollectionRoute, 1)
    if route is None:
        raise RoutingError("Collection routing has not been initialized")
    expected = collection_name(base, fingerprint, route.layout_version)
    if (
        route.embedding_fingerprint != fingerprint
        or route.collection_name != expected
        or route.analyzer_version != (ANALYZER if route.layout_version == HYBRID else None)
        or route.phase not in {"maintenance", "reconciling", "ready"}
        or (route.layout_version == LEGACY and route.phase != "maintenance")
        or (route.phase == "ready" and route.ready_at is None)
    ):
        raise RoutingError("Collection routing is incompatible")
    return route


def transition(session: Session, route: CollectionRoute, **values) -> None:
    result = session.execute(
        update(CollectionRoute)
        .where(CollectionRoute.id == 1, CollectionRoute.revision == route.revision)
        .values(revision=route.revision + 1, updated_at=datetime.now(UTC), **values)
    )
    if result.rowcount != 1:
        raise RoutingError("Collection routing changed during operation")
    session.commit()
