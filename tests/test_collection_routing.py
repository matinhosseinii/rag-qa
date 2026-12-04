from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rag.collection_routing import HYBRID, LEGACY, RoutingError, collection_name, load_route, transition
from rag.lexical import ANALYZER

FINGERPRINT = "f" * 64


def test_names_preserve_full_fingerprint_and_separate_versions():
    assert collection_name("chunks", FINGERPRINT, LEGACY) == f"chunks_{FINGERPRINT}"
    assert collection_name("chunks", FINGERPRINT, HYBRID) == f"chunks_{HYBRID}_{ANALYZER}_{FINGERPRINT}"


@pytest.mark.parametrize("changes", [
    {"phase": "ready"}, {"phase": "unknown"}, {"collection_name": "other"},
    {"embedding_fingerprint": "x" * 64}, {"analyzer_version": "old"},
])
def test_incompatible_routes_fail_closed(changes):
    route = dict(
        phase="maintenance", layout_version=LEGACY, analyzer_version=None,
        collection_name=collection_name("chunks", FINGERPRINT, LEGACY),
        embedding_fingerprint=FINGERPRINT,
    )
    route.update(changes)
    with pytest.raises(RoutingError):
        load_route(Mock(**{"get.return_value": SimpleNamespace(**route)}), "chunks", FINGERPRINT)


def test_stale_transition_does_not_commit():
    session = Mock()
    session.execute.return_value.rowcount = 0
    with pytest.raises(RoutingError):
        transition(session, SimpleNamespace(revision=7), phase="maintenance")
    session.commit.assert_not_called()
