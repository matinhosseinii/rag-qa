"""Probe Qdrant 1.12.6 on a disposable server. See the manual run commands."""

import argparse
import json
import math
from importlib.metadata import version
from time import monotonic, sleep
from uuid import uuid4

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def server_info(url):
    deadline = monotonic() + 30
    with httpx.Client(timeout=5, trust_env=False) as http:
        while True:
            try:
                response = http.get(url.rstrip("/") + "/")
                response.raise_for_status()
                return response.json()
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if monotonic() >= deadline:
                    raise
                sleep(0.5)


def probe(client, *, additive, modifier):
    name = f"rag_sparse_smoke_{uuid4().hex}"
    dense = {"dense": models.VectorParams(size=4, distance=models.Distance.COSINE)}
    sparse = {"lexical": models.SparseVectorParams(modifier=modifier)}
    created = False
    print(f"collection={name} additive={additive} modifier={modifier.value}", flush=True)
    try:
        require(client.create_collection(
            name, vectors_config=dense,
            sparse_vectors_config=None if additive else sparse,
        ), "Collection creation returned false")
        created = True
        texts = ["راهنمای HTTP_429", "تنظیمات شبکه", "خطای اتصال"]
        vectors = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]]
        result = client.upsert(name, points=[
            models.PointStruct(id=i, vector={"dense": vector}, payload={
                "document_type": "page", "document_id": str(uuid4()),
                "generation_id": str(uuid4()), "text": text, "sparse_pending": True,
            })
            for i, (vector, text) in enumerate(zip(vectors, texts, strict=True), 1)
        ], wait=True)
        print("dense upsert:", result.model_dump_json())
        require(result.status == models.UpdateStatus.COMPLETED, "Dense upsert incomplete")

        def snapshot():
            return {p.id: (p.vector["dense"], p.payload) for p in client.retrieve(
                name, ids=[1, 2, 3], with_vectors=["dense"], with_payload=True,
            )}

        before = snapshot()
        require(set(before) == {1, 2, 3}, "Missing baseline points")
        if additive:
            require(not client.get_collection(name).config.params.sparse_vectors,
                    "Baseline is not dense-only")
            try:
                updated = client.update_collection(name, sparse_vectors_config=sparse)
            except UnexpectedResponse as exc:
                if exc.status_code not in {400, 422}:
                    raise
                print(f"Add-field rejected: HTTP {exc.status_code} {exc.content!r}")
                return False
            print(f"Add-field acknowledgment: {updated!r}")
            require(updated, "Add-field request returned false")

        fields = client.get_collection(name).config.params.sparse_vectors or {}
        print("Effective sparse configuration:", fields)
        require("lexical" in fields and fields["lexical"].modifier == modifier,
                "Requested sparse field or modifier absent from server configuration")
        require(snapshot() == before, "Schema update changed dense values or payloads")

        result = client.update_vectors(name, points=[
            models.PointVectors(id=i, vector={"lexical": models.SparseVector(
                indices=[101 if i == 1 else 202], values=[1.0],
            )})
            for i in (1, 2, 3)
        ], wait=True)
        print("Sparse-only update:", result.model_dump_json())
        require(result.status == models.UpdateStatus.COMPLETED, "Sparse update incomplete")
        require(snapshot() == before, "Sparse update changed point IDs, dense values or payloads")
        require(client.count(name, exact=True).count == 3, "Point count changed")

        hits = client.query_points(
            name, using="lexical", query=models.SparseVector(
                indices=[101, 202], values=[1.0, 1.0],
            ), limit=3,
        ).points
        scores = {hit.id: hit.score for hit in hits}
        print("Sparse hits:", scores)
        require(len(hits) == 3 and set(scores) == {1, 2, 3}, "Unexpected sparse hits")
        require(math.isclose(scores[2], scores[3], rel_tol=1e-6), "Common term scores differ")
        if modifier == models.Modifier.IDF:
            require(scores[1] > scores[2] > 0, "IDF did not favor the rare term")
        else:
            require(all(math.isclose(score, 1.0, rel_tol=1e-6) for score in scores.values()),
                    "Unweighted control did not tie")

        hits = client.query_points(name, using="dense", query=vectors[0], limit=1).points
        print("Dense top hit:", [(hit.id, hit.score) for hit in hits])
        require(len(hits) == 1 and hits[0].id == 1, "Unexpected dense top hit")
        return True
    finally:
        if created:
            require(client.delete_collection(name), f"Cleanup returned false for {name}")
            print(f"Deleted {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="URL of the disposable Qdrant server")
    args = parser.parse_args()
    require(version("qdrant-client") == "1.12.1", "Expected qdrant-client 1.12.1")
    server = server_info(args.url)
    print("Server:", json.dumps(server))
    require(server.get("version") == "1.12.6", "Expected Qdrant server 1.12.6")
    client = QdrantClient(url=args.url, timeout=10, trust_env=False)
    try:
        results = {}
        for label, additive, modifier in (
            ("control", False, models.Modifier.NONE),
            ("additive_idf", True, models.Modifier.IDF),
            ("sibling_idf", False, models.Modifier.IDF),
        ):
            try:
                passed = probe(client, additive=additive, modifier=modifier)
                results[label] = "pass" if passed else "add-field rejected"
            except Exception as exc:
                print(f"{label} failed: {type(exc).__name__}: {exc}")
                results[label] = "error"
        print("RESULT", json.dumps(results))
        if any(result == "error" for result in results.values()):
            raise SystemExit(1)
    finally:
        client.close()


if __name__ == "__main__":
    main()
