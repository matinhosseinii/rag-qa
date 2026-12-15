"""Explicit smoke check of provisioned local models; never pulls artifacts."""
import asyncio
import json

import httpx

from rag.config import Settings, get_settings
from rag.embedding import create_embedding_provider
from rag.generation import create_generation_provider

EXPECTED_OLLAMA_VERSION = "0.40.22"


async def verify(settings: Settings) -> dict:
    if settings.embedding_provider != "ollama" or settings.generation_provider != "ollama":
        raise ValueError("Select Ollama explicitly for both providers before verification")
    async with httpx.AsyncClient(base_url=str(settings.ollama_base_url), timeout=10,
                                 follow_redirects=False, trust_env=False) as client:
        version = await client.get("/api/version")
        version.raise_for_status()
        runtime_version = version.json()["version"]
        if runtime_version != EXPECTED_OLLAMA_VERSION:
            raise ValueError(f"Expected pinned Ollama {EXPECTED_OLLAMA_VERSION} runtime")
        tags = await client.get("/api/tags")
        tags.raise_for_status()
        artifacts = {item["name"]: item["digest"] for item in tags.json()["models"]}
        if not {settings.embedding_model, settings.generation_model} <= artifacts.keys():
            raise ValueError("Provision the configured models before running verification")
    embeddings = create_embedding_provider(settings)
    try:
        vectors = await embeddings.embed_documents(["کد خطا HTTP_429 است.", "راهنمای شبکه"])
        query = await embeddings.embed_query("کد خطا چیست؟")
        assert len(vectors) == 2 and len(query) == settings.embedding_dimensions
    finally:
        await embeddings.aclose()
    async with create_generation_provider(settings) as generation:
        output = await generation.generate("کد خطا چیست؟", [{"id": "E1", "text": "کد خطا HTTP_429 است."}])
    if any(set(statement.evidence_ids) != {"E1"} for statement in output.statements):
        raise ValueError("Model produced invalid evidence references")
    if output.status == "insufficient_evidence" and output.statements:
        raise ValueError("Model produced claims while abstaining")
    if output.status != "insufficient_evidence" and not output.statements:
        raise ValueError("Model omitted required claims")
    grounding_probe = (output.status in {"answered", "partial"} and
                       "HTTP_429" in " ".join(statement.text for statement in output.statements))
    return {"status": "ok", "runtime": runtime_version, "dimensions": len(query),
            "embedding_fingerprint": embeddings.identity.fingerprint,
            "models": {name: artifacts[name] for name in (settings.embedding_model, settings.generation_model)},
            "answer_status": output.status, "grounding_probe": grounding_probe}


def main():
    try:
        result = asyncio.run(verify(get_settings()))
    except Exception as error:
        # No raw provider exception or response is printed.
        raise SystemExit(f"Local inference verification failed: {type(error).__name__}") from None
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
