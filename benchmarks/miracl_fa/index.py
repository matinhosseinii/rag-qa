"""Persistent benchmark index lifecycle. No application DB or ingestion imports."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import importlib.metadata
import math
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

from qdrant_client import QdrantClient, models

from benchmarks.miracl_fa.data import DEFAULT, dumps, sha, validate, validate_active
from rag.lexical import ANALYZER, encode

LABEL = 'Reduced-corpus experimental MIRACL scores — not official MIRACL scores.'
COLLECTION = 'benchmark_miracl_fa_passages_v2'
CONTROL = 'benchmark_miracl_fa_control_v2'
OWNER = 'miracl-fa-benchmark-v2'
QDRANT_URL = 'http://miracl-qdrant:6333'
OLLAMA_URL = 'http://miracl-ollama:11434'
SCHEMA = 2


def log(message):
    """Benchmark metadata only; flush stdout for attached and Docker log readers."""
    print(message, flush=True)


class IndexError(ValueError):
    """Missing, partial, foreign, corrupt, or incompatible benchmark index."""


def embedding_settings(args):
    from rag.config import Settings
    if args.ollama_url != OLLAMA_URL:
        raise ValueError('Only the dedicated benchmark Ollama network alias is allowed')
    if args.dimensions < 1 or args.max_input_characters < 1 or args.max_input_tokens < 1:
        raise ValueError('Embedding dimensions and limits must be positive')
    # Avoid all BaseSettings environment and .env loading.
    return Settings.model_construct(embedding_provider='ollama', embedding_model=args.model,
        embedding_response_model=args.model, embedding_dimensions=args.dimensions,
        embedding_document_prefix=args.document_prefix, embedding_query_prefix=args.query_prefix,
        embedding_max_input_characters=args.max_input_characters,
        embedding_model_max_input_tokens=args.max_input_tokens,
        ollama_base_url=OLLAMA_URL)


def new_client():
    # No arbitrary endpoint, local production port, API key, or env configuration.
    return QdrantClient(url=QDRANT_URL, timeout=30, trust_env=False)


async def model_digest(settings):
    import httpx
    async with httpx.AsyncClient(base_url=OLLAMA_URL, trust_env=False, follow_redirects=False, timeout=15) as client:
        response = await client.get('/api/tags')
        response.raise_for_status()
        name = settings.embedding_model
        matches = [m for m in response.json()['models'] if m.get('name') in (name, name + ':latest')]
        if len(matches) != 1 or not isinstance(matches[0].get('digest'), str) or not matches[0]['digest']:
            raise IndexError('Configured Ollama model is missing or ambiguous; provision it separately')
        return matches[0]['digest']


async def model_version():
    import httpx
    async with httpx.AsyncClient(base_url=OLLAMA_URL, trust_env=False, follow_redirects=False, timeout=15) as client:
        response = await client.get('/api/version')
        response.raise_for_status()
        version = response.json().get('version')
        if not isinstance(version, str) or not version:
            raise IndexError('Ollama runtime version is unavailable')
        return version


async def verify_model(settings, expected):
    if (await model_digest(settings) != expected['ollama_model_digest']
            or await model_version() != expected['software']['ollama_server']):
        raise IndexError('Ollama model or runtime changed during the command')


def identity(root, settings, digest, server_version, *, ollama_version):
    from rag.embedding import embedding_identity
    log('Dataset validation started')
    queries, corpus, qrels, manifest = validate(root)
    log(f'Dataset validation completed: queries={len(queries)} passages={len(corpus)}')
    repo = Path(__file__).resolve().parents[2]
    result = {'owner': OWNER, 'schema_version': SCHEMA,
        'dataset_manifest_sha256': sha(root / 'manifest.json'), 'dataset_version': manifest['version'],
        'corpus_sha256': sha(root / 'corpus.jsonl'), 'passages': len(corpus), 'queries': len(queries),
        'embedding': asdict(embedding_identity(settings)), 'ollama_model_digest': digest,
        'sparse_analyzer': ANALYZER, 'sparse_source_sha256': sha(repo / 'src/rag/lexical.py'),
        'embedding_source_sha256': sha(repo / 'src/rag/embedding.py'),
        'index_recipe': 'original title + newline + text; original passage boundaries; dense cosine + sparse IDF; sorted-docid integer point IDs',
        'vector_schema': {'dense': {'size': settings.embedding_dimensions, 'distance': 'Cosine'},
                          'lexical': {'modifier': 'idf'}},
        'software': {'python': '.'.join(map(str, sys.version_info[:2])),
                     'qdrant_server': server_version,
                     'ollama_server': ollama_version,
                     **{p: importlib.metadata.version(p) for p in ('qdrant-client', 'numpy', 'httpx', 'pydantic', 'pydantic-settings')}}}
    return result, (queries, corpus, qrels, manifest)


def fingerprint(value):
    return hashlib.sha256(dumps(value).encode()).hexdigest()


def passage_hash(passage):
    return fingerprint(passage)


@contextmanager
def index_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'index.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise IndexError('Another benchmark lifecycle/evaluation command holds the index lock') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def marker(client):
    names = {c.name for c in client.get_collections().collections}
    if names - {COLLECTION, CONTROL}:
        raise IndexError('Foreign collections present; refusing this Qdrant instance')
    if CONTROL not in names:
        if COLLECTION in names:
            raise IndexError('Passage collection lacks benchmark ownership metadata')
        return None
    records = client.retrieve(CONTROL, ids=[0], with_payload=True)
    if not records:
        if COLLECTION in names or client.count(CONTROL, exact=True).count:
            raise IndexError('Invalid benchmark ownership metadata')
        return None  # Interrupted before writing first marker; explicit rebuild can recover.
    result = records[0].payload
    if result.get('owner') != OWNER or client.count(CONTROL, exact=True).count != 1:
        raise IndexError('Foreign benchmark owner or invalid control collection')
    return result


def save_marker(client, value):
    client.upsert(CONTROL, points=[models.PointStruct(id=0, vector=[1.0], payload=value)], wait=True)


def verify(client, expected, corpus, *, allow_building=False):
    state = marker(client)
    if state is None:
        raise IndexError('No index: run build explicitly')
    if state.get('identity') != expected or state.get('identity_sha256') != fingerprint(expected):
        raise IndexError('Index identity mismatch; explicit rebuild required')
    if state.get('status') != ('building' if allow_building else 'complete'):
        raise IndexError('Partial/failed index; explicit rebuild required')
    if not client.collection_exists(COLLECTION):
        raise IndexError('Passage collection missing')
    info = client.get_collection(COLLECTION)
    vectors = info.config.params.vectors
    sparse = info.config.params.sparse_vectors
    if (not isinstance(vectors, dict) or set(vectors) != {'dense'}
            or vectors['dense'].size != expected['embedding']['dimensions']
            or vectors['dense'].distance != models.Distance.COSINE
            or not sparse or set(sparse) != {'lexical'} or sparse['lexical'].modifier != models.Modifier.IDF):
        raise IndexError('Actual Qdrant schema differs from the recorded identity')
    if str(info.status).lower().split('.')[-1] == 'red':
        raise IndexError('Qdrant collection is unhealthy')
    if client.count(COLLECTION, exact=True).count != len(corpus):
        raise IndexError('Partial indexing: passage count mismatch')
    expected_ids = {i: (did, passage_hash(p)) for i, (did, p) in enumerate(sorted(corpus.items()))}
    seen = set()
    offset = None
    while True:
        rows, offset = client.scroll(COLLECTION, limit=32, offset=offset, with_payload=True, with_vectors=True)
        for row in rows:
            payload = row.payload or {}
            vector = row.vector or {}
            dense = vector.get('dense', [])
            if (row.id in seen or row.id not in expected_ids
                    or (payload.get('docid'), payload.get('passage_sha256')) != expected_ids[row.id]
                    or payload.get('build_id') != state.get('build_id')
                    or set(vector) != {'dense', 'lexical'}
                    or len(dense) != expected['embedding']['dimensions']
                    or not any(dense) or not all(math.isfinite(v) for v in dense)):
                raise IndexError('Missing, duplicate, malformed or foreign indexed passage')
            seen.add(row.id)
            # Sparse values can be checked against the versioned encoder without
            # contacting the embedding service. Allow float32 server rounding.
            did = expected_ids[row.id][0]
            passage = corpus[did]
            lexical = encode(passage['title'] + '\n' + passage['text'])
            actual = vector['lexical']
            if (actual.indices != lexical.indices or len(actual.values) != len(lexical.values)
                    or not all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7) for a, b in zip(actual.values, lexical.values))):
                raise IndexError('Indexed sparse vector differs from the configured analyzer')
        if offset is None:
            break
    if seen != expected_ids.keys() or (not allow_building and state.get('indexed_passages') != len(corpus)):
        raise IndexError('Partial indexing: coverage/completion mismatch')
    return state


async def build_index(client, expected, corpus, provider, *, rebuild=False, confirmation=None, batch_size=16, finalize_check=None):
    if not 1 <= batch_size <= 32:
        raise ValueError('Upsert batch size must be between 1 and 32')
    state = marker(client)  # Always establish ownership before any deletion.
    exists = client.collection_exists(CONTROL) or client.collection_exists(COLLECTION)
    if rebuild:
        if confirmation != COLLECTION:
            raise IndexError('Rebuild requires --confirm-rebuild with the exact benchmark collection name')
        # Revoke completion before deleting; interruptions always remain incomplete.
        if state:
            save_marker(client, {**state, 'status': 'building'})
        if client.collection_exists(COLLECTION):
            client.delete_collection(COLLECTION)
    elif exists:
        raise IndexError('Index already exists; use reuse, or explicit rebuild')
    if not client.collection_exists(CONTROL):
        client.create_collection(CONTROL, vectors_config=models.VectorParams(size=1, distance=models.Distance.DOT))
    state = {'owner': OWNER, 'status': 'building', 'identity': expected,
             'identity_sha256': fingerprint(expected), 'build_id': str(uuid4()), 'indexed_passages': 0}
    save_marker(client, state)
    started = perf_counter()
    embedded = 0
    log(f'Embedding generation started: total={len(corpus)}; indexing counts only completed Qdrant writes')
    try:
        client.create_collection(COLLECTION,
            vectors_config={'dense': models.VectorParams(size=expected['embedding']['dimensions'], distance=models.Distance.COSINE)},
            sparse_vectors_config={'lexical': models.SparseVectorParams(modifier=models.Modifier.IDF)})
        items = sorted(corpus.items())
        offset = 0
        while offset < len(items):
            points = []
            size = min(batch_size, 10 - offset % 10)
            for i, (did, passage) in enumerate(items[offset:offset + size]):
                text = passage['title'] + '\n' + passage['text']
                # One bounded document request; never cache all embeddings in runner RAM.
                dense = (await provider.embed_documents([text]))[0]
                if len(dense) != expected['embedding']['dimensions'] or not any(dense) or not all(math.isfinite(v) for v in dense):
                    raise IndexError('Invalid document embedding')
                embedded += 1
                points.append(models.PointStruct(id=offset+i, vector={'dense': dense, 'lexical': encode(text)},
                    payload={'docid': did, 'passage_sha256': passage_hash(passage), 'build_id': state['build_id']}))
            result = client.upsert(COLLECTION, points=points, wait=True)
            if result.status != models.UpdateStatus.COMPLETED:
                raise IndexError('Qdrant passage write did not report completed status')
            state['indexed_passages'] += len(points)
            save_marker(client, state)
            offset += len(points)
            if offset % 10 == 0 or offset == len(items):
                elapsed = max(perf_counter() - started, 1e-9)
                speed = offset / elapsed
                log(f'Indexed {offset}/{len(items)} ({100 * offset / len(items):.1f}%) | '
                    f'embedded={embedded} | elapsed={elapsed:.1f}s | '
                    f'avg={speed:.3f} passages/s | ETA {(len(items) - offset) / speed:.1f}s')
        log('Final index verification started')
        verify(client, expected, corpus, allow_building=True)
        if finalize_check is not None:
            await finalize_check()
        log('Final index verification completed')
        state.update(status='complete', build_seconds=perf_counter()-started)
        save_marker(client, state)  # Commit only after full schema/coverage/vector validation.
        log(f'Index build completed: persisted={state["indexed_passages"]}/{len(corpus)} '
            f'embedded={embedded} elapsed={state["build_seconds"]:.1f}s')
        return state
    except BaseException:
        log(f'Index build failed: persisted={state["indexed_passages"]}/{len(corpus)} '
            f'embedded={embedded}; partial index preserved')
        state['status'] = 'failed'
        try:
            save_marker(client, state)
        except Exception:
            pass  # Existing durable 'building' marker still prevents reuse.
        raise


def add_arguments(parser):
    parser.add_argument('--control-dir', type=Path, default=Path('/results/.control'))
    parser.add_argument('--ollama-url', default=OLLAMA_URL, choices=[OLLAMA_URL])
    parser.add_argument('--model', default='qwen3-embedding:0.6b')
    parser.add_argument('--dimensions', type=int, default=1024)
    parser.add_argument('--document-prefix', default='')
    parser.add_argument('--query-prefix', default='')
    parser.add_argument('--max-input-characters', type=int, default=32000)
    parser.add_argument('--max-input-tokens', type=int, default=4096)


async def context(args, client):
    settings = embedding_settings(args)
    log('Connecting to dedicated benchmark Qdrant')
    server_version = client.info().version
    log('Qdrant connection established')
    log('Connecting to benchmark Ollama; checking model and runtime identity')
    digest = await model_digest(settings)
    ollama_version = await model_version()
    log('Ollama connection established; model and runtime identity received')
    validate_active()
    expected, data = identity(DEFAULT, settings, digest, server_version,
                              ollama_version=ollama_version)
    return settings, expected, data


async def lifecycle(args):
    client = None
    provider = None
    log(f'Index lifecycle started: command={args.command}')
    try:
        client = new_client()
        if args.command == 'status':
            state = marker(client)
            print(dumps({'label': LABEL, 'collection': COLLECTION, 'state': state,
                         'actual_passages': client.count(COLLECTION, exact=True).count if client.collection_exists(COLLECTION) else 0}))
            if state is None:
                raise IndexError('Index absent')
        settings, expected, data = await context(args, client)
        if args.command in ('reuse', 'status'):
            state = verify(client, expected, data[1])
        else:
            from rag.embedding import create_embedding_provider
            provider = create_embedding_provider(settings)
            async def finalize_check():
                await verify_model(settings, expected)
            state = await build_index(client, expected, data[1], provider,
                rebuild=args.command == 'rebuild', confirmation=args.confirm_rebuild, batch_size=args.batch_size,
                finalize_check=finalize_check)
        log(dumps({'label': LABEL, 'status': state['status'], 'identity_sha256': state['identity_sha256'], 'indexed_passages': state['indexed_passages']}))
    except BaseException as exc:
        log(f'Index lifecycle failed: error_type={type(exc).__name__}; no automatic rebuild or deletion')
        raise
    finally:
        if provider:
            await provider.aclose()
        if client is not None:
            client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['build', 'reuse', 'status', 'rebuild'])
    add_arguments(parser)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--confirm-rebuild')
    args = parser.parse_args()
    with index_lock(args.control_dir):
        asyncio.run(lifecycle(args))


if __name__ == '__main__':
    main()
