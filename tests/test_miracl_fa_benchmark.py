"""Focused offline benchmark invariants; no services, model downloads or real retrieval."""
import argparse
import json
import math
from pathlib import Path

import pytest

from benchmarks.miracl_fa import data
from benchmarks.miracl_fa.runner import embedding_settings, fuse, metrics, summary


def sources(tmp_path):
    import pyarrow as pa
    import pyarrow.ipc as ipc
    corpus = [{'docid': f'{i}#0', 'title': f'عنوان {i}', 'text': f'متن موضوع {i} زمین تاریخ دانش'} for i in range(60)]
    dev = [{'query_id': str(i), 'query': f'تاریخ موضوع {i} چیست؟',
            'positive_passages': [corpus[i]], 'negative_passages': [corpus[i + 10]]} for i in range(8)]
    roots = []
    for name, rows in [('corpus', corpus), ('dev', dev)]:
        root = tmp_path / name
        root.mkdir()
        table = pa.Table.from_pylist(rows)
        with pa.OSFile(str(root / 'data.arrow'), 'wb') as sink:
            with ipc.new_stream(sink, table.schema) as writer:
                writer.write_table(table)
        (root / 'state.json').write_text(json.dumps({'_data_files': [{'filename': 'data.arrow'}], '_fingerprint': name}))
        (root / 'dataset_info.json').write_text(json.dumps({'dataset_name': name, 'config_name': 'fa', 'version': '1.0.0', 'features': {}}))
        roots.append(root)
    return roots


def test_builder_reproducible_preserves_source_and_judgments(tmp_path):
    corpus, dev = sources(tmp_path)
    a, b = tmp_path / 'a', tmp_path / 'b'
    for output in (a, b):
        data.build(corpus, dev, output, query_count=4, passage_count=40, pool_size=60)
        queries, passages, qrels, _ = data.validate(output, corpus, dev)
        assert len(queries) == 4 and len(passages) == 40
        assert all(set(labels.values()) == {0, 1} for labels in qrels.values())
    assert {p.name: p.read_bytes() for p in a.iterdir()} == {p.name: p.read_bytes() for p in b.iterdir()}
    with pytest.raises(ValueError, match='overwrite'):
        data.build(corpus, dev, a)


def test_validator_rejects_missing_positive_even_with_updated_hash(tmp_path):
    corpus, dev = sources(tmp_path)
    output = tmp_path / 'subset'
    data.build(corpus, dev, output, query_count=4, passage_count=40, pool_size=60)
    rows = data.read_rows(output / 'qrels.jsonl')
    data.write_rows(output / 'qrels.jsonl', [r for r in rows if r['relevance'] == 0])
    manifest = json.loads((output / 'manifest.json').read_text())
    manifest['files']['qrels.jsonl'] = data.sha(output / 'qrels.jsonl')
    (output / 'manifest.json').write_text(data.dumps(manifest))
    with pytest.raises(ValueError, match='Missing positive'):
        data.validate(output)


def test_validator_rejects_altered_original_query(tmp_path):
    corpus, dev = sources(tmp_path)
    output = tmp_path / 'subset'
    data.build(corpus, dev, output, query_count=4, passage_count=40, pool_size=60)
    rows = data.read_rows(output / 'queries.jsonl')
    rows[0]['query'] = 'سؤال جعلی'
    data.write_rows(output / 'queries.jsonl', rows)
    manifest = json.loads((output / 'manifest.json').read_text())
    manifest['files']['queries.jsonl'] = data.sha(output / 'queries.jsonl')
    (output / 'manifest.json').write_text(data.dumps(manifest))
    with pytest.raises(ValueError, match='Original query'):
        data.validate(output, corpus, dev)


def test_metrics_multiple_positives_and_unjudged():
    result = metrics(['unjudged', 'b', 'negative', 'a'], {'a': 1, 'b': 1, 'negative': 0})
    assert result['recall@1'] == 0
    assert result['recall@5'] == result['recall@10'] == 1
    assert result['mrr@10'] == .5
    assert result['ndcg@10'] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3)))
    assert metrics(['a'], {'a': 1, 'b': 1})['recall@10'] == .5
    assert metrics([], {'a': 1})['ndcg@10'] == 0
    with pytest.raises(ValueError):
        metrics(['a', 'a'], {'a': 1})
    with pytest.raises(ValueError):
        metrics([], {'a': 0})


def test_rrf_and_latency_summary():
    assert fuse([['b', 'a'], ['a', 'c']]) == ['a', 'b', 'c']
    rows = [{'ranking': ['a'], 'latency_ms': i, 'metrics': metrics(['a'], {'a': 1})} for i in range(1, 21)]
    result = summary(rows)
    assert result['latency_ms'] == {'mean': 10.5, 'p50': 10.5, 'p95_nearest_rank': 19}
    assert result['fewer_than_10_results'] == 20


def test_embedding_configuration_ignores_production_environment(monkeypatch):
    monkeypatch.setenv('RAG_EMBEDDING_MODEL', 'production-model')
    monkeypatch.setenv('RAG_OLLAMA_BASE_URL', 'https://production.invalid')
    args = argparse.Namespace(ollama_url='http://miracl-ollama:11434', model='test-model', dimensions=3,
                              document_prefix='', query_prefix='', max_input_characters=4000, max_input_tokens=4096)
    settings = embedding_settings(args)
    assert settings.embedding_model == 'test-model'
    assert settings.ollama_base_url == args.ollama_url
    args.ollama_url = 'https://production.invalid'
    with pytest.raises(ValueError, match='dedicated benchmark'):
        embedding_settings(args)


def test_runner_import_does_not_initialize_database():
    import subprocess
    import sys
    subprocess.run([sys.executable, '-c',
        "import sys; import benchmarks.miracl_fa.runner; assert 'rag.db' not in sys.modules; assert 'rag.retrieval' not in sys.modules"], check=True)



class FakeProvider:
    def __init__(self, fail_after=None):
        self.document_calls = 0
        self.query_calls = 0
        self.fail_after = fail_after
    async def embed_documents(self, texts):
        if self.fail_after is not None and self.document_calls >= self.fail_after:
            raise RuntimeError('synthetic embedding failure')
        self.document_calls += len(texts)
        return [[1., 0., 1.] for _ in texts]
    async def embed_query(self, text):
        self.query_calls += 1
        return [1., 0., 1.]
    async def aclose(self):
        pass


@pytest.fixture
def persistent(tmp_path):
    from benchmarks.miracl_fa import index
    from qdrant_client import QdrantClient
    corpus, dev = sources(tmp_path)
    dataset = tmp_path / 'subset'
    data.build(corpus, dev, dataset, query_count=4, passage_count=40, pool_size=60)
    args = argparse.Namespace(dataset=dataset, output=tmp_path / 'results', modes=['dense', 'sparse', 'hybrid'],
        candidates=40, rrf_constant=60, ollama_url=index.OLLAMA_URL, model='synthetic', dimensions=3,
        document_prefix='', query_prefix='', max_input_characters=4000, max_input_tokens=4096)
    settings = index.embedding_settings(args)
    expected, loaded = index.identity(dataset, settings, 'synthetic-digest', 'synthetic-server', ollama_version='synthetic-ollama')
    client = QdrantClient(path=str(tmp_path / 'qdrant'))
    yield index, client, expected, loaded, args
    client.close()


def test_persistent_reuse_without_reembedding(persistent):
    import asyncio
    index, client, expected, loaded, args = persistent
    provider = FakeProvider()
    state = asyncio.run(index.build_index(client, expected, loaded[1], provider, batch_size=8))
    assert state['status'] == 'complete' and provider.document_calls == 40
    assert index.verify(client, expected, loaded[1])['build_id'] == state['build_id']
    assert provider.document_calls == 40
    with pytest.raises(index.IndexError, match='already exists'):
        asyncio.run(index.build_index(client, expected, loaded[1], provider))
    assert provider.document_calls == 40
    # A fresh client reads persisted vectors and completion metadata from disk.
    from qdrant_client import QdrantClient
    location = client._client.location
    client.close()
    reopened = QdrantClient(path=location)
    try:
        assert index.verify(reopened, expected, loaded[1])['build_id'] == state['build_id']
    finally:
        reopened.close()


@pytest.mark.parametrize('path', [
    ('dataset_manifest_sha256',), ('corpus_sha256',), ('ollama_model_digest',),
    ('embedding', 'model'), ('embedding', 'dimensions'), ('embedding', 'document_prefix'),
    ('embedding', 'query_prefix'), ('embedding', 'model_max_input_tokens'),
    ('embedding', 'conservative_max_input_characters'), ('sparse_analyzer',),
    ('schema_version',), ('software', 'qdrant_server'), ('software', 'qdrant-client'), ('software', 'ollama_server'),
])
def test_index_identity_mismatch_fails_closed(persistent, path):
    import asyncio
    import copy
    index, client, expected, loaded, _ = persistent
    provider = FakeProvider()
    asyncio.run(index.build_index(client, expected, loaded[1], provider))
    changed = copy.deepcopy(expected)
    target = changed
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = 'incompatible'
    with pytest.raises(index.IndexError, match='identity mismatch'):
        index.verify(client, changed, loaded[1])
    assert provider.document_calls == 40


def test_failed_build_requires_explicit_rebuild_and_recovers(persistent):
    import asyncio
    index, client, expected, loaded, _ = persistent
    with pytest.raises(RuntimeError):
        asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider(fail_after=9), batch_size=8))
    assert index.marker(client)['status'] == 'failed'
    assert client.count(index.COLLECTION, exact=True).count == 8
    with pytest.raises(index.IndexError, match='Partial/failed'):
        index.verify(client, expected, loaded[1])
    with pytest.raises(index.IndexError, match='confirm-rebuild'):
        asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider(), rebuild=True))
    state = asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider(),
        rebuild=True, confirmation=index.COLLECTION))
    assert index.verify(client, expected, loaded[1])['status'] == state['status'] == 'complete'


def test_hard_interruption_marker_and_partial_count(persistent):
    import asyncio
    index, client, expected, loaded, _ = persistent
    asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider()))
    state = index.marker(client)
    index.save_marker(client, {**state, 'status': 'building'})
    with pytest.raises(index.IndexError, match='Partial/failed'):
        index.verify(client, expected, loaded[1])
    index.save_marker(client, state)
    from qdrant_client import models
    client.delete(index.COLLECTION, models.PointIdsList(points=[0]), wait=True)
    with pytest.raises(index.IndexError, match='passage count'):
        index.verify(client, expected, loaded[1])


def test_wrong_point_payload_rejected_even_with_correct_count(persistent):
    import asyncio
    index, client, expected, loaded, _ = persistent
    asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider()))
    client.set_payload(index.COLLECTION, payload={'docid': 'foreign'}, points=[0], wait=True)
    with pytest.raises(index.IndexError, match='indexed passage'):
        index.verify(client, expected, loaded[1])


def test_model_change_before_completion_fails_build(persistent):
    import asyncio
    index, client, expected, loaded, _ = persistent
    async def changed():
        raise index.IndexError('model changed')
    with pytest.raises(index.IndexError, match='model changed'):
        asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider(), finalize_check=changed))
    assert index.marker(client)['status'] == 'failed'
    with pytest.raises(index.IndexError):
        index.verify(client, expected, loaded[1])


def test_persistent_evaluation_all_modes_never_embeds_documents(persistent, monkeypatch):
    import asyncio
    import rag.embedding
    from benchmarks.miracl_fa import runner
    index, client, expected, loaded, args = persistent
    asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider()))
    provider = FakeProvider(fail_after=0)  # Any document embedding would fail this test.
    async def fake_context(args, client):
        return index.embedding_settings(args), expected, loaded
    async def fake_model(settings, expected):
        pass
    monkeypatch.setattr(runner, 'new_client', lambda: client)
    monkeypatch.setattr(runner, 'context', fake_context)
    monkeypatch.setattr(runner, 'verify_model', fake_model)
    monkeypatch.setattr(rag.embedding, 'create_embedding_provider', lambda settings: provider)
    # Compare independently requested branches against stored hybrid RRF results.
    from rag.lexical import encode
    query = next(iter(loaded[0].values()))['query']
    dense = runner.branch(client, [1., 0., 1.], 'dense', 40)
    sparse = runner.branch(client, encode(query, document=False), 'lexical', 40)
    expected_hybrid = runner.fuse([dense, sparse])[:10]
    asyncio.run(runner.evaluate(args))
    report = json.loads((args.output / 'results.json').read_text())
    assert report['status'] == 'complete' and len(report['per_query']) == 12
    assert provider.document_calls == 0 and provider.query_calls == 10
    first = next(r for r in report['per_query'] if r['query_id'] == next(iter(loaded[0])) and r['mode'] == 'hybrid')
    assert first['ranking'] == expected_hybrid
    assert set(report['summary']) == {'dense', 'sparse', 'hybrid'}
    assert all(set(r['ranking']) <= loaded[1].keys() for r in report['per_query'])
    assert all(0 <= v <= 1 for r in report['per_query'] for v in r['metrics'].values())


def test_foreign_instance_and_collection_never_deleted(persistent):
    import asyncio
    from qdrant_client import models
    index, client, expected, loaded, _ = persistent
    client.create_collection('production', vectors_config=models.VectorParams(size=1, distance=models.Distance.DOT))
    with pytest.raises(index.IndexError, match='Foreign collections'):
        asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider(), rebuild=True, confirmation=index.COLLECTION))
    assert client.collection_exists('production')


def test_exclusive_index_lock(tmp_path):
    from benchmarks.miracl_fa.index import index_lock, IndexError
    with index_lock(tmp_path):
        with pytest.raises(IndexError, match='holds the index lock'):
            with index_lock(tmp_path):
                pass


def test_compose_isolation_and_no_production_imports():
    import subprocess
    import sys
    import yaml
    root = Path(__file__).resolve().parents[1]
    compose = yaml.safe_load((root / 'benchmarks/miracl_fa/compose.yaml').read_text())
    assert compose['name'] == 'miracl-fa-lightweight'
    assert set(compose['services']) == {'miracl-qdrant', 'runner'}
    assert compose['networks']['index']['internal'] is True
    assert compose['networks']['embedding']['external'] is True
    for service in compose['services'].values():
        assert 'ports' not in service and 'env_file' not in service
        assert 'network_mode' not in service and 'privileged' not in service
        assert service['mem_limit'] and service['cpus'] and service['pids_limit']
    runner = compose['services']['runner']
    assert runner['read_only'] is True and runner['user']
    assert any(v['read_only'] for v in runner['volumes'] if 'datasets' in v['source'])
    assert all('.env' not in str(v) and 'docker.sock' not in str(v) for v in runner['volumes'])
    assert set(compose['services']['miracl-qdrant']['networks']) == {'index'}
    subprocess.run([sys.executable, '-c',
        "import sys; import benchmarks.miracl_fa.runner; import benchmarks.miracl_fa.index; assert 'rag.db' not in sys.modules; assert 'rag.retrieval' not in sys.modules; assert 'rag.mock_kb.client' not in sys.modules"], check=True)


def test_original_subset_and_successful_sparse_result_unchanged():
    root = Path(__file__).resolve().parents[1]
    queries, corpus, _, _ = data.validate_active()
    assert len(queries) == 100 and len(corpus) == 1000
    # Historical results are optional on a fresh checkout and must never be overwritten.
    result = root / 'benchmarks/results/miracl-fa-sparse-001/results.json'
    if result.exists():
        assert data.sha(result) == '2235f39f9947cfe8be674212ac4105439857f35af57bff9f8b5d0b1792b6dcc0'


def test_fixed_qdrant_endpoint_ignores_production_environment(monkeypatch):
    from benchmarks.miracl_fa import index
    monkeypatch.setenv('RAG_QDRANT_URL', 'http://production:6333')
    monkeypatch.setenv('HTTP_PROXY', 'http://production-proxy:8000')
    captured = {}
    def client(**kwargs):
        captured.update(kwargs)
        return object()
    monkeypatch.setattr(index, 'QdrantClient', client)
    index.new_client()
    assert captured == {'url': 'http://miracl-qdrant:6333', 'timeout': 30, 'trust_env': False}


def test_actual_schema_mismatch_rejected(persistent):
    import asyncio
    from qdrant_client import models
    index, client, expected, loaded, _ = persistent
    asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider()))
    client.delete_collection(index.COLLECTION)
    client.create_collection(index.COLLECTION,
        vectors_config={'dense': models.VectorParams(size=4, distance=models.Distance.COSINE)},
        sparse_vectors_config={'lexical': models.SparseVectorParams(modifier=models.Modifier.IDF)})
    with pytest.raises(index.IndexError, match='schema differs'):
        index.verify(client, expected, loaded[1])


def test_sparse_vector_corruption_rejected(persistent):
    import asyncio
    from qdrant_client import models
    index, client, expected, loaded, _ = persistent
    asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider()))
    client.update_vectors(index.COLLECTION, points=[models.PointVectors(id=0,
        vector={'lexical': models.SparseVector(indices=[123], values=[1.0])})], wait=True)
    with pytest.raises(index.IndexError, match='sparse vector differs'):
        index.verify(client, expected, loaded[1])


def test_model_digest_uses_only_local_tags_no_model_download(monkeypatch):
    import asyncio
    import httpx
    from benchmarks.miracl_fa import index
    requests = []
    def handle(request):
        requests.append(str(request.url))
        assert request.method == 'GET' and request.url.path == '/api/tags'
        return httpx.Response(200, json={'models': [{'name': 'synthetic:latest', 'digest': 'sha256:pinned'}]})
    original = httpx.AsyncClient
    def client(**kwargs):
        assert kwargs['trust_env'] is False and kwargs['follow_redirects'] is False
        return original(**kwargs, transport=httpx.MockTransport(handle))
    monkeypatch.setattr(httpx, 'AsyncClient', client)
    settings = argparse.Namespace(embedding_model='synthetic')
    assert asyncio.run(index.model_digest(settings)) == 'sha256:pinned'
    settings.embedding_model = 'unprovisioned'
    with pytest.raises(index.IndexError, match='missing or ambiguous'):
        asyncio.run(index.model_digest(settings))
    assert requests == [index.OLLAMA_URL + '/api/tags'] * 2


def test_interrupted_evaluation_does_not_damage_index(persistent, monkeypatch):
    import asyncio
    import rag.embedding
    from benchmarks.miracl_fa import runner
    from qdrant_client import QdrantClient
    index, client, expected, loaded, args = persistent
    asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider()))
    location = client._client.location
    class QueryFailure(FakeProvider):
        async def embed_query(self, text):
            raise RuntimeError('synthetic query failure')
    provider = QueryFailure(fail_after=0)
    async def fake_context(args, client):
        return index.embedding_settings(args), expected, loaded
    monkeypatch.setattr(runner, 'new_client', lambda: client)
    monkeypatch.setattr(runner, 'context', fake_context)
    monkeypatch.setattr(rag.embedding, 'create_embedding_provider', lambda settings: provider)
    with pytest.raises(RuntimeError, match='query failure'):
        asyncio.run(runner.evaluate(args))
    assert json.loads((args.output / 'results.json').read_text())['status'] == 'incomplete'
    reopened = QdrantClient(path=location)
    try:
        assert index.verify(reopened, expected, loaded[1])['status'] == 'complete'
    finally:
        reopened.close()
    assert provider.document_calls == 0


def test_evaluation_refuses_to_overwrite_existing_results(persistent, monkeypatch):
    import asyncio
    from benchmarks.miracl_fa import runner
    index, client, expected, loaded, args = persistent
    asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider()))
    args.output.mkdir()
    prior = args.output / 'results.json'
    prior.write_text('preserve historical result')
    async def fake_context(args, client):
        return index.embedding_settings(args), expected, loaded
    monkeypatch.setattr(runner, 'new_client', lambda: client)
    monkeypatch.setattr(runner, 'context', fake_context)
    with pytest.raises(FileExistsError):
        asyncio.run(runner.evaluate(args))
    assert prior.read_text() == 'preserve historical result'


def test_ollama_runtime_change_invalidates_completion(monkeypatch):
    import asyncio
    from benchmarks.miracl_fa import index
    async def digest(settings):
        return 'pinned-model'
    async def version():
        return 'changed-runtime'
    monkeypatch.setattr(index, 'model_digest', digest)
    monkeypatch.setattr(index, 'model_version', version)
    expected = {'ollama_model_digest': 'pinned-model', 'software': {'ollama_server': 'original-runtime'}}
    with pytest.raises(index.IndexError, match='runtime changed'):
        asyncio.run(index.verify_model(object(), expected))
    expected['software']['ollama_server'] = 'changed-runtime'
    assert asyncio.run(index.verify_model(object(), expected)) is None
