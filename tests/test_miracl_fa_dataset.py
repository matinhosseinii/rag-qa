"""Offline frozen dataset, index separation and acknowledged progress checks."""
import asyncio
import json
from pathlib import Path

import pytest

from benchmarks.miracl_fa import data, index, subset
from test_miracl_fa_benchmark import FakeProvider, persistent, sources


def test_frozen_active_dataset_integrity():
    queries, corpus, qrels, manifest = data.validate_active()
    assert len(queries) == 100 and len(corpus) == 1000
    assert sum(g == 1 for labels in qrels.values() for g in labels.values()) == 186
    assert sum(g == 0 for labels in qrels.values() for g in labels.values()) == 615
    assert manifest['official_miracl_score'] is False


def test_reusable_reducer_reproduces_with_synthetic_parent(tmp_path):
    corpus, dev = sources(tmp_path)
    parent = tmp_path / 'parent'
    data.build(corpus, dev, parent, query_count=4, passage_count=40, pool_size=60)
    before = {p.name: data.sha(p) for p in parent.iterdir()}
    for name in ['a', 'b']:
        subset.build(parent, tmp_path / name, passage_count=20, reserve=2)
        subset.validate(tmp_path / name, parent)
    assert {p.name: p.read_bytes() for p in (tmp_path / 'a').iterdir()} == {
        p.name: p.read_bytes() for p in (tmp_path / 'b').iterdir()}
    assert before == {p.name: data.sha(p) for p in parent.iterdir()}
    with pytest.raises(ValueError, match='overwrite'):
        subset.build(parent, tmp_path / 'a', passage_count=20, reserve=2)
    root = tmp_path / 'a'
    rows = data.read_rows(root / 'qrels.jsonl')
    target = next(r for r in rows if r['relevance'] == 0)
    data.write_rows(root / 'qrels.jsonl', [r for r in rows if r != target])
    manifest = json.loads((root / 'manifest.json').read_text())
    manifest['files']['qrels.jsonl'] = data.sha(root / 'qrels.jsonl')
    (root / 'manifest.json').write_text(data.dumps(manifest))
    with pytest.raises(ValueError, match='judgments changed'):
        subset.validate(root, parent)


def test_active_validation_rejects_rehashed_judgment_edit(tmp_path):
    import shutil
    root = tmp_path / 'tampered'
    shutil.copytree(data.DEFAULT, root)
    rows = data.read_rows(root / 'qrels.jsonl')
    rows[0]['relevance'] = 1 - rows[0]['relevance']
    data.write_rows(root / 'qrels.jsonl', rows)
    manifest = json.loads((root / 'manifest.json').read_text())
    manifest['files']['qrels.jsonl'] = data.sha(root / 'qrels.jsonl')
    (root / 'manifest.json').write_text(data.dumps(manifest))
    with pytest.raises(ValueError, match='manifest identity mismatch'):
        data.validate_active(root)


@pytest.mark.parametrize('batch_size', [1, 8, 16, 32])
def test_progress_at_acknowledged_tens(persistent, capsys, batch_size):
    _, client, expected, loaded, _ = persistent
    asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider(), batch_size=batch_size))
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith('Indexed ')]
    assert len(lines) == 4
    for n, line in zip([10, 20, 30, 40], lines):
        assert f'Indexed {n}/40 ({100*n/40:.1f}%)' in line
        assert 'passages/s' in line and 'ETA ' in line and 'elapsed=' in line
        assert f'embedded={n}' in line
    assert lines[-1].endswith('ETA 0.0s')


def test_old_dataset_identity_rejected_without_mutation(persistent):
    _, client, expected, loaded, _ = persistent
    asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider()))
    incompatible = {**expected, 'dataset_manifest_sha256': data.sha(data.DEFAULT / 'manifest.json')}
    before = index.marker(client)
    with pytest.raises(index.IndexError, match='identity mismatch'):
        index.verify(client, incompatible, loaded[1])
    assert index.marker(client) == before


def test_compose_has_separate_resources_and_read_only_dataset():
    import yaml
    root = Path(__file__).resolve().parents[1] / 'benchmarks/miracl_fa'
    new = yaml.safe_load((root / 'compose.yaml').read_text())
    assert new['name'] == 'miracl-fa-lightweight'
    assert new['volumes']['miracl-index']['name'] == 'miracl-fa-lightweight-index-data'
    assert new['networks']['index']['name'] == 'miracl-fa-lightweight-index'
    assert new['networks']['embedding']['name'] == 'miracl-fa-lightweight-embedding'
    for name, service in new['services'].items():
        assert service['container_name'].startswith('miracl-fa-lightweight-')
        assert 'ports' not in service and 'env_file' not in service
    mounts = new['services']['runner']['volumes']
    assert mounts[0]['read_only'] and '100_1000' in mounts[0]['source']
    assert mounts[1]['source'] == '../results/miracl-lightweight'
    assert new['networks']['index']['internal'] is True


def test_reducer_cannot_write_inside_preserved_parent(tmp_path):
    with pytest.raises(ValueError, match='outside the preserved parent'):
        subset.build(data.DEFAULT, data.DEFAULT / 'nested')


def test_cli_context_accepts_only_frozen_active_dataset(monkeypatch):
    import argparse
    from types import SimpleNamespace
    async def digest(_):
        return 'synthetic-digest'
    async def version():
        return 'synthetic-version'
    monkeypatch.setattr(index, 'model_digest', digest)
    monkeypatch.setattr(index, 'model_version', version)
    args = argparse.Namespace(dataset=data.DEFAULT, ollama_url=index.OLLAMA_URL,
        model='qwen3-embedding:0.6b', dimensions=1024, document_prefix='', query_prefix='',
        max_input_characters=32000, max_input_tokens=4096)
    client = SimpleNamespace(info=lambda: SimpleNamespace(version='synthetic-server'))
    _, small, loaded = asyncio.run(index.context(args, client))
    assert len(loaded[1]) == 1000
    assert small['dataset_manifest_sha256'] == data.ACTIVE_MANIFEST_SHA256
    def reject():
        raise ValueError('Active dataset manifest identity mismatch')
    monkeypatch.setattr(index, 'validate_active', reject)
    with pytest.raises(ValueError, match='manifest identity mismatch'):
        asyncio.run(index.context(args, client))


def test_failed_batch_does_not_claim_unacknowledged_progress(persistent, capsys):
    _, client, expected, loaded, _ = persistent
    with pytest.raises(RuntimeError, match='synthetic embedding failure'):
        asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider(fail_after=15), batch_size=16))
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith('Indexed ')]
    assert len(lines) == 1 and 'Indexed 10/40' in lines[0]
    assert index.marker(client)['indexed_passages'] == 10
    assert index.marker(client)['status'] == 'failed'


def test_build_logs_are_flushed_and_count_only_completed_writes(persistent, monkeypatch):
    import builtins
    _, client, expected, loaded, _ = persistent
    original_upsert = client.upsert
    acknowledged = 0
    messages = []

    def upsert(collection_name, *args, **kwargs):
        nonlocal acknowledged
        result = original_upsert(collection_name, *args, **kwargs)
        if collection_name == index.COLLECTION:
            assert kwargs['wait'] is True
            assert result.status == index.models.UpdateStatus.COMPLETED
            acknowledged += len(kwargs['points'])
        return result

    def output(message, **kwargs):
        assert kwargs == {'flush': True}  # Default print stream is stdout.
        messages.append(message)
        if message.startswith('Indexed '):
            completed = int(message.split()[1].split('/')[0])
            assert completed == acknowledged
            assert index.marker(client)['indexed_passages'] == acknowledged

    monkeypatch.setattr(client, 'upsert', upsert)
    monkeypatch.setattr(builtins, 'print', output)
    asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider()))
    assert [m.split()[1] for m in messages if m.startswith('Indexed ')] == ['10/40', '20/40', '30/40', '40/40']
    assert messages[0].startswith('Embedding generation started')
    assert messages[-3:-1] == ['Final index verification started', 'Final index verification completed']
    assert messages[-1].startswith('Index build completed: persisted=40/40 embedded=40')
    # No source text or vector values are passed to print.
    assert all(p['text'] not in '\n'.join(messages) for p in loaded[1].values())


@pytest.mark.parametrize('outcome', ['acknowledged', 'exception'])
def test_uncompleted_qdrant_write_is_not_logged_as_indexed(persistent, monkeypatch, capsys, outcome):
    from types import SimpleNamespace
    _, client, expected, loaded, _ = persistent
    original_upsert = client.upsert

    def upsert(collection_name, *args, **kwargs):
        if collection_name == index.COLLECTION:
            if outcome == 'exception':
                raise RuntimeError('synthetic write failure')
            return SimpleNamespace(status=index.models.UpdateStatus.ACKNOWLEDGED)
        return original_upsert(collection_name, *args, **kwargs)

    monkeypatch.setattr(client, 'upsert', upsert)
    with pytest.raises((index.IndexError, RuntimeError)):
        asyncio.run(index.build_index(client, expected, loaded[1], FakeProvider()))
    output = capsys.readouterr().out
    assert 'Indexed ' not in output and 'Index build completed' not in output
    assert 'Index build failed: persisted=0/40 embedded=10' in output
    assert index.marker(client)['status'] == 'failed'
    assert index.marker(client)['indexed_passages'] == 0


def test_runner_python_output_is_unbuffered():
    import yaml
    root = Path(__file__).resolve().parents[1] / 'benchmarks/miracl_fa'
    compose = yaml.safe_load((root / 'compose.yaml').read_text())
    assert str(compose['services']['runner']['environment']['PYTHONUNBUFFERED']) == '1'
    assert 'PYTHONUNBUFFERED=1' in (root / 'Dockerfile').read_text()


def test_context_lifecycle_logs_are_flushed(monkeypatch):
    import argparse
    import builtins
    from types import SimpleNamespace
    messages = []
    def output(message, **kwargs):
        assert kwargs == {'flush': True}
        messages.append(message)
    async def digest(_):
        return 'synthetic-digest'
    async def version():
        return 'synthetic-version'
    monkeypatch.setattr(builtins, 'print', output)
    monkeypatch.setattr(index, 'model_digest', digest)
    monkeypatch.setattr(index, 'model_version', version)
    args = argparse.Namespace(dataset=data.DEFAULT, ollama_url=index.OLLAMA_URL,
        model='qwen3-embedding:0.6b', dimensions=1024, document_prefix='', query_prefix='',
        max_input_characters=32000, max_input_tokens=4096)
    client = SimpleNamespace(info=lambda: SimpleNamespace(version='synthetic-server'))
    asyncio.run(index.context(args, client))
    assert messages == [
        'Connecting to dedicated benchmark Qdrant', 'Qdrant connection established',
        'Connecting to benchmark Ollama; checking model and runtime identity',
        'Ollama connection established; model and runtime identity received',
        'Dataset validation started', 'Dataset validation completed: queries=100 passages=1000']


def test_runtime_cli_has_no_dataset_selection_option():
    import argparse
    parser = argparse.ArgumentParser()
    index.add_arguments(parser)
    assert not hasattr(parser.parse_args([]), 'dataset')
    with pytest.raises(SystemExit):
        parser.parse_args(['--dataset', '/tmp/other-corpus'])
