"""Write-only tests for the one-shot launcher; Docker calls are mocked."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.ocr_retrieval import docker_run


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(docker_run.os, 'getuid', lambda: 1234)
    monkeypatch.setattr(docker_run.os, 'getgid', lambda: 1235)
    root = tmp_path / 'working tree'
    for name in ('src', 'benchmarks/datasets/ocr_retrieval_pilot_20'):
        (root / name).mkdir(parents=True)
    model = tmp_path / 'bina model'
    model.mkdir()
    for name in docker_run.ASSETS:
        (model / name).write_text('provisioned-test-asset')
    return root, model


def arguments(command, flag):
    return [command[i + 1] for i, value in enumerate(command) if value == flag]


def environment(command):
    return dict(value.split('=', 1) for value in arguments(command, '--env'))


def test_endpoint_model_and_standalone_settings(setup, monkeypatch):
    root, model = setup
    command = docker_run.docker_command(root, model, 'worker-image', 'project_rag-internal')
    env = environment(command)
    for key in list(docker_run.os.environ):
        if key.startswith('RAG_'):
            monkeypatch.delenv(key)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    from rag.config import Settings
    settings = Settings(_env_file=None)
    assert str(settings.ollama_base_url).rstrip('/') == 'http://ollama:11434'
    assert settings.embedding_model == 'qwen3-embedding:0.6b'
    assert settings.embedding_dimensions == 1024
    assert settings.postgres_host == '127.0.0.1' and settings.postgres_port == 1
    assert settings.qdrant_url == 'http://127.0.0.1:1'
    assert settings.parsing.ocr_memory_limit_bytes == 2147483648
    assert settings.parsing.ocr_timeout_seconds == 60
    assert settings.parsing.pdf_timeout_seconds == 90
    assert settings.parsing.ocr_bina_model_dir == Path('/opt/models/bina')
    assert not settings.parsing.ocr_enabled  # Benchmark enables it locally.


def test_mounts_and_temporary_container_isolation(setup):
    root, model = setup
    command = docker_run.docker_command(root, model, 'worker-image', 'project_rag-internal')
    mounts = arguments(command, '--mount')
    assert f'type=bind,src={root / "src"},dst=/benchmark/src,readonly' in mounts
    assert f'type=bind,src={model},dst=/opt/models/bina,readonly' in mounts
    assert any('dst=/benchmark/benchmarks/datasets/ocr_retrieval_pilot_20,readonly' in m for m in mounts)
    writable = [m for m in mounts if not m.endswith(',readonly')]
    assert writable == [f'type=bind,src={root / "benchmarks/results/ocr_retrieval"},dst=/benchmark/benchmarks/results/ocr_retrieval']
    assert '--rm' in command and '--init' in command and '--pull=never' in command
    assert '--read-only' in command and '--env-file' not in command
    assert arguments(command, '--user') == ['1234:1235']
    assert arguments(command, '--network') == ['project_rag-internal']
    assert arguments(command, '--memory') == arguments(command, '--memory-swap') == ['6g']
    assert '-p' not in command and '--publish' not in command
    assert command[-3:] == ['-m', 'benchmarks.ocr_retrieval.runner', '--allow-create-collections']
    assert not any('.env' in m or 'docker.sock' in m or '/qdrant/storage' in m for m in mounts)


@pytest.mark.parametrize('asset', docker_run.ASSETS)
def test_missing_models_fail_before_docker(setup, asset):
    root, model = setup
    (model / asset).unlink()
    with pytest.raises(ValueError, match='Missing local Bina asset'):
        docker_run.docker_command(root, model, 'worker', 'network')


def test_lfs_placeholder_is_rejected(setup):
    root, model = setup
    (model / 'reader.onnx').write_text('version https://git-lfs.github.com/spec/v1')
    with pytest.raises(ValueError, match='unprovisioned'):
        docker_run.docker_command(root, model, 'worker', 'network')


@pytest.mark.parametrize('memory,cpus,threads', [(2, 2, 1), (6, 0, 1), (6, 2, 3), (6, 10, 9)])
def test_invalid_resources(setup, memory, cpus, threads):
    root, model = setup
    with pytest.raises(ValueError):
        docker_run.docker_command(root, model, 'worker', 'network', memory, cpus, threads)


@pytest.mark.parametrize('record', [{'Internal': False, 'Labels': {'com.docker.compose.network': 'rag-internal'}},
                                   {'Internal': True, 'Labels': {'com.docker.compose.network': 'integration'}}])
def test_wrong_network_is_refused(monkeypatch, record):
    call = Mock(return_value=SimpleNamespace(stdout=json.dumps([record])))
    monkeypatch.setattr(docker_run.subprocess, 'run', call)
    with pytest.raises(ValueError):
        docker_run.require_internal_network('wrong-network')
    assert call.call_args.args[0] == ['docker', 'network', 'inspect', 'wrong-network']


def test_correct_internal_network(monkeypatch):
    monkeypatch.setattr(docker_run.subprocess, 'run', Mock(return_value=SimpleNamespace(stdout=json.dumps([
        {'Internal': True, 'Labels': {'com.docker.compose.network': 'rag-internal'}}]))))
    docker_run.require_internal_network('project_rag-internal')


def test_failure_status_and_artifacts_are_preserved(setup, monkeypatch):
    root, model = setup
    monkeypatch.setattr(docker_run, 'ROOT', root)
    monkeypatch.setattr(docker_run, 'require_internal_network', Mock())
    monkeypatch.setattr('sys.argv', ['launcher', '--image', 'worker', '--network', 'internal',
        '--model-dir', str(model), '--allow-create-collections'])
    output = root / 'benchmarks/results/ocr_retrieval'
    def run(command, check):
        assert output.is_dir()
        (output / 'partial-report.json').write_text('{"status":"incomplete"}')
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(docker_run.subprocess, 'run', run)
    assert docker_run.main() == 1
    assert (output / 'partial-report.json').is_file()


def test_print_command_has_no_docker_calls_or_writes(setup, monkeypatch, capsys):
    root, model = setup
    monkeypatch.setattr(docker_run, 'ROOT', root)
    call = Mock()
    monkeypatch.setattr(docker_run.subprocess, 'run', call)
    monkeypatch.setattr('sys.argv', ['launcher', '--image', 'worker', '--network', 'internal',
        '--model-dir', str(model), '--allow-create-collections', '--print-command'])
    assert docker_run.main() == 0
    assert 'http://ollama:11434' in capsys.readouterr().out
    call.assert_not_called()
    assert not (root / 'benchmarks/results').exists()


def test_missing_opt_in_does_not_contact_docker(monkeypatch):
    call = Mock()
    monkeypatch.setattr(docker_run.subprocess, 'run', call)
    monkeypatch.setattr('sys.argv', ['launcher', '--image', 'worker', '--network', 'network', '--model-dir', '/model'])
    with pytest.raises(SystemExit) as error:
        docker_run.main()
    assert error.value.code == 2
    call.assert_not_called()


def test_benchmark_qdrant_client_uses_only_run_local_storage(tmp_path, monkeypatch):
    import asyncio
    from benchmarks.ocr_retrieval import runner
    from rag.parsing.config import ParsingSettings
    settings = SimpleNamespace(parsing=ParsingSettings(), search_dense_candidates=50, search_sparse_candidates=50)
    monkeypatch.setattr(runner, 'generate_fresh_ocr', Mock(return_value={'image_013': object()}))
    chunker = Mock()
    chunker.chunk.return_value = [object()]
    monkeypatch.setattr(runner, 'StructureAwareChunker', Mock(return_value=chunker))
    monkeypatch.setattr(runner, 'embedding_identity', Mock(return_value=SimpleNamespace(dimensions=1024)))
    client = Mock()
    factory = Mock(return_value=client)
    monkeypatch.setattr(runner, 'QdrantClient', factory)
    # Stop at collection setup; no embeddings, queries or real Qdrant operations.
    monkeypatch.setattr(runner, 'create_collections', Mock(side_effect=RuntimeError('stop before indexing')))
    provider = Mock()
    monkeypatch.setattr(runner, 'create_embedding_provider', provider)
    report = {'configuration': {}}
    with pytest.raises(RuntimeError, match='stop before indexing'):
        asyncio.run(runner.evaluate(settings, tmp_path,
            ({'image_013': {}}, {'image_013': {'text': 'reference text'}}, {'queries': []}, 'digest'), report, True))
    factory.assert_called_once_with(path=str(tmp_path / 'qdrant'))
    client.close.assert_called_once()
    provider.assert_not_called()
    assert all(name.startswith('benchmark_ocr_pilot_') for name in report['collections'].values())
