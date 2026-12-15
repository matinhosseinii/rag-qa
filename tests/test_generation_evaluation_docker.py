"""One-shot Docker execution tests. Docker is mocked throughout."""
import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.generation_evaluation import docker_run


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(docker_run.os, 'getuid', lambda: 1234)
    monkeypatch.setattr(docker_run.os, 'getgid', lambda: 1235)
    for name in ('src', 'benchmarks/generation_evaluation', 'benchmarks/datasets/generation_evaluation'):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / 'benchmarks/__init__.py').write_text('')
    monkeypatch.setattr(docker_run, 'ROOT', tmp_path)
    return tmp_path


def values(command, flag):
    return [command[i + 1] for i, value in enumerate(command) if value == flag]


def test_endpoint_model_and_unrelated_settings_are_isolated(root, monkeypatch):
    monkeypatch.setenv('RAG_POSTGRES_PASSWORD', 'actual-host-secret')
    monkeypatch.setenv('RAG_OLLAMA_BASE_URL', 'http://production-other:11434')
    env = docker_run.environment()
    assert env['RAG_GENERATION_MODEL'] == 'qwen3:4b-instruct-2507-q4_K_M'
    assert env['RAG_OLLAMA_BASE_URL'] == 'http://ollama:11434'
    assert env['RAG_POSTGRES_HOST'] == '127.0.0.1' and env['RAG_POSTGRES_PORT'] == '1'
    assert env['RAG_QDRANT_URL'] == env['RAG_MOCK_KB_BASE_URL'] == 'http://127.0.0.1:1'
    assert 'actual-host-secret' not in str(env)
    assert not any('OCR' in k or 'BINA' in k for k in env)
    for key in list(docker_run.os.environ):
        if key.startswith('RAG_'):
            monkeypatch.delenv(key)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    from rag.config import Settings
    settings = Settings(_env_file=None)
    assert settings.generation_temperature == Settings.model_fields['generation_temperature'].default
    assert settings.generation_max_output_tokens == Settings.model_fields['generation_max_output_tokens'].default
    assert settings.generation_read_timeout_seconds == Settings.model_fields['generation_read_timeout_seconds'].default
    assert settings.generation_malformed_max_retries == Settings.model_fields['generation_malformed_max_retries'].default


def test_mounts_nonroot_readonly_and_no_ports(root):
    command = docker_run.docker_command(root, 'existing-image', allow_draft=True)
    assert '--rm' in command and '--read-only' in command and '--pull=never' in command
    assert values(command, '--user') == ['1234:1235']
    assert values(command, '--network') == ['rag-qa_rag-internal']
    mounts = values(command, '--mount')
    writable = [m for m in mounts if not m.endswith(',readonly')]
    assert writable == [f'type=bind,src={root / "benchmarks/results/generation_evaluation"},dst=/benchmark/benchmarks/results/generation_evaluation']
    assert any('dst=/benchmark/src,readonly' in m for m in mounts)
    assert any('dst=/benchmark/benchmarks/datasets/generation_evaluation,readonly' in m for m in mounts)
    assert not any('.env' in m or 'docker.sock' in m or '/opt/models' in m for m in mounts)
    assert '-p' not in command and '--publish' not in command and '--env-file' not in command
    assert command[-3:] == ['-m', 'benchmarks.generation_evaluation.runner', '--allow-draft']


def test_explicit_generation_tuning_and_credential_rejection():
    env = docker_run.environment({'generation_temperature': 0.1, 'ollama_num_ctx': 8192})
    assert env['RAG_GENERATION_TEMPERATURE'] == '0.1' and env['RAG_OLLAMA_NUM_CTX'] == '8192'
    with pytest.raises(ValueError):
        docker_run.environment({'postgres_password': 'production-secret'})
    with pytest.raises(ValueError):
        docker_run.environment({'ollama_base_url': 'http://other'})


def test_preview_never_calls_docker_or_writes(root, monkeypatch, capsys):
    monkeypatch.setattr('sys.argv', ['launcher', '--image', 'existing-image', '--allow-draft', '--print-command'])
    call = Mock()
    monkeypatch.setattr(docker_run.subprocess, 'run', call)
    assert docker_run.main() == 0
    assert 'http://ollama:11434' in capsys.readouterr().out
    call.assert_not_called()
    assert not (root / 'benchmarks/results').exists()


def test_no_opt_in_stops_before_docker(root, monkeypatch):
    monkeypatch.setattr('sys.argv', ['launcher', '--image', 'existing-image'])
    call = Mock()
    monkeypatch.setattr(docker_run.subprocess, 'run', call)
    with pytest.raises(SystemExit) as caught:
        docker_run.main()
    assert caught.value.code == 2
    call.assert_not_called()
    with pytest.raises(ValueError):
        docker_run.docker_command(root, 'existing-image')


@pytest.mark.parametrize('failure', ['image', 'network'])
def test_missing_image_or_network_never_starts_container(root, monkeypatch, failure):
    monkeypatch.setattr('sys.argv', ['launcher', '--image', 'missing-image', '--allow-draft'])
    def run(command, **kwargs):
        assert command[1] != 'run', 'Container must not start after failed prerequisites'
        if command[1] == failure:
            raise subprocess.CalledProcessError(1, command)
        return SimpleNamespace(stdout=json.dumps([{'Internal': True, 'Labels': {'com.docker.compose.network': 'rag-internal'}}]))
    monkeypatch.setattr(docker_run.subprocess, 'run', run)
    with pytest.raises(SystemExit) as caught:
        docker_run.main()
    assert caught.value.code == 1
    assert not (root / 'benchmarks/results').exists()


@pytest.mark.parametrize('status', [0, 1, 125, -9])
def test_launcher_propagates_exit_and_retains_artifacts(root, monkeypatch, status):
    monkeypatch.setattr('sys.argv', ['launcher', '--image', 'existing-image', '--allow-draft'])
    monkeypatch.setattr(docker_run, 'require_image', Mock())
    monkeypatch.setattr(docker_run, 'require_internal_network', Mock())
    output = root / 'benchmarks/results/generation_evaluation'
    def run(command, **kwargs):
        (output / 'partial-artifact.json').write_text('{}')
        return SimpleNamespace(returncode=status)
    monkeypatch.setattr(docker_run.subprocess, 'run', run)
    assert docker_run.main() == (status if status >= 0 else 128 - status)
    assert (output / 'partial-artifact.json').is_file()


def test_noninternal_network_is_rejected(monkeypatch):
    call = Mock(return_value=SimpleNamespace(stdout=json.dumps([
        {'Internal': False, 'Labels': {'com.docker.compose.network': 'rag-internal'}}])))
    monkeypatch.setattr(docker_run.subprocess, 'run', call)
    with pytest.raises(ValueError):
        docker_run.require_internal_network(docker_run.NETWORK)


def test_generation_launcher_import_does_not_require_ocr_tooling(tmp_path):
    import os
    from pathlib import Path
    import sys

    root = Path(__file__).resolve().parents[1]
    code = '''
import importlib.abc
import sys
class DenyOCR(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'benchmarks.ocr_retrieval' or fullname.startswith('benchmarks.ocr_retrieval.'):
            raise AssertionError('Generation launcher imported ' + fullname)
sys.meta_path.insert(0, DenyOCR())
from benchmarks.generation_evaluation.docker_run import require_internal_network
assert callable(require_internal_network)
'''
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(root)), text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
