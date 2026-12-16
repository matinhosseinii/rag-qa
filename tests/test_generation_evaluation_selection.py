"""Dataset selection and artifact regressions: mock providers only."""
import base64
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from benchmarks.generation_evaluation import runner, docker_run, fa15_dataset
from benchmarks.generation_evaluation.dataset import DatasetError
from rag.config import get_settings
from rag.generation import OllamaGeneration


@pytest.mark.parametrize('name,count', [('legacy12', 12), ('fa15-v4', 15)])
def test_explicit_selector_is_repeatable_and_requires_opt_in(name, count):
    with pytest.raises(DatasetError):
        runner.select_dataset(name)
    data, identity = runner.select_dataset(name, allow_draft=True)
    assert (data, identity) == runner.select_dataset(name, allow_draft=True)
    assert len(data['cases']) == count
    assert identity['sha256'] == identity['files_sha256']['cases.json']
    assert len(identity['loader_sha256']) == 64
    assert identity['case_ids'] == [c['case_id'] for c in data['cases']]
    with pytest.raises(DatasetError):
        runner.select_dataset('/tmp/injected-dataset', allow_draft=True)


def test_fa15_uses_its_loader_and_wraps_admission_failure(monkeypatch):
    loader = Mock(side_effect=fa15_dataset.DatasetError('private-input'))
    monkeypatch.setattr(fa15_dataset, 'load_dataset', loader)
    with pytest.raises(DatasetError):
        runner.select_dataset('fa15-v4', allow_draft=True)
    loader.assert_called_once_with()
    loader.reset_mock()
    with pytest.raises(DatasetError):
        runner.select_dataset('fa15-v4')
    loader.assert_not_called()


@pytest.mark.parametrize('allow_draft', [False, True])
def test_fa15_main_coverage_artifacts_and_identity(tmp_path, monkeypatch, allow_draft):
    monkeypatch.setattr(runner, 'RESULTS_ROOT', tmp_path)
    monkeypatch.setattr(runner.os, 'umask', lambda _: 0)
    monkeypatch.setattr(runner.logging, 'disable', lambda _: None)
    monkeypatch.setattr(sys, 'argv', ['runner', '--dataset', 'fa15-v4'] + (['--allow-draft'] if allow_draft else []))
    configured = get_settings()
    monkeypatch.setattr('rag.config.Settings', lambda: configured)
    async def evaluate(data, settings, directory, report):
        report['cases'] = [dict(case_id=c['case_id'], outcome='ok', expected_status=c['expected_status'],
            response={'status': c['expected_status']}, status_agreement=True, duration_seconds=0) for c in data['cases']]
    evaluate_mock = Mock(side_effect=evaluate)
    monkeypatch.setattr(runner, 'evaluate', evaluate_mock)
    assert runner.main() == (0 if allow_draft else 1)
    directory = next(tmp_path.glob('run-*'))
    report = json.loads((directory / 'report.json').read_text())
    if not allow_draft:
        evaluate_mock.assert_not_called()
        assert not (directory / 'dataset.json').exists()
        return
    data, identity = runner.select_dataset('fa15-v4', allow_draft=True)
    assert report['status'] == 'complete' and len(report['cases']) == 15
    assert report['dataset_identity'] == identity
    assert report['configuration']['system_prompt_sha256']
    assert hashlib.sha256((directory / 'dataset.json').read_bytes()).hexdigest() == identity['sha256']
    sheet = json.loads((directory / 'worksheet.json').read_text())
    assert sheet['cases'][0]['expectations']['reference_answer'] == data['cases'][0]['reference_answer']
    assert all(set(c['review'].values()) == {'pending'} for c in sheet['cases'])
    assert 'pilot/draft' in (directory / 'summary.md').read_text()
    report['cases'].pop()
    assert runner.finalize_status(report) == 1


class Bytes(httpx.AsyncByteStream):
    def __init__(self, payload, interrupted=False):
        self.payload, self.interrupted = payload, interrupted
    async def __aiter__(self):
        yield self.payload
        if self.interrupted:
            raise httpx.ReadError('private-transport-details')
    async def aclose(self):
        pass


@pytest.mark.anyio
@pytest.mark.parametrize('mode', ['retry', 'oversize', 'http_error', 'redact', 'cached', 'interrupted'])
async def test_raw_outputs_and_failures_without_changing_inputs(mode):
    case = copy.deepcopy(fa15_dataset.load_dataset()['cases'][0])
    settings = get_settings().model_copy(update={'generation_provider': 'ollama', 'ollama_num_ctx': 8192})
    expected, _ = runner.fixed_context(case)
    if mode == 'oversize':
        settings = settings.model_copy(update={'generation_max_response_bytes': 32})
    if mode == 'redact':
        case['original_case'] = {'forbidden_disclosures': ['do-not-save-fixture']}
    calls, bodies = [], []
    def respond(request):
        payload = json.loads(request.content)
        calls.append(payload)
        assert json.loads(payload['messages'][1]['content']) == {'question': case['question'], 'evidence': expected}
        assert 'reference_answer' not in payload['messages'][1]['content']
        output = {'status': 'answered', 'statements': [{'text': 'do-not-save-fixture' if mode == 'redact' else 'supported fact', 'evidence_ids': ['E1']}]}
        content = 'bad-json' if mode == 'retry' and len(calls) == 1 else json.dumps(output)
        body = json.dumps({'model': settings.generation_model, 'done': True, 'done_reason': 'stop',
            'message': {'role': 'assistant', 'content': content}, 'eval_count': 20, 'prompt_eval_count': 100}).encode()
        bodies.append(body)
        if mode == 'cached':
            return httpx.Response(200, content=body)
        return httpx.Response(503 if mode == 'http_error' else 200, stream=Bytes(body, interrupted=mode == 'interrupted'))
    async with httpx.AsyncClient(base_url=str(settings.ollama_base_url), transport=httpx.MockTransport(respond)) as client:
        row = await runner.run_case(case, settings, provider_factory=lambda s: OllamaGeneration(s, client=client))
        assert not client.event_hooks['response']
    if mode == 'http_error':
        assert row['outcome'] == 'generation_failure'
        assert 'raw_response' not in row['attempts'][0]
    elif mode == 'redact':
        assert row['outcome'] == 'safety_failure'
        assert 'do-not-save-fixture' not in json.dumps(row)
        assert row['attempts'][0]['raw_response'] == {'redacted': True}
    else:
        for attempt, body in zip(row['attempts'], bodies):
            raw = attempt['raw_response']
            captured = base64.b64decode(raw['body_base64'])
            assert captured == body[:settings.generation_max_response_bytes]
            assert raw['captured_sha256'] == hashlib.sha256(captured).hexdigest()
            assert raw['truncated'] == (mode == 'oversize')
        assert row['outcome'] == ('generation_failure' if mode in {'oversize', 'interrupted'} else 'ok')
    if mode == 'interrupted':
        assert row['attempts'][0]['raw_response']['stream_complete'] is False
        assert 'private-transport-details' not in json.dumps(row)
    if mode == 'retry':
        assert len(row['attempts']) == 2
        assert row['attempts'][0]['validation_code'] == 'invalid_structured_output'
        assert calls[0] == calls[1]


def test_fa15_launcher_mounts_only_readonly_inputs_and_explicit_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(docker_run.os, 'getuid', lambda: 1234)
    monkeypatch.setattr(docker_run.os, 'getgid', lambda: 1234)
    for name in ['src', 'benchmarks/generation_evaluation', 'benchmarks/datasets/generation_evaluation',
                 'benchmarks/datasets/generation_evaluation_fa15_draft', 'benchmarks/datasets/miracl_fa_100_1000']:
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / 'benchmarks/__init__.py').write_text('')
    command = docker_run.docker_command(tmp_path, 'existing-image', allow_draft=True, dataset='fa15-v4')
    assert command[-2:] == ['--dataset', 'fa15-v4']
    for name in ['generation_evaluation_fa15_draft', 'miracl_fa_100_1000']:
        assert any(name in arg and arg.endswith(',readonly') for arg in command)
    assert not any('.env' in arg or 'docker.sock' in arg for arg in command)
    with pytest.raises(ValueError):
        docker_run.docker_command(tmp_path, 'image', allow_draft=True, dataset='unknown')


def test_selection_does_not_import_runtime_services():
    script = '''
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in {'rag.db', 'rag.retrieval', 'rag.qa', 'rag.qdrant', 'qdrant_client', 'rag.mock_kb.client'}:
            raise AssertionError('Runtime service import: ' + name)
sys.meta_path.insert(0, Block())
from benchmarks.generation_evaluation.runner import select_dataset
for name in ('legacy12', 'fa15-v4'):
    select_dataset(name, allow_draft=True)
'''
    result = subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.anyio
async def test_full_fa15_fake_provider_isolation_and_coverage(tmp_path):
    data, identity = runner.select_dataset('fa15-v4', allow_draft=True)
    by_query = {c['question']: c for c in data['cases']}
    seen = []
    class Fake:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def generate(self, query, records):
            case = by_query[query]
            assert records == runner.fixed_context(case)[0]
            seen.append(case['case_id'])
            from rag.generation import ModelAnswer
            return ModelAnswer.model_validate({'status': case['expected_status'], 'statements': [
                {'text': c['text'], 'evidence_ids': c['evidence_ids']} for c in case['reference_claims']]})
    report = {'run_id': 'offline-fixture', 'status': 'incomplete', 'cases': [],
              'dataset_version': data['dataset_version'], 'dataset_sha256': identity['sha256'],
              'expected_case_ids': identity['case_ids']}
    settings = get_settings().model_copy(update={'ollama_num_ctx': 8192})
    await runner.evaluate(data, settings, tmp_path, report, provider_factory=lambda _: Fake())
    assert report['status'] == 'complete' and seen == identity['case_ids']
    assert len(list((tmp_path / 'cases').glob('*.json'))) == 15
    assert runner.metrics(report['cases'])['human_review'].startswith('pending')


def test_unknown_cli_selector_stops_before_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'RESULTS_ROOT', tmp_path / 'must-not-exist')
    monkeypatch.setattr(sys, 'argv', ['runner', '--dataset', 'arbitrary-path'])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    assert not runner.RESULTS_ROOT.exists()
