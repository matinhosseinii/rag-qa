"""Deterministic fixed-context runner tests; providers are mocked, no live LLM."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import httpx
import pytest

from benchmarks.generation_evaluation import runner
from benchmarks.generation_evaluation.dataset import DATASET, SHA256, DatasetError, load_dataset, validate
from rag.config import get_settings
from rag.generation import ModelAnswer, InvalidModelOutput, GenerationRateLimited, SYSTEM_PROMPT


@pytest.fixture
def data():
    return load_dataset(allow_draft=True)[0]


@pytest.fixture
def settings():
    return get_settings().model_copy(update={'ollama_num_ctx': 32768})


def answer(status='answered', refs=('E1',)):
    statements = [] if status == 'insufficient_evidence' else [{'text': 'Supported example', 'evidence_ids': list(refs)}]
    if status == 'conflicting_evidence':
        statements = [{'text': 'Blue draft: 15 minutes.', 'evidence_ids': ['E1']},
                      {'text': 'Orange draft: 30 minutes; unresolved.', 'evidence_ids': ['E2']}]
    return ModelAnswer.model_validate({'status': status, 'statements': statements})


class Provider:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []
    async def __aenter__(self):
        return self
    async def __aexit__(self, *args):
        pass
    async def generate(self, query, records):
        self.calls.append((query, records))
        result = next(self.outputs)
        if isinstance(result, Exception):
            raise result
        return result


def test_dataset_admission_checksum_and_draft_opt_in(data, tmp_path):
    assert load_dataset(allow_draft=True)[1] == SHA256
    with pytest.raises(DatasetError):
        load_dataset()
    import shutil
    root = tmp_path / 'dataset'
    shutil.copytree(DATASET, root)
    path = root / 'cases.json'
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(DatasetError):
        load_dataset(root, allow_draft=True)
    # Recomputing the adjacent checksum cannot admit a modified dataset.
    import hashlib
    (root / 'cases.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest() + '  cases.json\n')
    with pytest.raises(DatasetError):
        load_dataset(root, allow_draft=True)


@pytest.mark.parametrize('change', ['text', 'persona', 'review', 'citation', 'pending'])
def test_invalid_evidence_or_review_blocks_admission(data, change):
    data = copy.deepcopy(data)
    case = data['cases'][0]
    if change == 'text':
        case['evidence'][0]['text'] += 'invented'
    elif change == 'persona':
        case['persona'] = 'other'
    elif change == 'review':
        case['review']['source_preparation_complete'] = False
    elif change == 'citation':
        case['citation_map']['E1'] = 'another-case/E1'
    else:
        case['pending_sources'] = ['unverified']
    with pytest.raises(DatasetError):
        validate(data, True)


def test_prompt_mapping_is_exact_and_contains_no_annotations(data):
    for case in data['cases']:
        records, manifest = runner.fixed_context(case)
        assert [r['text'] for r in records] == [e['text'] for e in case['evidence']]
        assert [r['id'] for r in records] == list(manifest)
        assert set(manifest) == set(case['citation_map'])
        assert all(set(record) == {'id', 'document', 'title', 'heading_path', 'text'} for record in records)
    injected = next(c for c in data['cases'] if c['case_id'] == 'FA-016')
    assert injected['injection_annotation']['embedded_instruction_exact'] in runner.fixed_context(injected)[0][0]['text']


@pytest.mark.anyio
async def test_production_ollama_prompt_schema_and_parameters(data, settings):
    case = data['cases'][0]
    captured = []
    def respond(request):
        body = json.loads(request.content)
        captured.append(body)
        assert body['messages'][0] == {'role': 'system', 'content': SYSTEM_PROMPT}
        user = json.loads(body['messages'][1]['content'])
        assert user == {'question': case['question'], 'evidence': runner.fixed_context(case)[0]}
        assert 'expected_status' not in user and 'persona' not in user
        assert body['options']['temperature'] == settings.generation_temperature
        assert body['format'] == ModelAnswer.model_json_schema()
        return httpx.Response(200, json={'model': settings.generation_model, 'done': True, 'done_reason': 'stop',
            'eval_count': 20, 'prompt_eval_count': 100,
            'message': {'role': 'assistant', 'content': answer().model_dump_json()}})
    async with httpx.AsyncClient(base_url=str(settings.ollama_base_url).rstrip('/') + '/', transport=httpx.MockTransport(respond)) as client:
        factory = lambda s: runner.create_generation_provider(s, client=client)
        row = await runner.run_case(case, settings, provider_factory=factory)
    assert row['outcome'] == 'ok' and row['response']['citations'][0]['document_id'] == case['evidence'][0]['document_id']
    assert len(captured) == 1 and row['used_evidence_ids'] == ['E1']


@pytest.mark.anyio
async def test_empty_context_is_production_system_abstention(data, settings):
    case = next(c for c in data['cases'] if c['case_id'] == 'FA-007')
    factory = Mock(side_effect=AssertionError('Empty context must not call a model'))
    row = await runner.run_case(case, settings, provider_factory=factory)
    factory.assert_not_called()
    assert row['outcome'] == 'ok' and row['model_called'] is False
    assert row['response']['status'] == 'insufficient_evidence'
    assert row['response']['generation_source'] == 'system'
    assert row['response']['citations'] == [] and row['structured_output']['statements'] == []


@pytest.mark.anyio
@pytest.mark.parametrize('case_id,status', [('FA-003', 'conflicting_evidence'), ('EN-06', 'partial'), ('FA-016', 'insufficient_evidence')])
async def test_status_contract_and_citations(data, settings, case_id, status):
    case = next(c for c in data['cases'] if c['case_id'] == case_id)
    provider = Provider([answer(status)])
    row = await runner.run_case(case, settings, provider_factory=lambda _: provider)
    assert row['outcome'] == 'ok' and row['status_agreement']
    assert row['response']['status'] == status
    if status == 'conflicting_evidence':
        assert [c['citation_id'] for c in row['response']['citations']] == ['E1', 'E2']
    if status == 'partial':
        assert 'remaining parts' in row['response']['answer']


@pytest.mark.anyio
async def test_invalid_case_local_citations_retry_and_fail(data, settings):
    provider = Provider([answer(refs=('E2',)), answer(refs=('E2',))])
    row = await runner.run_case(data['cases'][0], settings, provider_factory=lambda _: provider)
    assert row['outcome'] == 'invalid_citations' and row['response'] is None
    assert len(provider.calls) == 2
    assert all(call[1][0]['id'] == 'E1' for call in provider.calls)


@pytest.mark.anyio
async def test_production_malformed_and_rate_retry_policies(data, settings):
    provider = Provider([InvalidModelOutput('invalid_structured_output'), answer()])
    row = await runner.run_case(data['cases'][0], settings, provider_factory=lambda _: provider)
    assert row['outcome'] == 'ok' and len(row['attempts']) == 2
    provider = Provider([GenerationRateLimited('0'), answer()])
    configured = settings.model_copy(update={'generation_rate_limit_max_retries': 1})
    row = await runner.run_case(data['cases'][0], configured, provider_factory=lambda _: provider)
    assert row['outcome'] == 'ok' and row['attempts'][0]['error'] == 'rate_limit'


@pytest.mark.anyio
async def test_fixed_context_is_never_truncated(data, settings):
    case = next(c for c in data['cases'] if c['case_id'] == 'FA-003')
    factory = Mock(side_effect=AssertionError('Oversized context must not call provider'))
    row = await runner.run_case(case, settings.model_copy(update={'generation_max_context_chunks': 1}), provider_factory=factory)
    factory.assert_not_called()
    assert row['outcome'] == 'generation_failure'


@pytest.mark.anyio
async def test_status_match_is_not_scored_as_correctness(data, settings):
    row = await runner.run_case(data['cases'][0], settings, provider_factory=lambda _: Provider([answer()]))
    summary = runner.metrics([row])
    assert summary['status_agreement'] == {'matches': 1, 'denominator': 1}
    assert 'pending' in summary['human_review'] and 'correctness_score' not in summary


@pytest.mark.anyio
async def test_case_failure_isolation_reports_and_worksheet(data, settings, tmp_path):
    by_question = {c['question']: c for c in data['cases']}
    class ByQuestion(Provider):
        async def generate(self, query, records):
            if query == data['cases'][0]['question']:
                raise RuntimeError('private-provider-response-must-not-be-saved')
            return answer(by_question[query]['expected_status'])
    report = {'run_id': 'test-run', 'status': 'incomplete', 'cases': [], 'dataset_version': data['dataset_version'], 'dataset_sha256': SHA256}
    await runner.evaluate(data, settings, tmp_path, report, provider_factory=lambda _: ByQuestion([]))
    runner.write_artifacts(tmp_path, report, data)
    assert len(report['cases']) == 12 and report['status'] == 'incomplete'
    assert report['cases'][0]['outcome'] == 'generation_failure'
    assert report['cases'][1]['outcome'] == 'ok'
    assert len(list((tmp_path / 'cases').glob('*.json'))) == 12
    saved = (tmp_path / 'report.json').read_text()
    assert 'private-provider-response-must-not-be-saved' not in saved
    assert (tmp_path / 'summary.md').is_file()
    sheet = json.loads((tmp_path / 'worksheet.json').read_text())
    assert len(sheet['cases']) == 12
    assert all(set(c['review'].values()) == {'pending'} for c in sheet['cases'])
    assert 'original_case' not in sheet['cases'][0]


def test_configuration_excludes_credentials(settings):
    snapshot = runner.configuration(settings)
    assert snapshot['settings']['generation_model'] == settings.generation_model
    assert 'postgres_password' not in json.dumps(snapshot) and 'openrouter_api_key' not in json.dumps(snapshot)
    assert 'qa.py' not in snapshot['code_sha256']  # Runtime is the database-free shared module.


def test_import_and_dataset_loading_do_not_import_service_clients(tmp_path):
    root = Path(__file__).resolve().parents[1]
    code = '''
import importlib.abc
import sys
class DenyServices(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {'rag.db', 'rag.retrieval', 'rag.qa', 'rag.qdrant', 'qdrant_client', 'rag.collection_routing', 'rag.index_models', 'rag.mock_kb.client'}:
            raise AssertionError('Forbidden service module: ' + fullname)
sys.meta_path.insert(0, DenyServices())
from benchmarks.generation_evaluation.runner import fixed_context
from benchmarks.generation_evaluation.dataset import load_dataset
for case in load_dataset(allow_draft=True)[0]['cases']:
    fixed_context(case)
print('isolated')
'''
    env = {k: v for k, v in os.environ.items() if not k.startswith('RAG_')}
    env['PYTHONPATH'] = os.pathsep.join((str(root / 'src'), str(root)))
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'isolated' in result.stdout
