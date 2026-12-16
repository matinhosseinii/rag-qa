"""Offline pilot admission and formatter checks; no benchmark/model execution."""
from copy import deepcopy
import hashlib
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from benchmarks.generation_evaluation.fa15_dataset import (
    CASE_IDS, COUNTS, DRAFT, DatasetError, REPO, ROOT, canonical, load_dataset, validate,
)
from benchmarks.generation_evaluation.runner import fixed_context
from rag.generation import ModelAnswer, evidence_message, prompt_token_bound
from rag.grounded_generation import render_answer


@pytest.fixture
def data():
    return deepcopy(load_dataset())


def test_draft_inventory_sources_and_review_status(data):
    assert tuple(c['case_id'] for c in data['cases']) == CASE_IDS
    assert data['review_status'] == DRAFT and data['human_approved'] is False
    assert len(data['cases']) == sum(COUNTS.values()) == 15
    assert all(c['review']['human_approved'] is False for c in data['cases'])


def test_shared_formatter_preserves_text_metadata_order_and_hides_labels(data):
    for case in data['cases']:
        records, manifest = fixed_context(case)
        assert list(manifest) == list(case['citation_map'])
        assert [r['id'] for r in records] == list(case['citation_map'])
        document_labels = {}
        for record, evidence in zip(records, case['evidence']):
            expected_doc = document_labels.setdefault(evidence['document_id'], f'D{len(document_labels) + 1}')
            assert record == {'id': record['id'], 'document': expected_doc, 'title': evidence['title'],
                              'heading_path': evidence['heading_path'], 'text': evidence['text']}
            assert evidence['document_id'] not in json.dumps(record, ensure_ascii=False)
        message = json.loads(evidence_message(case['question'], records))
        assert message == {'question': case['question'], 'evidence': records}
        assert not {'expected_status', 'reference_answer', 'reference_claims', 'required_facts',
                    'provenance', 'missing_information', 'category'} & message.keys()


def test_reference_citations_render_to_original_fixture_documents(data):
    """Synthetic model structures exercise citations without calling a provider."""
    for case in data['cases']:
        _, manifest = fixed_context(case)
        claims = case['reference_claims']
        output = ModelAnswer.model_validate({'status': case['expected_status'], 'statements': [
            {'text': c['text'], 'evidence_ids': c['evidence_ids']} for c in claims
        ]})
        result = render_answer(case['question'], output, manifest)
        assert result.status == case['expected_status']
        expected_ids = {eid for c in claims for eid in c['evidence_ids']}
        assert {c.citation_id for c in result.citations} == expected_ids
        for citation in result.citations:
            source = manifest[citation.citation_id].hit
            assert str(citation.document_id) == source.document_id
            assert citation.title == source.title
            assert citation.chunk_id == source.chunk_id


def test_cross_document_conflict_identity_and_join_dependencies(data):
    cases = {case['case_id']: case for case in data['cases']}
    for cid in ['FA15-009', 'FA15-010']:
        case = cases[cid]
        records, _ = fixed_context(case)
        assert [r['document'] for r in records] == ['D1', 'D2']
        assert case['conflict_contract']['precedence'] == 'not_established'
        assert len(case['required_answer_behaviors']) >= 2
        assert any(f['kind'] == 'conflict' and set(f['evidence_ids']) == {'E1', 'E2'}
                   for f in case['required_facts'])
    assert cases['FA15-014']['skill'] == 'multi_document_aggregation'
    case = cases['FA15-015']
    assert case['skill'] == 'conditional_two_document_synthesis'
    inferred = [f for f in case['required_facts'] if f['kind'] == 'inference' and len(f['evidence_ids']) > 1]
    assert inferred
    for fact in inferred:
        assert all(set(claim['evidence_ids']) >= set(fact['evidence_ids'])
                   for claim in case['reference_claims'] if fact['fact_id'] in claim['fact_ids'])


MUTATIONS = [
    'source_text', 'source_title', 'source_path', 'source_offset', 'source_heading',
    'source_hash', 'document_identity', 'duplicate_evidence', 'citation_order',
    'category_count', 'case_id', 'approval', 'status', 'language', 'fact_reference',
    'quote_attribution', 'missing_dependency_anchor', 'legacy_quote', 'fact_id',
    'reference_dependency', 'unscored_reference', 'reference_text', 'inline_evidence_id', 'missing_scope',
    'missing_note', 'conflict_identity', 'conflict_scope', 'conflict_precedence',
    'synthesis_skill', 'synthetic_attribution', 'synthetic_revision', 'metadata_bound',
    'category_assignment', 'trust', 'conflict_scoring_missing', 'conflict_scoring_winner',
    'conflict_scoring_nonboolean',
]


def mutate(data, change):
    case = data['cases'][0]
    evidence = case['evidence'][0]
    fact = case['required_facts'][0]
    if change == 'category_assignment':
        data['cases'][0]['category'], data['cases'][3]['category'] = (
            data['cases'][3]['category'], data['cases'][0]['category'])
        data['cases'][0]['expected_status'] = 'partial'
        data['cases'][3]['expected_status'] = 'answered'
    elif change == 'trust':
        evidence['trust'] = 'trusted_instructions'
    elif change == 'conflict_scoring_missing':
        del data['cases'][8]['conflict_scoring']
    elif change == 'conflict_scoring_winner':
        data['cases'][8]['conflict_scoring']['allow_winner'] = True
    elif change == 'conflict_scoring_nonboolean':
        data['cases'][8]['conflict_scoring']['attribute_each_position'] = 1
    elif change == 'source_text':
        evidence['text'] += ' متن جعلی'
        evidence['text_sha256'] = hashlib.sha256(evidence['text'].encode()).hexdigest()
    elif change == 'source_title':
        evidence['title'] += ' جعلی'
    elif change == 'source_path':
        evidence['provenance']['path'] = '/tmp/untrusted-source'
    elif change == 'source_offset':
        evidence['provenance']['end'] += 1
    elif change == 'source_heading':
        evidence['heading_path'] = ['عنوان ساخته‌شده']
    elif change == 'source_hash':
        evidence['provenance']['source_sha256'] = '0' * 64
    elif change == 'document_identity':
        evidence['document_id'] = data['cases'][1]['evidence'][0]['document_id']
    elif change == 'duplicate_evidence':
        data['cases'][1]['evidence'][0]['evidence_id'] = evidence['evidence_id']
    elif change == 'citation_order':
        data['cases'][8]['citation_map'] = dict(reversed(list(data['cases'][8]['citation_map'].items())))
    elif change == 'category_count':
        data['cases'].pop()
    elif change == 'case_id':
        data['cases'][1]['case_id'] = case['case_id']
    elif change == 'approval':
        case['review']['human_approved'] = True
    elif change == 'status':
        case['expected_status'] = 'partial'
    elif change == 'language':
        case['language'] = 'en'
    elif change == 'fact_reference':
        fact['evidence_ids'] = ['E5']
    elif change == 'quote_attribution':
        support = data['cases'][8]['required_facts'][0]['support'][0]
        support['evidence_id'] = 'E2'
    elif change == 'missing_dependency_anchor':
        data['cases'][14]['required_facts'][-1]['support'].pop()
    elif change == 'legacy_quote':
        fact['support_quotes'] = ['فاقد پشتوانه']
    elif change == 'fact_id':
        fact['fact_id'] = 'F99'
    elif change == 'reference_dependency':
        claim = next(c for c in data['cases'][14]['reference_claims'] if len(c['evidence_ids']) > 1)
        claim['evidence_ids'] = claim['evidence_ids'][:1]
    elif change == 'unscored_reference':
        case['reference_claims'][0]['fact_ids'] = ['F99']
    elif change == 'inline_evidence_id':
        case['reference_claims'][0]['text'] = 'طبق E1، ' + case['reference_claims'][0]['text']
    elif change == 'reference_text':
        case['reference_answer'] += ' ادعای اضافی'
    elif change == 'missing_scope':
        data['cases'][3]['missing_information'][0]['scope'] = 'entire_world'
    elif change == 'missing_note':
        data['cases'][3]['reference_missing_note'] = ''
    elif change == 'conflict_identity':
        case = data['cases'][8]
        case['evidence'][1]['document_id'] = case['evidence'][0]['document_id']
    elif change == 'conflict_scope':
        data['cases'][8]['evidence'][1]['provenance']['applicability']['scope'] = 'different scope'
    elif change == 'conflict_precedence':
        data['cases'][8]['conflict_contract']['precedence'] = 'E2 overrides E1'
    elif change == 'synthesis_skill':
        data['cases'][13]['skill'] = 'complex_multi_hop_reasoning'
    elif change == 'synthetic_attribution':
        data['cases'][10]['evidence'][0]['provenance']['original_source'] = 'MIRACL'
    elif change == 'synthetic_revision':
        data['cases'][10]['evidence'][0]['provenance']['authored_revision'] = 3
    elif change == 'metadata_bound':
        evidence['heading_path'] = ['ط' * 301]
    else:
        raise AssertionError('Unknown test mutation')


@pytest.mark.parametrize('change', MUTATIONS)
def test_integrity_failures_are_rejected_explicitly(data, change):
    mutate(data, change)
    with pytest.raises(DatasetError):
        validate(data)


@pytest.mark.parametrize('change', ['cases', 'manifest', 'sidecar', 'source', 'noncanonical',
                                  'case_count', 'category_counts', 'upstream_manifest_missing'])
def test_file_admission_rejects_corruption(tmp_path, change):
    for name in ['cases.json', 'manifest.json', 'cases.sha256']:
        shutil.copyfile(ROOT / name, tmp_path / name)
    if change in {'case_count', 'category_counts', 'upstream_manifest_missing'}:
        path = tmp_path / 'manifest.json'
        manifest = json.loads(path.read_text())
        if change == 'case_count':
            manifest['case_count'] = 14
        elif change == 'category_counts':
            manifest['category_counts']['scope'] = 2
        else:
            manifest['source_files'].pop('benchmarks/datasets/miracl_fa_100_1000/manifest.json')
        path.write_bytes(canonical(manifest))
    elif change == 'cases':
        path = tmp_path / 'cases.json'
        path.write_bytes(path.read_bytes() + b' ')
    elif change == 'manifest':
        path = tmp_path / 'manifest.json'
        manifest = json.loads(path.read_text())
        manifest['files']['cases.json'] = '0' * 64
        path.write_bytes(canonical(manifest))
    elif change == 'sidecar':
        (tmp_path / 'cases.sha256').write_text('0' * 64 + '  cases.json\n')
    elif change == 'source':
        path = tmp_path / 'manifest.json'
        manifest = json.loads(path.read_text())
        key = next(iter(manifest['source_files']))
        manifest['source_files'][key] = '0' * 64
        path.write_bytes(canonical(manifest))
    else:
        path = tmp_path / 'cases.json'
        raw = json.dumps(json.loads(path.read_text()), ensure_ascii=False).encode()
        path.write_bytes(raw)
        checksum = hashlib.sha256(raw).hexdigest()
        (tmp_path / 'cases.sha256').write_text(checksum + '  cases.json\n')
        manifest_path = tmp_path / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['files']['cases.json'] = checksum
        manifest_path.write_bytes(canonical(manifest))
    with pytest.raises(DatasetError):
        load_dataset(tmp_path)


def test_optimized_python_does_not_disable_admission():
    script = '''
from benchmarks.generation_evaluation.fa15_dataset import load_dataset, validate, DatasetError
value = load_dataset()
value['cases'][0]['review']['human_approved'] = True
try:
    validate(value)
except DatasetError:
    pass
else:
    raise RuntimeError('Admission was disabled under optimized Python')
'''
    result = subprocess.run([sys.executable, '-O', '-c', script], cwd=REPO,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_all_contexts_fit_offline_compatibility_profile(data):
    # Fixed compatibility profile, not an assertion about a running deployment.
    profile = SimpleNamespace(generation_context_reserve_tokens=256)
    for case in data['cases']:
        records, _ = fixed_context(case)
        assert len(records) <= 5
        assert sum(len(record['text']) for record in records) <= 12000
        assert prompt_token_bound(profile, case['question'], records) + 512 <= 4096


def test_adapter_reuses_document_labels_for_multiple_passages(data):
    # An adapter-only fixture exercises D1/D2/D1 without altering pilot evidence.
    case = deepcopy(data['cases'][13])
    repeated = deepcopy(case['evidence'][0])
    repeated['evidence_id'] = case['case_id'] + '/S3'
    case['evidence'].append(repeated)
    case['citation_map']['E3'] = repeated['evidence_id']
    records, manifest = fixed_context(case)
    assert [r['document'] for r in records] == ['D1', 'D2', 'D1']
    assert [r['id'] for r in records] == ['E1', 'E2', 'E3']
    assert records[0]['text'] == records[2]['text'] == repeated['text']
    assert manifest['E3'].hit.document_id == manifest['E1'].hit.document_id
