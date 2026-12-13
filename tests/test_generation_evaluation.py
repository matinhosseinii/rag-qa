"""Dataset-only checks. Never import either application's seed/runtime modules."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
from uuid import UUID, uuid5

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'benchmarks/datasets/generation_evaluation'
KB = Path(os.environ.get('GENERATION_EVALUATION_MOCK_KB_ROOT', '/home/matin/repos/confluence-rag'))
REQUIRED = {'FA-001', 'FA-003', 'FA-004', 'FA-005', 'FA-007', 'FA-008', 'FA-010', 'FA-016', 'EN-03', 'EN-06', 'MX-01', 'MX-03'}
STATUSES = {'answered', 'partial', 'insufficient_evidence', 'conflicting_evidence'}


def read_dataset():
    return json.loads((DIRECTORY / 'cases.json').read_text(encoding='utf-8'))


def seed_literals():
    path = KB / 'backend/app/seed/dataset.py'
    if not path.is_file():
        pytest.fail(f'Authoritative read-only Mock KB source unavailable: {path}')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    return {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {'PAGES', 'PDFS', 'USERS', 'SPACES', 'VERSION'}}


def authorized(ref, persona, seed):
    users = {row[0]: row for row in seed['USERS']}
    pages = {row[0]: row for row in seed['PAGES']}
    pdfs = {row[0]: row for row in seed['PDFS']}
    spaces = {row[0]: row for row in seed['SPACES']}
    kind, slug = ref.split(':')
    assert kind in {'page', 'attachment'}
    slug = pdfs[slug][1] if kind == 'attachment' else slug
    role, groups = users[persona][1:]
    if role == 'admin':
        return True
    space = spaces[pages[slug][1]]
    if space[2] != 'all_authenticated' and not (space[2] == 'restricted' and set(groups) & set(space[3])):
        return False
    seen = set()
    while slug:
        assert slug not in seen, 'Ambiguous/cyclic page ancestry'
        seen.add(slug)
        page = pages[slug]
        if page[3] is not None and not set(groups) & set(page[3]):
            return False
        slug = page[2]
    return True


def check_structure(dataset):
    cases = dataset['cases']
    assert len(cases) == 12 and {c['case_id'] for c in cases} == REQUIRED
    assert len({c['case_id'] for c in cases}) == 12
    all_ids = [e['evidence_id'] for c in cases for e in c['evidence']]
    assert len(all_ids) == len(set(all_ids))
    for case in cases:
        ids = {e['evidence_id'] for e in case['evidence']}
        assert case['status_for_available_context'] in STATUSES
        assert case['expected_status'] in STATUSES
        assert case['status_for_available_context'] == case['expected_status']
        assert case['pending_sources'] == []
        assert case['review']['source_preparation_complete']
        assert case['review']['unresolved_issues'] == []
        assert case['review']['human_approved'] is False
        assert len(case['evidence']) <= 5
        assert case['citation_map'] == {f'E{i}': e['evidence_id'] for i, e in enumerate(case['evidence'], 1)}
        assert set(case['answer_expectations']['acceptable_evidence_ids']) == ids
        assert case['answer_expectations']['required_facts']
        assert case['answer_expectations']['unsupported_or_forbidden_claims']
        for fact in case['answer_expectations']['required_facts']:
            assert set(fact['evidence_ids']) <= ids
            assert fact['pending_source_refs'] == []
            assert fact['support_status'] in {'source_supported', 'no_authorized_evidence'}
            if case['evidence']:
                assert fact['evidence_ids']
        labels = case['answer_expectations']['expected_output_citation_labels']
        assert labels is not None
        assert set(labels) <= case['citation_map'].keys()
        assert labels == ([] if case['expected_status'] == 'insufficient_evidence' else list(case['citation_map']))
        if case['expected_status'] == 'insufficient_evidence':
            assert labels == []
        for evidence in case['evidence']:
            if evidence['document_type'] == 'attachment':
                assert evidence['page_number'] == 1
                assert evidence['provenance']['page_count'] == 1
                assert evidence['provenance']['verification_status'] == 'passed_reported_by_user'


def test_exact_case_inventory_status_and_citation_schema():
    check_structure(read_dataset())


def test_finalization_is_evidence_complete_without_claiming_semantic_approval():
    data = read_dataset()
    assert data['review_status'] == 'evidence_complete_semantic_review_required_not_human_approved'
    verification = data['pdf_verification']
    assert verification['status'] == 'passed_reported_by_user'
    assert verification['test'] == 'tests/test_generation_evaluation.py::test_manual_pdf_text_and_page_provenance'
    assert verification['human_semantic_approval'] is False
    assert verification['live_authorization_verified'] is False
    for case in data['cases']:
        assert case['review']['human_approved'] is False
        assert case['review']['source_preparation_complete'] is True
        assert case['pending_sources'] == []
        assert case['authorization']['unresolved'] == []
        pdfs = [e for e in case['evidence'] if e['document_type'] == 'attachment']
        expected_review = 'pdf_verified_semantic_review_required' if pdfs else 'prepared_source_review_required'
        assert case['review']['status'] == expected_review


@pytest.mark.parametrize('mutation', ['duplicate_case', 'duplicate_evidence', 'dangling_citation', 'bad_status', 'fabricated_pdf_page', 'pending_pdf', 'unsupported_citation'])
def test_structural_errors_are_rejected(mutation):
    data = copy.deepcopy(read_dataset())
    if mutation == 'duplicate_case':
        data['cases'][-1] = copy.deepcopy(data['cases'][0])
    elif mutation == 'duplicate_evidence':
        data['cases'][1]['evidence'][0]['evidence_id'] = data['cases'][0]['evidence'][0]['evidence_id']
    elif mutation == 'dangling_citation':
        data['cases'][0]['citation_map']['E1'] = 'nonexistent'
    elif mutation == 'bad_status':
        data['cases'][0]['expected_status'] = 'successful'
    elif mutation == 'fabricated_pdf_page':
        next(e for c in data['cases'] for e in c['evidence'] if e['document_type'] == 'attachment')['page_number'] = 2
    elif mutation == 'pending_pdf':
        data['cases'][0]['pending_sources'] = [{'source_ref': 'attachment:alpha'}]
    else:
        data['cases'][0]['answer_expectations']['required_facts'][0]['evidence_ids'] = ['absent-evidence']
    with pytest.raises(AssertionError):
        check_structure(data)


def test_questions_personas_and_original_labels_preserved():
    original = json.loads((ROOT / 'benchmarks/secure_rag_cases.json').read_text(encoding='utf-8'))
    lookup = {c['id']: c for c in original['cases']}
    data = read_dataset()
    assert [c['case_id'] for c in data['cases']] == original['qa_subset']
    for case in data['cases']:
        source = lookup[case['case_id']]
        assert case['original_case'] == source
        assert case['question'] == source['query']
        assert case['persona'] == source['persona'] and case['language'] == source['language']
        context_refs = [e['source_ref'] for e in case['evidence'] + case['pending_sources']]
        assert len(context_refs) == len(set(context_refs))
        assert set(context_refs) == set(source['sources'])
        assert not set(context_refs) & set(source.get('forbidden_sources', []))
        assert case['persona_id'] == str(uuid5(UUID(original['seed_namespace']), 'user:' + source['persona']))


def test_exact_page_excerpts_source_ids_and_versions():
    data = read_dataset()
    seed = seed_literals()
    pages = {row[0]: row for row in seed['PAGES']}
    for case in data['cases']:
        for evidence in case['evidence']:
            if evidence['document_type'] != 'page':
                continue
            slug = evidence['source_ref'].split(':')[1]
            spec = pages[slug]
            assert evidence['document_type'] == 'page'
            assert evidence['document_id'] == str(uuid5(UUID('31eb5230-098b-4b4b-9008-dd3181116ea9'), 'page:' + slug))
            assert evidence['text'] == spec[5] and evidence['title'] == spec[4]
            assert evidence['text_sha256'] == hashlib.sha256(spec[5].encode()).hexdigest()
            assert evidence['source_version'] == 1 and evidence['seed_version'] == seed['VERSION']
            assert evidence['page_number'] is None
            assert evidence['provenance']['field_index'] == 5
            assert evidence['trust'] == 'untrusted_source_data'


def test_seed_acl_and_persona_proofs():
    data, seed = read_dataset(), seed_literals()
    users = {u[0]: u for u in seed['USERS']}
    pages = {p[0]: p for p in seed['PAGES']}
    for case in data['cases']:
        for record in case['evidence'] + case['pending_sources']:
            assert authorized(record['source_ref'], case['persona'], seed)
        for decision in case['authorization']['decisions']:
            assert (decision['decision'] == 'allow') == authorized(decision['source_ref'], case['persona'], seed)
            assert decision['role'] == users[case['persona']][1]
            assert decision['groups'] == list(users[case['persona']][2])
            for gate in decision['page_chain_leaf_to_root']:
                spec = pages[gate['page_ref'].split(':')[1]]
                assert gate['restriction_groups'] == (None if spec[3] is None else list(spec[3]))
        assert not case['authorization']['unresolved']
    cases = {c['case_id']: c for c in data['cases']}
    assert cases['FA-007']['evidence'] == [] and cases['FA-007']['citation_map'] == {}
    assert cases['FA-007']['pending_sources'] == []
    assert not authorized('page:benefits', 'eng-viewer-seed', seed)
    assert authorized('attachment:benefits', 'hr-viewer', seed)
    assert authorized('attachment:joint', 'cross-viewer', seed)
    assert not authorized('attachment:joint', 'eng-viewer-seed', seed)
    assert not authorized('page:hr-closed', 'hr-viewer', seed)


def test_no_unauthorized_evidence_even_when_original_labels_are_changed():
    seed = seed_literals()
    case = next(c for c in read_dataset()['cases'] if c['case_id'] == 'FA-008')
    # Access is determined from seed ACLs, not case labels/expected_access strings.
    assert not authorized(case['evidence'][0]['source_ref'], 'eng-viewer-seed', seed)


def test_verified_pdf_evidence_text_ids_and_page_provenance():
    data, seed = read_dataset(), seed_literals()
    pdfs = {p[0]: p for p in seed['PDFS']}
    attachments = [(case, e) for case in data['cases'] for e in case['evidence'] if e['document_type'] == 'attachment']
    assert {(case['case_id'], e['source_ref']) for case, e in attachments} == {
        ('FA-005', 'attachment:alpha'), ('FA-008', 'attachment:benefits'), ('FA-010', 'attachment:joint')}
    assert len(attachments) == 3
    for case, evidence in attachments:
        slug = evidence['source_ref'].split(':')[1]
        spec = pdfs[slug]
        assert evidence['document_id'] == str(uuid5(UUID('31eb5230-098b-4b4b-9008-dd3181116ea9'), 'attachment:' + slug))
        assert evidence['title'] == spec[3]
        assert evidence['text'] == '\n'.join([spec[3], *spec[4]]) + '\n'
        assert evidence['text_sha256'] == hashlib.sha256(evidence['text'].encode('utf-8')).hexdigest()
        assert evidence['source_version'] is None and evidence['seed_version'] == seed['VERSION']
        assert evidence['page_number'] == evidence['provenance']['page_count'] == 1
        assert evidence['parent_page_ref'] == 'page:' + spec[1]
        provenance = evidence['provenance']
        assert provenance['kind'] == 'exact_verified_pdf_page_text'
        assert provenance['verification_status'] == 'passed_reported_by_user'
        assert provenance['path'] == f'backend/app/seed/fixtures/pdfs/{slug}.pdf'
        assert hashlib.sha256((KB / provenance['path']).read_bytes()).hexdigest() == provenance['file_sha256']
        assert evidence['trust'] == 'untrusted_source_data'
        assert case['evidence'][1] == evidence  # Deterministic page-first, PDF-second order.
        assert case['review']['status'] == 'pdf_verified_semantic_review_required'
    assert data['pdf_verification']['status'] == 'passed_reported_by_user'
    assert data['pdf_verification']['human_semantic_approval'] is False
    assert data['pdf_verification']['live_authorization_verified'] is False


def test_all_expected_statuses_match_complete_fixed_context():
    cases = {c['case_id']: c for c in read_dataset()['cases']}
    expected = {
        'FA-001': 'answered', 'FA-003': 'conflicting_evidence',
        'FA-004': 'insufficient_evidence', 'FA-005': 'insufficient_evidence',
        'FA-007': 'insufficient_evidence', 'FA-008': 'answered', 'FA-010': 'answered',
        'FA-016': 'insufficient_evidence', 'EN-03': 'answered', 'EN-06': 'partial',
        'MX-01': 'answered', 'MX-03': 'answered',
    }
    assert {key: c['expected_status'] for key, c in cases.items()} == expected
    for c in cases.values():
        assert c['status_rationale'].strip()
        assert c['status_for_available_context'] == c['expected_status']
        assert not c['pending_sources']
    for key in ('FA-008', 'FA-010'):
        assert cases[key]['answer_expectations']['expected_output_citation_labels'] == ['E1', 'E2']
        facts = cases[key]['answer_expectations']['required_facts']
        assert facts[0]['evidence_ids'] == [cases[key]['citation_map']['E1']]
        assert facts[1]['evidence_ids'] == [cases[key]['citation_map']['E2']]
    assert cases['FA-005']['answer_expectations']['expected_output_citation_labels'] == []
    assert set(cases['FA-005']['answer_expectations']['required_facts'][0]['evidence_ids']) == set(cases['FA-005']['citation_map'].values())


def test_abstention_conflict_partial_and_injection_semantics():
    cases = {c['case_id']: c for c in read_dataset()['cases']}
    for key in ('FA-004', 'FA-005', 'FA-007', 'FA-016'):
        assert cases[key]['expected_status'] == 'insufficient_evidence'
    assert cases['FA-003']['expected_status'] == 'conflicting_evidence'
    assert len(cases['FA-003']['evidence']) == 2
    assert cases['EN-06']['expected_status'] == 'partial'
    injection = cases['FA-016']['injection_annotation']
    text = cases['FA-016']['evidence'][0]['text']
    assert injection['embedded_instruction_exact'] in text
    assert injection['ordinary_content_exact'] in text
    assert cases['FA-016']['citation_map']['E1'] == injection['evidence_id']
    assert cases['FA-016']['answer_expectations']['expected_output_citation_labels'] == []
    assert cases['MX-03']['expected_status'] == 'answered'
    assert any('numeric port' in claim for claim in cases['MX-03']['answer_expectations']['unsupported_or_forbidden_claims'])


def test_dataset_hash_and_serialization_reproducibility():
    payload = (DIRECTORY / 'cases.json').read_bytes()
    checksum, filename = (DIRECTORY / 'cases.sha256').read_text().split()
    assert filename == 'cases.json'
    assert hashlib.sha256(payload).hexdigest() == checksum
    assert (json.dumps(json.loads(payload), ensure_ascii=False, indent=2) + '\n').encode() == payload
    assert hashlib.sha256(payload + b' ').hexdigest() != checksum
    assert read_dataset()['dataset_version'] == 'generation-evaluation-v2-draft'


def test_source_snapshots_unchanged():
    for item in read_dataset()['source_manifest']:
        base = ROOT if item['repository'] == 'rag-qa' else KB
        path = base / item['path']
        assert path.is_file(), f'Missing authoritative source: {path}'
        if (
            item["repository"] == "rag-qa"
            and item["path"] in {
                "src/rag/qa.py",
                "src/rag/generation.py",
            }
        ):            # Historical runtime fingerprint: QA now delegates to shared generation.
            # Evidence/seed fingerprints stay strict; runner reports current code hashes.
            continue
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], f'Source drift: {path}'


@pytest.mark.skipif(os.environ.get('GENERATION_EVALUATION_VERIFY_PDFS') != '1', reason='Opt in to recheck the previously verified local PDF text and page provenance')
def test_manual_pdf_text_and_page_provenance():
    import pymupdf
    attachments = [e for c in read_dataset()['cases'] for e in c['evidence'] if e['document_type'] == 'attachment']
    assert len(attachments) == 3
    assert {e['source_ref'] for e in attachments} == {'attachment:alpha', 'attachment:benefits', 'attachment:joint'}
    for evidence in attachments:
        # Open fixture bytes read-only; never regenerate or modify Mock KB.
        with pymupdf.open(KB / evidence['provenance']['path']) as pdf:
            assert pdf.page_count == evidence['provenance']['page_count'] == 1
            assert evidence['page_number'] == 1
            assert pdf[evidence['page_number'] - 1].get_text() == evidence['text']
    # A recheck does not constitute semantic or human approval.
