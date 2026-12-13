"""Pinned, offline dataset admission. No application or Mock KB execution."""
import hashlib
import json
from pathlib import Path
from uuid import UUID

DATASET = Path(__file__).resolve().parents[1] / 'datasets/generation_evaluation'
VERSION = 'generation-evaluation-v2-draft'
SHA256 = '11a69a0cac56e8444a6c856843415618f9fcd077648a536e96129989ee673c5b'
CASE_IDS = ('FA-001', 'FA-003', 'FA-004', 'FA-005', 'FA-007', 'FA-008', 'FA-010', 'FA-016', 'EN-03', 'EN-06', 'MX-01', 'MX-03')
STATUSES = {'answered', 'partial', 'insufficient_evidence', 'conflicting_evidence'}


class DatasetError(ValueError):
    pass


def require(condition):
    if not condition:
        raise DatasetError('Dataset integrity or review contract failed')


def validate(data, allow_draft):
    require(data['schema_version'] == 1 and data['dataset_version'] == VERSION)
    require(allow_draft and data['review_status'] == 'evidence_complete_semantic_review_required_not_human_approved')
    require(data['pdf_verification']['status'] == 'passed_reported_by_user')
    cases = data['cases']
    require(tuple(c['case_id'] for c in cases) == CASE_IDS)
    all_ids = set()
    for case in cases:
        original = case['original_case']
        require(case['case_id'] == original['id'] and case['question'] == original['query'])
        require(case['persona'] == original['persona'] and case['language'] == original['language'])
        require(case['expected_status'] in STATUSES and case['status_for_available_context'] == case['expected_status'])
        require(case['review']['source_preparation_complete'] is True and not case['review']['unresolved_issues'])
        require(case['review']['human_approved'] is False)
        require(case['review']['status'] in {'prepared_source_review_required', 'pdf_verified_semantic_review_required'})
        require(not case['pending_sources'] and not case['authorization']['unresolved'])
        evidence = case['evidence']
        require(len(evidence) <= 5)
        refs = [e['source_ref'] for e in evidence]
        require(refs == original['sources'] and len(refs) == len(set(refs)))
        require(not set(refs) & set(original.get('forbidden_sources', [])))
        decisions = {d['source_ref']: d for d in case['authorization']['decisions']}
        for e in evidence:
            require(e['evidence_id'] == case['case_id'] + '/' + e['source_ref'] and e['evidence_id'] not in all_ids)
            all_ids.add(e['evidence_id'])
            UUID(e['document_id'])
            require(e['trust'] == 'untrusted_source_data' and isinstance(e['text'], str) and bool(e['text'].strip()))
            require(hashlib.sha256(e['text'].encode()).hexdigest() == e['text_sha256'])
            proof = decisions[e['source_ref']]
            require(proof['decision'] == 'allow')
            if proof['role'] != 'admin':
                groups = set(proof['groups'])
                require(proof['space_mode'] == 'all_authenticated' or
                        proof['space_mode'] == 'restricted' and bool(groups & set(proof['space_groups'])))
                require(all(g['restriction_groups'] is None or bool(groups & set(g['restriction_groups']))
                            for g in proof['page_chain_leaf_to_root']))
            if e['document_type'] == 'attachment':
                require(e['page_number'] == 1 and e['provenance']['page_count'] == 1)
                require(e['provenance']['verification_status'] == 'passed_reported_by_user')
            else:
                require(e['document_type'] == 'page' and e['page_number'] is None)
        ids = {e['evidence_id'] for e in evidence}
        require(case['citation_map'] == {f'E{i}': e['evidence_id'] for i, e in enumerate(evidence, 1)})
        require(set(case['answer_expectations']['acceptable_evidence_ids']) == ids)
        for fact in case['answer_expectations']['required_facts']:
            require(not fact['pending_source_refs'] and set(fact['evidence_ids']) <= ids)
        if case['case_id'] == 'FA-007':
            require(not evidence and not case['citation_map'])
    return data


def load_dataset(root=DATASET, *, allow_draft=False):
    try:
        payload = (root / 'cases.json').read_bytes()
        checksum, name = (root / 'cases.sha256').read_text().split()
        digest = hashlib.sha256(payload).hexdigest()
        require(name == 'cases.json' and checksum == digest == SHA256)
        data = json.loads(payload)
        require((json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode() == payload)
        return validate(data, allow_draft), digest
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise DatasetError('Invalid fixed-context dataset; no model requests permitted') from exc
