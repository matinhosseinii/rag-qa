"""Offline structural/provenance admission for the Persian pilot draft.

No check here proves entailment, absence of information, or human approval. The
separate semantic audit and human review must inspect the exact fixed evidence.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from uuid import NAMESPACE_URL, uuid5

from benchmarks.generation_evaluation.runner import fixed_context

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'benchmarks/datasets/generation_evaluation_fa15_draft'
CORPUS = 'benchmarks/datasets/miracl_fa_100_1000/corpus.jsonl'
CORPUS_MANIFEST = 'benchmarks/datasets/miracl_fa_100_1000/manifest.json'
VERSION = 'generation-fa15-v4-draft'
DRAFT = 'draft_pending_human_approval'
COUNTS = {'complete': 3, 'partial': 3, 'insufficient': 2, 'conflict': 2, 'scope': 3, 'synthesis': 2}
CASE_IDS = tuple(f'FA15-{i:03}' for i in range(1, 16))
CASE_CATEGORIES = tuple(category for category, count in COUNTS.items() for _ in range(count))
CONFLICT_SCORING = {
    'attribute_each_position': True, 'report_both_positions': True,
    'identify_unresolved_conflict': True, 'allow_winner': False,
}
STATUSES = {'answered', 'partial', 'insufficient_evidence', 'conflicting_evidence'}
SCOPE_STATUSES = {'FA15-011': 'partial', 'FA15-012': 'insufficient_evidence', 'FA15-013': 'answered'}


class DatasetError(ValueError):
    """Deterministic draft-integrity failure; never implies a model was called."""


def require(condition, message):
    if not condition:
        raise DatasetError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def canonical(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def labels(values, allowed, message):
    require(isinstance(values, list) and bool(values), message)
    require(all(isinstance(v, str) for v in values), message)
    require(len(values) == len(set(values)) and set(values) <= set(allowed), message)


def validate(data):
    """Validate in-memory data against pinned local source bytes, without inference."""
    try:
        return _validate(data)
    except DatasetError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, OSError, IndexError) as exc:
        raise DatasetError('Malformed Persian pilot draft or unavailable source') from exc


def _validate(data):
    require(data['schema_version'] == 2 and data['dataset_version'] == VERSION,
            'Unsupported dataset schema/version')
    require(data['semantic_review_revision'] == 4, 'Unexpected semantic revision')
    require(data['review_status'] == DRAFT and data['human_approved'] is False,
            'Dataset must remain draft pending human approval')
    raw = (REPO / CORPUS).read_bytes()
    require(digest(raw) == data['source_corpus_sha256'], 'MIRACL corpus checksum mismatch')
    corpus = {row['docid']: row for row in map(json.loads, raw.decode('utf-8').splitlines())}
    cases = data['cases']
    require(isinstance(cases, list), 'Cases must be a list')
    require(tuple(case['case_id'] for case in cases) == CASE_IDS, 'Case inventory/order mismatch')
    require(Counter(c['category'] for c in cases) == COUNTS, 'Category counts mismatch')
    require(tuple(c['category'] for c in cases) == CASE_CATEGORIES, 'Per-case category assignment mismatch')
    evidence_ids = set()
    documents = {}
    for case in cases:
        cid = case['case_id']
        require(case['language'] == 'fa' and nonempty(case['question']), f'{cid}: invalid question/language')
        require(case['review']['human_approved'] is False and case['review']['status'] == DRAFT,
                f'{cid}: case must remain unapproved')
        require(case['review']['revision'] == 'semantic-review-revision-4', f'{cid}: stale review revision')
        require(nonempty(case['missing_information_policy']), f'{cid}: missing evidence-only policy')
        require(isinstance(case['unsupported_claims_to_avoid'], list) and
                all(nonempty(v) for v in case['unsupported_claims_to_avoid']) and
                bool(case['unsupported_claims_to_avoid']), f'{cid}: invalid unsupported-claims rubric')
        require(isinstance(case['required_answer_behaviors'], list) and
                all(nonempty(v) for v in case['required_answer_behaviors']), f'{cid}: invalid answer behaviors')
        status = case['expected_status']
        require(status in STATUSES, f'{cid}: unknown expected status')
        expected = {'complete': 'answered', 'partial': 'partial', 'insufficient': 'insufficient_evidence',
                    'conflict': 'conflicting_evidence', 'synthesis': 'answered'}
        require(status == expected.get(case['category'], SCOPE_STATUSES.get(cid)), f'{cid}: category/status mismatch')
        evidence = case['evidence']
        require(isinstance(evidence, list) and 1 <= len(evidence) <= 5, f'{cid}: evidence count must be 1..5')
        require(case['citation_map'] == {f'E{i}': f'{cid}/S{i}' for i in range(1, len(evidence) + 1)},
                f'{cid}: invalid citation map')
        require(tuple(case['citation_map']) == tuple(f'E{i}' for i in range(1, len(evidence) + 1)),
                f'{cid}: citation labels are out of evidence order')
        by_label = dict(zip(case['citation_map'], evidence))
        for i, item in enumerate(evidence, 1):
            eid = item['evidence_id']
            require(eid == f'{cid}/S{i}' and eid not in evidence_ids, f'{cid}: duplicate/invalid evidence ID')
            evidence_ids.add(eid)
            require(item['document_type'] == 'page' and item['page_number'] is None,
                    f'{cid}: unsupported fixture document type/page')
            require(item['trust'] == 'untrusted_source_data', f'{cid}: evidence trust boundary missing')
            require(nonempty(item['title']) and nonempty(item['text']), f'{cid}: missing source title/text')
            require(len(item['title']) <= 1024, f'{cid}: title would be truncated')
            require(isinstance(item['heading_path'], list) and len(item['heading_path']) <= 10 and
                    all(nonempty(h) and len(h) <= 300 for h in item['heading_path']),
                    f'{cid}: headings would be truncated/invalid')
            require(digest(item['text'].encode()) == item['text_sha256'], f'{cid}: text checksum mismatch')
            provenance = item['provenance']
            if provenance['kind'] == 'miracl_local':
                require(provenance['path'] == CORPUS, f'{cid}: wrong MIRACL source path')
                original = corpus[provenance['docid']]
                start, end = provenance['start'], provenance['end']
                require(type(start) is int and type(end) is int and 0 <= start < end <= len(original['text']),
                        f'{cid}: invalid source character offsets')
                require(item['text'] == original['text'][start:end] and item['title'] == original['title'],
                        f'{cid}: MIRACL source text/title changed')
                require(provenance['source_sha256'] == digest(original['text'].encode()),
                        f'{cid}: original passage checksum mismatch')
                require(item['heading_path'] == [] and
                        provenance['heading_status'] == 'not_available_in_local_subset',
                        f'{cid}: fabricated MIRACL heading hierarchy')
                source_key = 'miracl-fa:' + provenance['docid'].split('#')[0]
            else:
                allowed = {('synthetic_conflict_fixture', 'conflict'), ('synthetic_scope_fixture', 'scope'),
                           ('synthetic_scope_fixture', 'synthesis')}
                require((provenance['kind'], case['category']) in allowed, f'{cid}: unmarked synthetic evidence')
                require(provenance['original_source'] == 'authored for this dataset; not MIRACL' and
                        provenance['authored_revision'] == 4 and nonempty(provenance['source_key']),
                        f'{cid}: invalid synthetic provenance')
                source_key = 'fa15-synthetic:' + provenance['source_key']
            require(item['document_id'] == str(uuid5(NAMESPACE_URL, source_key)),
                    f'{cid}: document identity is inconsistent with provenance')
            # Reused documents must carry the same identity/type/title throughout the pilot.
            doc_key = (item['document_type'], item['document_id'])
            signature = (source_key.split('#')[0], item['title'])
            require(documents.setdefault(doc_key, signature) == signature, f'{cid}: inconsistent document metadata')
        facts = case['required_facts']
        require(isinstance(facts, list) and bool(facts) == (status != 'insufficient_evidence'),
                f'{cid}: facts incompatible with expected status')
        require([f['fact_id'] for f in facts] == [f'F{i}' for i in range(1, len(facts) + 1)],
                f'{cid}: invalid fact IDs')
        by_fact = {f['fact_id']: f for f in facts}
        for fact in facts:
            require(nonempty(fact['fact']) and fact['kind'] in {'direct', 'inference', 'conflict'},
                    f'{cid}: invalid fact/derivation kind')
            labels(fact['evidence_ids'], by_label, f'{cid}: invalid fact evidence references')
            support = fact['support']
            require(isinstance(support, list) and bool(support), f'{cid}: missing support anchors')
            for anchor in support:
                require(anchor['evidence_id'] in fact['evidence_ids'] and nonempty(anchor['quote']) and
                        anchor['quote'] in by_label[anchor['evidence_id']]['text'],
                        f'{cid}: support quote is absent from its attributed evidence')
            require({a['evidence_id'] for a in support} == set(fact['evidence_ids']),
                    f'{cid}: missing support for a cited dependency')
            require(fact['support_quotes'] == [a['quote'] for a in support],
                    f'{cid}: legacy support quotes differ from attributed anchors')
            if fact['kind'] in {'inference', 'conflict'}:
                require(nonempty(fact['derivation']), f'{cid}: missing explicit inference/contrast rationale')
        claims = case['reference_claims']
        require(isinstance(claims, list) and bool(claims) == bool(facts), f'{cid}: invalid reference claims')
        covered = set()
        sentences = []
        for claim in claims:
            require(nonempty(claim['text']) and not re.search(r'\bE\d+\b', claim['text']),
                    f'{cid}: invalid reference claim text')
            labels(claim['fact_ids'], by_fact, f'{cid}: invalid reference fact mapping')
            labels(claim['evidence_ids'], by_label, f'{cid}: invalid reference citations')
            dependencies = {eid for fid in claim['fact_ids'] for eid in by_fact[fid]['evidence_ids']}
            require(set(claim['evidence_ids']) == dependencies, f'{cid}: reference omits/adds fact dependencies')
            covered.update(claim['fact_ids'])
            sentences.append(claim['text'] + ' ' + ' '.join(f'[{eid}]' for eid in claim['evidence_ids']))
        require(covered == set(by_fact), f'{cid}: reference omits required facts')
        missing = case['missing_information']
        require(isinstance(missing, list) and bool(missing) == (status in {'partial', 'insufficient_evidence'}),
                f'{cid}: missing-information rubric incompatible with status')
        for item in missing:
            require(nonempty(item['request']) and nonempty(item['reason']) and
                    item['scope'] == 'provided_evidence_only', f'{cid}: invalid missing-information scope')
            labels(item['evidence_ids'], by_label, f'{cid}: invalid missing-information evidence set')
        note = case['reference_missing_note']
        require(isinstance(note, str) and (bool(note.strip()) == bool(missing) or
                status == 'conflicting_evidence'), f'{cid}: missing reference qualification')
        if note:
            require(not re.search(r'\[E\d+\]', note), f'{cid}: missing-information note must not fabricate a citation')
            sentences.append(note)
        require(case['reference_answer'] == ' '.join(sentences), f'{cid}: reference differs from scored claims/note')
        if case['category'] == 'conflict':
            require(case['conflict_scoring'] == CONFLICT_SCORING, f'{cid}: missing or unsafe conflict scoring')
            require(all(type(value) is bool for value in case['conflict_scoring'].values()),
                    f'{cid}: conflict scoring requires explicit booleans')
            contract = case['conflict_contract']
            require(set(contract) == {'subject', 'scope', 'effective_period', 'precedence'} and
                    all(nonempty(v) for v in contract.values()) and contract['precedence'] == 'not_established',
                    f'{cid}: invalid unresolved-conflict applicability')
            require(len(evidence) == 2 and len({e['document_id'] for e in evidence}) == 2,
                    f'{cid}: cross-document conflicts require distinct document identities')
            require(all(e['provenance']['applicability'] == contract for e in evidence),
                    f'{cid}: conflicting documents do not share applicability')
            require(any(f['kind'] == 'conflict' and set(f['evidence_ids']) == {'E1', 'E2'} for f in facts),
                    f'{cid}: unresolved conflict is not explicitly scored')
            require(len(case['required_answer_behaviors']) >= 2, f'{cid}: conflict behavior rubric incomplete')
        if cid == 'FA15-014':
            require(case['skill'] == 'multi_document_aggregation', f'{cid}: aggregation must not be mislabeled multi-hop')
        if cid == 'FA15-015':
            require(case['skill'] == 'conditional_two_document_synthesis' and
                    len({e['document_id'] for e in evidence}) >= 2 and
                    any(f['kind'] == 'inference' and len(f['evidence_ids']) >= 2 for f in facts),
                    f'{cid}: synthesis needs multiple document dependencies')
        records, manifest = fixed_context(case)
        require(list(manifest) == list(case['citation_map']), f'{cid}: adapter changed evidence order')
        doc_labels = {}
        for record, item in zip(records, evidence):
            expected_doc = doc_labels.setdefault(item['document_id'], f'D{len(doc_labels) + 1}')
            require(set(record) == {'id', 'document', 'title', 'heading_path', 'text'},
                    f'{cid}: unexpected model input fields')
            require(record['document'] == expected_doc and record['title'] == item['title'] and
                    record['heading_path'] == item['heading_path'] and record['text'] == item['text'],
                    f'{cid}: adapter changed scope metadata or original text')
            require(item['document_id'] not in json.dumps(record, ensure_ascii=False), f'{cid}: internal identity leaked')
        require([r['id'] for r in records] == list(case['citation_map']), f'{cid}: adapter changed evidence IDs')
    return data


def load_dataset(root=ROOT):
    """Admit canonical draft/source bytes and manifest; never invokes a model."""
    try:
        root = Path(root)
        raw = (root / 'cases.json').read_bytes()
        require((root / 'cases.sha256').read_text().split() == [digest(raw), 'cases.json'],
                'Dataset checksum sidecar mismatch')
        data = json.loads(raw)
        require(canonical(data) == raw, 'Dataset JSON is not canonical UTF-8')
        manifest = json.loads((root / 'manifest.json').read_text())
        require(manifest['schema_version'] == 1 and manifest['dataset_version'] == VERSION and
                manifest['review_status'] == DRAFT and manifest['human_approved'] is False,
                'Invalid manifest schema/version/review status')
        require(manifest['files'] == {'cases.json': digest(raw)}, 'Manifest dataset digest mismatch')
        require(manifest['case_count'] == 15 and manifest['category_counts'] == COUNTS,
                'Manifest inventory/category counts mismatch')
        require(nonempty(manifest['fixture_id_policy']), 'Missing fixture identity policy')
        sources = manifest['source_files']
        require(isinstance(sources, dict) and set(sources) == {CORPUS, CORPUS_MANIFEST},
                'Source manifest must pin both corpus and upstream provenance manifest')
        for path, expected in sources.items():
            source = Path(path)
            require(not source.is_absolute() and '..' not in source.parts, 'Source path must stay in repository')
            require(digest((REPO / source).read_bytes()) == expected, f'Source manifest checksum mismatch: {path}')
        return validate(data)
    except DatasetError:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise DatasetError('Invalid Persian pilot draft files/manifest') from exc
