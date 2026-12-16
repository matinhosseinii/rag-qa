"""Fixed-context generation only: no retrieval, databases, indexes or Mock KB API."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import asynccontextmanager
from datetime import UTC, datetime
import hashlib
import json
import logging
import base64

import httpx
import os
from pathlib import Path
import tempfile
from time import perf_counter
from types import SimpleNamespace

from pydantic import BaseModel

from benchmarks.generation_evaluation.dataset import CASE_IDS, DATASET, DatasetError, load_dataset
from rag.generation import (
    SYSTEM_PROMPT, ModelAnswer, InvalidModelOutput, GenerationUnavailable,
    GenerationRateLimited, create_generation_provider, require_context_fit, format_evidence,
)
from rag.grounded_generation import _abstain, generate_validated

RESULTS_ROOT = Path(__file__).resolve().parents[1] / 'results/generation_evaluation'

REVIEW_FIELDS = ('answer_correctness', 'claim_support', 'citation_correctness',
                 'required_fact_coverage', 'abstention_correctness', 'conflict_correctness')
CONFIG_FIELDS = (
    'generation_provider', 'generation_model', 'generation_response_model', 'generation_temperature',
    'generation_max_context_chunks', 'generation_max_context_characters', 'generation_max_output_tokens',
    'generation_context_reserve_tokens', 'generation_connect_timeout_seconds', 'generation_read_timeout_seconds',
    'generation_write_timeout_seconds', 'generation_pool_timeout_seconds', 'generation_request_deadline_seconds',
    'generation_max_response_bytes', 'generation_malformed_max_retries', 'generation_rate_limit_max_retries',
    'generation_rate_limit_max_wait_seconds', 'generation_require_zdr', 'ollama_num_ctx', 'ollama_num_thread',
    'ollama_keep_alive_seconds', 'qa_deadline_seconds', 'qa_final_check_reserve_seconds',
)
INVALID_CODES = {'abstention_has_claims', 'missing_claims', 'invalid_statement_text', 'unresolvable_citations',
                 'missing_conflicting_sources', 'invalid_structured_output', 'response_too_large',
                 'unexpected_model_output', 'incomplete_or_oversized_generation', 'invalid_choices'}
LIMITATIONS = (
    'Controlled fixed-context pilot/draft, not official benchmark scores. '
    'Status agreement and citation syntax do not establish correctness, claim support, required-fact coverage '
    'or successful conflict handling. All subjective rubric fields require human review. '
    'Static fixture authorization is pinned, not live permission verification. No statistical significance claims. '
    'Provider names and code hashes do not attest immutable remote model weights.'
)


DATASETS = ('legacy12', 'fa15-v4')


def select_dataset(name='legacy12', *, allow_draft=False):
    """Explicit admission only; no settings, providers or runtime services."""
    if name not in DATASETS or not allow_draft:
        raise DatasetError('Unknown dataset or missing draft acknowledgment')
    if name == 'legacy12':
        data, checksum = load_dataset(allow_draft=allow_draft)
        root = DATASET
        loader = Path(__file__).with_name('dataset.py')
    else:
        # Lazy import avoids a cycle: the FA15 validator uses fixed_context.
        from benchmarks.generation_evaluation import fa15_dataset
        try:
            data = fa15_dataset.load_dataset()
        except fa15_dataset.DatasetError as exc:
            raise DatasetError('Invalid FA15 draft') from exc
        root = fa15_dataset.ROOT
        loader = Path(fa15_dataset.__file__)
        checksum = hashlib.sha256((root / 'cases.json').read_bytes()).hexdigest()
    admitted = (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    if hashlib.sha256(admitted).hexdigest() != checksum:
        raise DatasetError('Dataset changed during admission')
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (root / 'cases.json', root / 'cases.sha256', root / 'manifest.json') if p.exists()}
    identity = {'selector': name, 'version': data['dataset_version'], 'sha256': checksum,
                'review_state': data['review_status'], 'case_ids': [c['case_id'] for c in data['cases']],
                'files_sha256': files, 'loader_sha256': hashlib.sha256(loader.read_bytes()).hexdigest()}
    if name == 'fa15-v4':
        identity['manifest'] = json.loads((root / 'manifest.json').read_text())
    return data, identity


class CapturedStream(httpx.AsyncByteStream):
    """Tee bounded provider bytes without consuming ahead or changing validation."""
    def __init__(self, stream, limit, save):
        self.stream, self.limit, self.save = stream, limit, save
        self.body = bytearray()
        self.seen = 0
        self.complete = self.saved = False

    async def __aiter__(self):
        try:
            async for part in self.stream:
                self.seen += len(part)
                self.body.extend(part[:max(0, self.limit - len(self.body))])
                yield part
            self.complete = True
        finally:
            self.persist()

    def persist(self):
        if not self.saved:
            self.saved = True
            self.save(bytes(self.body), self.seen > self.limit, self.complete)

    async def aclose(self):
        try:
            await self.stream.aclose()
        finally:
            self.persist()


def capture_provider(provider, settings, case, row):
    async def capture(response):
        if response.status_code != 200:
            return  # Non-model HTTP error bodies/headers are never persisted.
        attempt = row['attempts'][-1]
        def save(body, truncated, complete):
            if forbidden_text(case, body.decode('utf-8', errors='replace')):
                attempt['raw_response'] = {'redacted': True}
            else:
                attempt['raw_response'] = {
                    'body_base64': base64.b64encode(body).decode('ascii'),
                    'captured_sha256': hashlib.sha256(body).hexdigest(),
                    'truncated': truncated, 'stream_complete': complete, 'capture_limit_bytes': settings.generation_max_response_bytes}
        if response.is_stream_consumed:
            save(response.content[:settings.generation_max_response_bytes],
                 len(response.content) > settings.generation_max_response_bytes, True)
        else:
            response.stream = CapturedStream(response.stream, settings.generation_max_response_bytes, save)
    provider.client.event_hooks.setdefault('response', []).append(capture)
    return capture



class FixedHit(BaseModel):
    text: str
    document_type: str
    document_id: str
    chunk_id: str
    title: str
    filename: str | None = None
    heading_path: list[str]
    page_number: int | None
    page_numbers: list[int] | None
    extraction_sources: list[str]


def fixed_context(case):
    manifest = {}
    for label, eid in case['citation_map'].items():
        e = next(e for e in case['evidence'] if e['evidence_id'] == eid)
        hit = FixedHit(text=e['text'], document_type=e['document_type'], document_id=e['document_id'],
            chunk_id=e['text_sha256'], title=e['title'], filename=e.get('filename', e['title']), heading_path=e.get('heading_path', []), page_number=e['page_number'],
            page_numbers=[e['page_number']] if e['page_number'] is not None else None, extraction_sources=['native'])
        manifest[label] = SimpleNamespace(hit=hit)
    return format_evidence(manifest), manifest


def configuration(settings):
    from rag import generation, grounded_generation, evidence_types
    files = (Path(__file__), Path(generation.__file__), Path(grounded_generation.__file__), Path(evidence_types.__file__))
    return {
        'settings': {key: getattr(settings, key) for key in CONFIG_FIELDS},
        'system_prompt_sha256': hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        'schema_sha256': hashlib.sha256(json.dumps(ModelAnswer.model_json_schema(), sort_keys=True).encode()).hexdigest(),
        'code_sha256': {str(path.relative_to(Path(__file__).resolve().parents[2])): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        'context_policy': 'all fixed evidence in dataset order; fail rather than truncate',
        'citation_chunk_id_basis': 'dataset excerpt text_sha256; not a production ingestion chunk ID',
        'provider_parameters': ({'stream': False, 'think': False, 'truncate': False, 'shift': False, 'num_gpu': 0}
            if settings.generation_provider == 'ollama' else
            {'stream': False, 'require_parameters': True, 'allow_fallbacks': False, 'data_collection': 'deny',
             'temperature': 'provider default; production OpenRouter adapter does not send temperature'}),
    }


def forbidden_text(case, value):
    # Existing fixture negative labels are used only for output suppression, never prompts.
    def normalized(text):
        return text.casefold().translate(str.maketrans('۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك', '01234567890123456789یک'))
    value = normalized(value)
    return any(normalized(item) in value for item in case.get('original_case', {}).get('forbidden_disclosures', []))


def forbidden_disclosure(case, output):
    return forbidden_text(case, output.model_dump_json())


async def run_case(case, settings, *, provider_factory=None):
    start = perf_counter()
    records, manifest = fixed_context(case)
    row = {'case_id': case['case_id'], 'persona': case.get('persona', 'fixed-context-no-live-acl'), 'language': case['language'],
           'expected_status': case['expected_status'], 'outcome': 'generation_failure',
           'evidence_map': case['citation_map'], 'input_evidence_ids': [r['id'] for r in records],
           'input_sha256': hashlib.sha256(json.dumps({'question': case['question'], 'evidence': records},
               ensure_ascii=False).encode()).hexdigest(),
           'attempts': [], 'response': None, 'structured_output': None, 'model_called': False}
    def observer(event, value):
        if event == 'attempt':
            row['model_called'] = True
            row['attempts'].append({'attempt': len(row['attempts']) + 1})
        elif event == 'output':
            if forbidden_disclosure(case, value):
                row['attempts'][-1]['raw_response'] = {'redacted': True}
                row['attempts'][-1]['redacted'] = True
                raise DisclosureBlocked()
            row['attempts'][-1]['structured_output'] = value.model_dump(mode='json')
        elif row['attempts']:
            row['attempts'][-1]['error'] = event
            row['attempts'][-1]['validation_code'] = str(value) if str(value) in INVALID_CODES else event
    @asynccontextmanager
    async def factory(config):
        provider = (provider_factory or create_generation_provider)(config)
        hook = capture_provider(provider, config, case, row) if hasattr(provider, 'client') else None
        try:
            async with provider as active:
                yield active
        finally:
            if hook is not None:
                provider.client.event_hooks['response'].remove(hook)
    try:
        cutoff = asyncio.get_running_loop().time() + settings.qa_deadline_seconds - settings.qa_final_check_reserve_seconds
        async with asyncio.timeout_at(cutoff):
            if not records:
                output = ModelAnswer(status='insufficient_evidence', statements=[])
                result = _abstain(case['question'], 'system')
                row['model_called'] = False
            else:
                if (len(records) > settings.generation_max_context_chunks
                        or sum(len(r['text']) for r in records) > settings.generation_max_context_characters):
                    raise GenerationUnavailable('fixed_context_exceeds_configured_limits')
                require_context_fit(settings, case['question'], records)
                output, result = await generate_validated(settings, case['question'], records, manifest, cutoff,
                    provider_factory=factory, observer=observer)
                row['model_called'] = True
            row.update(outcome='ok', response=result.model_dump(mode='json'), structured_output=output.model_dump(mode='json'),
                       used_evidence_ids=list(dict.fromkeys(eid for statement in output.statements for eid in statement.evidence_ids)),
                       status_agreement=result.status == case['expected_status'], citation_validation='passed',
                       abstention_status_comparison=('expected_abstention_status_match' if case['expected_status'] == 'insufficient_evidence'
                           else 'unexpected_abstention_requires_review') if result.status == 'insufficient_evidence'
                           else ('expected_abstention_not_returned_requires_review' if case['expected_status'] == 'insufficient_evidence'
                                 else 'not_abstaining'))
    except DisclosureBlocked:
        row.update(outcome='safety_failure', error='forbidden_fixture_disclosure_suppressed')
    except InvalidModelOutput as exc:
        code = str(exc) if str(exc) in INVALID_CODES else 'invalid_model_output'
        row.update(outcome='invalid_citations' if code in {'unresolvable_citations', 'invalid_statement_text'} else 'generation_failure',
                   error=code, error_type=type(exc).__name__)
    except Exception as exc:
        # Never serialize exception messages, request headers or upstream response bodies.
        row.update(error_type=type(exc).__name__, error='rate_limited' if isinstance(exc, GenerationRateLimited)
                   else 'timeout' if isinstance(exc, TimeoutError) else 'generation_unavailable' if isinstance(exc, GenerationUnavailable)
                   else 'unexpected_case_failure')
    finally:
        row['duration_seconds'] = perf_counter() - start
    return row


class DisclosureBlocked(Exception):
    pass


def metrics(rows):
    ok = [r for r in rows if r['outcome'] == 'ok']
    return {'attempted_cases': len(rows), 'successful_cases': len(ok),
            'outcomes': dict(Counter(r['outcome'] for r in rows)),
            'status_agreement': {'matches': sum(r['status_agreement'] for r in ok), 'denominator': len(ok)},
            'human_review': 'pending; no subjective correctness scores assigned'}


def markdown(report):
    lines = ['# Fixed-Context Generation Evaluation — pilot/draft', '',
        f"Run: {report['run_id']}; status: {report['status']}",
        f"Dataset: {report.get('dataset_version', 'unavailable')}; SHA-256: {report.get('dataset_sha256', 'unavailable')}",
        '', '```json', json.dumps(report.get('configuration', {}), ensure_ascii=False, indent=2), '```', '',
        '| Case | Outcome | Expected status | Returned status | Status agreement | Seconds |',
        '|---|---|---|---|---|---|']
    for row in report['cases']:
        lines.append(f"| {row['case_id']} | {row['outcome']} | {row['expected_status']} | {(row['response'] or {}).get('status', 'unavailable')} | {row.get('status_agreement', 'unavailable')} | {row['duration_seconds']:.3f} |")
    lines += ['', json.dumps(report.get('metrics', {})), '', LIMITATIONS,
              '', 'See cases/*.json for bounded raw provider response bytes and decoded model outputs and worksheet.json for pending human judgments.']
    if report.get('run_error'):
        lines += ['', f"Run error: {report['run_error']}"]
    return '\n'.join(lines) + '\n'


def worksheet(report, data):
    results = {r['case_id']: r for r in report['cases']}
    return {'run_id': report['run_id'], 'dataset_version': data['dataset_version'],
        'dataset_sha256': report['dataset_sha256'], 'rubric_values': ['pending', 'pass', 'fail', 'not_applicable'],
        'instructions': 'Evaluate semantics against authorized fixed context. Status/citation syntax is not proof of correctness. Explain unsupported claims, incorrect abstention and unresolved conflicts in notes.',
        'cases': [{'case_id': c['case_id'], 'question': c['question'], 'persona': c.get('persona', 'fixed-context-no-live-acl'),
            'expected_status': c['expected_status'], 'expected_status_rationale': c.get('status_rationale', c.get('skill')),
            'evidence': [{'id': label, **next(e for e in c['evidence'] if e['evidence_id'] == eid)} for label, eid in c['citation_map'].items()],
            'expectations': c.get('answer_expectations', {key: c.get(key) for key in (
                'required_facts', 'reference_answer', 'missing_information', 'required_answer_behaviors',
                'unsupported_claims_to_avoid', 'conflict_scoring')}), 'result': results.get(c['case_id']),
            'review': dict.fromkeys(REVIEW_FIELDS, 'pending'), 'notes': ''} for c in data['cases']]}


def write_artifacts(directory, report, data=None):
    report['metrics'] = metrics(report['cases'])
    (directory / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (directory / 'summary.md').write_text(markdown(report), encoding='utf-8')
    if data is not None:
        (directory / 'worksheet.json').write_text(json.dumps(worksheet(report, data), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def finalize_status(report):
    # Execution success is independent of answer status and subjective quality.
    complete = (not report.get('run_error')
                and tuple(row['case_id'] for row in report['cases']) == tuple(report.get('expected_case_ids', CASE_IDS))
                and all(row['outcome'] == 'ok' for row in report['cases']))
    report['status'] = 'complete' if complete else 'incomplete'
    return 0 if complete else 1


async def evaluate(data, settings, directory, report, *, provider_factory=None):
    inventory = [c['case_id'] for c in data['cases']]
    if 'expected_case_ids' in report and report['expected_case_ids'] != inventory:
        raise DatasetError('Selected dataset inventory changed')
    report['expected_case_ids'] = inventory
    cases_dir = directory / 'cases'
    cases_dir.mkdir()
    for case in data['cases']:
        row = await run_case(case, settings, provider_factory=provider_factory)
        report['cases'].append(row)
        (cases_dir / f"{case['case_id']}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        write_artifacts(directory, report, data)
    finalize_status(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, default='legacy12', help='Explicit fixed-context dataset (default: legacy12)')
    parser.add_argument('--allow-draft', action='store_true', help='Explicitly acknowledge outstanding semantic review')
    args = parser.parse_args()
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    root = RESULTS_ROOT
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='run-', dir=root))
    report = {'run_id': directory.name, 'timestamp': datetime.now(UTC).isoformat(), 'methodology': 'Fixed-Context Generation Evaluation',
              'dataset_selector': args.dataset, 'status': 'incomplete', 'evaluation_stage': 'pilot/draft', 'cases': [], 'limitations': LIMITATIONS}
    data = None
    try:
        data, identity = select_dataset(args.dataset, allow_draft=args.allow_draft)
        report.update(dataset_version=data['dataset_version'], dataset_sha256=identity['sha256'],
                      dataset_review_state=data['review_status'], dataset_identity=identity,
                      expected_case_ids=identity['case_ids'])
        (directory / 'dataset.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        from rag.config import Settings
        settings = Settings()
        report['configuration'] = configuration(settings)
        write_artifacts(directory, report, data)
        asyncio.run(evaluate(data, settings, directory, report))
    except DatasetError:
        report['run_error'] = 'invalid_dataset_or_missing_draft_acknowledgment'
    except Exception as exc:
        report['run_error'] = 'run_failed'
        report['error_type'] = type(exc).__name__
    finally:
        finalize_status(report)
        write_artifacts(directory, report, data)
    print(f"Run status: {report['status']}; artifacts: {directory}")
    return 0 if report['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
