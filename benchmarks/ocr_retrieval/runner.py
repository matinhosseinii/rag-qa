"""Opt-in, local Qdrant comparison; never calls application ingestion or databases."""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import hashlib
from io import BytesIO
from time import perf_counter
import json
from pathlib import Path
import tempfile
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from rag.embedding import create_embedding_provider, embedding_identity
from rag.lexical import ANALYZER, encode
from rag.parsing.bina import BinaOCRProvider
from rag.parsing.pdf import PyMuPDFParser
from rag.parsing.ocr import OCRFailedError
from rag.parsing.quality import assess
from rag.parsing.chunking import StructureAwareChunker
from rag.parsing.models import ParsedBlock, ParsedDocument
from rag.parsing.unicode import normalize_extracted_text

DATASET = Path(__file__).resolve().parents[1] / 'datasets/ocr_retrieval_pilot_20'
VERSION = 'pilot-approved-frozen-2'
HASH_SCOPE = 'source-images-reference-golden-v2'
MODES = ('dense', 'sparse', 'hybrid')
CONDITIONS = ('ground_truth', 'bina_ocr')
LIMITATIONS = (
    'Small non-representative pilot; descriptive differences, no statistical significance claim. '
    'Ground Truth denotes supplied corrected reference labels, not independently reverified transcriptions. '
    'Document judgments are non-exhaustive. Precision@5 is labeled-positive precision, '
    'not a determination that unjudged documents or chunks are irrelevant. '
    'No chunk relevance judgments exist. Distinct documents are scored after chunk ranking; '
    'Exhaustive pilot candidate pools differ from production candidate limits; sparse matching can still '
    'yield fewer than five documents. Local Qdrant may differ from server execution.'
)


def unique(rows, key):
    if not isinstance(rows, list) or any(not isinstance(r, dict) or not isinstance(r.get(key), str) or not r[key] for r in rows):
        raise ValueError(f'Invalid {key} records')
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate {key}')
    return result


def validate_dataset(manifest, references, golden):
    docs, refs = (unique(rows, 'id') for rows in (manifest, references))
    if len(docs) != 20 or set(docs) != set(refs):
        raise ValueError('Expected the same 20 unique documents in every source')
    if golden.get('version') != VERSION or golden.get('frozen') is not True or golden.get('relevance_level') != 'document':
        raise ValueError('Expected frozen document-level pilot version')
    queries = unique(golden['queries'], 'query_id')
    if set(queries) != {f'ocrret_{i:03d}' for i in range(1, 51)}:
        raise ValueError('Expected all 50 pilot queries')
    policy = golden['scoring_policy']
    if policy['scored_query_count'] != 50 or policy['held_out_query_count'] != 0 or policy['relevance_unit'] != 'document':
        raise ValueError('Invalid scoring policy')
    for key, doc in docs.items():
        for text in (refs[key].get('text'),):
            if not isinstance(text, str) or not text.strip():
                raise ValueError('Missing reference text')
        if not isinstance(doc.get('category'), str) or not doc['category']:
            raise ValueError('Invalid document category')
    for query in queries.values():
        labels = query.get('relevant_document_ids')
        if (not isinstance(labels, list) or not labels or any(not isinstance(x, str) for x in labels)
                or len(set(labels)) != len(labels) or not set(labels) <= docs.keys()
                or query.get('source_document_id') not in docs
                or query.get('approved') is not True or query.get('eligible_for_scoring') is not True
                or query.get('judgment_status') not in policy['include_statuses']
                or query.get('judgment_status') in policy['exclude_statuses']
                or not isinstance(query.get('question'), str) or not query['question'].strip()
                or not isinstance(query.get('query_type'), str) or not query['query_type']):
            raise ValueError('Invalid or unapproved query/document reference')
    return docs, refs


def dataset_hash(root):
    """Hash exact input bytes and image bytes, framed by sorted relative paths."""
    names = ['manifest.json', 'ocr_eval_20.jsonl', 'golden_queries.json']
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    names += [row['image'] for row in manifest]
    digest = hashlib.sha256()
    for name in sorted(set(names)):
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError('Missing or unsafe dataset path')
        content = path.read_bytes()
        digest.update(name.encode() + b'\0' + str(len(content)).encode() + b'\0' + content)
    return digest.hexdigest()


def load_dataset(root=DATASET):
    read = lambda name: json.loads((root / name).read_text(encoding='utf-8'))
    golden = read('golden_queries.json')
    refs = [json.loads(line) for line in (root / 'ocr_eval_20.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    docs, refs = validate_dataset(read('manifest.json'), refs, golden)
    return docs, refs, golden, dataset_hash(root)


def benchmark_ocr_settings(settings):
    # Override only the opt-in/provider locally; preserve every production limit.
    return settings.parsing.model_copy(update={'ocr_enabled': True, 'ocr_provider': 'bina'})


def image_to_scanned_pdf(path):
    """Embed unchanged pixels at 300 DPI; production owns rendering/preprocessing."""
    import pymupdf
    from PIL import Image

    content = path.read_bytes()
    with Image.open(BytesIO(content)) as image:
        if getattr(image, 'n_frames', 1) != 1:
            raise ValueError('Expected one source image frame')
        width, height = image.size
        # MuPDF embeds JPEG/PNG directly. GIF/WebP need lossless container conversion.
        if image.format not in {'JPEG', 'PNG'}:
            buffer = BytesIO()
            image.save(buffer, format='PNG')
            content = buffer.getvalue()
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=width * 72 / 300, height=height * 72 / 300)
        page.insert_image(page.rect, stream=content)
        return pdf.tobytes()


def require_usable_ocr(parsed, settings):
    if (len(parsed.pages) != 1 or parsed.pages[0].selected_source != 'ocr'
            or not parsed.blocks or any(block.extraction_source != 'ocr' for block in parsed.blocks)):
        raise OCRFailedError()
    text = parsed.pages[0].ocr_text
    if not isinstance(text, str) or not text.strip():
        raise OCRFailedError()
    if any(issue.severity == 'error' for issue in assess(normalize_extracted_text(text).text, settings.quality_min_alnum)):
        raise OCRFailedError()
    return text


def generate_fresh_ocr(docs, root, directory, settings):
    """Attempt every image, persist each outcome, then refuse incomplete corpora."""
    config = settings.model_dump(mode='json')
    parser = PyMuPDFParser(settings, ocr_provider=BinaOCRProvider(
        model_dir=settings.ocr_bina_model_dir, cpu_threads=settings.ocr_cpu_threads))
    artifacts = directory / 'fresh_ocr'
    artifacts.mkdir()
    records = {key: {'document_id': key, 'ocr_text': None, 'selected_extraction_source': None,
                     'processing_seconds': None, 'ocr_configuration': config, 'status': 'not_run'} for key in docs}
    output = directory / 'fresh_ocr.json'
    def save():
        output.write_text(json.dumps(list(records.values()), ensure_ascii=False, indent=2), encoding='utf-8')
    save()
    parsed_documents = {}
    for key, doc in docs.items():
        started = perf_counter()
        record = records[key]
        try:
            path = (root / doc['image']).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError('Unsafe image path')
            pdf = image_to_scanned_pdf(path)
            (artifacts / f'{key}.pdf').write_bytes(pdf)
            parsed = parser.parse(uuid5(NAMESPACE_URL, f'ocr-pilot/{key}'), pdf, source_version=VERSION)
            # Persist parser provenance even if the benchmark rejects its selection.
            (artifacts / f'{key}.parsed.json').write_text(parsed.model_dump_json(indent=2), encoding='utf-8')
            if len(parsed.pages) == 1:
                record.update(ocr_text=parsed.pages[0].ocr_text,
                              selected_extraction_source=parsed.pages[0].selected_source)
            record['ocr_text'] = require_usable_ocr(parsed, settings)
            record['status'] = 'ok'
            parsed_documents[key] = parsed
        except Exception as exc:
            record.update(status='failed', error_type=type(exc).__name__)
            if isinstance(getattr(exc, 'code', None), str):
                record['error_code'] = exc.code
        finally:
            record['processing_seconds'] = perf_counter() - started
            save()
    if any(record['status'] != 'ok' for record in records.values()):
        raise OCRFailedError()
    return parsed_documents


def collection_names(run_id):
    return {condition: f'benchmark_ocr_pilot_{run_id}_{condition}' for condition in CONDITIONS}


def validate_configuration(settings):
    if min(settings.search_dense_candidates, settings.search_sparse_candidates) < 5:
        raise ValueError('Both candidate counts must be at least five')
    if settings.parsing.chunk_overlap_tokens >= settings.parsing.chunk_max_tokens:
        raise ValueError('Chunk overlap must be smaller than chunk size')


def create_collections(client, names, dimensions, opt_in):
    if not opt_in:
        raise ValueError('Explicit --allow-create-collections required')
    if type(dimensions) is not int or dimensions < 1:
        raise ValueError('Invalid vector dimensions')
    if set(names) != set(CONDITIONS) or len(set(names.values())) != 2 or any(not n.startswith('benchmark_ocr_pilot_') for n in names.values()):
        raise ValueError('Invalid isolated collection names')
    if any(client.collection_exists(name) for name in names.values()):
        raise ValueError('Refusing to modify preexisting collections')
    for name in names.values():
        client.create_collection(collection_name=name,
            vectors_config={'dense': models.VectorParams(size=dimensions, distance=models.Distance.COSINE)},
            sparse_vectors_config={'lexical': models.SparseVectorParams(modifier=models.Modifier.IDF)})


def candidate_pool_size(chunk_counts, settings):
    """One exhaustive branch limit shared across conditions, independent of labels."""
    if set(chunk_counts) != set(CONDITIONS) or any(type(n) is not int or n < 1 for n in chunk_counts.values()):
        raise ValueError('Expected nonempty chunk corpora for both conditions')
    return max(*chunk_counts.values(), settings.search_dense_candidates, settings.search_sparse_candidates)


def retrieve_candidate_branches(client, collection, dense, sparse, pool_size, corpus_chunks):
    # Retrieval imports initialize application DB state; keep them out of spawn imports.
    from rag.retrieval import _rank_branch

    branches, diagnostics = {}, {}
    for branch, vector in (('dense', dense), ('sparse', sparse)):
        if branch == 'sparse' and not sparse.indices:
            branches[branch] = []
            returned = 0
        else:
            response = client.query_points(collection_name=collection,
                using='dense' if branch == 'dense' else 'lexical', query=vector,
                limit=pool_size, with_payload=True)
            branches[branch] = _rank_branch(response, pool_size)
            returned = len(response.points)
        diagnostics[branch] = {
            'candidate_pool_size': pool_size, 'returned_chunks': returned,
            'unique_retrieved_chunks': len(branches[branch]),
            'pool_exhausted': returned < pool_size or len(branches[branch]) >= corpus_chunks,
        }
    return branches, diagnostics


def rank_document_candidates(branches, branch_diagnostics, mode, constant, mapping):
    from rag.retrieval import rank

    selected_names = ('dense', 'sparse') if mode == 'hybrid' else (mode,)
    selected = [branches[name] for name in selected_names]
    allowed = {candidate for branch in selected for candidate in branch}
    ranked = rank(selected, allowed, constant)
    chunks = [{'chunk_id': c.chunk_id, 'point_id': str(c.point_id), 'document_id': mapping[c.document_id]} for c in ranked]
    return chunks, {
        'candidate_pool_size': branch_diagnostics[selected_names[0]]['candidate_pool_size'],
        'pool_exhausted': all(branch_diagnostics[name]['pool_exhausted'] for name in selected_names),
        'branches': {name: branch_diagnostics[name] for name in selected_names},
    }


def document_metrics(gold, chunks):
    from benchmarks.evaluation_metrics import score_retrieval

    documents = list(dict.fromkeys(row['document_id'] for row in chunks))[:5]
    scored = score_retrieval(gold, documents, top_k=5)
    return {'documents': documents,
            'retrieved_chunks': len(chunks),
            'unique_retrieved_documents': len({row['document_id'] for row in chunks}),
            'unique_top_5_documents': len(documents),
            'fewer_than_five_unique_results': len(documents) < 5,
            'first_relevant_rank': next((i for i, d in enumerate(documents, 1) if d in gold), None),
            'metrics': {key: scored[key] for key in ('recall', 'mrr', 'precision')}}


def summarize(rows):
    def average(items):
        return {metric: sum(r['metrics'][metric] for r in items) / len(items) for metric in ('recall', 'mrr', 'precision')}
    result = {}
    for condition in CONDITIONS:
        result[condition] = {}
        for mode in MODES:
            selected = [r for r in rows if r['condition'] == condition and r['mode'] == mode]
            if not selected:
                continue
            groups = {'all': selected}
            for field in ('document_category', 'source_document_id', 'query_type'):
                for value in sorted({r[field] for r in selected}):
                    groups[f'{field}/{value}'] = [r for r in selected if r[field] == value]
            result[condition][mode] = {name: {'count': len(items), **average(items)} for name, items in groups.items()}
    deltas = {}
    for mode in MODES:
        if mode not in result['ground_truth'] or mode not in result['bina_ocr']:
            continue
        deltas[mode] = {'metrics_by_group': {group: {m: result['bina_ocr'][mode][group][m] - base[m]
                       for m in ('recall', 'mrr', 'precision')} for group, base in result['ground_truth'][mode].items() if group in result['bina_ocr'][mode]},
                        'first_relevant_rank': {'improves': 0, 'worsens': 0, 'preserves': 0}}
        paired = {(r['query_id'], r['condition']): r for r in rows if r['mode'] == mode}
        for qid in {r['query_id'] for r in rows if r['mode'] == mode}:
            if not all((qid, c) in paired for c in CONDITIONS):
                continue
            a, b = (paired[qid, c]['first_relevant_rank'] or 6 for c in CONDITIONS)
            label = 'improves' if b < a else 'worsens' if b > a else 'preserves'
            deltas[mode]['first_relevant_rank'][label] += 1
    return {'conditions': result, 'ocr_minus_ground_truth': deltas,
            'queries_with_fewer_than_five_unique_results': [
                {key: row[key] for key in ('condition', 'mode', 'query_id', 'unique_top_5_documents', 'candidate_pool_size', 'pool_exhausted') if key in row}
                for row in rows if len(row['documents']) < 5]}


def markdown(report):
    lines = ['# OCR retrieval pilot', '', f"Dataset: {report['dataset_version']}",
             f"SHA-256: {report['dataset_sha256']}",
             f"Hash scope: {report.get('dataset_hash_scope', HASH_SCOPE)}; fresh OCR artifact: fresh_ocr.json", 'Documents: 20; questions: 50; cutoff: 5 distinct documents.',
             '', 'Configuration:', '```json', json.dumps(report['configuration'], ensure_ascii=False, indent=2), '```',
             '', 'Metrics and paired deltas (including document, category and query type groups):',
             '```json', json.dumps(report.get('summary', {}), ensure_ascii=False, indent=2), '```',
             '', '| Condition | Mode | Query | Documents | First relevant rank | Recall@5 | MRR@5 | Precision@5 |',
             '|---|---|---|---|---|---|---|---|']
    for r in report['per_query']:
        lines.append(f"| {r['condition']} | {r['mode']} | {r['query_id']} | {', '.join(r['documents'])} | {r['first_relevant_rank']} | {r['metrics']['recall']} | {r['metrics']['mrr']} | {r['metrics']['precision']} |")
    lines += ['', '## Candidate-pool diagnostics', '',
              '| Condition | Mode | Query | Retrieved chunks | Unique documents | Unique Top-5 | Pool per branch | Exhausted | Fewer than five |',
              '|---|---|---|---|---|---|---|---|---|']
    for row in report['per_query']:
        values = [row.get(key, 'unavailable') for key in ('condition', 'mode', 'query_id', 'retrieved_chunks',
            'unique_retrieved_documents', 'unique_top_5_documents', 'candidate_pool_size', 'pool_exhausted',
            'fewer_than_five_unique_results')]
        lines.append('| ' + ' | '.join(map(str, values)) + ' |')
    lines += ['', LIMITATIONS, '', f"Run status: {report['status']}"]
    return '\n'.join(lines) + '\n'


async def evaluate(settings, directory, data, report, opt_in):
    if not opt_in:
        raise ValueError('Explicit --allow-create-collections required')
    docs, refs, golden, digest = data
    ocr = generate_fresh_ocr(docs, DATASET, directory, benchmark_ocr_settings(settings))
    chunker = StructureAwareChunker(settings.parsing)
    corpora = {condition: {} for condition in CONDITIONS}
    for key in docs:
        raw = refs[key]['text']
        reference = ParsedDocument(document_id=uuid5(NAMESPACE_URL, f'ocr-pilot/{key}'), media_type='application/pdf',
            content_sha256=hashlib.sha256(raw.encode()).hexdigest(), source_version=VERSION,
            blocks=(ParsedBlock(index=0, kind='pdf_text', text=normalize_extracted_text(raw).text, raw_text=raw, page_number=1),))
        corpora['ground_truth'][key] = chunker.chunk(reference)
        corpora['bina_ocr'][key] = chunker.chunk(ocr[key])
    chunk_counts = {condition: sum(len(chunks) for chunks in corpus.values()) for condition, corpus in corpora.items()}
    pool_size = candidate_pool_size(chunk_counts, settings)
    report['configuration']['candidate_pool_policy'] = {
        'name': 'exhaustive_pilot_shared_limit_v1', 'candidate_pool_size': pool_size,
        'indexed_chunks_by_condition': chunk_counts,
        'effective_dense_candidates': pool_size, 'effective_sparse_candidates': pool_size,
        'document_order': 'first_occurrence_in_production_chunk_ranking',
    }
    # OCR (including nested spawn) has finished before DB-dependent imports.
    from rag.retrieval import CandidateIdentity

    identity = embedding_identity(settings)
    names = collection_names(directory.name)
    report['collections'] = names
    client = QdrantClient(path=str(directory / 'qdrant'))
    mapping = {uuid5(NAMESPACE_URL, f'ocr-pilot/{key}'): key for key in docs}
    try:
        create_collections(client, names, identity.dimensions, opt_in)
        async with create_embedding_provider(settings) as provider:
            query_vectors = {q['query_id']: await provider.embed_query(normalize_extracted_text(q['question']).text) for q in golden['queries']}
            for condition in CONDITIONS:
                generation = uuid5(NAMESPACE_URL, names[condition])
                for document_uuid, key in mapping.items():
                    for chunk in corpora[condition][key]:
                        vector = (await provider.embed_documents([chunk.text]))[0]
                        candidate = CandidateIdentity(document_type='page', document_id=document_uuid,
                            generation_id=generation, chunk_id=chunk.chunk_id, source_version=VERSION,
                            embedding_fingerprint=identity.fingerprint, sparse_analyzer=ANALYZER)
                        client.upsert(collection_name=names[condition], wait=True, points=[models.PointStruct(
                            id=str(candidate.point_id), payload=candidate.model_dump(mode='json'),
                            vector={'dense': vector, 'lexical': encode(chunk.text)})])
                for query in golden['queries']:
                    sparse = encode(normalize_extracted_text(query['question']).text, document=False)
                    branches, diagnostics = retrieve_candidate_branches(client, names[condition],
                        query_vectors[query['query_id']], sparse, pool_size, chunk_counts[condition])
                    for mode in MODES:
                        chunks, pool_diagnostics = rank_document_candidates(branches, diagnostics, mode,
                            settings.search_rrf_constant, mapping)
                        report['per_query'].append(dict(condition=condition, mode=mode, query_id=query['query_id'],
                            question=query['question'], relevant_document_ids=query['relevant_document_ids'],
                            source_document_id=query['source_document_id'], document_category=docs[query['source_document_id']]['category'],
                            query_type=query['query_type'], chunks=chunks, **pool_diagnostics, **document_metrics(query['relevant_document_ids'], chunks)))
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-create-collections', action='store_true')
    args = parser.parse_args()
    if not args.allow_create_collections:
        parser.error('Explicit --allow-create-collections required; creates fresh local collections')
    # Fixed dataset and output roots prevent indexing arbitrary organizational data.
    from rag.config import Settings
    settings = Settings()
    try:
        validate_configuration(settings)
    except ValueError as exc:
        parser.error(str(exc))
    data = load_dataset()
    root = Path(__file__).resolve().parents[1] / 'results/ocr_retrieval'
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='run-', dir=root))
    identity = embedding_identity(settings)
    report = {'dataset_hash_scope': HASH_SCOPE, 'fresh_ocr_artifact': 'fresh_ocr.json', 'dataset_version': VERSION, 'dataset_sha256': data[-1], 'document_count': 20, 'query_count': 50,
        'status': 'incomplete', 'per_query': [], 'limitations': LIMITATIONS,
        'configuration': {'ocr': benchmark_ocr_settings(settings).model_dump(mode='json'),
            'image_pdf_conversion': 'unchanged pixels; lossless GIF/WebP to PNG; 300 DPI page geometry',
            'embedding': asdict(identity), 'embedding_fingerprint': identity.fingerprint,
            'chunking': {'max_tokens': settings.parsing.chunk_max_tokens, 'overlap_tokens': settings.parsing.chunk_overlap_tokens,
                         'max_chunks': settings.parsing.chunk_max_chunks},
            'normalization': 'rag.parsing.unicode.normalize_extracted_text', 'sparse_analyzer': ANALYZER,
            'sparse_modifier': 'idf', 'dense_distance': 'cosine', 'modes': MODES, 'top_k_documents': 5,
            'dense_candidates': settings.search_dense_candidates, 'sparse_candidates': settings.search_sparse_candidates,
            'rrf_constant': settings.search_rrf_constant, 'backend': 'persistent local Qdrant'}}
    try:
        asyncio.run(evaluate(settings, directory, data, report, args.allow_create_collections))
        report['status'] = 'complete'
    except Exception as exc:
        report['error_type'] = type(exc).__name__  # No endpoints, credentials or response bodies.
        if isinstance(getattr(exc, 'code', None), str):
            report['error_code'] = exc.code
    finally:
        report['summary'] = summarize(report['per_query'])
        (directory / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        (directory / 'summary.md').write_text(markdown(report), encoding='utf-8')
    print(f"Run status: {report['status']}; error: {report.get('error_type', 'none')}; artifacts: {directory}")
    return 0 if report['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
