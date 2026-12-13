"""Deterministic offline tests. No embeddings, OCR, application or remote services."""
import copy
import json
from unittest.mock import Mock

import pytest

from benchmarks.ocr_retrieval.runner import (
    CONDITIONS, DATASET, VERSION, collection_names, create_collections,
    dataset_hash, document_metrics, load_dataset, markdown, summarize, validate_dataset, validate_configuration,
    benchmark_ocr_settings, generate_fresh_ocr, image_to_scanned_pdf, require_usable_ocr,
)


def inputs():
    read = lambda name: json.loads((DATASET / name).read_text(encoding='utf-8'))
    return [read('manifest.json'),
            [json.loads(line) for line in (DATASET / 'ocr_eval_20.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()],
            read('golden_queries.json')]


def test_frozen_schema_and_all_50_queries():
    docs, refs, golden, digest = load_dataset()
    assert len(docs) == len(refs) == 20
    assert len(golden['queries']) == 50
    assert golden['version'] == VERSION and len(digest) == 64
    assert all(q['approved'] and q['eligible_for_scoring'] for q in golden['queries'])
    approved = [q for q in golden['queries'] if q['judgment_status'] == 'developer_approved']
    assert {q['query_id'] for q in approved} == {'ocrret_010', 'ocrret_011', 'ocrret_012'}
    assert all(q['previous_judgment_status'] == 'needs_image_numeric_verification' and q['review_note'] for q in approved)


@pytest.mark.parametrize('source', [0, 1])
@pytest.mark.parametrize('change', ['missing', 'duplicate'])
def test_missing_or_duplicate_document_ids(source, change):
    values = inputs()
    if change == 'missing':
        values[source].pop()
    else:
        values[source].append(copy.deepcopy(values[source][0]))
    with pytest.raises(ValueError):
        validate_dataset(*values)


@pytest.mark.parametrize('source,field', [(1, 'text')])
@pytest.mark.parametrize('value', [None, '', '   '])
def test_missing_text(source, field, value):
    values = inputs()
    values[source][0][field] = value
    with pytest.raises(ValueError):
        validate_dataset(*values)


@pytest.mark.parametrize('field,value', [('relevant_document_ids', ['unknown']), ('source_document_id', 'unknown'),
                                        ('approved', False), ('eligible_for_scoring', False), ('question', '')])
def test_invalid_query(field, value):
    values = inputs()
    values[2]['queries'][0][field] = value
    with pytest.raises(ValueError):
        validate_dataset(*values)


def test_missing_and_duplicate_query():
    for duplicate in (False, True):
        values = inputs()
        values[2]['queries'].pop()
        if duplicate:
            values[2]['queries'].append(copy.deepcopy(values[2]['queries'][0]))
        with pytest.raises(ValueError):
            validate_dataset(*values)


def test_hash_reproducibility_and_content_sensitivity(tmp_path):
    import shutil
    root = tmp_path / 'dataset'
    shutil.copytree(DATASET, root)
    original = dataset_hash(root)
    assert original == dataset_hash(root) == dataset_hash(DATASET)
    path = root / 'golden_queries.json'
    path.write_bytes(path.read_bytes() + b'\n')
    assert dataset_hash(root) != original
    path.write_bytes((DATASET / 'golden_queries.json').read_bytes())
    image = next((root / 'images').iterdir())
    image.write_bytes(image.read_bytes() + b'x')
    assert dataset_hash(root) != original


def test_document_mapping_and_metrics():
    chunks = [{'document_id': d, 'chunk_id': str(i)} for i, d in enumerate(['b', 'b', 'a', 'c', 'd', 'e', 'z'])]
    result = document_metrics(['a', 'z'], chunks)
    assert result['documents'] == ['b', 'a', 'c', 'd', 'e']
    assert result['first_relevant_rank'] == 2
    assert result['metrics'] == {'recall': .5, 'mrr': .5, 'precision': .2}
    assert document_metrics(['z'], [])['metrics'] == {'recall': 0, 'mrr': 0, 'precision': 0}


def test_collection_isolation_and_explicit_opt_in():
    names = collection_names('deterministic')
    assert len(set(names.values())) == 2
    client = Mock()
    client.collection_exists.return_value = False
    with pytest.raises(ValueError):
        create_collections(client, names, 8, False)
    client.create_collection.assert_not_called()
    create_collections(client, names, 8, True)
    assert {c.kwargs['collection_name'] for c in client.create_collection.call_args_list} == set(names.values())
    assert client.delete_collection.call_count == 0


def test_preexisting_collection_never_modified():
    client = Mock()
    client.collection_exists.side_effect = [False, True]
    with pytest.raises(ValueError):
        create_collections(client, collection_names('existing'), 8, True)
    client.create_collection.assert_not_called()
    client.upsert.assert_not_called()
    client.delete_collection.assert_not_called()


@pytest.mark.parametrize('names', [{'ground_truth': 'production', 'bina_ocr': 'production'},
                                   {'ground_truth': 'benchmark_ocr_pilot_one'},
                                   {'ground_truth': 'benchmark_ocr_pilot_one', 'bina_ocr': 'benchmark_ocr_pilot_one'}])
def test_invalid_configuration(names):
    client = Mock()
    with pytest.raises(ValueError):
        create_collections(client, names, 8, True)
    client.create_collection.assert_not_called()


def test_paired_deltas_and_reports(tmp_path):
    rows = []
    for condition in CONDITIONS:
        for i, (a, b) in enumerate([(None, 2), (1, None), (3, 3)]):
            first = a if condition == 'ground_truth' else b
            docs = ['other'] * (first - 1) + ['gold'] if first else []
            # Unique nonrelevant documents preserve the intended document ranks.
            chunks = [{'document_id': f'other-{j}' if d == 'other' else d} for j, d in enumerate(docs)]
            rows.append(dict(condition=condition, mode='hybrid', query_id=f'q{i}', source_document_id='gold',
                             document_category='letters', query_type='semantic', **document_metrics(['gold'], chunks)))
    summary = summarize(rows)
    assert summary['ocr_minus_ground_truth']['hybrid']['first_relevant_rank'] == {'improves': 1, 'worsens': 1, 'preserves': 1}
    assert summary['conditions']['ground_truth']['hybrid']['all']['count'] == 3
    assert 'document_category/letters' in summary['conditions']['bina_ocr']['hybrid']
    report = dict(dataset_version=VERSION, dataset_sha256='a' * 64, configuration={'top_k_documents': 5},
                  per_query=rows, summary=summary, status='complete')
    path = tmp_path / 'report.json'
    path.write_text(json.dumps(report), encoding='utf-8')
    assert json.loads(path.read_text()) == report
    text = markdown(report)
    assert VERSION in text and 'a' * 64 in text and 'Precision@5' in text
    assert 'no statistical significance' in text and 'q0' in text


@pytest.mark.parametrize('dense,sparse', [(4, 50), (50, 4), (0, 0)])
def test_invalid_candidate_counts(dense, sparse):
    from types import SimpleNamespace
    settings = SimpleNamespace(search_dense_candidates=dense, search_sparse_candidates=sparse)
    with pytest.raises(ValueError):
        validate_configuration(settings)


def test_invalid_dimensions():
    client = Mock()
    with pytest.raises(ValueError):
        create_collections(client, collection_names('bad-dimensions'), 0, True)
    client.create_collection.assert_not_called()


def ocr_document(text='متن آزمایشی خوانا برای ارزیابی استخراج', selected='ocr'):
    from uuid import NAMESPACE_URL, uuid5
    from rag.parsing.models import ParsedBlock, ParsedDocument, PageExtraction
    return ParsedDocument(document_id=uuid5(NAMESPACE_URL, 'ocr-pilot/image_013'),
        media_type='application/pdf', content_sha256='a' * 64,
        blocks=(ParsedBlock(index=0, kind='pdf_text', text=text or 'empty', raw_text=text or 'empty',
                            page_number=1, extraction_source=selected),),
        pages=(PageExtraction(page_number=1, native_text='', ocr_text=text, selected_source=selected),))


def test_benchmark_override_preserves_limits_and_production_default():
    from types import SimpleNamespace
    from rag.parsing.config import ParsingSettings
    original = ParsingSettings(ocr_timeout_seconds=17, ocr_max_pixels=1234567)
    actual = benchmark_ocr_settings(SimpleNamespace(parsing=original))
    assert not original.ocr_enabled
    assert actual.ocr_enabled and actual.ocr_provider == 'bina'
    expected = original.model_dump()
    expected.update(ocr_enabled=True, ocr_provider='bina')
    assert actual.model_dump() == expected


@pytest.mark.parametrize('text,selected', [('', 'ocr'), ('   ', 'ocr'), ('bad\ufffd', 'ocr'), ('native', 'native')])
def test_unusable_or_non_ocr_selection_rejected(text, selected):
    from rag.parsing.config import ParsingSettings
    from rag.parsing.ocr import OCRFailedError
    with pytest.raises(OCRFailedError):
        require_usable_ocr(ocr_document(text, selected), ParsingSettings())


def test_loader_and_hash_ignore_historical_ocr(tmp_path):
    import shutil
    root = tmp_path / 'dataset'
    shutil.copytree(DATASET, root)
    before = dataset_hash(root)
    historical = root / "bina_results_20.json"
    historical.write_text('{"historical": true}', encoding="utf-8")

    assert dataset_hash(root) == before

    historical.unlink()

    assert dataset_hash(root) == before
    docs, refs, golden, after = load_dataset(root)
    assert before == after and len(docs) == 20 and len(golden['queries']) == 50


def test_fresh_ocr_uses_production_parser_and_persists_provenance(tmp_path, monkeypatch):
    import benchmarks.ocr_retrieval.runner as runner
    from rag.parsing.config import ParsingSettings
    from rag.parsing.bina import BinaOCRProvider
    from uuid import NAMESPACE_URL, uuid5
    parsed = ocr_document()
    parser = Mock()
    parser.parse.return_value = parsed
    factory = Mock(return_value=parser)
    monkeypatch.setattr(runner, 'PyMuPDFParser', factory)
    converter = Mock(return_value=b'%PDF-test')
    monkeypatch.setattr(runner, 'image_to_scanned_pdf', converter)
    settings = ParsingSettings(ocr_enabled=True, ocr_provider='bina')
    result = generate_fresh_ocr({'image_013': {'image': 'images/image_013.jpg'}}, DATASET, tmp_path, settings)
    assert result['image_013'] == parsed
    assert factory.call_args.args[0] == settings
    assert isinstance(factory.call_args.kwargs['ocr_provider'], BinaOCRProvider)
    parser.parse.assert_called_once_with(uuid5(NAMESPACE_URL, 'ocr-pilot/image_013'), b'%PDF-test', source_version=VERSION)
    records = json.loads((tmp_path / 'fresh_ocr.json').read_text())
    assert records[0]['status'] == 'ok' and records[0]['selected_extraction_source'] == 'ocr'
    assert records[0]['ocr_text'] == parsed.pages[0].ocr_text
    assert records[0]['processing_seconds'] >= 0
    assert records[0]['ocr_configuration']['ocr_enabled']
    assert (tmp_path / 'fresh_ocr/image_013.pdf').read_bytes() == b'%PDF-test'
    assert (tmp_path / 'fresh_ocr/image_013.parsed.json').is_file()


def test_fresh_ocr_attempts_all_documents_and_fails_without_fallback(tmp_path, monkeypatch):
    import benchmarks.ocr_retrieval.runner as runner
    from rag.parsing.config import ParsingSettings
    from rag.parsing.ocr import OCRFailedError, OCRUnavailable
    parser = Mock()
    parser.parse.side_effect = [OCRUnavailable(), ocr_document()]
    monkeypatch.setattr(runner, 'PyMuPDFParser', Mock(return_value=parser))
    monkeypatch.setattr(runner, 'image_to_scanned_pdf', Mock(return_value=b'%PDF-test'))
    with pytest.raises(OCRFailedError):
        generate_fresh_ocr({'image_013': {'image': 'images/image_013.jpg'},
                            'image_028': {'image': 'images/image_028.jpg'}},
                           DATASET, tmp_path, ParsingSettings(ocr_enabled=True, ocr_provider='bina'))
    assert parser.parse.call_count == 2
    records = json.loads((tmp_path / 'fresh_ocr.json').read_text())
    assert records[0]['status'] == 'failed' and records[0]['ocr_text'] is None
    assert records[0]['error_code'] == 'ocr_not_provisioned'
    assert records[1]['status'] == 'ok'


@pytest.mark.parametrize('format,suffix', [('PNG', '.png'), ('JPEG', '.jpg'), ('GIF', '.gif'), ('WEBP', '.webp')])
def test_image_conversion_is_single_page_scanned_pdf(tmp_path, format, suffix):
    import pymupdf
    from PIL import Image
    image = tmp_path / ('source' + suffix)
    Image.new('RGB', (300, 600), 'white').save(image, format=format)
    original = image.read_bytes()
    content = image_to_scanned_pdf(image)
    assert image.read_bytes() == original
    with pymupdf.open(stream=content, filetype='pdf') as pdf:
        assert pdf.page_count == 1
        page = pdf[0]
        assert page.rect.width == pytest.approx(72)
        assert page.rect.height == pytest.approx(144)
        assert page.get_text() == ''
        images = page.get_images()
        assert len(images) == 1 and images[0][2:4] == (300, 600)



def test_ocr_failure_prevents_indexing_and_embeddings(tmp_path, monkeypatch):
    import asyncio
    import benchmarks.ocr_retrieval.runner as runner
    from rag.parsing.ocr import OCRFailedError
    fresh = Mock(side_effect=OCRFailedError())
    client = Mock()
    provider = Mock()
    monkeypatch.setattr(runner, 'generate_fresh_ocr', fresh)
    monkeypatch.setattr(runner, 'benchmark_ocr_settings', Mock(return_value=object()))
    monkeypatch.setattr(runner, 'QdrantClient', client)
    monkeypatch.setattr(runner, 'create_embedding_provider', provider)
    with pytest.raises(OCRFailedError):
        asyncio.run(runner.evaluate(object(), tmp_path, ({}, {}, {}, 'digest'), {}, True))
    fresh.assert_called_once()
    client.assert_not_called()
    provider.assert_not_called()


def test_no_opt_in_does_not_start_ocr(tmp_path, monkeypatch):
    import asyncio
    import benchmarks.ocr_retrieval.runner as runner
    fresh = Mock()
    monkeypatch.setattr(runner, 'generate_fresh_ocr', fresh)
    with pytest.raises(ValueError):
        asyncio.run(runner.evaluate(object(), tmp_path, (), {}, False))
    fresh.assert_not_called()


def test_multiframe_source_is_rejected(tmp_path):
    from PIL import Image
    path = tmp_path / 'animated.gif'
    Image.new('RGB', (10, 10), 'white').save(path, save_all=True,
        append_images=[Image.new('RGB', (10, 10), 'black')])
    with pytest.raises(ValueError, match='one source image frame'):
        image_to_scanned_pdf(path)


def candidate_fixture(document, ordinal):
    from uuid import NAMESPACE_URL, uuid5
    from rag.retrieval import CandidateIdentity
    from rag.lexical import ANALYZER
    import hashlib
    return CandidateIdentity(document_type='page', document_id=uuid5(NAMESPACE_URL, document),
        generation_id=uuid5(NAMESPACE_URL, 'benchmark-generation'),
        chunk_id=hashlib.sha256(f'{document}/{ordinal}'.encode()).hexdigest(),
        source_version=VERSION, embedding_fingerprint='a' * 64, sparse_analyzer=ANALYZER)


def candidate_client(candidates, sparse_candidates=None):
    from types import SimpleNamespace
    client = Mock()
    def query(**kwargs):
        source = candidates if kwargs['using'] == 'dense' else (sparse_candidates or [])
        return SimpleNamespace(points=[SimpleNamespace(id=str(c.point_id), score=float(len(source) - i),
            payload=c.model_dump(mode='json')) for i, c in enumerate(source[:kwargs['limit']])])
    client.query_points.side_effect = query
    return client


def test_exhaustive_pool_reaches_documents_beyond_duplicate_document_chunks():
    from types import SimpleNamespace
    from rag.lexical import encode
    from benchmarks.ocr_retrieval.runner import candidate_pool_size, retrieve_candidate_branches, rank_document_candidates
    candidates = [candidate_fixture('a', i) for i in range(55)] + [candidate_fixture(d, 0) for d in 'bcdef']
    settings = SimpleNamespace(search_dense_candidates=50, search_sparse_candidates=50)
    size = candidate_pool_size({'ground_truth': len(candidates), 'bina_ocr': 75}, settings)
    assert size == 75
    client = candidate_client(candidates)
    branches, diagnostics = retrieve_candidate_branches(client, 'benchmark-only', [1.0], encode('query', document=False), size, len(candidates))
    mapping = {c.document_id: d for d in 'abcdef' for c in candidates if c.document_id == candidate_fixture(d, 0).document_id}
    chunks, pool = rank_document_candidates(branches, diagnostics, 'dense', 60, mapping)
    result = document_metrics(['e'], chunks)
    assert result['documents'] == list('abcde')
    assert result['retrieved_chunks'] == 60 and result['unique_retrieved_documents'] == 6
    assert result['unique_top_5_documents'] == 5 and not result['fewer_than_five_unique_results']
    assert result['metrics'] == {'recall': 1.0, 'mrr': .2, 'precision': .2}
    assert pool['candidate_pool_size'] == 75 and pool['pool_exhausted']
    assert all(call.kwargs['limit'] == 75 for call in client.query_points.call_args_list)


def test_sparse_insufficient_candidates_are_reported_without_padding():
    from rag.lexical import encode
    from benchmarks.ocr_retrieval.runner import retrieve_candidate_branches, rank_document_candidates
    a, b = candidate_fixture('a', 0), candidate_fixture('b', 0)
    # An exact duplicate point is deduplicated by production candidate ranking.
    client = candidate_client([a, b], [a, a, b])
    branches, diagnostics = retrieve_candidate_branches(client, 'benchmark-only', [1.0], encode('query', document=False), 20, 10)
    chunks, pool = rank_document_candidates(branches, diagnostics, 'sparse', 60, {a.document_id: 'a', b.document_id: 'b'})
    result = document_metrics(['b', 'missing'], chunks)
    assert result['documents'] == ['a', 'b']
    assert result['retrieved_chunks'] == result['unique_retrieved_documents'] == result['unique_top_5_documents'] == 2
    assert result['fewer_than_five_unique_results'] and pool['pool_exhausted']
    assert pool['branches']['sparse']['returned_chunks'] == 3
    assert result['metrics'] == {'recall': .5, 'mrr': .5, 'precision': .2}


def test_tokenless_sparse_pool_is_exhausted_without_query_or_fabrication():
    from qdrant_client import models
    from benchmarks.ocr_retrieval.runner import retrieve_candidate_branches, rank_document_candidates
    client = candidate_client([])
    branches, diagnostics = retrieve_candidate_branches(client, 'benchmark-only', [1.0],
        models.SparseVector(indices=[], values=[]), 20, 20)
    chunks, pool = rank_document_candidates(branches, diagnostics, 'sparse', 60, {})
    assert chunks == [] and pool['pool_exhausted']
    assert document_metrics(['a'], chunks)['unique_top_5_documents'] == 0
    assert client.query_points.call_count == 1  # Dense only.


@pytest.mark.parametrize('mode', ['dense', 'sparse', 'hybrid'])
def test_document_order_is_first_occurrence_of_unchanged_production_ranking(mode):
    from rag.retrieval import rank
    from benchmarks.ocr_retrieval.runner import rank_document_candidates
    a1, a2, b, c = (candidate_fixture(d, i) for d, i in [('a', 0), ('a', 1), ('b', 0), ('c', 0)])
    branches = {'dense': [a1, a2, b, c], 'sparse': [c, a2, b]}
    diagnostics = {name: {'candidate_pool_size': 10, 'pool_exhausted': True} for name in branches}
    mapping = {a1.document_id: 'a', b.document_id: 'b', c.document_id: 'c'}
    selected = list(branches.values()) if mode == 'hybrid' else [branches[mode]]
    expected = rank(selected, {x for branch in selected for x in branch}, 60)
    chunks, _ = rank_document_candidates(branches, diagnostics, mode, 60, mapping)
    assert [row['point_id'] for row in chunks] == [str(x.point_id) for x in expected]
    result = document_metrics(['b'], chunks)
    assert result['documents'] == list(dict.fromkeys(mapping[x.document_id] for x in expected))[:5]


def test_exact_limit_and_truncated_pool_exhaustion_are_distinguished():
    from rag.lexical import encode
    from benchmarks.ocr_retrieval.runner import retrieve_candidate_branches
    candidates = [candidate_fixture('a', i) for i in range(5)]
    for corpus_count, exhausted in [(5, True), (10, False)]:
        _, diagnostics = retrieve_candidate_branches(candidate_client(candidates), 'benchmark-only', [1.0],
            encode('query', document=False), 5, corpus_count)
        assert diagnostics['dense']['pool_exhausted'] is exhausted


def test_short_result_queries_are_listed_in_json_and_markdown():
    from benchmarks.ocr_retrieval.runner import summarize, markdown
    row = dict(condition='bina_ocr', mode='sparse', query_id='ocrret_001', source_document_id='a',
        document_category='letters', query_type='semantic', candidate_pool_size=100, pool_exhausted=True,
        **document_metrics(['a'], [{'document_id': 'a'}]))
    summary = summarize([row])
    short = summary['queries_with_fewer_than_five_unique_results']
    assert len(short) == 1 and short[0]['query_id'] == 'ocrret_001'
    assert short[0]['unique_top_5_documents'] == 1 and short[0]['pool_exhausted']
    text = markdown(dict(dataset_version=VERSION, dataset_sha256='a' * 64,
        configuration={}, summary=summary, per_query=[row], status='complete'))
    assert 'Retrieved chunks' in text and 'Pool per branch' in text and 'ocrret_001' in text


def test_pool_policy_is_shared_and_independent_of_condition_order():
    from types import SimpleNamespace
    from benchmarks.ocr_retrieval.runner import candidate_pool_size
    settings = SimpleNamespace(search_dense_candidates=50, search_sparse_candidates=80)
    assert candidate_pool_size({'ground_truth': 90, 'bina_ocr': 120}, settings) == 120
    assert candidate_pool_size({'ground_truth': 120, 'bina_ocr': 90}, settings) == 120
    assert candidate_pool_size({'ground_truth': 20, 'bina_ocr': 25}, settings) == 80


def test_hybrid_counts_distinct_chunks_across_branches():
    from benchmarks.ocr_retrieval.runner import rank_document_candidates
    a, b, c = [candidate_fixture(d, 0) for d in 'abc']
    branches = {'dense': [a, b], 'sparse': [b, c]}
    diagnostics = {name: {'candidate_pool_size': 20, 'pool_exhausted': True,
                          'returned_chunks': 2, 'unique_retrieved_chunks': 2} for name in branches}
    mapping = {candidate.document_id: d for candidate, d in zip((a, b, c), 'abc')}
    chunks, pool = rank_document_candidates(branches, diagnostics, 'hybrid', 60, mapping)
    result = document_metrics(['b'], chunks)
    assert result['retrieved_chunks'] == result['unique_retrieved_documents'] == 3
    assert result['documents'][0] == 'b'  # Supported by both branches, using production RRF.
    assert result['metrics']['mrr'] == 1.0 and pool['candidate_pool_size'] == 20
    assert pool['pool_exhausted']
