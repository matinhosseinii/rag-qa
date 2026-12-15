"""Local Arrow inspection, deterministic selection, and source-grounded validation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import sys

DEFAULT = Path(__file__).resolve().parents[1] / 'datasets/miracl_fa_100_1000'
ACTIVE_MANIFEST_SHA256 = 'b52bc0e7a029d9da202fb065d7aba0bb517559522a7f44ec298a48f6dc662b33'
VERSION = 'miracl-fa-reduced-v1'
SEED = 20261215


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def write_rows(path, rows):
    path.write_text(''.join(dumps(r) + '\n' for r in rows), encoding='utf-8')


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def arrow_rows(root):
    import pyarrow as pa
    import pyarrow.ipc as ipc
    state = json.loads((root / 'state.json').read_text())
    for item in state['_data_files']:
        filename = item['filename']
        if Path(filename).name != filename:
            raise ValueError('Unsafe Arrow filename')
        with pa.memory_map(str(root / filename), 'r') as source:
            for batch in ipc.open_stream(source):
                yield from batch.to_pylist()


def source_record(root):
    state = json.loads((root / 'state.json').read_text())
    names = ['dataset_info.json', 'state.json'] + [f['filename'] for f in state['_data_files']]
    info = json.loads((root / 'dataset_info.json').read_text())
    return {'dataset_name': info['dataset_name'], 'config': info['config_name'],
            'version': info['version'], 'fingerprint': state.get('_fingerprint'),
            'features': info['features'], 'files': {n: sha(root / n) for n in sorted(names)}}


def terms(text):
    # Reuse production Persian lexical normalization, without application retrieval/DB imports.
    from rag.lexical import tokens
    return tokens(text)


def stable(seed, value):
    return hashlib.sha256(f'{seed}\0{value}'.encode()).hexdigest()


def select_queries(rows, count, seed):
    """TF-IDF cosine farthest-first with length/form coverage, no relevance input."""
    import numpy as np
    if not 1 <= count <= len(rows):
        raise ValueError('Invalid query count')
    ordered = sorted(rows, key=lambda r: stable(seed, r['query_id']))
    bags = [Counter(terms(r['query'])) for r in ordered]
    vocab = sorted(set().union(*bags))
    lookup = {t: i for i, t in enumerate(vocab)}
    df = Counter(t for b in bags for t in b)
    matrix = np.zeros((len(rows), len(vocab)), dtype=np.float64)
    for i, b in enumerate(bags):
        for t, frequency in b.items():
            matrix[i, lookup[t]] = (1 + math.log(frequency)) * math.log(1 + len(rows) / df[t])
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    def stratum(row):
        ts = terms(row['query'])
        form = next((w for w in ('چند', 'چه', 'کدام', 'چرا', 'چگونه', 'کی', 'کجا', 'آیا') if w in ts), 'other')
        return f'{form}/{"short" if len(ts) <= 6 else "medium" if len(ts) <= 12 else "long"}'
    strata = [stratum(r) for r in ordered]
    coverage = Counter()
    similarity = np.zeros(len(rows))
    chosen = []
    for _ in range(count):
        scores = 1 - similarity + np.array([0.15 / (1 + coverage[s]) for s in strata])
        scores[chosen] = -float('inf')
        i = int(np.argmax(scores))
        chosen.append(i)
        coverage[strata[i]] += 1
        similarity = np.maximum(similarity, matrix @ matrix[i])
    selected = [ordered[i] for i in chosen]
    return selected, {ordered[i]['query_id']: strata[i] for i in chosen}


def judgments(row):
    result = {}
    for field, grade in [('positive_passages', 1), ('negative_passages', 0)]:
        for passage in row[field]:
            did = passage['docid']
            if did in result and result[did] != grade:
                raise ValueError('Contradictory local judgments')
            result[did] = grade
    if not any(result.values()):
        raise ValueError('Query has no positives')
    return result


def build(corpus_root, dev_root, output, *, seed=SEED, query_count=100, passage_count=1000, pool_size=12000):
    if any(output.resolve().is_relative_to(source.resolve()) for source in (corpus_root, dev_root)):
        raise ValueError('Output must be outside the source datasets')
    if output.exists():
        raise ValueError('Refusing to overwrite existing output')
    dev = list(arrow_rows(dev_root))
    if len({r['query_id'] for r in dev}) != len(dev):
        raise ValueError('Duplicate source query IDs')
    selected, strata = select_queries(dev, query_count, seed)
    required = {}
    for row in selected:
        for field in ('positive_passages', 'negative_passages'):
            for passage in row[field]:
                if passage['docid'] in required and required[passage['docid']] != passage:
                    raise ValueError('Conflicting source passage content')
                required[passage['docid']] = passage
    for r in selected:
        judgments(r)
    if len(required) > passage_count:
        raise ValueError('Target too small to preserve all selected-query judgments')
    # A bounded uniform reservoir over the complete local corpus; no retrieval service.
    rng = random.Random(seed)
    reservoir, found = [], {}
    source_count = 0
    for i, passage in enumerate(arrow_rows(corpus_root)):
        source_count += 1
        did = passage['docid']
        if did in required:
            if did in found or passage != required[did]:
                raise ValueError('Duplicate ID or corpus/dev content mismatch')
            found[did] = passage
        if len(reservoir) < pool_size:
            reservoir.append(passage)
        else:
            j = rng.randrange(i + 1)
            if j < pool_size:
                reservoir[j] = passage
    if found.keys() != required.keys():
        raise ValueError('Judged passages missing from source corpus')
    pool = {p['docid']: p for p in reservoir}
    bags = {did: Counter(terms(p['title'] + '\n' + p['text'])) for did, p in pool.items()}
    df = Counter(t for b in bags.values() for t in b)
    inverted = defaultdict(list)
    for did, bag in bags.items():
        for t in bag:
            inverted[t].append(did)
    chosen = dict(found)
    reasons = defaultdict(set)
    for r in selected:
        for did, grade in judgments(r).items():
            reasons[did].add('original_positive' if grade else 'original_negative')
    hard = {}
    # Lexical hard-negative candidates are unjudged, never relabeled as zero.
    for r in selected:
        known = judgments(r)
        scores = defaultdict(float)
        for t in set(terms(r['query'])):
            for did in inverted.get(t, []):
                scores[did] += math.log(1 + len(pool) / df[t]) * min(bags[did][t], 3) / math.sqrt(sum(bags[did].values()))
        ranked = sorted((d for d in scores if d not in known), key=lambda d: (-scores[d], stable(seed, d)))[:5]
        hard[r['query_id']] = ranked
        for did in ranked:
            chosen[did] = pool[did]
            reasons[did].add('lexical_hard_candidate_unjudged')
    if len(chosen) > passage_count:
        raise ValueError('Target too small for hard candidates')
    # Prefer different Wikipedia articles in the random background.
    articles = {d.split('#')[0] for d in chosen}
    ordered = sorted(pool, key=lambda d: stable(seed, d))
    for unique_article in (True, False):
        for did in ordered:
            if len(chosen) == passage_count:
                break
            article = did.split('#')[0]
            if did in chosen or (unique_article and article in articles):
                continue
            chosen[did] = pool[did]
            reasons[did].add('random_background_unjudged')
            articles.add(article)
    if len(chosen) != passage_count:
        raise ValueError('Insufficient reservoir; increase pool size')
    manifest = {'version': VERSION, 'official_miracl_score': False, 'seed': seed,
                'software': {'python': sys.version.split()[0], **{p: importlib.metadata.version(p) for p in ('numpy', 'pyarrow', 'qdrant-client')}},
                'lexical_source_sha256': sha(Path(__file__).resolve().parents[2] / 'src/rag/lexical.py'),
                'query_count': query_count, 'passage_count': passage_count,
                'source_corpus_count': source_count, 'source_dev_count': len(dev),
                'reservoir_size': pool_size, 'sources': {'corpus': source_record(corpus_root), 'dev': source_record(dev_root)},
                'methodology': {'queries': 'TF-IDF cosine farthest-first; 0.15/(1+stratum_count) bonus; question-form/length strata; SHA256 seeded order breaks ties',
                                'passages': 'all positive and negative selected-query judgments; five lexical candidates/query from seeded full-corpus reservoir; article-diverse random fill',
                                'qrels': 'local positive_passages=1, negative_passages=0; all other query/passage pairs unjudged',
                                'hard_candidates': 'lexical similarity proxy, not human-verified negatives; may be relevant',
                                'text': 'unchanged title and text; one original passage per retrieval unit'},
                'selection': {'strata': dict(sorted(Counter(strata.values()).items())),
                              'passage_reasons': dict(sorted(Counter(reason for rs in reasons.values() for reason in rs).items()))}}
    output.mkdir(parents=True)
    write_rows(output / 'queries.jsonl', [{'query_id': r['query_id'], 'query': r['query']} for r in sorted(selected, key=lambda r: r['query_id'])])
    write_rows(output / 'corpus.jsonl', [chosen[d] for d in sorted(chosen)])
    qrels = [{'query_id': r['query_id'], 'docid': did, 'relevance': grade} for r in sorted(selected, key=lambda r: r['query_id']) for did, grade in sorted(judgments(r).items())]
    write_rows(output / 'qrels.jsonl', qrels)
    write_rows(output / 'selection.jsonl', [{'query_id': r['query_id'], 'stratum': strata[r['query_id']], 'hard_candidate_ids': hard[r['query_id']]} for r in sorted(selected, key=lambda r: r['query_id'])])
    manifest['files'] = {n: sha(output / n) for n in ('queries.jsonl', 'corpus.jsonl', 'qrels.jsonl', 'selection.jsonl')}
    manifest['builder_sha256'] = sha(Path(__file__))
    (output / 'manifest.json').write_text(dumps(manifest) + '\n', encoding='utf-8')
    return manifest


def validate(root, corpus_root=None, dev_root=None):
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest['version'] != VERSION or manifest['official_miracl_score'] is not False:
        raise ValueError('Unexpected dataset identity')
    names = {'queries.jsonl', 'corpus.jsonl', 'qrels.jsonl', 'selection.jsonl'}
    if set(manifest['files']) != names:
        raise ValueError('Unexpected dataset file inventory')
    for name, digest in manifest['files'].items():
        if sha(root / name) != digest:
            raise ValueError(f'Checksum mismatch: {name}')
    def unique(name, key):
        rows = read_rows(root / name)
        result = {r[key]: r for r in rows}
        if len(rows) != len(result) or any(not isinstance(k, str) or not k for k in result):
            raise ValueError(f'Invalid/duplicate IDs: {name}')
        return result
    queries = unique('queries.jsonl', 'query_id')
    corpus = unique('corpus.jsonl', 'docid')
    if len(queries) != manifest['query_count'] or len(corpus) != manifest['passage_count']:
        raise ValueError('Count mismatch')
    if any(not r['query'].strip() for r in queries.values()) or any(not r['text'].strip() for r in corpus.values()):
        raise ValueError('Empty query or passage')
    qrels = defaultdict(dict)
    for r in read_rows(root / 'qrels.jsonl'):
        qid, did, grade = r['query_id'], r['docid'], r['relevance']
        if qid not in queries or did not in corpus or type(grade) is not int or grade not in (0, 1) or did in qrels[qid]:
            raise ValueError('Invalid qrel')
        qrels[qid][did] = grade
    if set(qrels) != set(queries) or any(not any(v.values()) for v in qrels.values()):
        raise ValueError('Missing positive judgments')
    selections = unique('selection.jsonl', 'query_id')
    if selections.keys() != queries.keys():
        raise ValueError('Selection/query mismatch')
    if dict(Counter(r['stratum'] for r in selections.values())) != manifest['selection']['strata']:
        raise ValueError('Stratum counts do not match selection')
    for qid, row in selections.items():
        ids = row['hard_candidate_ids']
        if len(ids) != len(set(ids)) or not set(ids) <= corpus.keys() or set(ids) & qrels[qid].keys():
            raise ValueError('Invalid unjudged hard candidates')
    if (corpus_root is None) != (dev_root is None):
        raise ValueError('Provide both source directories')
    if corpus_root is not None:
        for name, source in [('corpus', corpus_root), ('dev', dev_root)]:
            if source_record(source) != manifest['sources'][name]:
                raise ValueError('Source identity mismatch')
        dev = list(arrow_rows(dev_root))
        selected = {r['query_id']: r for r in dev if r['query_id'] in queries}
        if selected.keys() != queries.keys():
            raise ValueError('Unknown source query')
        for qid, r in selected.items():
            if r['query'] != queries[qid]['query'] or judgments(r) != qrels[qid]:
                raise ValueError('Original query/judgments not preserved')
        sampled, strata = select_queries(dev, len(queries), manifest['seed'])
        if {r['query_id'] for r in sampled} != queries.keys() or any(strata[qid] != row['stratum'] for qid, row in selections.items()):
            raise ValueError('Query sampling does not reproduce')
        found = set()
        for p in arrow_rows(corpus_root):
            if p['docid'] in corpus:
                if p != corpus[p['docid']] or p['docid'] in found:
                    raise ValueError('Original passage changed or duplicate')
                found.add(p['docid'])
        if found != corpus.keys():
            raise ValueError('Missing source passage')
    return queries, corpus, dict(qrels), manifest


def validate_active(root=DEFAULT):
    """Admit only the frozen active dataset, independently of removed parent files."""
    if sha(root / 'manifest.json') != ACTIVE_MANIFEST_SHA256:
        raise ValueError('Active dataset manifest identity mismatch')
    result = validate(root)
    if len(result[0]) != 100 or len(result[1]) != 1000:
        raise ValueError('Active benchmark requires 100 queries / 1,000 passages')
    return result


def main():
    parser = argparse.ArgumentParser(description='Validate the frozen active MIRACL dataset offline')
    parser.add_argument('action', choices=['validate'])
    parser.parse_args()
    queries, corpus, _, _ = validate_active()
    print(f'PASS: {len(queries)} queries / {len(corpus)} passages; '
          'Reduced-corpus experimental MIRACL scores — not official MIRACL scores.')


if __name__ == '__main__':
    main()
