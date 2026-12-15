"""Reusable deterministic subset reducer for explicitly supplied source datasets.

Historical builder provenance is recorded in the frozen active manifest.
This utility does not regenerate that dataset without its original parent.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from benchmarks.miracl_fa import data


def build(parent, output, *, seed=data.SEED, passage_count=1000, reserve=100):
    if output.resolve().is_relative_to(parent.resolve()):
        raise ValueError('Output must be outside the preserved parent dataset')
    if output.exists():
        raise ValueError('Refusing to overwrite existing output')
    queries, corpus, qrels, manifest = data.validate(parent)
    positives = {did for labels in qrels.values() for did, grade in labels.items() if grade > 0}
    if passage_count > len(corpus) or passage_count < len(positives) or reserve < 0:
        raise ValueError('Invalid budget: all positives must fit')
    chosen = set(positives)
    reasons = {did: 'original_positive' for did in chosen}
    selections = data.read_rows(parent / 'selection.jsonl')
    # Round-robin seeded query order prevents early queries consuming the budget.
    order = sorted(queries, key=lambda q: data.stable(seed, q))
    by_query = {r['query_id']: r for r in selections}
    hard_lists = {q: by_query[q]['hard_candidate_ids'] for q in queries}
    negative_lists = {q: sorted((d for d, g in qrels[q].items() if g == 0),
                              key=lambda d: data.stable(seed, d)) for q in queries}

    def round_robin(lists, limit, reason):
        for rank in range(max(map(len, lists.values()), default=0)):
            for q in order:
                if len(chosen) >= limit:
                    return
                if rank < len(lists[q]):
                    did = lists[q][rank]
                    if did not in chosen:
                        chosen.add(did)
                        reasons[did] = reason

    # Reserve hard candidates and diverse background before fitting judged negatives.
    round_robin(hard_lists, min(passage_count, len(chosen) + reserve), 'lexical_hard_candidate')
    articles = {d.split('#')[0] for d in chosen}
    background_limit = min(passage_count, len(chosen) + reserve)
    judged = {d for labels in qrels.values() for d in labels}
    for did in sorted(corpus, key=lambda d: data.stable(seed, d)):
        if len(chosen) >= background_limit:
            break
        article = did.split('#')[0]
        if did not in judged and did not in chosen and article not in articles:
            chosen.add(did)
            reasons[did] = 'article_diverse_background'
            articles.add(article)
    round_robin(negative_lists, passage_count, 'original_negative')
    for did in sorted(corpus, key=lambda d: data.stable(seed, d)):
        if len(chosen) == passage_count:
            break
        if did not in chosen:
            chosen.add(did)
            reasons[did] = 'seeded_background'
    output.mkdir(parents=True)
    # Preserve query bytes, IDs and text exactly.
    (output / 'queries.jsonl').write_bytes((parent / 'queries.jsonl').read_bytes())
    data.write_rows(output / 'corpus.jsonl', [corpus[d] for d in sorted(chosen)])
    retained = [r for r in data.read_rows(parent / 'qrels.jsonl') if r['docid'] in chosen]
    data.write_rows(output / 'qrels.jsonl', retained)
    data.write_rows(output / 'selection.jsonl', [{**r, 'hard_candidate_ids': [d for d in r['hard_candidate_ids'] if d in chosen]} for r in selections])
    result = {
        'version': data.VERSION, 'official_miracl_score': False, 'seed': seed,
        'query_count': len(queries), 'passage_count': len(chosen),
        'sources': manifest['sources'],
        'selection': {'strata': manifest['selection']['strata'], 'passage_reasons': dict(sorted(Counter(reasons.values()).items()))},
        'methodology': {'label': 'Reduced-corpus experimental scores, not official MIRACL scores',
            'passages': 'All positives; seeded round-robin hard candidates; article-diverse background; seeded round-robin judged negatives; seeded fallback fill',
            'hard_candidates': 'Inherited lexical proxies, not verified negatives; unjudged pairs stay unjudged',
            'reserve_per_distractor_category': reserve},
        'derivation': {'parent_manifest_sha256': data.sha(parent / 'manifest.json'),
            'parent_files': manifest['files'], 'parent_passage_count': len(corpus),
            'omitted_negative_judgments': sum(d not in chosen and g == 0 for labels in qrels.values() for d, g in labels.items())},
        'builder_sha256': data.sha(Path(__file__)),
        'files': {n: data.sha(output / n) for n in manifest['files']},
    }
    (output / 'manifest.json').write_text(data.dumps(result) + '\n', encoding='utf-8')
    validate(output, parent)
    return result


def validate(root, parent):
    queries, corpus, qrels, manifest = data.validate(root)
    pq, pc, pr, pm = data.validate(parent)
    origin = manifest['derivation']
    if (origin['parent_manifest_sha256'] != data.sha(parent / 'manifest.json')
            or origin['parent_files'] != pm['files'] or queries != pq
            or (root / 'queries.jsonl').read_bytes() != (parent / 'queries.jsonl').read_bytes()
            or any(pc.get(d) != p for d, p in corpus.items())):
        raise ValueError('Parent identity, queries or passage content changed')
    for q, labels in pr.items():
        if any(g > 0 and d not in corpus for d, g in labels.items()):
            raise ValueError('Original positive passage omitted')
        if qrels[q] != {d: g for d, g in labels.items() if d in corpus}:
            raise ValueError('Original relevance judgments changed')
    if origin['omitted_negative_judgments'] != sum(d not in corpus and g == 0 for labels in pr.values() for d, g in labels.items()):
        raise ValueError('Omitted judgment count mismatch')
    return manifest
