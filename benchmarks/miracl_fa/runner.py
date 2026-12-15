"""Opt-in evaluation of an already complete, compatible benchmark index."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
import statistics
from time import perf_counter

from benchmarks.miracl_fa.data import DEFAULT, dumps, sha
from benchmarks.miracl_fa.index import (
    LABEL, COLLECTION, add_arguments, context, embedding_settings, index_lock,
    new_client, verify, verify_model,
)

MODES = ('dense', 'sparse', 'hybrid')


def metrics(ranking, qrels):
    if len(ranking) != len(set(ranking)):
        raise ValueError('Duplicate ranked passage')
    positives = {d for d, grade in qrels.items() if grade > 0}
    if not positives:
        raise ValueError('No positive judgments')
    result = {f'recall@{k}': len(set(ranking[:k]) & positives) / len(positives) for k in (1, 5, 10)}
    result['mrr@10'] = next((1 / i for i, d in enumerate(ranking[:10], 1) if d in positives), 0.0)
    dcg = sum((2 ** qrels.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(ranking[:10], 1))
    ideal = sum((2 ** grade - 1) / math.log2(i + 1) for i, grade in enumerate(sorted(qrels.values(), reverse=True)[:10], 1))
    result['ndcg@10'] = dcg / ideal
    return result


def fuse(branches, constant=60):
    if constant <= 0:
        raise ValueError('RRF constant must be positive')
    scores = {}
    for branch in branches:
        if len(branch) != len(set(branch)):
            raise ValueError('Duplicate branch candidate')
        for rank, did in enumerate(branch, 1):
            scores[did] = scores.get(did, 0.0) + 1 / (constant + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))


def summary(rows):
    if not rows:
        raise ValueError('No query results')
    times = sorted(r['latency_ms'] for r in rows)
    return {'queries': len(rows), 'metrics': {k: statistics.mean(r['metrics'][k] for r in rows) for k in rows[0]['metrics']},
            'latency_ms': {'mean': statistics.mean(times), 'p50': statistics.median(times),
                           'p95_nearest_rank': times[math.ceil(len(times) * .95) - 1]},
            'fewer_than_10_results': sum(len(r['ranking']) < 10 for r in rows)}


def branch(client, vector, using, limit):
    if using == 'lexical' and not vector.indices:
        return []
    response = client.query_points(collection_name=COLLECTION, query=vector, using=using,
                                   limit=limit, with_payload=True)
    return [p.payload['docid'] for p in sorted(response.points, key=lambda p: (-p.score, p.payload['docid']))]


async def evaluate(args):
    from rag.lexical import ANALYZER, encode
    if args.candidates < 10 or args.rrf_constant < 1 or len(args.modes) != len(set(args.modes)):
        raise ValueError('Invalid candidate limit, fusion constant or duplicate modes')
    if args.output.resolve().is_relative_to(DEFAULT.resolve()):
        raise ValueError('Results must be outside the dataset')
    client = new_client()
    provider = None
    report = None
    try:
        settings, expected, data = await context(args, client)
        queries, corpus, qrels, manifest = data
        state = verify(client, expected, corpus)
        # Fail before creating output if the index is absent, incomplete or incompatible.
        args.output.mkdir(parents=True, exist_ok=False)
        report = {'label': LABEL, 'status': 'incomplete', 'dataset_version': manifest['version'],
            'dataset_manifest_sha256': expected['dataset_manifest_sha256'],
            'runner_sha256': sha(Path(__file__)), 'index_identity': expected,
            'index_identity_sha256': state['identity_sha256'], 'index_build_id': state['build_id'],
            'configuration': {'modes': args.modes, 'index': 'dedicated persistent Qdrant',
                'collection': COLLECTION, 'analyzer': ANALYZER,
                'candidates_per_branch': args.candidates, 'rrf_constant': args.rrf_constant,
                'warmup_queries_per_mode': 1, 'document_embeddings_generated': 0,
                'latency': 'sequential wall time: query encoding/embedding, search, sorting and fusion; excludes identity verification, warmup, scoring and I/O',
                'unjudged_policy': 'zero gain for scoring only; not asserted nonrelevant',
                'tie_policy': 'returned candidates: descending score then docid; candidate-boundary ties may vary'},
            'per_query': [], 'summary': {}}
        if any(m != 'sparse' for m in args.modes):
            from rag.embedding import create_embedding_provider
            provider = create_embedding_provider(settings)

        async def retrieve(text, mode):
            branches = []
            if mode in ('dense', 'hybrid'):
                branches.append(branch(client, await provider.embed_query(text), 'dense', args.candidates))
            if mode in ('sparse', 'hybrid'):
                branches.append(branch(client, encode(text, document=False), 'lexical', args.candidates))
            return (fuse(branches, args.rrf_constant) if mode == 'hybrid' else branches[0])[:10]

        for mode in args.modes:
            await retrieve(next(iter(queries.values()))['query'], mode)
            for qid, row in sorted(queries.items()):
                started = perf_counter()
                ranking = await retrieve(row['query'], mode)
                elapsed = (perf_counter() - started) * 1000
                report['per_query'].append({'query_id': qid, 'mode': mode, 'ranking': ranking,
                    'latency_ms': elapsed, 'metrics': metrics(ranking, qrels[qid]),
                    'unjudged_top10': sum(d not in qrels[qid] for d in ranking)})
            report['summary'][mode] = summary([r for r in report['per_query'] if r['mode'] == mode])
        await verify_model(settings, expected)
        report['status'] = 'complete'
    except BaseException as exc:
        if report is not None:
            report['failure_type'] = type(exc).__name__
        raise
    finally:
        # Persist an incomplete result even for an interrupted query run. Never
        # open/overwrite an old result directory or modify the index on this path.
        if report is not None:
            (args.output / 'results.json').write_text(dumps(report) + '\n', encoding='utf-8')
        if provider:
            await provider.aclose()
        client.close()
    print(LABEL)
    print(json.dumps(report['summary'], indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true')
    add_arguments(p)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    p.add_argument('--candidates', type=int, default=100)
    p.add_argument('--rrf-constant', type=int, default=60)
    args = p.parse_args()
    if not args.run:
        p.error('Evaluation requires --run; build/reuse/status/rebuild are separate index commands')
    with index_lock(args.control_dir):
        asyncio.run(evaluate(args))


if __name__ == '__main__':
    main()
