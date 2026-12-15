"""Synthetic MIRACL sources, embeddings and per-test local index fixture."""
import argparse
import json

import pytest

from benchmarks.miracl_fa import data


def sources(tmp_path):
    import pyarrow as pa
    import pyarrow.ipc as ipc
    corpus = [{'docid': f'{i}#0', 'title': f'عنوان {i}', 'text': f'متن موضوع {i} زمین تاریخ دانش'} for i in range(60)]
    dev = [{'query_id': str(i), 'query': f'تاریخ موضوع {i} چیست؟',
            'positive_passages': [corpus[i]], 'negative_passages': [corpus[i + 10]]} for i in range(8)]
    roots = []
    for name, rows in [('corpus', corpus), ('dev', dev)]:
        root = tmp_path / name
        root.mkdir()
        table = pa.Table.from_pylist(rows)
        with pa.OSFile(str(root / 'data.arrow'), 'wb') as sink:
            with ipc.new_stream(sink, table.schema) as writer:
                writer.write_table(table)
        (root / 'state.json').write_text(json.dumps({'_data_files': [{'filename': 'data.arrow'}], '_fingerprint': name}))
        (root / 'dataset_info.json').write_text(json.dumps({'dataset_name': name, 'config_name': 'fa', 'version': '1.0.0', 'features': {}}))
        roots.append(root)
    return roots


class FakeProvider:
    def __init__(self, fail_after=None):
        self.document_calls = 0
        self.query_calls = 0
        self.fail_after = fail_after
    async def embed_documents(self, texts):
        if self.fail_after is not None and self.document_calls >= self.fail_after:
            raise RuntimeError('synthetic embedding failure')
        self.document_calls += len(texts)
        return [[1., 0., 1.] for _ in texts]
    async def embed_query(self, text):
        self.query_calls += 1
        return [1., 0., 1.]
    async def aclose(self):
        pass


@pytest.fixture
def persistent(tmp_path):
    from benchmarks.miracl_fa import index
    from qdrant_client import QdrantClient
    corpus, dev = sources(tmp_path)
    dataset = tmp_path / 'subset'
    data.build(corpus, dev, dataset, query_count=4, passage_count=40, pool_size=60)
    args = argparse.Namespace(dataset=dataset, output=tmp_path / 'results', modes=['dense', 'sparse', 'hybrid'],
        candidates=40, rrf_constant=60, ollama_url=index.OLLAMA_URL, model='synthetic', dimensions=3,
        document_prefix='', query_prefix='', max_input_characters=4000, max_input_tokens=4096)
    settings = index.embedding_settings(args)
    expected, loaded = index.identity(dataset, settings, 'synthetic-digest', 'synthetic-server', ollama_version='synthetic-ollama')
    client = QdrantClient(path=str(tmp_path / 'qdrant'))
    yield index, client, expected, loaded, args
    client.close()
