"""Regression probes in clean interpreters; no models, databases or services."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def clean_environment():
    env = {key: value for key, value in os.environ.items() if not key.startswith('RAG_')}
    env.update(PYTHONPATH=os.pathsep.join((str(ROOT / 'src'), str(ROOT))),
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    return env


# Re-executed in every spawn child. Fail if runner imports application DB modules
# or reads Settings, rather than relying on pytest's configured parent process.
IMPORT_GUARD = '''
import importlib.abc
import sys
class BlockApplicationDB(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {'rag.db', 'rag.index_models', 'rag.collection_routing', 'rag.retrieval'}:
            raise AssertionError('database-dependent import during OCR startup: ' + fullname)
sys.meta_path.insert(0, BlockApplicationDB())
import rag.config as config

def forbidden_settings(*args, **kwargs):
    raise AssertionError('application settings read during OCR startup')
config.get_settings = forbidden_settings
config.Settings.__init__ = forbidden_settings
import benchmarks.ocr_retrieval.runner as runner
assert 'rag.db' not in sys.modules
'''


def test_runner_import_without_app_settings_or_database_initialization(tmp_path):
    script = tmp_path / 'import_probe.py'
    script.write_text(textwrap.dedent(IMPORT_GUARD) + '''
import importlib
importlib.reload(runner)
assert 'rag.db' not in sys.modules
assert 'rag.retrieval' not in sys.modules
print('import-safe')
''', encoding='utf-8')
    result = subprocess.run([sys.executable, str(script)], cwd=tmp_path,
                            env=clean_environment(), capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'import-safe' in result.stdout


def test_fresh_ocr_nested_spawn_preserves_cleared_environment_and_provenance(tmp_path):
    script = tmp_path / 'spawn_probe.py'
    script.write_text(textwrap.dedent(IMPORT_GUARD) + '''
import json
import multiprocessing
import os
from pathlib import Path
from rag.parsing.config import ParsingSettings

TEXT = 'Fresh OCR text for the isolated benchmark regression'

class ProbeOCR:
    def __init__(self, **kwargs):
        pass
    def extract(self, image, **kwargs):
        assert multiprocessing.get_start_method() == 'spawn'
        assert 'OCR_ISOLATION_SENTINEL' not in os.environ
        assert not any(key.startswith('RAG_') for key in os.environ)
        assert 'rag.db' not in sys.modules
        assert 'rag.retrieval' not in sys.modules
        assert image.width * image.height <= kwargs['max_pixels']
        assert len(image.samples) == image.width * image.height * 3
        assert kwargs['timeout_seconds'] > 0
        # The same module import must remain safe inside the OCR worker too.
        import benchmarks.ocr_retrieval.runner
        return TEXT

if __name__ == '__main__':
    from PIL import Image
    os.environ['OCR_ISOLATION_SENTINEL'] = 'must-not-reach-ocr'
    Image.new('RGB', (300, 300), 'white').save('source.png')
    directory = Path('artifacts')
    directory.mkdir()
    # Replace recognition only: use the real PDF parser, nested spawn, rendering,
    # resource limits, environment clearing, selection and cleanup machinery.
    runner.BinaOCRProvider = ProbeOCR
    settings = ParsingSettings(ocr_enabled=True, ocr_provider='bina',
        pdf_timeout_seconds=30, ocr_timeout_seconds=15,
        pdf_memory_limit_bytes=2147483648, ocr_memory_limit_bytes=2147483648)
    documents = runner.generate_fresh_ocr({'image_013': {'image': 'source.png'}},
        Path.cwd(), directory, settings)
    parsed = documents['image_013']
    assert parsed.pages[0].selected_source == 'ocr'
    assert parsed.pages[0].ocr_text == TEXT
    assert all(block.extraction_source == 'ocr' for block in parsed.blocks)
    assert parsed.source_version == runner.VERSION
    assert 'rag.db' not in sys.modules
    assert os.environ['OCR_ISOLATION_SENTINEL'] == 'must-not-reach-ocr'
    assert not multiprocessing.active_children()
    record = json.loads((directory / 'fresh_ocr.json').read_text())[0]
    assert record['status'] == 'ok' and record['ocr_text'] == TEXT
    print('nested-spawn-safe')
''', encoding='utf-8')
    result = subprocess.run([sys.executable, str(script)], cwd=tmp_path,
                            env=clean_environment(), capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr + result.stdout
    assert 'nested-spawn-safe' in result.stdout


def test_lazy_retrieval_helpers_preserve_production_ranking_and_metrics():
    from uuid import UUID
    from types import SimpleNamespace
    from unittest.mock import Mock
    from rag.lexical import ANALYZER, encode
    from rag.retrieval import CandidateIdentity, rank
    from benchmarks.ocr_retrieval import runner
    from benchmarks.secure_rag_eval import score_retrieval

    candidates = [CandidateIdentity(document_type='page', document_id=UUID(int=i),
        generation_id=UUID(int=10), chunk_id=str(i) * 64, source_version=runner.VERSION,
        embedding_fingerprint='a' * 64, sparse_analyzer=ANALYZER) for i in (1, 2)]
    client = Mock()
    client.query_points.return_value = SimpleNamespace(points=[
        SimpleNamespace(id=str(c.point_id), score=float(3 - i), payload=c.model_dump(mode='json'))
        for i, c in enumerate(candidates)])
    branches, diagnostics = runner.retrieve_candidate_branches(client, 'benchmark-test',
        [1.0], encode('query', document=False), 50, 2)
    mapping = {c.document_id: f'doc-{i}' for i, c in enumerate(candidates)}
    for mode in runner.MODES:
        selected = list(branches.values()) if mode == 'hybrid' else [branches[mode]]
        expected = rank(selected, {c for branch in selected for c in branch}, 60)
        chunks, _ = runner.rank_document_candidates(branches, diagnostics, mode, 60, mapping)
        assert [c['point_id'] for c in chunks] == [str(c.point_id) for c in expected]
        result = runner.document_metrics(['doc-1'], chunks)
        original = score_retrieval(['doc-1'], result['documents'], top_k=5)
        assert result['metrics'] == {key: original[key] for key in ('recall', 'mrr', 'precision')}


def test_installed_worker_entrypoint_nested_ocr(tmp_path):
    # Top-level application imports must work in the first spawn, but must never
    # be repeated in the environment-cleared nested spawn.
    (tmp_path / 'provider_probe.py').write_text('''
import os
import sys
class ProbeOCR:
    def extract(self, image, **kwargs):
        assert not any(k.startswith('RAG_') for k in os.environ)
        assert 'APP_SECRET_SENTINEL' not in os.environ
        assert 'rag.db' not in sys.modules
        return 'Synthetic OCR text long enough for a usable document.'
''')
    script = tmp_path / 'rag-worker'
    script.write_text('''
from rag.worker import main
if __name__ == '__main__':
    import multiprocessing
    import pymupdf
    from uuid import uuid4
    from rag.parsing import PyMuPDFParser
    from rag.parsing.config import ParsingSettings
    from provider_probe import ProbeOCR
    doc = pymupdf.open()
    doc.new_page()
    content = doc.tobytes()
    settings = ParsingSettings(ocr_enabled=True, ocr_provider='bina',
        pdf_timeout_seconds=30, ocr_timeout_seconds=15,
        pdf_memory_limit_bytes=2147483648, ocr_memory_limit_bytes=2147483648)
    result = PyMuPDFParser(settings, ocr_provider=ProbeOCR()).parse(uuid4(), content)
    assert result.pages[0].selected_source == 'ocr'
    assert not multiprocessing.active_children()
    print('worker-spawn-safe')
''')
    from conftest import TEST_SETTINGS
    env = clean_environment()
    env.update(TEST_SETTINGS)
    env['APP_SECRET_SENTINEL'] = 'synthetic-secret'
    result = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr + result.stdout
    assert 'worker-spawn-safe' in result.stdout
