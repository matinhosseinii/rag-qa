"""Fresh-interpreter import regressions; no service calls or client instances."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def run_import_probe(tmp_path, code):
    # Other test modules import the client during collection. A new interpreter
    # proves that models alone do not load it, independently of test ordering.
    env = {key: value for key, value in os.environ.items() if not key.startswith('RAG_')}
    env['PYTHONPATH'] = os.pathsep.join((str(ROOT / 'src'), str(ROOT)))
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_models_and_package_do_not_import_service_client(tmp_path):
    run_import_probe(tmp_path, '''
        import importlib.abc
        import sys

        class DenyClient(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == 'rag.mock_kb.client':
                    raise AssertionError('Models must not import the service client')

        sys.meta_path.insert(0, DenyClient())
        import rag.mock_kb as package
        from rag.mock_kb.models import DocumentKey, DocumentType
        assert package.__all__ == ['MockKBClient']
        assert 'rag.mock_kb.client' not in sys.modules
        assert DocumentType.PAGE.value == 'page'
        try:
            package.nonexistent_export
        except AttributeError as exc:
            assert 'nonexistent_export' in str(exc)
        else:
            raise AssertionError('Unknown attributes must raise AttributeError')
        assert 'rag.mock_kb.client' not in sys.modules
    ''')


def test_public_client_export_preserves_class_identity(tmp_path):
    run_import_probe(tmp_path, '''
        import sys
        import rag.mock_kb as package
        from rag.mock_kb.models import DocumentType
        assert 'rag.mock_kb.client' not in sys.modules
        from rag.mock_kb import MockKBClient
        from rag.mock_kb.client import MockKBClient as DirectClient
        assert MockKBClient is DirectClient
        assert package.MockKBClient is DirectClient
        from rag.mock_kb import MockKBClient as Again
        assert Again is DirectClient
        exports = {}
        exec('from rag.mock_kb import *', exports)
        assert exports['MockKBClient'] is DirectClient
    ''')


def test_direct_client_import_remains_compatible(tmp_path):
    run_import_probe(tmp_path, '''
        from rag.mock_kb.client import MockKBClient as DirectClient
        from rag.mock_kb import MockKBClient
        assert MockKBClient is DirectClient
        assert MockKBClient.__module__ == 'rag.mock_kb.client'
    ''')
