"""Host-side one-shot Docker launcher. Standard library only; never builds or pulls."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ('microscopy.py', 'bina_rtl.py', 'vocab.json', 'reader.onnx', 'det_main.onnx', 'det_print.onnx')


def validate_inputs(root, model_dir, image, network, memory_gib, cpus, threads):
    if not image or image.startswith('-') or not network or network.startswith('-'):
        raise ValueError('Supply an existing Worker image and rag-internal network name')
    if type(memory_gib) is not int or memory_gib < 4 or type(cpus) is not int or not 1 <= cpus <= 64:
        raise ValueError('Use at least 4 GiB container memory and 1–64 CPUs')
    if type(threads) is not int or not 1 <= threads <= min(cpus, 8):
        raise ValueError('OCR threads must be 1–8 and no greater than container CPUs')
    if os.getuid() == 0:
        raise ValueError('Run this launcher as the non-root user who should own the artifacts')
    if not model_dir.is_absolute() or not model_dir.is_dir():
        raise ValueError('Supply the absolute existing local Bina model directory')
    for name in ASSETS:
        path = model_dir / name
        if not path.is_file():
            raise ValueError(f'Missing local Bina asset: {name}')
        with path.open('rb') as stream:
            prefix = stream.read(256)
        if not prefix.strip() or b'git-lfs.github.com/spec/' in prefix:
            raise ValueError(f'Empty or unprovisioned local Bina asset: {name}')
    for directory in (root / 'src', root / 'benchmarks', root / 'benchmarks/datasets/ocr_retrieval_pilot_20'):
        if not directory.is_dir():
            raise ValueError('Missing working-tree code or pilot dataset')
    # Docker --mount has no comma escaping; refuse ambiguous mount specifications.
    if any(',' in str(path) or '\n' in str(path) for path in (root, model_dir)):
        raise ValueError('Mount paths must not contain commas or newlines')


def docker_command(root, model_dir, image, network, memory_gib=6, cpus=2, threads=1):
    validate_inputs(root, model_dir, image, network, memory_gib, cpus, threads)
    output = root / 'benchmarks/results/ocr_retrieval'
    command = ['docker', 'run', '--rm', '--init', '--pull=never',
        '--network', network, '--user', f'{os.getuid()}:{os.getgid()}',
        '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges',
        '--memory', f'{memory_gib}g', '--memory-swap', f'{memory_gib}g',
        '--cpus', str(cpus), '--pids-limit', '256',
        '--tmpfs', '/tmp:rw,nosuid,nodev,size=512m,mode=1777',
        '--workdir', '/benchmark', '--entrypoint', '/opt/venv/bin/python']
    mounts = ((root / 'src', '/benchmark/src', True),
              (root / 'benchmarks', '/benchmark/benchmarks', True),
              (root / 'benchmarks/datasets/ocr_retrieval_pilot_20', '/benchmark/benchmarks/datasets/ocr_retrieval_pilot_20', True),
              (model_dir, '/opt/models/bina', True),
              (output, '/benchmark/benchmarks/results/ocr_retrieval', False))
    for source, target, readonly in mounts:
        command += ['--mount', f'type=bind,src={source},dst={target}' + (',readonly' if readonly else '')]
    environment = {
        'PYTHONPATH': '/benchmark/src:/benchmark', 'PYTHONDONTWRITEBYTECODE': '1', 'HOME': '/tmp',
        'RAG_EMBEDDING_PROVIDER': 'ollama', 'RAG_EMBEDDING_MODEL': 'qwen3-embedding:0.6b',
        'RAG_EMBEDDING_DIMENSIONS': '1024', 'RAG_OLLAMA_BASE_URL': 'http://ollama:11434',
        'RAG_GENERATION_PROVIDER': 'ollama',
        'RAG_MOCK_KB_BASE_URL': 'https://unused-benchmark.invalid',
        'RAG_MOCK_KB_SERVICE_TOKEN': 'unused-benchmark-service-token-00000000',
        'RAG_MOCK_KB_WEBHOOK_SIGNING_SECRETS': 'unused-benchmark-webhook-secret-00000000',
        'RAG_IDENTITY_JWT_SECRET': 'unused-benchmark-identity-secret-00000000',
        'RAG_IDENTITY_JWT_ISSUER': 'unused-benchmark', 'RAG_IDENTITY_JWT_AUDIENCE': 'unused-benchmark',
        'RAG_POSTGRES_HOST': '127.0.0.1', 'RAG_POSTGRES_PORT': '1',
        'RAG_POSTGRES_DATABASE': 'unused_benchmark', 'RAG_POSTGRES_USER': 'unused_benchmark',
        'RAG_POSTGRES_PASSWORD': 'unused_benchmark',
        'RAG_QDRANT_URL': 'http://127.0.0.1:1', 'RAG_QDRANT_COLLECTION': 'benchmark_unused_remote',
        'RAG_PARSING_OCR_BINA_MODEL_DIR': '/opt/models/bina',
        'RAG_PARSING_OCR_MEMORY_LIMIT_BYTES': '2147483648',
        'RAG_PARSING_OCR_TIMEOUT_SECONDS': '60', 'RAG_PARSING_PDF_TIMEOUT_SECONDS': '90',
        'RAG_PARSING_OCR_CPU_THREADS': str(threads), 'RAG_OLLAMA_NUM_THREAD': str(cpus),
        'OMP_NUM_THREADS': str(threads), 'OPENBLAS_NUM_THREADS': str(threads),
        'MKL_NUM_THREADS': str(threads), 'NUMEXPR_NUM_THREADS': str(threads),
    }
    for key, value in environment.items():
        command += ['--env', f'{key}={value}']
    command += [image, '-m', 'benchmarks.ocr_retrieval.runner', '--allow-create-collections']
    return command


def require_internal_network(network):
    result = subprocess.run(['docker', 'network', 'inspect', network], check=True, capture_output=True, text=True)
    records = json.loads(result.stdout)
    if (len(records) != 1 or records[0].get('Internal') is not True
            or (records[0].get('Labels') or {}).get('com.docker.compose.network') != 'rag-internal'):
        raise ValueError('Expected the existing internal Compose rag-internal network')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True, help='Existing OCR-enabled Worker image ID or tag')
    parser.add_argument('--network', required=True, help='Existing Compose project rag-internal network name')
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--memory-gib', type=int, default=6)
    parser.add_argument('--cpus', type=int, default=2)
    parser.add_argument('--ocr-threads', type=int, default=1)
    parser.add_argument('--allow-create-collections', action='store_true')
    parser.add_argument('--print-command', action='store_true', help='Print the plan without Docker calls or writes')
    args = parser.parse_args()
    if not args.allow_create_collections:
        parser.error('Explicit --allow-create-collections required')
    try:
        command = docker_command(ROOT, args.model_dir, args.image, args.network,
                                 args.memory_gib, args.cpus, args.ocr_threads)
        if args.print_command:
            print(shlex.join(command))
            return 0
        require_internal_network(args.network)
        output = ROOT / 'benchmarks/results/ocr_retrieval'
        output.mkdir(parents=True, exist_ok=True)
        print(f'Persistent benchmark artifacts: {output}', flush=True)
        return subprocess.run(command, check=False).returncode
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'Benchmark container launch failed: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
