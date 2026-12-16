
"""One-shot fixed-context Docker launcher. Standard library; no builds or pulls."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess

from benchmarks.docker_support import require_internal_network

ROOT = Path(__file__).resolve().parents[2]
NETWORK = 'rag-qa_rag-internal'
MODEL = 'qwen3:4b-instruct-2507-q4_K_M'

# Only non-secret production generation controls may be explicitly reproduced.
CONFIG_KEYS = {
    'generation_response_model',
    'generation_temperature',
    'generation_max_context_chunks',
    'generation_max_context_characters',
    'generation_max_output_tokens',
    'generation_context_reserve_tokens',
    'generation_connect_timeout_seconds',
    'generation_read_timeout_seconds',
    'generation_write_timeout_seconds',
    'generation_pool_timeout_seconds',
    'generation_request_deadline_seconds',
    'generation_max_response_bytes',
    'generation_malformed_max_retries',
    'generation_rate_limit_max_retries',
    'generation_rate_limit_max_wait_seconds',
    'generation_require_zdr',
    'ollama_num_ctx',
    'ollama_num_thread',
    'ollama_keep_alive_seconds',
    'qa_deadline_seconds',
    'qa_final_check_reserve_seconds',
}


def environment(overrides=None, *, model=MODEL):
    env = {
        'PYTHONPATH': '/benchmark/src:/benchmark',
        'PYTHONDONTWRITEBYTECODE': '1',
        'HOME': '/tmp',
        'RAG_GENERATION_PROVIDER': 'ollama',
        'RAG_GENERATION_MODEL': model,
        'RAG_OLLAMA_BASE_URL': 'http://ollama:11434',
        'RAG_POSTGRES_HOST': '127.0.0.1',
        'RAG_POSTGRES_PORT': '1',
        'RAG_POSTGRES_DATABASE': 'unused_benchmark',
        'RAG_POSTGRES_USER': 'unused_benchmark',
        'RAG_POSTGRES_PASSWORD': 'unused_benchmark',
        'RAG_QDRANT_URL': 'http://127.0.0.1:1',
        'RAG_QDRANT_API_KEY': '',
        'RAG_QDRANT_COLLECTION': 'benchmark_unused_remote',
        'RAG_MOCK_KB_BASE_URL': 'http://127.0.0.1:1',
        'RAG_MOCK_KB_ALLOW_INSECURE_HTTP': 'true',
        'RAG_ENVIRONMENT': 'development',
        'RAG_MOCK_KB_SERVICE_TOKEN': 'unused-benchmark-service-token-00000000',
        'RAG_MOCK_KB_WEBHOOK_SIGNING_SECRETS': 'unused-benchmark-webhook-secret-00000000',
        'RAG_IDENTITY_JWT_SECRET': 'unused-benchmark-identity-secret-00000000',
        'RAG_IDENTITY_JWT_ISSUER': 'unused-benchmark',
        'RAG_IDENTITY_JWT_AUDIENCE': 'unused-benchmark',
    }

    if overrides is not None:
        if not isinstance(overrides, dict) or not set(overrides) <= CONFIG_KEYS:
            raise ValueError(
                'Generation config must contain only allowlisted non-secret Settings fields'
            )

        for key, value in overrides.items():
            if value is None and key == 'generation_response_model':
                continue

            if (
                type(value) not in (str, int, float, bool)
                or (isinstance(value, float) and not math.isfinite(value))
            ):
                raise ValueError('Invalid generation configuration value')

            env['RAG_' + key.upper()] = (
                str(value).lower() if isinstance(value, bool) else str(value)
            )

    return env


def docker_command(
    root,
    image,
    network=NETWORK,
    *,
    allow_draft=False,
    memory_gib=4,
    cpus=2,
    overrides=None,
    model=MODEL,
    dataset='legacy12',
):
    if dataset not in {'legacy12', 'fa15-v4'}:
        raise ValueError('Unknown fixed-context dataset')
    if not allow_draft:
        raise ValueError(
            'Explicit --allow-draft required for this pilot dataset'
        )

    if os.getuid() == 0:
        raise ValueError(
            'Run as the non-root user who should own the artifacts'
        )

    if not image or image.startswith('-') or not network or network.startswith('-'):
        raise ValueError(
            'Supply an existing compatible RAG image and internal network'
        )

    if (
        not isinstance(model, str)
        or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}', model)
    ):
        raise ValueError('Invalid Ollama model name')

    if (
        type(memory_gib) is not int
        or memory_gib < 1
        or type(cpus) is not int
        or not 1 <= cpus <= 64
    ):
        raise ValueError(
            'Use at least 1 GiB container memory and 1-64 CPUs'
        )

    if any(c in str(root) for c in (',', '\n')):
        raise ValueError(
            'Mount paths must not contain commas or newlines'
        )

    paths = (
        'src',
        'benchmarks/__init__.py',
        'benchmarks/generation_evaluation',
        'benchmarks/datasets/generation_evaluation',
    )

    if dataset == 'fa15-v4':
        paths += ('benchmarks/datasets/generation_evaluation_fa15_draft',
                  'benchmarks/datasets/miracl_fa_100_1000')

    if any(not (root / path).exists() for path in paths):
        raise ValueError(
            'Missing working-tree source or fixed-context dataset'
        )

    command = [
        'docker', 'run',
        '--rm',
        '--init',
        '--pull=never',
        '--network', network,
        '--user', f'{os.getuid()}:{os.getgid()}',
        '--read-only',
        '--cap-drop=ALL',
        '--security-opt=no-new-privileges',
        '--memory', f'{memory_gib}g',
        '--memory-swap', f'{memory_gib}g',
        '--cpus', str(cpus),
        '--pids-limit', '128',
        '--tmpfs', '/tmp:rw,nosuid,nodev,size=256m,mode=1777',
        '--workdir', '/benchmark',
        '--entrypoint', '/opt/venv/bin/python',
    ]

    for path in paths:
        command += [
            '--mount',
            f'type=bind,src={root / path},dst=/benchmark/{path},readonly',
        ]

    output = root / 'benchmarks/results/generation_evaluation'

    command += [
        '--mount',
        f'type=bind,src={output},dst=/benchmark/benchmarks/results/generation_evaluation',
    ]

    for key, value in environment(overrides, model=model).items():
        command += ['--env', f'{key}={value}']

    command += [
        image,
        '-m',
        'benchmarks.generation_evaluation.runner',
        '--allow-draft',
    ]

    if dataset != 'legacy12':
        command += ['--dataset', dataset]
    return command


def require_image(image):
    # Inspection never pulls a missing image.
    # Docker run also uses --pull=never.
    subprocess.run(
        ['docker', 'image', 'inspect', image],
        check=True,
        capture_output=True,
        text=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        '--image',
        required=True,
        help='Existing compatible RAG runtime image ID or tag',
    )
    parser.add_argument('--dataset', choices=('legacy12', 'fa15-v4'), default='legacy12')
    parser.add_argument('--network', default=NETWORK)
    parser.add_argument('--allow-draft', action='store_true')
    parser.add_argument(
        '--print-command',
        action='store_true',
        help='Preview only; no Docker calls or writes',
    )
    parser.add_argument(
        '--generation-config',
        type=Path,
        help='Optional JSON object of allowlisted Settings fields; never a .env',
    )
    parser.add_argument(
        '--model',
        default=MODEL,
        help='Provisioned Ollama model name for this benchmark',
    )
    parser.add_argument('--memory-gib', type=int, default=4)
    parser.add_argument('--cpus', type=int, default=2)

    args = parser.parse_args()

    if not args.allow_draft:
        parser.error(
            'Explicit --allow-draft required; results remain pilot/draft'
        )

    try:
        overrides = (
            json.loads(args.generation_config.read_text())
            if args.generation_config
            else None
        )

        command = docker_command(
            ROOT,
            args.image,
            args.network,
            allow_draft=args.allow_draft,
            memory_gib=args.memory_gib,
            cpus=args.cpus,
            overrides=overrides,
            model=args.model,
            dataset=args.dataset,
        )

        if args.print_command:
            print(shlex.join(command))
            return 0

        require_image(args.image)
        require_internal_network(args.network)

        output = ROOT / 'benchmarks/results/generation_evaluation'
        output.mkdir(parents=True, exist_ok=True)

        print(f'Pilot/draft artifacts: {output}', flush=True)

        result = subprocess.run(command, check=False)

        return (
            result.returncode
            if result.returncode >= 0
            else 128 - result.returncode
        )

    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(
            1,
            f'Generation Evaluation container launch failed: {type(exc).__name__}\n',
        )


if __name__ == '__main__':
    raise SystemExit(main())
