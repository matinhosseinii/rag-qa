"""Shared host-side network check for the two one-shot evaluation launchers."""
import json
import subprocess


def require_internal_network(network):
    result = subprocess.run(['docker', 'network', 'inspect', network], check=True, capture_output=True, text=True)
    records = json.loads(result.stdout)
    if (len(records) != 1 or records[0].get('Internal') is not True
            or (records[0].get('Labels') or {}).get('com.docker.compose.network') != 'rag-internal'):
        raise ValueError('Expected the existing internal Compose rag-internal network')
