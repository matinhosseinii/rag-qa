"""Compose configuration checks; do not connect to a Docker daemon."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from rag.verify_local import EXPECTED_OLLAMA_VERSION


def test_ollama_image_matches_verifier():
    import yaml

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "compose.yaml").read_text())
    assert config["services"]["ollama"]["image"] == f"ollama/ollama:{EXPECTED_OLLAMA_VERSION}"


def test_private_cpu_ollama_deployment():
    if not shutil.which("docker"):
        pytest.skip("Docker Compose CLI unavailable")
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["docker", "compose", "--env-file", str(root / ".env.example"),
         "-f", str(root / "compose.yaml"), "config", "--format", "json"],
        capture_output=True, text=True, check=True,
    )
    config = json.loads(result.stdout)
    ollama = config["services"]["ollama"]
    assert ollama["image"] == f"ollama/ollama:{EXPECTED_OLLAMA_VERSION}"
    assert not ollama.get("ports") and not ollama.get("gpus")
    assert set(ollama["networks"]) == {"rag-internal"}
    assert config["networks"]["rag-internal"]["internal"] is True
    assert ollama["environment"]["OLLAMA_NO_CLOUD"] == "1"
    assert ollama["environment"]["OLLAMA_NUM_PARALLEL"] == "1"
    assert ollama["environment"]["OLLAMA_MAX_LOADED_MODELS"] == "1"
    assert ollama["healthcheck"]["test"] == ["CMD", "ollama", "list"]
    assert config["volumes"]["ollama-models"]["external"] is True
    assert config["volumes"]["ollama-models"]["name"] == "ollama_models"
    for name in ("api", "worker"):
        assert config["services"][name]["depends_on"]["ollama"]["condition"] == "service_healthy"
        assert set(config["services"][name]["networks"]) == {"rag-internal", "integration"}
    assert {"postgres-data", "qdrant-data"} <= config["volumes"].keys()
