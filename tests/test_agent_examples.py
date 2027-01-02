"""Exercise the tutorial and project configuration snippets from a checkout."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
if not (EXAMPLES / "agent_quickstart.py").is_file():
    pytest.skip("Source examples unavailable", allow_module_level=True)


def example(name, *args):
    return subprocess.check_output(
        [sys.executable, str(EXAMPLES / name), *args], text=True, timeout=60
    )


def test_agent_quickstart():
    pytest.importorskip("jsonschema")
    result = json.loads(example("agent_quickstart.py"))
    assert result["plan"]["max_screening_draws"] == 4
    assert result["rounds"][0]["rejected"] == 2
    assert result["rounds"][1]["passed"] == 2
    assert result["selected"] == "blur" and result["verified"]
    assert result["draw"]["sample_id"] == "a" and result["draw"]["seed"] == 7
    assert len(result["output_sha256"]) == 64


@pytest.mark.parametrize("client", ["codex", "claude", "cursor"])
def test_client_config(client):
    snippet = example("agent_config.py", client)
    if client == "codex":
        tomllib = pytest.importorskip("tomllib")
        server = tomllib.loads(snippet)["mcp_servers"]["medaugmentx"]
    else:
        server = json.loads(snippet)["mcpServers"]["medaugmentx"]
    assert server["command"] == sys.executable
    assert server["args"] == ["-m", "medaugmentx.cli", "mcp"]
    if client == "claude":
        assert server["type"] == "stdio"
