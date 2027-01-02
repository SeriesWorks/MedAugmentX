"""Exercise the installed SDK, including initialization, discovery and real calls."""

import asyncio
import sys

import pytest

from medaugmentx.agent_mcp import _scope
from medaugmentx.agent_schema import DESCRIPTIONS


def test_path_controls(tmp_path):
    path = tmp_path / "source.npy"
    path.touch()
    request = {"samples": [{"image": "source.npy", "channels": {"second": "source.npy"}}]}
    scoped = _scope(request, tmp_path, False)
    assert scoped["samples"][0]["channels"]["second"] == str(path)
    with pytest.raises(PermissionError):
        _scope(request, None, False)
    with pytest.raises(PermissionError):
        _scope({"output_dir": "out"}, tmp_path, False)
    with pytest.raises(PermissionError):
        _scope(
            {"evaluation": {"predictions": {"candidate": {"0": {"id": "../outside.npy"}}}}},
            tmp_path,
            False,
        )
    with pytest.raises(ValueError):
        _scope({"image": str(path)}, tmp_path, False)
    assert _scope({"output": "output.npz"}, tmp_path, True)["output"] == str(
        tmp_path / "output.npz"
    )


def test_mcp_round_trip():
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def exercise():
        server = StdioServerParameters(
            command=sys.executable, args=["-m", "medaugmentx.cli", "mcp"]
        )
        async with stdio_client(server) as streams, ClientSession(*streams) as client:
            await client.initialize()
            assert {tool.name for tool in (await client.list_tools()).tools} == {
                "medaugmentx_" + action for action in DESCRIPTIONS
            }
            run = await client.call_tool(
                "medaugmentx_apply", {"phantom": "mri", "policy": {"name": "GaussianBlur"}}
            )
            assert not run.isError, run.content
            record = run.structuredContent["result"]["record"]
            replay = await client.call_tool(
                "medaugmentx_replay", {"phantom": "mri", "record": record}
            )
            assert replay.structuredContent["result"]["verified"]
            for args in [{"image": "source.npy"}, {"phantom": "ct", "unknown": True}]:
                err = await client.call_tool("medaugmentx_inspect", args)
                assert err.isError
            args = {"samples": [{"id": "a", "phantom": "ct"}], "draws": 1}
            screen = await client.call_tool("medaugmentx_screen", args)
            result = screen.structuredContent["result"]
            assert result["complete"] and len(result["rounds"]) == 2
            assert "batch" not in result
            invalid = await client.call_tool("medaugmentx_screen", {**args, "output_dir": "out"})
            assert invalid.isError
            job = await client.call_tool(
                "medaugmentx_workflow", {"samples": [{"id": "a", "phantom": "ct"}], "draws": 1}
            )
            assert job.structuredContent["result"]["complete"]

    asyncio.run(asyncio.wait_for(exercise(), timeout=60))
