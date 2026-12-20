"""Local stdio transport. File access is opt-in and confined to one trusted tree."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from typing import Any

from medaugmentx.agent import _failure, run_request
from medaugmentx.agent_schema import DESCRIPTIONS, request_schema, validate


def _scope(request: dict[str, Any], root: Path | None, write: bool) -> dict[str, Any]:
    """Resolve all file arguments before starting any job, including nested comparisons."""

    def resolve(value: str, *, output: bool = False) -> str:
        if root is None or (output and not write):
            raise PermissionError("File access needs --root and writes also need --allow-write")
        if Path(value).is_absolute() or value != value.strip():
            raise ValueError("Supply relative paths without surrounding whitespace")
        path = (root / value).resolve()
        if not path.is_relative_to(root):
            raise PermissionError("Path outside the configured root")
        if not output:
            if path.is_dir():
                if any(p.is_symlink() or not (p.is_dir() or p.is_file()) for p in path.rglob("*")):
                    raise PermissionError(
                        "DICOM directories must contain regular files without links"
                    )
            elif not path.is_file():
                raise ValueError("Expected a regular file or DICOM directory")
        return str(path)

    job = copy.deepcopy(request)
    for source in [job, *job.get("samples", [])]:
        for key in ("image", "mask"):
            if key in source:
                source[key] = resolve(source[key])
        for name, value in source.get("channels", {}).items():
            source["channels"][name] = resolve(value)
    for key in ("output", "output_dir"):
        if key in job:
            job[key] = resolve(job[key], output=True)
    comparison = job.get("evaluation", job)
    maps = [comparison.get("references", {})]
    for runs in comparison.get("predictions", {}).values():
        maps.extend(runs.values())
    for paths in maps:
        for case, path in paths.items():
            paths[case] = resolve(path)
    return job


async def _serve(root: Path | None, write: bool) -> None:
    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    server = Server("medaugmentx")
    tools = [
        types.Tool(
            name=f"medaugmentx_{name}",
            description=description,
            inputSchema=request_schema(name, tool=True),
        )
        for name, description in DESCRIPTIONS.items()
    ]

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return tools

    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict[str, Any]) -> types.CallToolResult:
        try:
            if not name.startswith("medaugmentx_") or "action" in arguments:
                raise ValueError("Use a listed tool and omit the action field")
            job = {"action": name.removeprefix("medaugmentx_"), **arguments}
            validate(job)
            scoped = _scope(job, root, write)
            envelope = await asyncio.to_thread(run_request, scoped)
        except Exception as exc:
            envelope = _failure(exc)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(envelope, allow_nan=False))],
            structuredContent=envelope,
            isError=not envelope["ok"],
        )

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def serve(root: str | None, write: bool) -> None:
    directory = Path(root).resolve(strict=True) if root else None
    if directory is not None and not directory.is_dir():
        raise ValueError("--root must be an existing directory")
    if write and directory is None:
        raise ValueError("--allow-write requires --root")
    try:
        asyncio.run(_serve(directory, write))
    except ImportError as exc:
        raise ImportError(
            "Install medaugmentx[mcp] on Python 3.10+ to run the stdio server"
        ) from exc
