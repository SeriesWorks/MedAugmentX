"""Print a project MCP configuration snippet using this Python environment."""

import argparse
import json
import sys


def config(client):
    # Resolving the interpreter symlink would bypass the virtual environment.
    server = {"command": sys.executable, "args": ["-m", "medaugmentx.cli", "mcp"]}
    if client == "codex":
        lines = [
            f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in server.items()
        ]
        return "\n".join(["[mcp_servers.medaugmentx]", *lines])
    if client == "claude":
        server["type"] = "stdio"
    return json.dumps({"mcpServers": {"medaugmentx": server}}, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client", choices=["codex", "claude", "cursor"])
    print(config(parser.parse_args().client))
