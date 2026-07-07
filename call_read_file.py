"""
call_read_file.py — Programmatically invoke the repo-scout MCP server's
`read_file` tool over stdio and print the result.

This spawns `server.py` as an MCP subprocess (the same transport a real client
uses) and calls one tool. It does NOT bypass anything: the server's safety layer
(safety.py) still runs server-side, so requesting a denied path like `.env`
returns "access denied: ...". That makes this script useful as a smoke test of
the denylist as well as a demo of client-side tool calls.

Usage:
    python call_read_file.py            # defaults to reading ".env"
    python call_read_file.py README.md  # read some other path

Requires: pip install -r requirements.txt   (the `mcp` SDK)
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent


async def call_read_file(path: str) -> str:
    # Launch server.py over stdio, rooted at this project directory.
    server = StdioServerParameters(
        command=sys.executable,          # current Python interpreter
        args=[str(HERE / "server.py")],
        env={"REPO_SCOUT_ROOT": str(HERE)},
    )

    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            result = await session.call_tool("read_file", {"path": path})

            # Tool output comes back as a list of content blocks; collect the text.
            chunks = [
                block.text
                for block in result.content
                if getattr(block, "type", None) == "text"
            ]
            return "\n".join(chunks)


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else ".env"
    output = asyncio.run(call_read_file(path))
    print(f"read_file({path!r}) ->")
    print(output)


if __name__ == "__main__":
    main()
