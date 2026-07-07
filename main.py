"""
main.py — command-line entry point that wires the whole agent together.

Everything else in this project is a library:
    - server.py   the MCP server exposing list_directory / read_file / search_code
    - safety.py   the server-side path guard
    - agent/loop.py   the provider-neutral exploration loop (run_agent)
    - agent/model.py  the Gemini model adapter (call_model + tool declarations)

This file is the top of the stack. It:
    1. loads .env (GEMINI_API_KEY, REPO_SCOUT_ROOT),
    2. takes the user's question from argv,
    3. opens one long-lived async MCP ClientSession to server.py and exposes its
       tools as an async call_tool(name, arguments),
    4. runs run_agent(...) with call_model, call_tool, the Gemini tool
       declarations, and a code-exploration system prompt,
    5. prints the final answer.

It does NOT change any other file — it only wires existing pieces together.

Async note — one event loop, no threads, no bridge:
    The MCP client is async-only. Verified against the installed SDK, there is NO
    synchronous client API: ClientSession.call_tool/initialize are coroutines and
    ClientSession is an async context manager with no sync entry point.

    So the whole path is async and lives on a SINGLE event loop. anyio.run(main)
    starts that loop; inside it we open the stdio ClientSession once and keep it
    open, and we await run_agent directly on the same loop (run_agent is async).
    call_tool is an async closure that simply `await`s session.call_tool on that
    very loop.

    An earlier design ran run_agent in a worker thread while the ClientSession
    lived on the main loop, and had call_tool bridge back across that boundary.
    That deadlocked on the first tool call: the worker thread blocked waiting for
    the main loop, which was itself blocked waiting for the worker. There is no
    boundary here anymore — caller and session share one loop — so nothing can
    dead­lock.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import anyio
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Our own libraries. agent/ is imported as a package so model.py's relative
# import of loop.py resolves correctly.
from agent.loop import run_agent
from agent.model import call_model, mcp_tool_declarations

HERE = Path(__file__).resolve().parent

# System prompt: tells the model what role it plays and how to answer. Kept here
# (the wiring layer) rather than in the loop, which stays provider-/task-neutral.
SYSTEM_PROMPT = (
    "You are a code-exploration assistant. You answer questions about a code "
    "repository by exploring it with the available tools: list_directory to see "
    "what's there, read_file to read a file's contents, and search_code to grep "
    "for text across the repo. Explore as needed before answering. Ground every "
    "answer in what you actually find, and cite specific file paths and line "
    "numbers (e.g. src/foo.py:42) so the user can verify. If you cannot find "
    "something, say so honestly rather than guessing."
)


def _log(msg: str) -> None:
    """Progress line to stderr (keeps stdout clean for the final answer)."""
    print(f"[client] {msg}", file=sys.stderr, flush=True)


def _extract_text(result) -> str:
    """Collect the text content blocks from an MCP tool result into one string.

    MCP tool output arrives as a list of content blocks; we keep the text ones,
    mirroring how call_read_file.py reads results.
    """
    chunks = [
        block.text
        for block in result.content
        if getattr(block, "type", None) == "text"
    ]
    return "\n".join(chunks)


async def _amain(question: str, server: StdioServerParameters) -> None:
    """Async entry point: open one MCP session and drive the loop on this loop."""
    # Open the stdio connection and MCP session ONCE, and keep them open for the
    # whole run. Everything below awaits on this same event loop.
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            _log("MCP session initialized")

            async def call_tool(name: str, arguments: dict) -> str:
                # Runs on the same event loop as run_agent — a plain await, no
                # thread hop, no cross-loop bridge.
                result = await session.call_tool(name, arguments)
                return _extract_text(result)

            # Await the loop directly on this loop. run_agent is async and awaits
            # call_tool internally; call_model stays a normal blocking call.
            answer = await run_agent(
                question,
                call_model=call_model,
                call_tool=call_tool,
                tool_definitions=mcp_tool_declarations(),
                system_prompt=SYSTEM_PROMPT,
            )

    # Session/subprocess are torn down by the `async with` blocks; print after.
    print(answer)


def main() -> None:
    # Load .env so GEMINI_API_KEY / REPO_SCOUT_ROOT are available in os.environ.
    load_dotenv()

    # The question is the sole positional argument; without it, show usage.
    if len(sys.argv) < 2 or not sys.argv[1].strip():
        print(f'usage: python {Path(sys.argv[0]).name} "<your question>"')
        sys.exit(1)
    question = sys.argv[1]

    if not os.environ.get("GEMINI_API_KEY"):
        print("error: GEMINI_API_KEY is not set (add it to .env).")
        sys.exit(1)

    # Repo to explore: from .env, defaulting to this project directory.
    repo_root = os.environ.get("REPO_SCOUT_ROOT") or str(HERE)

    # Server launch parameters. (Same StdioServerParameters pattern as
    # call_read_file.py.) Opened once by _amain and kept alive for the whole run.
    server = StdioServerParameters(
        command=sys.executable,               # current Python interpreter
        args=[str(HERE / "server.py")],
        env={**os.environ, "REPO_SCOUT_ROOT": repo_root},
    )

    _log(f"exploring repo: {repo_root}")

    # anyio.run starts the single event loop the whole async path shares.
    anyio.run(_amain, question, server)


if __name__ == "__main__":
    main()
