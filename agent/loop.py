"""
loop.py — the code-exploration agent loop.

Drives an agent that answers questions about a repository by calling the three
read-only MCP tools exposed by our server (`list_directory`, `read_file`,
`search_code`). This module owns ONLY the control flow: ask the model, run any
tool it requests, feed results back, and stop either when the model produces a
final answer (the *semantic* stop) or when a hard tool-call budget runs out (the
*budget* stop).

Deliberately NOT built here (injected instead, so the provider can be swapped):

    - the model:  `call_model(messages, tools) -> ModelResponse`
    - the tools:  `call_tool(name, arguments) -> str`

`loop.py` keeps a provider-neutral transcript (plain dicts, see the message
helpers below). The injected `call_model` adapter is responsible for translating
that transcript into whatever the underlying model provider expects and for
translating the provider's reply back into a `ModelResponse`. That keeps this
file free of any provider-specific types.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional


def _log(msg: str) -> None:
    """Print a progress line to stderr (keeps stdout clean for the final answer)."""
    print(f"[loop] {msg}", file=sys.stderr, flush=True)

# ---------------------------------------------------------------------------
# Provider-neutral response types.
#
# The injected model adapter returns one of these. A response either carries a
# final answer (no tool calls -> semantic stop) or one or more tool calls to
# execute, and optionally some assistant text alongside the calls (which we keep
# as the "best partial answer so far").
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    """A single tool invocation requested by the model."""

    id: str                       # provider-assigned id, echoed back on the result
    name: str                     # tool name, e.g. "search_code"
    arguments: dict[str, Any]     # keyword arguments for the tool


@dataclass
class ModelResponse:
    """What the injected `call_model` adapter hands back each turn."""

    text: Optional[str] = None            # assistant prose (final answer or reasoning)
    tool_calls: list[ToolCall] = field(default_factory=list)


# Types of the two injected dependencies. call_tool is awaited by the loop so it
# can share the caller's event loop with the live MCP ClientSession (see main.py).
CallModel = Callable[[list[dict], list[dict]], ModelResponse]
CallTool = Callable[[str, dict[str, Any]], Awaitable[str]]


# ---------------------------------------------------------------------------
# Provider-neutral transcript helpers.
#
# The loop appends these plain dicts to `messages`; the model adapter reads them.
# ---------------------------------------------------------------------------


def _user_message(content: str) -> dict:
    return {"role": "user", "content": content}


def _assistant_message(response: ModelResponse) -> dict:
    """The assistant turn to record before we run its requested tool calls."""
    return {
        "role": "assistant",
        "content": response.text or "",
        "tool_calls": [
            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
            for tc in response.tool_calls
        ],
    }


def _tool_message(tool_call: ToolCall, result: str) -> dict:
    """A tool result, linked back to its call by id."""
    return {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "name": tool_call.name,
        "content": result,
    }


# ---------------------------------------------------------------------------
# search_code result ranking + capping.
#
# All the ranking heuristics live in this one function on purpose: they are
# simple, structural, and easy to read/explain. No embeddings, no semantic
# scoring — just three cheap signals derived from the path and the matched line.
# ---------------------------------------------------------------------------

# Path fragments that mark test or vendored/generated code we want to rank BELOW
# real source. Matched case-insensitively against the whole relative path.
_DEPRIORITIZED_PATH_HINTS = (
    "test",            # test/, tests/, foo_test.py, test_foo.py
    "spec",            # spec/ or *.spec.*
    "vendor",
    "node_modules",
    "third_party",
    "third-party",
    "site-packages",
    ".venv",
    "dist",
    "build",
    "fixtures",
    "mocks",
    "examples",
)

# A matched line that looks like a DEFINITION (as opposed to a usage) — kept
# simple and language-agnostic: the common leading keywords across popular
# languages. We only look near the start of the (stripped) line.
_DEFINITION_RE = re.compile(
    r"""^\s*(
        (async\s+)?def\b            # Python
        | class\b                   # Python / many OO languages
        | function\b                # JavaScript
        | func\b                    # Go
        | fn\b                      # Rust
        | (export\s+)?(default\s+)? # JS export prefixes
          (async\s+)?function\b
        | (public|private|protected|static|final)\b  # Java/C#/C++ member decls
        | (const|let|var)\b         # JS/TS bindings (often module-level defs)
        | type\b                    # Go/TS type decls
        | interface\b
        | struct\b
        | enum\b
        | trait\b
        | impl\b
    )""",
    re.VERBOSE,
)


def _rank_key(rel_path: str, code: str) -> tuple[int, int, int]:
    """Sort key for a single match. Smaller sorts first (i.e. is "better").

    Three simple structural signals, in priority order:
      1. source before test/vendored/generated paths
      2. likely definitions before usages
      3. shallower paths before deeply nested ones
    """
    lowered = rel_path.lower()

    # 1. Prefer source files over test/vendored/generated ones.
    is_deprioritized = any(hint in lowered for hint in _DEPRIORITIZED_PATH_HINTS)
    path_rank = 1 if is_deprioritized else 0

    # 2. Prefer likely definitions over usages.
    is_definition = bool(_DEFINITION_RE.match(code))
    def_rank = 0 if is_definition else 1

    # 3. Prefer shallower paths (fewer directory separators).
    depth = rel_path.count("/")

    return (path_rank, def_rank, depth)


def _rank_and_cap_search_results(raw: str, top_n: int) -> str:
    """Re-rank raw `search_code` output, cap to `top_n`, and note any truncation.

    `search_code` returns newline-joined "path:lineno: matched line" rows (plus
    possibly a server-side "... (results truncated)" sentinel). Non-match replies
    such as "no matches for ...", "error: ...", or "access denied: ..." are
    returned unchanged.
    """
    text = raw.rstrip("\n")

    # Pass through the server's own non-result messages untouched.
    if not text or text.startswith(("no matches", "error:", "access denied")):
        return raw

    # Each entry keeps (rel_path, code, original_line). We rank on rel_path/code
    # but emit `original_line` verbatim, so line numbers etc. are never lost.
    parsed: list[tuple[str, str, str]] = []
    server_truncated = False

    for line in text.split("\n"):
        # The server appends this sentinel when it hit its own hard cap; remember
        # it so our own truncation note reflects that there were still more.
        if line.strip() == "... (results truncated)":
            server_truncated = True
            continue

        # Each row is "path:lineno: code". maxsplit=2 keeps colons inside `code`.
        # Server paths are POSIX-style relative paths, so no drive-letter colons.
        parts = line.split(":", 2)
        if len(parts) < 3:
            # Doesn't look like a match row; keep it but treat as unrankable
            # (path unknown, no definition signal, depth 0).
            parsed.append(("", "", line))
            continue
        rel_path, _lineno, code = parts
        parsed.append((rel_path, code, line))

    # Stable sort by our structural key; equal-ranked matches keep server order.
    ranked = sorted(parsed, key=lambda e: _rank_key(e[0], e[1]))

    kept = ranked[:top_n]
    hidden = len(ranked) - len(kept)

    # Emit the original row text verbatim — we only reordered/trimmed rows.
    lines = [original for _rel, _code, original in kept]

    # TRUNCATION NOTE: if we (or the server) dropped matches, tell the model how
    # to recover — it can re-query more narrowly instead of assuming it saw all.
    if hidden > 0 or server_truncated:
        more = f"{hidden}+ " if server_truncated else f"{hidden} "
        lines.append(
            f"... {more}more matches not shown; call search_code with a "
            f"narrower query to see them."
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The exploration loop.
# ---------------------------------------------------------------------------


def _describe_location(tool_call: ToolCall) -> str:
    """A short, human-readable label for a tool call, for the honest report."""
    args = tool_call.arguments
    if tool_call.name == "search_code":
        return f"search_code(query={args.get('query')!r})"
    if tool_call.name in ("read_file", "list_directory"):
        return f"{tool_call.name}(path={args.get('path')!r})"
    return f"{tool_call.name}({args})"


async def run_agent(
    question: str,
    *,
    call_model: CallModel,
    call_tool: CallTool,
    tool_definitions: list[dict],
    system_prompt: Optional[str] = None,
    max_tool_calls: int = 15,
    max_search_results: int = 15,
) -> str:
    """Answer `question` about the repository, driving the model + tools.

    Args:
        question: the user's question about the repo.
        call_model: injected model adapter, `(messages, tools) -> ModelResponse`.
        call_tool: injected tool caller, `(name, arguments) -> str`.
        tool_definitions: tool schemas passed to the model each turn.
        system_prompt: optional system message prepended to the transcript.
        max_tool_calls: hard budget on total tool calls (the budget stop).
        max_search_results: cap on ranked `search_code` rows shown to the model.

    Returns:
        The model's final answer, or — if the budget is exhausted first — an
        honest partial report listing what was explored.
    """
    messages: list[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append(_user_message(question))

    # BUDGET: total tool calls allowed for the whole run. Enforced HERE, in the
    # loop — never left to the model to decide when to stop.
    budget = max_tool_calls

    explored: list[str] = []          # locations we actually looked at
    best_partial: Optional[str] = None  # most recent assistant prose

    while True:
        # Progress: show remaining budget at the top of each iteration.
        _log(f"--- iteration (budget remaining: {budget}) ---")

        response = call_model(messages, tool_definitions)

        # Progress: report what the model came back with.
        n_calls = len(response.tool_calls)
        has_text = bool(response.text)
        if n_calls and has_text:
            kind = f"text + {n_calls} tool call(s)"
        elif n_calls:
            kind = f"{n_calls} tool call(s)"
        elif has_text:
            kind = "final text answer"
        else:
            kind = "nothing (empty response)"
        _log(f"model returned: {kind}")

        # Remember any prose as our best partial answer, in case the budget runs
        # out before the model commits to a final answer.
        if response.text:
            best_partial = response.text

        # SEMANTIC STOP: no tool calls means the model is done — return its answer.
        if not response.tool_calls:
            return response.text or ""

        # Record the assistant's tool-calling turn before running the tools.
        messages.append(_assistant_message(response))

        for tool_call in response.tool_calls:
            # BUDGET STOP: check BEFORE spending a call. If we're out, stop the
            # loop and return an honest report instead of exploring further.
            if budget <= 0:
                _log("budget exhausted — stopping and returning partial report")
                return _budget_exhausted_report(question, explored, best_partial)

            budget -= 1  # decrement per tool call
            explored.append(_describe_location(tool_call))

            # Progress: announce the tool call (name + arguments) before running it.
            _log(f"calling {tool_call.name}({tool_call.arguments})")

            result = await call_tool(tool_call.name, tool_call.arguments)

            # search_code specifically: rank + cap + note truncation so the model
            # sees the most useful matches and can recover from an aggressive cap.
            if tool_call.name == "search_code":
                result = _rank_and_cap_search_results(result, max_search_results)

            # Progress: short summary of the result (first 100 chars, one line).
            summary = " ".join(result.split())[:100]
            _log(f"  -> {summary}{'…' if len(result) > 100 else ''}")

            messages.append(_tool_message(tool_call, result))

        # Loop back: the model gets to see the tool results and either finalize
        # (semantic stop) or request more calls (which the budget check gates).


def _budget_exhausted_report(
    question: str,
    explored: list[str],
    best_partial: Optional[str],
) -> str:
    """Honest message returned when the tool-call budget runs out.

    Lists the locations explored and the best partial answer we have, rather than
    pretending to a confident answer we never reached.
    """
    lines = [
        "I ran out of my exploration budget before reaching a confident answer.",
        "",
        f"Question: {question}",
        "",
    ]

    if explored:
        lines.append(f"Locations explored ({len(explored)} tool calls):")
        lines.extend(f"  - {loc}" for loc in explored)
    else:
        lines.append("No locations were explored.")

    lines.append("")
    if best_partial:
        lines.append("Best partial answer so far:")
        lines.append(best_partial)
    else:
        lines.append(
            "No partial answer was formed. Try asking a narrower question or "
            "pointing at a specific file or directory."
        )

    return "\n".join(lines)
