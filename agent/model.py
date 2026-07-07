"""
model.py — the Gemini model adapter for our provider-neutral agent loop.

`loop.py` speaks a small, provider-neutral transcript format and expects a
`call_model(messages, tool_definitions) -> ModelResponse` callable. This file is
the ONLY place that knows about Google's Gemini API (the `google-genai` SDK); it
translates in both directions so the loop stays provider-agnostic.

The transcript format is a hard contract shared with loop.py — the two files must
agree exactly. As produced by loop.py:

    {"role": "system",    "content": str}
    {"role": "user",      "content": str}
    {"role": "assistant", "content": str,
                          "tool_calls": [{"id", "name", "arguments": dict}, ...]}
    {"role": "tool",      "tool_call_id": str, "name": str, "content": str}

Every translation step below is commented against that contract.

SDK reference (google-genai, verified against the current docs):
    client = genai.Client(api_key=...)
    client.models.generate_content(model=, contents=[types.Content...], config=)
    types.GenerateContentConfig(tools=[types.Tool(...)], system_instruction=)
    types.FunctionDeclaration(name, description, parameters_json_schema)
    parts: types.Part.from_text / from_function_call / from_function_response
    roles: "user", "model", "tool"
    reply parsing: iterate response.candidates[0].content.parts and dispatch on
    part.function_call(.name/.args) vs part.text  (NOT response.text, which drops
    function-call parts)
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache

from google import genai
from google.genai import types

# Import the response types from loop.py so this adapter honors its exact
# contract — we construct the very objects the loop consumes. Support both
# package import (`agent.model`) and flat execution from inside agent/.
try:
    from .loop import ModelResponse, ToolCall
except ImportError:  # pragma: no cover - flat-layout fallback
    from loop import ModelResponse, ToolCall

# Model id is overridable via env so we don't hardcode a provider version.
_DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


@lru_cache(maxsize=1)
def _get_client() -> genai.Client:
    """Create (once) the Gemini client, reading the key from the environment.

    NEVER hardcode the key. `lru_cache` makes this lazy so importing this module
    does not require the key to be set yet.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set; export it before calling call_model()."
        )
    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------------------
# Tool definitions: our three MCP tools -> Gemini function declarations.
# ---------------------------------------------------------------------------


def mcp_tool_declarations() -> list[types.FunctionDeclaration]:
    """Return our three read-only MCP tools as Gemini function declarations.

    Each maps 1:1 to a tool on the repo-scout MCP server. The parameter
    schemas are plain JSON Schema (passed via `parameters_json_schema`), matching
    the server's signatures: list_directory(path), read_file(path),
    search_code(query).
    """
    return [
        types.FunctionDeclaration(
            name="list_directory",
            description=(
                "List the entries of a directory relative to the repository "
                "root. Subdirectories are shown with a trailing '/'."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Directory path relative to the repo root "
                            "(defaults to the root itself)."
                        ),
                    }
                },
                # `path` is optional server-side (defaults to "."), so not required.
                "required": [],
            },
        ),
        types.FunctionDeclaration(
            name="read_file",
            description="Read and return the text contents of a file relative to the repo root.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the repo root.",
                    }
                },
                "required": ["path"],
            },
        ),
        types.FunctionDeclaration(
            name="search_code",
            description=(
                "Grep-style plain-text search across the repository. Returns "
                "matching lines as 'path:line_number: matched line'."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Literal substring to search for (case-sensitive).",
                    }
                },
                "required": ["query"],
            },
        ),
    ]


# ---------------------------------------------------------------------------
# Transcript translation: loop.py messages -> Gemini contents.
# ---------------------------------------------------------------------------


def _translate_messages(
    messages: list[dict],
) -> tuple[str | None, list[types.Content]]:
    """Split our transcript into (system_instruction, Gemini contents).

    Gemini carries the system prompt out-of-band (config.system_instruction), not
    as a turn in `contents`, so we pull it out here and translate everything else
    into `types.Content` turns.
    """
    system_instruction: str | None = None
    contents: list[types.Content] = []

    for msg in messages:
        role = msg["role"]

        if role == "system":
            # System is passed via config, not as a content turn. Concatenate if
            # (unusually) more than one system message appears.
            text = msg.get("content") or ""
            system_instruction = (
                text if system_instruction is None else f"{system_instruction}\n{text}"
            )

        elif role == "user":
            # Plain user turn -> a single text part with role "user".
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=msg.get("content") or "")],
                )
            )

        elif role == "assistant":
            # Assistant turn -> Gemini role "model". It may carry text and/or the
            # tool calls the model requested. We reconstruct BOTH as parts so the
            # model sees a faithful record of its own previous turn.
            parts: list[types.Part] = []

            content_text = msg.get("content")
            if content_text:
                parts.append(types.Part.from_text(text=content_text))

            for call in msg.get("tool_calls", []):
                # Each loop-side tool_call {id, name, arguments} becomes a Gemini
                # function-call part. Gemini pairs the later function-response by
                # name, so we only need name + args here (id is loop-internal).
                parts.append(
                    types.Part.from_function_call(
                        name=call["name"],
                        args=call.get("arguments") or {},
                    )
                )

            # Guard against an empty parts list (SDK rejects empty content).
            if not parts:
                parts.append(types.Part.from_text(text=""))

            contents.append(types.Content(role="model", parts=parts))

        elif role == "tool":
            # A tool result -> Gemini role "tool" with a function-response part.
            # Our tool content is a plain string; Gemini wants a dict response, so
            # we wrap it under "result". We key the response by the tool `name`,
            # which is how Gemini matches it to the earlier function call.
            contents.append(
                types.Content(
                    role="tool",
                    parts=[
                        types.Part.from_function_response(
                            name=msg["name"],
                            response={"result": msg.get("content") or ""},
                        )
                    ],
                )
            )

        else:  # pragma: no cover - defensive; loop.py never emits other roles.
            raise ValueError(f"unknown transcript role: {role!r}")

    return system_instruction, contents


# ---------------------------------------------------------------------------
# Response translation: Gemini reply -> ModelResponse.
# ---------------------------------------------------------------------------


def _translate_response(response) -> ModelResponse:
    """Parse a Gemini reply into loop.py's ModelResponse.

    We iterate the candidate's content parts directly and dispatch per part TYPE,
    rather than reading the convenience `response.text`. Reading `.text` on a
    reply that contains function-call parts drops the calls (and emits the SDK
    warning "there are non-text parts in the response: ['function_call']"), which
    meant tool calls never reached the loop. Iterating parts fixes that.

    Handles all four cases the loop must tolerate:
      - function calls only  -> tool_calls populated (semantic *continue*)
      - text only            -> text populated (semantic *stop*)
      - both present         -> both populated (text kept as best-partial answer)
      - neither present      -> empty ModelResponse (loop treats as a stop)

    Attribute names verified against the google-genai docs:
      response.candidates[0].content.parts, part.function_call(.name/.args),
      part.text. FunctionCall.id is optional, so we synthesize one if absent.
    """
    tool_calls: list[ToolCall] = []
    text_chunks: list[str] = []

    # Navigate to the first candidate's parts. Any hop can be missing on an empty
    # or blocked reply, so guard each one and fall through to an empty response.
    candidates = getattr(response, "candidates", None) or []
    content = getattr(candidates[0], "content", None) if candidates else None
    parts = getattr(content, "parts", None) if content else None

    for i, part in enumerate(parts or []):
        # A function-call part -> one ToolCall.
        fc = getattr(part, "function_call", None)
        if fc is not None:
            # loop.py needs a stable id to pair a call with its result. Gemini may
            # supply fc.id; when it doesn't, synthesize a unique one.
            call_id = getattr(fc, "id", None) or f"{fc.name}-{i}"
            tool_calls.append(
                ToolCall(
                    id=call_id,
                    name=fc.name,
                    # fc.args is already a plain dict of arguments (or None).
                    arguments=dict(fc.args) if fc.args else {},
                )
            )
            continue

        # A text part -> collect its text.
        text = getattr(part, "text", None)
        if text:
            text_chunks.append(text)

    combined_text = "\n".join(text_chunks) if text_chunks else None
    return ModelResponse(text=combined_text, tool_calls=tool_calls)


# ---------------------------------------------------------------------------
# The public adapter entry point loop.py calls.
# ---------------------------------------------------------------------------


def call_model(
    messages: list[dict],
    tool_definitions: list[types.FunctionDeclaration],
) -> ModelResponse:
    """Adapter matching loop.py's `call_model` contract, backed by Gemini.

    Args:
        messages: the provider-neutral transcript (see module docstring).
        tool_definitions: Gemini function declarations (from mcp_tool_declarations()).

    Returns:
        A ModelResponse with tool_calls and/or text.
    """
    system_instruction, contents = _translate_messages(messages)

    # Wrap the function declarations in a single Tool; system prompt goes in the
    # config, not the contents.
    config = types.GenerateContentConfig(
        tools=[types.Tool(function_declarations=list(tool_definitions))]
        if tool_definitions
        else None,
        system_instruction=system_instruction,
    )

    # Progress: bracket the (blocking) network call so a hang is visible.
    print(f"[model] calling Gemini ({_DEFAULT_MODEL})…", file=sys.stderr, flush=True)
    response = _get_client().models.generate_content(
        model=_DEFAULT_MODEL,
        contents=contents,
        config=config,
    )
    print("[model] Gemini responded", file=sys.stderr, flush=True)

    return _translate_response(response)
