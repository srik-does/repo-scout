# repo-scout

An AI agent that answers questions about a codebase by actually exploring it — listing directories, searching, and reading files — and grounds every answer in specific `path:line` citations you can verify.

## The problem

Getting up to speed on an unfamiliar or large codebase is slow. The two obvious tools each fall short:

- **`grep` finds strings, not meaning.** It tells you *where* a token appears, but not which of the 200 hits is the definition that matters, and it can't answer "where does the bill OCR happen?" unless you already know the exact word the code uses.
- **Plain RAG retrieves chunks, not a reasoning thread.** Embedding-and-retrieve pulls back the top-k most similar snippets in one shot. But understanding code means *following* a thread — a route calls a service, which calls a parser, which reads a config — and a one-shot retriever can't chase that chain across files or recover when its first guess at the relevant chunk is wrong.

## Why an agent (not RAG)

The core idea is that the agent **decides what to read next**, in a loop, the way a human would:

1. **List** the directory tree to see how the project is laid out.
2. **Form a hypothesis** about where the answer lives.
3. **Search** for a likely term.
4. **Read** a promising file.
5. **Reformulate** — when a search misses, it tries a different term instead of giving up.
6. **Stop** when it has enough to answer, and cite what it found.

This adaptive re-querying is what a fixed retrieval step can't do. A missed search isn't a dead end — it's information the agent uses to phrase a better next query.

## Architecture

The system is a small set of libraries wired together by `main.py`. The agent loop is provider-neutral; a model adapter translates to Gemini, and an MCP server exposes the filesystem tools behind a safety layer.

```mermaid
flowchart TD
    U[User question] --> L{Agent loop<br/>run_agent}

    L -->|messages + tools| MA[Model adapter<br/>model.py]
    MA <-->|generate_content| G[Gemini]
    MA -->|ModelResponse:<br/>tool calls or final text| L

    L -->|call_tool name, args| MCP[MCP server<br/>server.py]
    MCP --> S[Safety layer<br/>safety.py]
    S -->|allowed| FS[(Filesystem)]
    S -.->|denied| MCP
    MCP -->|tool result| L

    L -->|no tool calls =<br/>SEMANTIC STOP| A[Final answer<br/>+ citations]
    L -->|budget exhausted =<br/>TOOL-CALL BUDGET STOP| P[Honest partial report]

    subgraph tools [MCP tools]
        MCP
        S
    end
```

The loop stops on one of **two conditions**:

- **Semantic stop** — the model returns prose with no tool calls, meaning it's ready to answer.
- **Tool-call budget stop** — a hard cap on total tool calls (default 15), enforced by the loop, not the model. If it runs out first, the agent returns an honest partial report of what it explored rather than bluffing a confident answer.

## Security model

The agent runs an LLM against a real filesystem, so the trust boundary matters. **Every filesystem access is guarded inside the MCP server, before the tool touches disk — never in the prompt.** A guardrail that runs before the model can't be talked past by prompt injection: no instruction in the question, a file, or a tool result can widen what the tools are allowed to reach.

There are two layers, in `safety.py`, applied by `safe_resolve()` on every call:

**(a) Path containment — the hard boundary.** The requested path is joined to the repo root and **resolved to a canonical, symlink-free absolute path first, then checked** to be inside the root. Resolving *before* checking is what defeats both `..` traversal (e.g. `../../etc/passwd`) and symlink escapes — a symlink that points outside the root resolves to its real location and fails the containment check. Absolute paths are rejected outright.

**(b) Denylist — defense in depth.** Even for in-root paths, known-sensitive names are refused (`.env`, `*.key`, `*.pem`, `secrets*`, `credentials*`, `.git/**`, SSH keys, keystores, `.netrc`, …). The patterns are matched against the full relative path *and* every path component, so a sensitive name at any depth is caught. This is a secondary net, not the primary boundary.

`search_code` additionally **prunes non-source directories** (`node_modules`, `.git`, `.venv`, `__pycache__`, `dist`, `build`, `site-packages`, caches, …) at the walk level so it never descends into them, **skips binary/large files by extension** (images, archives, compiled artifacts, lockfiles) without opening them, and **caps the total files scanned** (5,000) as a backstop — noting in the result when the cap is hit so the model knows to narrow its query.

## Setup & usage

```bash
# 1. Clone and enter the project
git clone <your-repo-url> repo-scout
cd repo-scout

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
```

Edit `.env` and fill in:

- `GEMINI_API_KEY` — a key from [Google AI Studio](https://aistudio.google.com).
- `REPO_SCOUT_ROOT` — the absolute path to the repository you want the agent to explore.

### Run the agent directly (no Claude Code needed)

`main.py` is fully standalone: it spawns the MCP server (`server.py`) itself over stdio, so you do **not** need Claude Code, `.mcp.json`, or any external MCP registration to run it. Just ask a question:

```bash
python main.py "where does the bill OCR happen?"
```

The agent prints its progress to stderr (which tool it's calling, remaining budget) and the final grounded answer to stdout.

### Optional: use the tools inside Claude Code

`.mcp.json` is only needed if you want to call repo-scout's tools **from within Claude Code** — it is not required for running the agent directly as above. The real `.mcp.json` is gitignored because it holds machine-specific absolute paths; a committable template is provided. Register the server in one of two ways:

**Option A — copy the template and fill in your paths:**

```bash
cp .mcp.json.example .mcp.json
```

Then edit `.mcp.json`, replacing `<absolute-path-to-project>/server.py` with the absolute path to this project's `server.py` and `<absolute-path-to-target-repo>` with the absolute path to the repository you want to explore:

```json
{
  "mcpServers": {
    "repo-scout": {
      "command": "python",
      "args": ["<absolute-path-to-project>/server.py"],
      "env": {
        "REPO_SCOUT_ROOT": "<absolute-path-to-target-repo>"
      }
    }
  }
}
```

**Option B — register via the Claude CLI** (general form):

```bash
claude mcp add repo-scout --env REPO_SCOUT_ROOT=<absolute-path-to-target-repo> -- python <absolute-path-to-project>/server.py
```

## Rubric concepts demonstrated

- **MCP Server** — `server.py` is an MCP server (FastMCP) exposing three read-only tools over stdio: `list_directory`, `read_file`, and `search_code`.
- **Agent system** — `agent/loop.py` is a provider-neutral exploration loop with adaptive re-querying and two explicit stop conditions; `agent/model.py` is a swappable Gemini adapter behind a neutral `call_model` contract.
- **Security features** — server-enforced path containment (resolve-then-check) and a sensitive-file denylist in `safety.py`, plus `search_code` directory pruning and a file-scan cap.

## Known limitations

- **The denylist is best-effort, not exhaustive.** It catches common sensitive filenames, but it can't know every project's secrets. Path containment (layer a) is the real boundary; the denylist is a secondary net.
- **There is a TOCTOU gap** between the safety check and the file open — the filesystem could in principle change in between. This is acceptable for a local, single-user, read-only tool, but would need addressing for a shared or writable deployment.
- **Lighter models explore less persistently.** Smaller or faster models tend to stop searching sooner and re-query less, so answer quality tracks the underlying model's willingness to keep digging.
- **Search-result parsing is a coupling worth refactoring.** The loop re-ranks `search_code` output by parsing its `path:line: text` string format, which couples the loop to the server's output formatting. Returning structured data from the tool instead would remove that coupling.
