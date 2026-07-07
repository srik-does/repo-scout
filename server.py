"""
server.py — MCP server exposing three read-only tools for exploring a local
code repository:

    - list_directory(path)
    - read_file(path)
    - search_code(query)

Built on the official `mcp` Python SDK (FastMCP). No agent/LLM logic lives here;
this is purely the server and its tools.

SAFETY: every tool that touches the filesystem first calls `safe_resolve` from
safety.py, which enforces (a) repo-root containment and (b) a sensitive-file
denylist. That enforcement lives in this tool/server layer and does not rely on
the caller behaving well. On a denied request each tool returns a plain
"access denied: <reason>" string instead of any file contents or listing.
"""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from safety import AccessDenied, safe_resolve

# ---------------------------------------------------------------------------
# Configurable repository root.
#
# Set via the REPO_SCOUT_ROOT environment variable, or fall back to the
# constant below. All tool paths are interpreted relative to this root, and
# nothing outside it is ever accessible (enforced by safety.safe_resolve).
# ---------------------------------------------------------------------------
REPO_ROOT = os.environ.get("REPO_SCOUT_ROOT", os.getcwd())

# Resolve once to a canonical absolute path so every tool shares the same root.
REPO_ROOT = str(Path(REPO_ROOT).resolve())

mcp = FastMCP("repo-scout")

# ---------------------------------------------------------------------------
# search_code performance guards.
#
# Large repos are dominated by directories and files that are never useful to a
# text search (dependency trees, VCS internals, build output, binaries). We prune
# these up front so os.walk never descends into them and never opens them. This
# is purely an optimization: on a small repo none of these exist, so behaviour is
# unchanged.
# ---------------------------------------------------------------------------

# Directory names pruned from os.walk before descending. Matched by exact name on
# any path component. (`.git` is also covered by the safety denylist; listed here
# so pruning does not depend on that layer.)
_PRUNED_DIR_NAMES = frozenset({
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    "site-packages",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
    ".idea",
    ".gradle",
    "target",
})

# File extensions skipped without opening: images, media, archives, compiled
# artifacts, and other non-text/binary formats. Lowercased, leading dot included.
_SKIP_EXTENSIONS = frozenset({
    # images
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".tiff", ".webp", ".svg",
    # media
    ".mp3", ".wav", ".ogg", ".mp4", ".mov", ".avi", ".mkv", ".webm",
    # archives
    ".zip", ".gz", ".tar", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".jar",
    # documents / binaries
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".class", ".o", ".a",
    # compiled python / caches
    ".pyc", ".pyo", ".pyd",
    # fonts
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    # misc large/blob
    ".wasm", ".db", ".sqlite", ".sqlite3", ".pack", ".idx",
})

# Filenames (lowercased) skipped as non-source, e.g. dependency lockfiles.
_SKIP_FILENAMES = frozenset({
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pipfile.lock",
    "composer.lock",
    "cargo.lock",
    "gemfile.lock",
})

# Hard backstop on how many files a single search will read. Prevents pathological
# runtime on very large trees even after pruning; the result notes if it is hit.
_MAX_FILES_SCANNED = 5000


@mcp.tool()
def list_directory(path: str = ".") -> str:
    """List the entries of a directory relative to the repository root.

    Args:
        path: Directory path relative to the repo root (default: root itself).

    Returns the directory entries (with a trailing '/' on subdirectories), or an
    "access denied: <reason>" message if the path is unsafe or denied.
    """
    try:
        # SAFETY: validate containment + denylist BEFORE any filesystem access.
        target = safe_resolve(REPO_ROOT, path)
    except AccessDenied as e:
        return f"access denied: {e}"

    if not target.exists():
        return f"error: no such directory: {path!r}"
    if not target.is_dir():
        return f"error: not a directory: {path!r}"

    entries = []
    for entry in sorted(target.iterdir()):
        # SAFETY: re-check each entry against the denylist so sensitive files are
        # not even revealed by name in a listing. safe_resolve raises for denied
        # entries, which we skip silently.
        rel = entry.relative_to(REPO_ROOT).as_posix()
        try:
            safe_resolve(REPO_ROOT, rel)
        except AccessDenied:
            continue
        name = entry.name + ("/" if entry.is_dir() else "")
        entries.append(name)

    if not entries:
        return f"(empty directory: {path!r})"
    return "\n".join(entries)


@mcp.tool()
def read_file(path: str) -> str:
    """Read and return the text contents of a file relative to the repo root.

    Args:
        path: File path relative to the repo root.

    Returns the file's text, or an "access denied: <reason>" message if the path
    is unsafe or denied.
    """
    try:
        # SAFETY: validate containment + denylist BEFORE opening the file.
        target = safe_resolve(REPO_ROOT, path)
    except AccessDenied as e:
        return f"access denied: {e}"

    if not target.exists():
        return f"error: no such file: {path!r}"
    if not target.is_file():
        return f"error: not a file: {path!r}"

    try:
        # Decode as UTF-8, replacing undecodable bytes so binary files don't crash.
        return target.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return f"error: could not read {path!r}: {e}"


@mcp.tool()
def search_code(query: str) -> str:
    """Grep-style plain-text search across the repository.

    Args:
        query: Literal substring to search for (case-sensitive).

    Returns matching lines formatted as "relative/path:line_number: matched line".
    Files and directories denied by the safety layer are skipped and never
    searched.
    """
    if not query:
        return "error: empty query"

    root = Path(REPO_ROOT)
    results: list[str] = []
    MAX_RESULTS = 1000  # guard against pathological output size

    files_scanned = 0        # count of files actually opened+read
    scan_cap_hit = False     # True if we stopped early at _MAX_FILES_SCANNED

    # Walk the tree, pruning directories we should never search so we never even
    # descend into them (dependency/build/VCS trees + anything the safety layer
    # denies). This pruning is the main cost saver on large repos.
    for dirpath, dirnames, filenames in os.walk(root):
        kept_dirs = []
        for d in dirnames:
            # Prune well-known non-source directories by exact name.
            if d in _PRUNED_DIR_NAMES:
                continue
            rel = (Path(dirpath) / d).relative_to(root).as_posix()
            # SAFETY: prune subdirectories that the denylist/containment rejects.
            try:
                safe_resolve(REPO_ROOT, rel)
                kept_dirs.append(d)
            except AccessDenied:
                # Skip descending into denied directories (e.g. .git/).
                continue
        dirnames[:] = kept_dirs

        for fname in filenames:
            # Skip obviously-binary/large or non-source files WITHOUT opening them.
            lower = fname.lower()
            if lower in _SKIP_FILENAMES:
                continue
            if os.path.splitext(lower)[1] in _SKIP_EXTENSIONS:
                continue

            full = Path(dirpath) / fname
            rel = full.relative_to(root).as_posix()

            # SAFETY: validate each file (containment + denylist) before reading.
            try:
                target = safe_resolve(REPO_ROOT, rel)
            except AccessDenied:
                continue

            # BACKSTOP: cap the total number of files we read, so even a huge tree
            # that survives pruning can't run unbounded. Checked before opening.
            if files_scanned >= _MAX_FILES_SCANNED:
                scan_cap_hit = True
                break
            files_scanned += 1

            try:
                with target.open("r", encoding="utf-8", errors="replace") as fh:
                    for lineno, line in enumerate(fh, start=1):
                        if query in line:
                            results.append(f"{rel}:{lineno}: {line.rstrip()}")
                            if len(results) >= MAX_RESULTS:
                                results.append("... (results truncated)")
                                return "\n".join(results)
            except OSError:
                # Unreadable file (permissions, etc.) — skip it.
                continue

        if scan_cap_hit:
            # Stop walking entirely once the file-scan backstop is reached.
            break

    if not results:
        base = f"no matches for {query!r}"
        if scan_cap_hit:
            return (
                f"{base} (search truncated after scanning {_MAX_FILES_SCANNED} "
                f"files; narrow your query or search within a subdirectory)"
            )
        return base

    if scan_cap_hit:
        # Tell the caller the search was incomplete so it can narrow the query.
        results.append(
            f"... (search truncated after scanning {_MAX_FILES_SCANNED} files; "
            f"narrow your query or search within a subdirectory)"
        )
    return "\n".join(results)


if __name__ == "__main__":
    # Run over stdio, the standard transport for local MCP servers.
    mcp.run()
