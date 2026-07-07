"""
safety.py — Centralized safety layer for the repo-scout MCP server.

Every tool in the server MUST route path access through this module BEFORE
touching the filesystem. The guarantees here do not depend on the caller (an
LLM, a client, a human) behaving well — enforcement happens server-side.

Two independent protections are provided:

  (a) Path containment: a requested path is resolved to an absolute, symlink-free
      real path and verified to live *inside* the configured repo root. This
      blocks `..` traversal, absolute paths, and symlink escapes.

  (b) Denylist: even for in-root paths, we refuse anything matching a set of
      sensitive patterns (secrets, keys, .git internals, etc.). This runs on the
      relative path AND on every path component, so a denied name anywhere in the
      path (e.g. `foo/.env`, `.git/config`) is caught.

On any violation we raise `AccessDenied`, whose message the tool turns into a
clear "access denied: <reason>" response instead of returning file contents.
"""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path


class AccessDenied(Exception):
    """Raised when a request violates a safety rule.

    The string value is a human-readable reason, surfaced to the caller as
    part of an "access denied: <reason>" message.
    """


# ---------------------------------------------------------------------------
# Denylist of sensitive patterns.
#
# Each entry is matched (case-insensitively) against the full relative path and
# against every individual path component using shell-style globbing
# (fnmatch). This means a pattern like "*.key" matches "certs/server.key", and
# ".git" matches any component named ".git" so ".git/config" is blocked.
# ---------------------------------------------------------------------------
DENYLIST_PATTERNS = [
    ".env",            # dotenv files
    ".env.*",          # .env.local, .env.production, ...
    "*.key",           # private key files
    "*.pem",           # PEM-encoded keys/certs
    "secrets*",        # secrets, secrets.json, secrets.yaml, ...
    "credentials*",    # credentials, credentials.json, ...
    ".git",            # git internals directory (matched as a component)
    ".git/*",          # anything under .git
    # Common private-key / secret filenames:
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "*.p12",
    "*.pfx",
    "*.keystore",
    "*.jks",
    ".htpasswd",
    ".netrc",
    ".pgpass",
]


def _matches_denylist(rel_path: Path) -> str | None:
    """Return the matched pattern if `rel_path` (or any of its components) is
    denied, otherwise None.

    We check the whole relative path (POSIX-style, lowercased) as well as each
    component so a sensitive name at any depth is caught, not just the leaf.
    """
    posix = rel_path.as_posix().lower()

    # Components: e.g. "a/.git/config" -> ["a", ".git", "config"]
    components = [c.lower() for c in rel_path.parts]

    for pattern in DENYLIST_PATTERNS:
        pat = pattern.lower()
        # Match against the full relative path (handles patterns like ".git/*").
        if fnmatch.fnmatch(posix, pat):
            return pattern
        # Match against each individual component (handles ".git", "*.key", ...).
        for comp in components:
            if fnmatch.fnmatch(comp, pat):
                return pattern
    return None


def safe_resolve(repo_root: str | os.PathLike, user_path: str) -> Path:
    """Validate `user_path` (given relative to `repo_root`) and return the
    resolved absolute Path if — and only if — it is safe to access.

    Raises AccessDenied with a descriptive reason on any violation. Callers must
    invoke this BEFORE any filesystem read/list operation.
    """
    # Resolve the configured root to a canonical, absolute path once. strict=False
    # because the root itself is trusted; we still normalize it fully.
    root = Path(repo_root).resolve()

    # Reject absolute user paths outright — everything must be relative to root.
    candidate = Path(user_path)
    if candidate.is_absolute():
        raise AccessDenied(f"absolute paths are not allowed: {user_path!r}")

    # (a) Path containment check.
    # Resolve the combined path, following symlinks, to get its true location.
    # strict=False so we can also validate paths that don't exist yet (the tool
    # will report a normal not-found afterwards) without leaking info via errors.
    resolved = (root / candidate).resolve()

    # The resolved path must be the root itself or live underneath it.
    # Path.is_relative_to (Python 3.9+) makes this containment check explicit;
    # because `resolved` is symlink-free, this defeats `..` and symlink escapes.
    if resolved != root and not resolved.is_relative_to(root):
        raise AccessDenied(
            f"path escapes the repository root: {user_path!r}"
        )

    # (b) Denylist check, applied to the path *relative to root* so patterns
    # like ".git/*" and "*.key" behave predictably regardless of where root is.
    rel = resolved.relative_to(root) if resolved != root else Path(".")
    matched = _matches_denylist(rel)
    if matched is not None:
        raise AccessDenied(
            f"path matches denied pattern {matched!r}: {user_path!r}"
        )

    return resolved
