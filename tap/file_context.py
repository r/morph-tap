"""File context formatting and workspace-based enrichment.

Trace-event extraction (``file_read``/``file_edit`` scanning) now lives in
:mod:`tap.morph_adapter`.  This module keeps:

- Text-based file path extraction (fallback for traces without file events)
- Disk-based file reading from workspace
- Enrichment of pairs that lack trace-provided file context
- Formatting utilities for prompt construction
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from tap.morph_adapter import _extract_file_context_from_events

logger = logging.getLogger(__name__)

DEFAULT_MAX_FILES = 5
DEFAULT_MAX_FILE_CHARS = 8_000
DEFAULT_MAX_CONTEXT_CHARS = 32_000

_CODE_EXTENSIONS = frozenset({
    ".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".rb", ".java",
    ".c", ".cpp", ".h", ".hpp", ".cs", ".swift", ".kt", ".scala",
    ".sh", ".bash", ".zsh", ".yaml", ".yml", ".toml", ".json", ".cfg",
    ".ini", ".md", ".txt", ".html", ".css", ".sql", ".xml", ".r",
})

_BACKTICK_PATH_RE = re.compile(r"`([^`\s]{2,})`")
_BARE_PATH_RE = re.compile(
    r"(?<![a-zA-Z0-9_/\-.])([a-zA-Z0-9_][a-zA-Z0-9_/\-.]*\.[a-zA-Z]{1,5})(?![a-zA-Z0-9_/\-.])"
)
_GLOB_CHARS = frozenset({"*", "?", "["})


def extract_file_context(
    sorted_events: list[dict],
    turn_end: int,
    *,
    include_edits: bool = False,
    max_files: int = DEFAULT_MAX_FILES,
) -> list[dict]:
    """Backward-compat shim — delegates to adapter."""
    return _extract_file_context_from_events(
        sorted_events, turn_end,
        include_edits=include_edits, max_files=max_files,
    )


# ---------------------------------------------------------------------------
# Text-based file path extraction (fallback for traces without file events)
# ---------------------------------------------------------------------------


def _is_code_path(path: str) -> bool:
    _, ext = os.path.splitext(path)
    return ext.lower() in _CODE_EXTENSIONS


def _has_glob(path: str) -> bool:
    return bool(_GLOB_CHARS & set(path))


def extract_file_paths_from_text(text: str) -> list[str]:
    """Extract likely file paths from free-form text (prompt or response)."""
    if not isinstance(text, str) or not text:
        return []

    seen: set[str] = set()
    paths: list[str] = []

    for m in _BACKTICK_PATH_RE.finditer(text):
        candidate = m.group(1).strip()
        if not _is_code_path(candidate):
            continue
        if _has_glob(candidate):
            continue
        if candidate.startswith(("http://", "https://")):
            continue
        if ":" in candidate and not candidate.startswith("/"):
            continue
        if candidate not in seen:
            seen.add(candidate)
            paths.append(candidate)

    for m in _BARE_PATH_RE.finditer(text):
        candidate = m.group(1).strip()
        if not _is_code_path(candidate):
            continue
        if _has_glob(candidate):
            continue
        if candidate.startswith(("http://", "https://")):
            continue
        if "/" not in candidate:
            continue
        if candidate not in seen:
            seen.add(candidate)
            paths.append(candidate)

    return paths


# ---------------------------------------------------------------------------
# Disk-based file reading
# ---------------------------------------------------------------------------


def read_files_from_workspace(
    paths: list[str],
    workspace: str,
    *,
    max_files: int = DEFAULT_MAX_FILES,
    max_file_chars: int = DEFAULT_MAX_FILE_CHARS,
) -> list[dict]:
    """Read files from *workspace* for the given *paths*."""
    ws = Path(workspace).resolve()
    results: list[dict] = []

    for rel_path in paths:
        if len(results) >= max_files:
            break

        clean = rel_path.lstrip("/")
        full = ws / clean
        try:
            resolved = full.resolve()
        except (OSError, ValueError):
            continue

        if not str(resolved).startswith(str(ws)):
            logger.debug("event=file_context_skip path=%s reason=outside_workspace", rel_path)
            continue

        if not resolved.is_file():
            logger.debug("event=file_context_skip path=%s reason=not_found", rel_path)
            continue

        try:
            stat = resolved.stat()
            if stat.st_size > max_file_chars * 4:
                logger.debug(
                    "event=file_context_skip path=%s reason=too_large size=%d",
                    rel_path, stat.st_size,
                )
                continue
            content = resolved.read_text(encoding="utf-8", errors="replace")
        except OSError:
            logger.debug("event=file_context_skip path=%s reason=read_error", rel_path)
            continue

        results.append({"path": rel_path, "content": content})
        logger.debug("event=file_context_read path=%s chars=%d", rel_path, len(content))

    return results


# ---------------------------------------------------------------------------
# Enrichment (combines text extraction + disk read)
# ---------------------------------------------------------------------------


def enrich_pairs_with_file_context(
    pairs: list[dict],
    workspace: str | None,
    *,
    max_files: int = DEFAULT_MAX_FILES,
    max_file_chars: int = DEFAULT_MAX_FILE_CHARS,
) -> int:
    """Enrich pairs in-place by reading referenced files from the workspace."""
    if not workspace:
        logger.info("event=file_context_skip reason=no_workspace")
        return 0

    enriched = 0
    for pair in pairs:
        if pair.get("file_context"):
            enriched += 1
            continue

        response = pair.get("response", "")
        prompt = pair.get("prompt", "")
        all_paths = extract_file_paths_from_text(response)
        prompt_paths = extract_file_paths_from_text(prompt)
        for p in prompt_paths:
            if p not in all_paths:
                all_paths.append(p)

        logger.debug(
            "event=file_context_paths_extracted trace=%s count=%d paths=%s",
            pair.get("trace_hash", "?")[:8],
            len(all_paths),
            all_paths[:5],
        )

        if not all_paths:
            continue

        file_ctx = read_files_from_workspace(
            all_paths, workspace,
            max_files=max_files, max_file_chars=max_file_chars,
        )
        if file_ctx:
            pair["file_context"] = file_ctx
            enriched += 1
            logger.info(
                "event=file_context_attached trace=%s files=%d",
                pair.get("trace_hash", "?")[:8],
                len(file_ctx),
            )

    return enriched


# ---------------------------------------------------------------------------
# Truncation and formatting
# ---------------------------------------------------------------------------


def truncate_content(content: str, max_chars: int = DEFAULT_MAX_FILE_CHARS) -> str:
    if len(content) <= max_chars:
        return content
    return content[:max_chars] + "\n... (truncated)"


def format_prompt_with_context(
    prompt_text: str,
    file_contexts: list[dict],
    *,
    max_file_chars: int = DEFAULT_MAX_FILE_CHARS,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    """Build a prompt string with file context prepended."""
    if not file_contexts:
        return prompt_text

    sections: list[str] = []
    total = 0
    for fc in file_contexts:
        body = truncate_content(fc["content"], max_file_chars)
        section = f"--- {fc['path']} ---\n{body}"
        if total + len(section) > max_context_chars:
            remaining = max_context_chars - total
            if remaining > 100:
                sections.append(section[:remaining] + "\n... (context budget exceeded)")
            break
        sections.append(section)
        total += len(section)

    context_block = "\n\n".join(sections)
    return f"{prompt_text}\n\nHere is the relevant code context:\n\n{context_block}"
