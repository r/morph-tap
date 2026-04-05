"""Normalize prompts and deduplicate pairs for eval quality."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


def normalize_prompt(text: str) -> str:
    """
    Conservatively normalize prompt text for comparison and export.

    * ``\\r\\n`` / ``\\r`` → ``\\n``
    * Collapse runs of **3+** consecutive blank lines to a single blank line
    * Strip leading/trailing whitespace on the whole string
    * Lines that are visually blank (strip to empty) count as blank lines
    * Non-blank lines are kept as-is (no per-line trim, no case change)
    """
    if not isinstance(text, str):
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    if not s:
        return ""

    lines = s.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.strip() != "":
            out.append(line)
            i += 1
            continue
        j = i
        while j < n and lines[j].strip() == "":
            j += 1
        run_len = j - i
        if run_len >= 3:
            out.append("")
        else:
            out.extend(lines[i:j])
        i = j

    return "\n".join(out).strip()


def _preview_prompt(text: str, max_len: int = 80) -> str:
    one_line = text.replace("\n", "\\n")
    if len(one_line) <= max_len:
        return one_line
    return f"{one_line[:max_len]}…"


@dataclass(frozen=True)
class DedupeStats:
    before: int
    after: int
    removed_duplicates: int
    dropped_empty_normalized: int

    @property
    def removed(self) -> int:
        """Total rows not carried to output (duplicates + empty-after-normalize)."""
        return self.before - self.after


def deduplicate_pairs(
    pairs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], DedupeStats]:
    """
    Keep the first pair for each normalized prompt; drop later exact duplicates.

    Each kept pair gets ``prompt`` set to the normalized form; other keys are
    copied from the first occurrence. Deduplication uses normalized prompt text
    only (not response). Pairs whose normalized prompt is empty are dropped
    defensively (should not occur after upstream filtering).
    """
    before = len(pairs)
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    removed_duplicates = 0
    dropped_empty_normalized = 0

    for pair in pairs:
        raw = pair.get("prompt")
        prompt_in = raw if isinstance(raw, str) else ""
        norm = normalize_prompt(prompt_in)
        if not norm:
            dropped_empty_normalized += 1
            continue
        if norm in seen:
            removed_duplicates += 1
            logger.debug(
                "event=duplicate_prompt_dropped preview=%s",
                _preview_prompt(norm),
            )
            continue
        seen.add(norm)
        copy = dict(pair)
        copy["prompt"] = norm
        out.append(copy)

    after = len(out)
    return out, DedupeStats(
        before=before,
        after=after,
        removed_duplicates=removed_duplicates,
        dropped_empty_normalized=dropped_empty_normalized,
    )
