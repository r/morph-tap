"""Filter extracted prompt/response pairs by simple quality heuristics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PromptFilterStats:
    total: int
    remaining: int
    skipped_length: int
    skipped_pattern: int


def parse_skip_patterns(value: str) -> list[str]:
    """Split comma-separated patterns, strip whitespace, drop empty entries."""
    return [part.strip() for part in value.split(",") if part.strip()]


def _stripped_prompt(prompt: Any) -> str:
    if not isinstance(prompt, str):
        return ""
    return prompt.strip()


def should_skip_prompt(
    prompt: str | None,
    min_length: int,
    skip_patterns: list[str],
) -> bool:
    """Return True if the prompt should be excluded (length then substring rules)."""
    stripped = _stripped_prompt(prompt)
    if not stripped:
        return True
    if len(stripped) < min_length:
        return True
    lowered = stripped.lower()
    for pat in skip_patterns:
        if not pat:
            continue
        if pat.lower() in lowered:
            return True
    return False


def filter_pairs(
    pairs: list[dict[str, Any]],
    min_length: int,
    skip_patterns: list[str],
) -> tuple[list[dict[str, Any]], PromptFilterStats]:
    """
    Keep pairs whose prompts pass length and skip-pattern checks.

    Order per pair: empty/whitespace → length → first matching skip pattern.
    Counts attribute each excluded pair to the first reason only.
    """
    out: list[dict[str, Any]] = []
    skipped_length = 0
    skipped_pattern = 0
    total = len(pairs)

    for pair in pairs:
        stripped = _stripped_prompt(pair.get("prompt"))
        if not stripped:
            skipped_length += 1
            continue
        if len(stripped) < min_length:
            skipped_length += 1
            continue
        lowered = stripped.lower()
        matched = False
        for pat in skip_patterns:
            if not pat:
                continue
            if pat.lower() in lowered:
                matched = True
                break
        if matched:
            skipped_pattern += 1
            continue
        out.append(pair)

    remaining = len(out)
    return out, PromptFilterStats(
        total=total,
        remaining=remaining,
        skipped_length=skipped_length,
        skipped_pattern=skipped_pattern,
    )
