"""Filter extracted prompt/response pairs by simple quality heuristics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PromptFilterStats:
    total: int
    remaining: int
    skipped_include: int = 0
    skipped_length: int = 0
    skipped_pattern: int = 0


def _parse_patterns(values: str | tuple[str, ...]) -> list[str]:
    """Split comma-separated patterns from one or many flag values."""
    raw_values = (values,) if isinstance(values, str) else values
    parsed: list[str] = []
    for raw in raw_values:
        for part in raw.split(","):
            cleaned = part.strip()
            if cleaned:
                parsed.append(cleaned)
    return parsed


def parse_include_patterns(values: tuple[str, ...]) -> list[str]:
    """Parse include patterns from repeated flags and comma-separated values."""
    return _parse_patterns(values)


def parse_skip_patterns(value: str) -> list[str]:
    """Parse skip patterns from a comma-separated value."""
    return _parse_patterns(value)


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
    include_patterns: list[str] | None = None,
) -> tuple[list[dict[str, Any]], PromptFilterStats]:
    """
    Keep pairs whose prompts pass include/length/skip checks.

    Order per pair: include pattern match (if provided) → empty/whitespace
    → length → first matching skip pattern.
    Counts attribute each excluded pair to the first reason only.
    """
    out: list[dict[str, Any]] = []
    includes = include_patterns or []
    lowered_includes = [pat.lower() for pat in includes if pat]
    lowered_skips = [pat.lower() for pat in skip_patterns if pat]
    skipped_include = 0
    skipped_length = 0
    skipped_pattern = 0
    total = len(pairs)

    for pair in pairs:
        stripped = _stripped_prompt(pair.get("prompt"))
        lowered = stripped.lower()
        if lowered_includes and not any(
            pattern in lowered for pattern in lowered_includes
        ):
            skipped_include += 1
            continue
        if not stripped:
            skipped_length += 1
            continue
        if len(stripped) < min_length:
            skipped_length += 1
            continue
        if any(pattern in lowered for pattern in lowered_skips):
            skipped_pattern += 1
            continue
        out.append(pair)

    remaining = len(out)
    return out, PromptFilterStats(
        total=total,
        remaining=remaining,
        skipped_include=skipped_include,
        skipped_length=skipped_length,
        skipped_pattern=skipped_pattern,
    )
