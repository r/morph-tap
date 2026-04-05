"""Deterministic subsampling of prompt/response pairs for eval size limits."""

from __future__ import annotations

import random
from typing import Any

# Fixed seed so the same filtered + deduped input always yields the same subset.
SAMPLE_SEED = 42


def sample_pairs(
    pairs: list[dict[str, Any]],
    max_prompts: int | None,
) -> list[dict[str, Any]]:
    """
    Return up to ``max_prompts`` pairs, chosen uniformly without replacement.

    * ``max_prompts`` is ``None`` → return ``pairs`` unchanged (same object).
    * ``max_prompts >= len(pairs)`` → return ``pairs`` unchanged.
    * Otherwise → new list from ``random.Random(SAMPLE_SEED).sample(...)``.

    Does not mutate ``pairs``. When no sampling is applied, order is unchanged.
    """
    if max_prompts is None:
        return pairs
    n = len(pairs)
    if max_prompts >= n:
        return pairs
    rng = random.Random(SAMPLE_SEED)
    return rng.sample(pairs, max_prompts)
