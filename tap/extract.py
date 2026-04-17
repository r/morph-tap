"""Extract prompt/response pairs from Morph trace JSON — backward-compat shim.

Turn-grouping logic now lives in :mod:`tap.morph_adapter`.  This module
re-exports ``extract_pairs`` so existing imports and tests keep working.
"""

from __future__ import annotations

from tap.morph_adapter import Turn, _extract_turns_from_trace


def extract_pairs(
    trace_json: dict,
    trace_hash: str,
    *,
    include_file_context: bool = False,
    include_edits: bool = False,
    max_context_files: int = 5,
    replay_mode: str = "oneshot",
) -> list[dict]:
    """Extract prompt/response pairs from a Morph trace.

    Delegates to :func:`tap.morph_adapter._extract_turns_from_trace` and
    converts the result to legacy pair dicts.
    """
    turns: list[Turn] = _extract_turns_from_trace(
        trace_json,
        trace_hash,
        include_file_context=include_file_context,
        include_edits=include_edits,
        max_context_files=max_context_files,
        replay_mode=replay_mode,
    )
    return [t.to_pair() for t in turns]
