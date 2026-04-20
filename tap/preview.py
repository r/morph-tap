"""Human-readable preview of prompt/response pairs (stdout)."""

from __future__ import annotations

import sys
from typing import Any, TextIO

from tap.replay import summarize_agentic_context

PREVIEW_HEADER = "--- Prompt ---"
PREVIEW_BODY_MAX_CHARS = 200


def _truncate_prompt_body(text: str, max_chars: int = PREVIEW_BODY_MAX_CHARS) -> str:
    """Truncate at Unicode code-point boundary (no split surrogate pairs)."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "…"


def format_preview(pair: dict[str, Any]) -> str:
    """One preview block for a pair.

    Format:
        --- Prompt ---
        Trace: ...
        Time: ...
        Length: N chars
        [Mode: agentic]        (only if agentic context present)
        [Files: ...]           (only if present)
        [Tool output: ...]     (only if present)
        [Errors: ...]          (only if present)
        [Recent context: ...]  (only if present)

        <truncated body>
    """
    trace = pair.get("trace_hash", "")
    if not isinstance(trace, str):
        trace = str(trace)
    ts = pair.get("timestamp", "")
    if not isinstance(ts, str):
        ts = str(ts)
    prompt = pair.get("prompt", "")
    if not isinstance(prompt, str):
        prompt = ""
    length = len(prompt)
    body = _truncate_prompt_body(prompt)

    parts: list[str] = [
        PREVIEW_HEADER,
        f"Trace: {trace}",
        f"Time: {ts}",
        f"Length: {length} chars",
    ]

    agentic_ctx = pair.get("agentic_context")
    if isinstance(agentic_ctx, dict) and agentic_ctx:
        parts.append("Mode: agentic")
        parts.extend(summarize_agentic_context(agentic_ctx))

    parts.extend(["", body, ""])
    return "\n".join(parts)


def preview_pairs(
    pairs: list[dict[str, Any]],
    count: int,
    *,
    stream: TextIO | None = None,
) -> None:
    """
    Print up to ``count`` prompts from the start of ``pairs`` (or all if fewer).

    Empty ``pairs`` prints a single line to stdout. ``stream`` defaults to stdout
    and is intended for tests.
    """
    out = stream if stream is not None else sys.stdout
    if not pairs:
        print("No prompts available after filtering", file=out)
        return
    n_show = min(count, len(pairs))
    for i in range(n_show):
        print(format_preview(pairs[i]), file=out, end="")
