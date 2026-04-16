"""Extract prompt/response pairs from Morph trace JSON."""

from __future__ import annotations

import re
from typing import Any

_USER_KINDS = frozenset({"prompt", "user"})
_ASSISTANT_KINDS = frozenset({"response", "assistant"})

_CONTINUE_RE = re.compile(
    r"^(continue|go ahead|keep going|proceed|continue if you have next steps)\.?$",
    re.IGNORECASE,
)


def _is_continue_prompt(text: str) -> bool:
    """Return True for boilerplate continuation signals that aren't real prompts."""
    return _CONTINUE_RE.match(text.strip()) is not None


def _event_sort_key(index: int, event: Any) -> tuple[float, int]:
    """Stable sort key: primary by seq, then by original index."""
    if not isinstance(event, dict):
        return (float("inf"), index)
    seq = event.get("seq")
    if type(seq) is bool:
        return (float(index), index)
    if isinstance(seq, (int, float)):
        return (float(seq), index)
    return (float(index), index)


def _extract_text(event: dict) -> str:
    """Pull payload.text from an event, or return empty string."""
    payload = event.get("payload")
    if isinstance(payload, dict):
        raw = payload.get("text")
        if isinstance(raw, str):
            return raw.strip()
    return ""


def extract_pairs(trace_json: dict, trace_hash: str) -> list[dict]:
    """Extract prompt/response pairs from a Morph trace.

    Groups events into turns: each user/prompt event starts a new turn, and all
    subsequent assistant/response events (until the next user event) are
    concatenated into a single response string.
    """
    events = trace_json.get("events")
    if not isinstance(events, list):
        return []

    ordered = sorted(enumerate(events), key=lambda ie: _event_sort_key(ie[0], ie[1]))
    sorted_events = [ev for _, ev in ordered]

    turns: list[tuple[str, str, str]] = []  # (prompt_text, ts, boundary_end_exclusive)
    user_indices: list[int] = []

    for i, ev in enumerate(sorted_events):
        if isinstance(ev, dict) and ev.get("kind") in _USER_KINDS:
            user_indices.append(i)

    for pos, ui in enumerate(user_indices):
        ev = sorted_events[ui]
        prompt_text = _extract_text(ev)
        if not prompt_text:
            continue
        if _is_continue_prompt(prompt_text):
            continue

        ts = ev.get("ts")
        ts_str = ts if isinstance(ts, str) else ""

        end = user_indices[pos + 1] if pos + 1 < len(user_indices) else len(sorted_events)

        response_parts: list[str] = []
        for j in range(ui + 1, end):
            nxt = sorted_events[j]
            if not isinstance(nxt, dict):
                continue
            if nxt.get("kind") not in _ASSISTANT_KINDS:
                continue
            part = _extract_text(nxt)
            if part:
                response_parts.append(part)

        if not response_parts:
            continue

        turns.append((prompt_text, "\n\n".join(response_parts), ts_str))

    return [
        {
            "prompt": prompt,
            "response": response,
            "timestamp": ts,
            "trace_hash": trace_hash,
        }
        for prompt, response, ts in turns
    ]
