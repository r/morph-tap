"""Extract prompt/response pairs from Morph trace JSON."""

from __future__ import annotations

import re
from typing import Any

from tap.file_context import extract_file_context
from tap.replay import extract_agentic_context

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

    Groups events into turns: each user/prompt event starts a new turn, and all
    subsequent assistant/response events (until the next user event) are
    concatenated into a single response string.

    When *include_file_context* is True, ``file_read`` (and optionally
    ``file_edit``) events preceding each turn's response are collected and
    attached as ``file_context`` on each returned dict.  If no such events
    exist in the trace, ``file_context`` is omitted and must be populated
    later via :func:`~tap.file_context.enrich_pairs_with_file_context`.

    When *replay_mode* is ``"agentic"``, each pair also receives an
    ``agentic_context`` dict containing file reads, tool outputs, prior
    assistant reasoning, and errors from the surrounding session.
    """
    events = trace_json.get("events")
    if not isinstance(events, list):
        return []

    ordered = sorted(enumerate(events), key=lambda ie: _event_sort_key(ie[0], ie[1]))
    sorted_events = [ev for _, ev in ordered]

    turns: list[tuple[str, str, str, list[dict], dict]] = []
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

        file_ctx: list[dict] = []
        if include_file_context:
            file_ctx = extract_file_context(
                sorted_events,
                end,
                include_edits=include_edits,
                max_files=max_context_files,
            )

        agentic_ctx: dict = {}
        if replay_mode == "agentic":
            prev_ui = user_indices[pos - 1] if pos > 0 else None
            agentic_ctx = extract_agentic_context(
                sorted_events,
                ui,
                prev_ui,
            )

        turns.append((prompt_text, "\n\n".join(response_parts), ts_str, file_ctx, agentic_ctx))

    pairs: list[dict] = []
    for prompt, response, ts, file_ctx, agentic_ctx in turns:
        pair: dict = {
            "prompt": prompt,
            "response": response,
            "timestamp": ts,
            "trace_hash": trace_hash,
        }
        if file_ctx:
            pair["file_context"] = file_ctx
        if agentic_ctx:
            pair["agentic_context"] = agentic_ctx
        pairs.append(pair)
    return pairs
