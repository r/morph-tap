"""Extract prompt/response pairs from Morph trace JSON."""

from __future__ import annotations

from typing import Any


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


def extract_pairs(trace_json: dict, trace_hash: str) -> list[dict]:
    """Extract prompt/response pairs from a Morph trace (sorted by event seq)."""
    events = trace_json.get("events")
    if not isinstance(events, list):
        return []

    ordered = sorted(enumerate(events), key=lambda ie: _event_sort_key(ie[0], ie[1]))
    sorted_events = [ev for _, ev in ordered]

    pairs: list[dict] = []
    n = len(sorted_events)
    # First response index that is still available (each response is consumed at most once).
    next_response_idx = 0

    for i in range(n):
        ev = sorted_events[i]
        if not isinstance(ev, dict) or ev.get("kind") != "prompt":
            continue

        payload = ev.get("payload")
        prompt_text = ""
        if isinstance(payload, dict):
            raw = payload.get("text")
            if isinstance(raw, str):
                prompt_text = raw.strip()

        if not prompt_text:
            continue

        ts = ev.get("ts")
        ts_str = ts if isinstance(ts, str) else ""

        response_text: str | None = None
        start = max(i + 1, next_response_idx)
        for j in range(start, n):
            nxt = sorted_events[j]
            if not isinstance(nxt, dict):
                continue
            if nxt.get("kind") != "response":
                continue
            next_response_idx = j + 1
            rp = nxt.get("payload")
            if isinstance(rp, dict):
                rt = rp.get("text")
                if isinstance(rt, str):
                    stripped = rt.strip()
                    if stripped:
                        response_text = stripped
            break

        if response_text is None:
            continue

        pairs.append(
            {
                "prompt": prompt_text,
                "response": response_text,
                "timestamp": ts_str,
                "trace_hash": trace_hash,
            }
        )

    return pairs
