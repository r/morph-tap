"""Parse CLI time inputs and filter traces by first-event timestamp."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any

_RELATIVE_RE = re.compile(r"^(\d+)([dhm])$")
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_iso_datetime_to_utc(s: str) -> datetime:
    """Parse an ISO-like string into an aware UTC datetime."""
    raw = s.strip()
    if not raw:
        raise ValueError("empty ISO timestamp")

    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"

    if _DATE_ONLY_RE.match(raw):
        raw = f"{raw}T00:00:00+00:00"

    dt = datetime.fromisoformat(raw)
    return _as_utc(dt)


def parse_time_input(value: str) -> datetime:
    """
    Parse a CLI ``--since`` / ``--until`` value.

    * Relative: ``<int>d|h|m`` (UTC, relative to now).
    * Otherwise: ISO 8601 date or datetime (naive values interpreted as UTC).
    """
    s = value.strip()
    if not s:
        raise ValueError("empty time value")

    m = _RELATIVE_RE.match(s)
    if m:
        amount = int(m.group(1))
        unit = m.group(2)
        if unit == "d":
            delta = timedelta(days=amount)
        elif unit == "h":
            delta = timedelta(hours=amount)
        else:
            delta = timedelta(minutes=amount)
        now = datetime.now(timezone.utc)
        return now - delta

    return _parse_iso_datetime_to_utc(s)


def is_within_range(
    ts: datetime,
    since: datetime | None,
    until: datetime | None,
) -> bool:
    """Return True if ``ts`` is within ``[since, until]`` (inclusive), using UTC."""
    t = _as_utc(ts)
    if since is not None and t < _as_utc(since):
        return False
    if until is not None and t > _as_utc(until):
        return False
    return True


def parse_trace_first_event_ts(trace_json: dict[str, Any]) -> datetime | None:
    """
    Timestamp from ``trace_json["events"][0]["ts"]`` (ISO), or None if missing/invalid.
    """
    events = trace_json.get("events")
    if not isinstance(events, list) or not events:
        return None
    first = events[0]
    if not isinstance(first, dict):
        return None
    raw = first.get("ts")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return _parse_iso_datetime_to_utc(raw)
    except ValueError:
        return None
