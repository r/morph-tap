"""Summary stats and report formatting for ``tap summary``."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def format_prompt_preview(text: str, max_len: int = 80) -> str:
    """
    One-line preview: collapse whitespace (including newlines) to single spaces,
    then truncate to ``max_len`` with ``...`` if needed.
    """
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return f"{collapsed[:max_len]}..."


def _ts_to_z(dt: datetime) -> str:
    u = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    u = u.replace(microsecond=0)
    s = u.isoformat().replace("+00:00", "Z")
    if s.endswith("Z"):
        return s
    return u.strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_summary_stats(
    *,
    runs_found: int,
    traces_loaded: int,
    trace_timestamps_utc: list[datetime],
    pairs_extracted: int,
    after_prompt_filter: int,
    after_deduplication: int,
    deduped_pairs: list[dict[str, Any]],
    top_n: int = 5,
    preview_max_chars: int = 80,
) -> dict[str, Any]:
    """Pure summary fields from pipeline outputs (no I/O)."""
    earliest: datetime | None = None
    latest: datetime | None = None
    if trace_timestamps_utc:
        earliest = min(trace_timestamps_utc)
        latest = max(trace_timestamps_utc)

    sorted_pairs = sorted(
        deduped_pairs,
        key=lambda p: len(p.get("prompt", "") if isinstance(p.get("prompt"), str) else ""),
        reverse=True,
    )
    top_longest: list[tuple[int, str]] = []
    for pair in sorted_pairs[:top_n]:
        raw = pair.get("prompt")
        prompt = raw if isinstance(raw, str) else ""
        top_longest.append((len(prompt), format_prompt_preview(prompt, preview_max_chars)))

    return {
        "runs_found": runs_found,
        "traces_loaded": traces_loaded,
        "date_range_earliest": earliest,
        "date_range_latest": latest,
        "has_date_range": earliest is not None and latest is not None,
        "pairs_extracted": pairs_extracted,
        "after_prompt_filter": after_prompt_filter,
        "after_deduplication": after_deduplication,
        "top_longest": top_longest,
        "top_n": top_n,
    }


def format_summary_report(stats: dict[str, Any]) -> str:
    """Human-readable multi-line report."""
    lines: list[str] = ["tap summary", ""]

    lines.append(f"Runs found: {stats['runs_found']}")
    lines.append(f"Traces loaded: {stats['traces_loaded']}")

    if stats.get("has_date_range") and stats.get("date_range_earliest") and stats.get("date_range_latest"):
        lo = _ts_to_z(stats["date_range_earliest"])
        hi = _ts_to_z(stats["date_range_latest"])
        lines.append(f"Trace date range: {lo} → {hi}")
    else:
        lines.append(
            "Trace date range: (no traces with a valid first-event timestamp "
            "for this selection)"
        )

    lines.append("")
    lines.append(f"Pairs extracted: {stats['pairs_extracted']}")
    lines.append(f"After prompt filtering: {stats['after_prompt_filter']}")
    lines.append(f"After deduplication: {stats['after_deduplication']}")
    lines.append("")

    top_n = stats.get("top_n", 5)
    lines.append(f"Top {top_n} longest prompts:")
    if not stats.get("top_longest"):
        lines.append("(no prompts remain after filtering and deduplication)")
    else:
        for i, (length, preview) in enumerate(stats["top_longest"], start=1):
            lines.append(f"{i}. {length} chars  {preview}")

    return "\n".join(lines)
