"""Fetch Morph runs/traces and extract prompt/response pairs — backward-compat shim.

The real implementation now lives in :class:`~tap.morph_adapter.MorphClient`.
This module re-exports ``MorphCollectOutcome`` and the legacy entry point
so existing tests and imports continue to work.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from tap.morph_adapter import CollectResult, MorphClient


@dataclass(frozen=True)
class MorphCollectOutcome:
    """Legacy result type — wraps :class:`CollectResult` for backward compat."""

    run_hashes: list[str]
    runs_with_trace: int
    traces_loaded: int
    traces_after_date_filter: int
    skipped_runs: int
    skipped_traces: int
    trace_timestamps_utc: list[datetime]
    pairs_before_filter: list[dict[str, Any]]

    @classmethod
    def from_collect_result(cls, cr: CollectResult) -> "MorphCollectOutcome":
        return cls(
            run_hashes=cr.run_hashes,
            runs_with_trace=cr.runs_with_trace,
            traces_loaded=cr.traces_loaded,
            traces_after_date_filter=cr.traces_after_date_filter,
            skipped_runs=cr.skipped_runs,
            skipped_traces=cr.skipped_traces,
            trace_timestamps_utc=cr.trace_timestamps_utc,
            pairs_before_filter=cr.pairs,
        )


def collect_morph_traces_and_pairs(
    since_dt: datetime | None,
    until_dt: datetime | None,
    *,
    include_file_context: bool = False,
    include_edits: bool = False,
    max_context_files: int = 5,
    replay_mode: str = "oneshot",
) -> MorphCollectOutcome | None:
    """Legacy entry point — delegates to :meth:`MorphClient.collect_pairs`."""
    from tap.morph import get_morph_workspace

    client = MorphClient(workspace=get_morph_workspace())
    result = client.collect_pairs(
        since_dt,
        until_dt,
        include_file_context=include_file_context,
        include_edits=include_edits,
        max_context_files=max_context_files,
        replay_mode=replay_mode,
    )
    if result is None:
        return None
    return MorphCollectOutcome.from_collect_result(result)
