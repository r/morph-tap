"""Fetch Morph runs/traces and extract prompt/response pairs (shared pipeline)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

import click

from tap.extract import extract_pairs
from tap.morph import morph_list_runs, morph_run_show_json, morph_show_trace
from tap.time_window import is_within_range, parse_trace_first_event_ts
from tap.utils import safe_json_loads, short_hash

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MorphCollectOutcome:
    run_hashes: list[str]
    runs_with_trace: int
    traces_loaded: int
    """Traces from which pairs were extracted (passed date filter when active)."""
    traces_after_date_filter: int
    skipped_runs: int
    skipped_traces: int
    """First-event timestamps (UTC) for date-range reporting (see module doc)."""
    trace_timestamps_utc: list[datetime]
    pairs_before_filter: list[dict]


def collect_morph_traces_and_pairs(
    since_dt: datetime | None,
    until_dt: datetime | None,
    *,
    include_file_context: bool = False,
    include_edits: bool = False,
    max_context_files: int = 5,
    replay_mode: str = "oneshot",
) -> MorphCollectOutcome | None:
    """
    List runs, load traces, apply trace-level date filtering, extract pairs.

    ``trace_timestamps_utc`` collects first-event times for traces that count
    toward the summary date range: loaded JSON, valid first ``ts``, and when
    ``--since``/``--until`` are set, only traces inside that window.
    """
    date_filter_active = since_dt is not None or until_dt is not None

    list_out = morph_list_runs()
    if list_out is None:
        return None

    run_hashes = [line.strip() for line in list_out.splitlines() if line.strip()]
    logger.info("event=runs_found count=%d", len(run_hashes))

    runs_with_trace = 0
    traces_loaded = 0
    traces_after_date_filter = 0
    skipped_runs = 0
    skipped_traces = 0
    trace_timestamps_utc: list[datetime] = []
    all_pairs: list[dict] = []

    for run_hash in run_hashes:
        logger.info("event=run_processing run=%s", short_hash(run_hash))
        logger.debug("event=run_processing run_hash=%s", run_hash)

        show_out = morph_run_show_json(run_hash)
        if show_out is None:
            logger.warning(
                "event=run_skipped run=%s reason=morph_run_show_failed",
                short_hash(run_hash),
            )
            logger.debug(
                "event=run_skipped run_hash=%s reason=morph_run_show_failed",
                run_hash,
            )
            skipped_runs += 1
            continue

        run_obj = safe_json_loads(show_out)
        if run_obj is None:
            logger.warning(
                "event=run_skipped run=%s reason=invalid_run_json",
                short_hash(run_hash),
            )
            logger.debug("event=run_skipped run_hash=%s reason=invalid_run_json", run_hash)
            skipped_runs += 1
            continue

        trace_hash = run_obj.get("trace")
        if not trace_hash or not isinstance(trace_hash, str):
            click.echo(
                f"Warning: run {short_hash(run_hash)} has no string `trace` field; skipping.",
                err=True,
            )
            logger.warning(
                "event=run_skipped run=%s reason=no_trace_field",
                short_hash(run_hash),
            )
            logger.debug("event=run_skipped run_hash=%s reason=no_trace_field", run_hash)
            skipped_runs += 1
            continue

        runs_with_trace += 1

        trace_out = morph_show_trace(trace_hash)
        if trace_out is None:
            logger.warning(
                "event=trace_skipped trace=%s reason=morph_show_failed",
                short_hash(trace_hash),
            )
            logger.debug(
                "event=trace_skipped trace_hash=%s reason=morph_show_failed",
                trace_hash,
            )
            skipped_traces += 1
            continue

        trace_obj = safe_json_loads(trace_out)
        if trace_obj is None:
            logger.warning(
                "event=trace_skipped trace=%s reason=invalid_trace_json",
                short_hash(trace_hash),
            )
            logger.debug(
                "event=trace_skipped trace_hash=%s reason=invalid_trace_json",
                trace_hash,
            )
            skipped_traces += 1
            continue

        traces_loaded += 1
        logger.info("event=trace_fetched trace=%s", short_hash(trace_hash))
        logger.debug("event=trace_fetched trace_hash=%s", trace_hash)

        first_ts: datetime | None = None
        if date_filter_active:
            first_ts = parse_trace_first_event_ts(trace_obj)
            if first_ts is None:
                click.echo(
                    f"Warning: trace {short_hash(trace_hash)} has no valid "
                    "first-event timestamp; skipping (date filter).",
                    err=True,
                )
                logger.warning(
                    "event=trace_skipped trace=%s reason=no_valid_first_event_ts",
                    short_hash(trace_hash),
                )
                logger.debug(
                    "event=trace_skipped trace_hash=%s reason=no_valid_first_event_ts",
                    trace_hash,
                )
                skipped_traces += 1
                continue
            if not is_within_range(first_ts, since_dt, until_dt):
                logger.debug(
                    "event=trace_skipped_date trace=%s ts=%s",
                    short_hash(trace_hash),
                    first_ts.isoformat(),
                )
                skipped_traces += 1
                continue
            trace_timestamps_utc.append(first_ts)
        else:
            first_ts = parse_trace_first_event_ts(trace_obj)
            if first_ts is not None:
                trace_timestamps_utc.append(first_ts)
            elif logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "event=trace_no_first_event_ts trace=%s (pairs still extracted)",
                    short_hash(trace_hash),
                )

        traces_after_date_filter += 1
        trace_pairs = extract_pairs(
            trace_obj,
            trace_hash,
            include_file_context=include_file_context,
            include_edits=include_edits,
            max_context_files=max_context_files,
            replay_mode=replay_mode,
        )
        all_pairs.extend(trace_pairs)
        logger.info(
            "event=pairs_extracted trace=%s count=%d",
            short_hash(trace_hash),
            len(trace_pairs),
        )
        logger.debug(
            "event=pairs_extracted trace_hash=%s count=%d",
            trace_hash,
            len(trace_pairs),
        )

    logger.info("event=traces_loaded count=%d", traces_loaded)
    logger.info("event=pairs_extracted_total count=%d", len(all_pairs))

    return MorphCollectOutcome(
        run_hashes=run_hashes,
        runs_with_trace=runs_with_trace,
        traces_loaded=traces_loaded,
        traces_after_date_filter=traces_after_date_filter,
        skipped_runs=skipped_runs,
        skipped_traces=skipped_traces,
        trace_timestamps_utc=trace_timestamps_utc,
        pairs_before_filter=all_pairs,
    )
