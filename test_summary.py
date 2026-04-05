"""Tests for ``tap summary`` stats and report formatting."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

from click.testing import CliRunner

from tap.cli import cli
from tap.morph_collect import MorphCollectOutcome
from tap.summary import compute_summary_stats, format_prompt_preview, format_summary_report


def test_format_prompt_preview_collapses_newlines() -> None:
    assert format_prompt_preview("a\nb\nc") == "a b c"
    assert format_prompt_preview("  x  \n  y  ") == "x y"


def test_format_prompt_preview_truncation() -> None:
    long = "x" * 100
    out = format_prompt_preview(long, max_len=80)
    assert out.endswith("...")
    assert len(out) == 83


def test_compute_summary_stats_empty_timestamps_no_range() -> None:
    stats = compute_summary_stats(
        runs_found=0,
        traces_loaded=0,
        trace_timestamps_utc=[],
        pairs_extracted=0,
        after_prompt_filter=0,
        after_deduplication=0,
        deduped_pairs=[],
        top_n=5,
    )
    assert stats["has_date_range"] is False
    assert stats["date_range_earliest"] is None
    assert stats["top_longest"] == []


def test_compute_summary_stats_date_range() -> None:
    t1 = datetime(2026, 3, 28, 9, 12, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 4, 4, 22, 51, 19, tzinfo=timezone.utc)
    stats = compute_summary_stats(
        runs_found=10,
        traces_loaded=2,
        trace_timestamps_utc=[t2, t1],
        pairs_extracted=5,
        after_prompt_filter=4,
        after_deduplication=3,
        deduped_pairs=[{"prompt": "z"}, {"prompt": "yy"}, {"prompt": "xxx"}],
        top_n=5,
    )
    assert stats["date_range_earliest"] == t1
    assert stats["date_range_latest"] == t2
    assert stats["has_date_range"] is True
    assert stats["pairs_extracted"] == 5
    assert stats["after_prompt_filter"] == 4
    assert stats["after_deduplication"] == 3


def test_compute_summary_stats_top_longest_by_length() -> None:
    stats = compute_summary_stats(
        runs_found=1,
        traces_loaded=1,
        trace_timestamps_utc=[datetime.now(timezone.utc)],
        pairs_extracted=3,
        after_prompt_filter=3,
        after_deduplication=3,
        deduped_pairs=[
            {"prompt": "short"},
            {"prompt": "medium length here"},
            {"prompt": "x" * 50},
        ],
        top_n=2,
        preview_max_chars=80,
    )
    assert len(stats["top_longest"]) == 2
    lengths = [x[0] for x in stats["top_longest"]]
    assert lengths == [50, 18]


def test_format_summary_report_includes_counts_and_range() -> None:
    t1 = datetime(2026, 3, 28, 9, 12, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 4, 4, 22, 51, 19, tzinfo=timezone.utc)
    stats = compute_summary_stats(
        runs_found=214,
        traces_loaded=198,
        trace_timestamps_utc=[t1, t2],
        pairs_extracted=342,
        after_prompt_filter=181,
        after_deduplication=146,
        deduped_pairs=[{"prompt": "Refactor the auth module to support refresh token rotation and things"}],
        top_n=5,
    )
    text = format_summary_report(stats)
    assert "Runs found: 214" in text
    assert "Traces loaded: 198" in text
    assert "2026-03-28T09:12:01Z" in text
    assert "2026-04-04T22:51:19Z" in text
    assert "Pairs extracted: 342" in text
    assert "After prompt filtering: 181" in text
    assert "After deduplication: 146" in text
    assert "Top 5 longest prompts:" in text
    assert "chars" in text
    assert "Refactor the auth module" in text


def test_format_summary_report_no_prompts_remain() -> None:
    stats = compute_summary_stats(
        runs_found=1,
        traces_loaded=1,
        trace_timestamps_utc=[datetime.now(timezone.utc)],
        pairs_extracted=10,
        after_prompt_filter=0,
        after_deduplication=0,
        deduped_pairs=[],
        top_n=5,
    )
    text = format_summary_report(stats)
    assert "After prompt filtering: 0" in text
    assert "no prompts remain after filtering" in text


def test_format_summary_report_no_valid_timestamps_message() -> None:
    stats = compute_summary_stats(
        runs_found=5,
        traces_loaded=3,
        trace_timestamps_utc=[],
        pairs_extracted=1,
        after_prompt_filter=1,
        after_deduplication=1,
        deduped_pairs=[{"prompt": "hello"}],
        top_n=5,
    )
    text = format_summary_report(stats)
    assert "no traces with a valid first-event timestamp" in text.lower()


def test_summary_cli_invalid_since_exits() -> None:
    with patch("tap.cli.ensure_morph_on_path", return_value=True):
        r = CliRunner().invoke(cli, ["summary", "--since", "not-a-time"])
    assert r.exit_code == 1
    assert "invalid --since" in r.output


def test_summary_cli_no_runs_message() -> None:
    with patch("tap.cli.ensure_morph_on_path", return_value=True), patch(
        "tap.cli.collect_morph_traces_and_pairs",
        return_value=MorphCollectOutcome(
            run_hashes=[],
            runs_with_trace=0,
            traces_loaded=0,
            traces_after_date_filter=0,
            skipped_runs=0,
            skipped_traces=0,
            trace_timestamps_utc=[],
            pairs_before_filter=[],
        ),
    ):
        r = CliRunner().invoke(cli, ["summary"])
    assert r.exit_code == 0
    assert "No runs found" in r.output


def test_summary_cli_prints_report_when_loaded() -> None:
    outcome = MorphCollectOutcome(
        run_hashes=["r1"],
        runs_with_trace=1,
        traces_loaded=1,
        traces_after_date_filter=1,
        skipped_runs=0,
        skipped_traces=0,
        trace_timestamps_utc=[datetime(2026, 1, 1, tzinfo=timezone.utc)],
        pairs_before_filter=[{"prompt": "hello world example", "response": "ok"}],
    )
    with patch("tap.cli.ensure_morph_on_path", return_value=True), patch(
        "tap.cli.collect_morph_traces_and_pairs",
        return_value=outcome,
    ):
        r = CliRunner().invoke(
            cli,
            ["summary", "--min-length", "0", "--skip-patterns", ""],
        )
    assert r.exit_code == 0
    assert "Traces loaded: 1" in r.output
    assert "Pairs extracted: 1" in r.output
    assert "Top 5 longest prompts:" in r.output


def test_summary_help() -> None:
    r = CliRunner().invoke(cli, ["summary", "--help"])
    assert r.exit_code == 0
    assert "--since" in r.output
    assert "--top" in r.output
    assert "--provider" not in r.output
