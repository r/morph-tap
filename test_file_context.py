"""Tests for file context extraction, formatting, and truncation."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from tap.cli import cli
from tap.extract import extract_pairs
from tap.file_context import (
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_MAX_FILE_CHARS,
    extract_file_context,
    format_prompt_with_context,
    truncate_content,
)
from tap.morph_collect import MorphCollectOutcome
from tap.promptfoo import generate_promptfoo_config, parse_provider


# ---------------------------------------------------------------------------
# extract_file_context
# ---------------------------------------------------------------------------


def test_extract_file_context_basic() -> None:
    events = [
        {"seq": 0, "kind": "file_read", "payload": {"path": "src/a.py", "content": "a = 1"}},
        {"seq": 1, "kind": "prompt", "payload": {"text": "Fix it"}},
        {"seq": 2, "kind": "response", "payload": {"text": "Done"}},
    ]
    ctx = extract_file_context(events, turn_end=3)
    assert len(ctx) == 1
    assert ctx[0] == {"path": "src/a.py", "content": "a = 1"}


def test_extract_file_context_deduplicates_by_path_keeps_last() -> None:
    events = [
        {"seq": 0, "kind": "file_read", "payload": {"path": "a.py", "content": "v1"}},
        {"seq": 1, "kind": "file_read", "payload": {"path": "a.py", "content": "v2"}},
        {"seq": 2, "kind": "prompt", "payload": {"text": "Fix"}},
        {"seq": 3, "kind": "response", "payload": {"text": "Done"}},
    ]
    ctx = extract_file_context(events, turn_end=4)
    assert len(ctx) == 1
    assert ctx[0]["content"] == "v2"


def test_extract_file_context_respects_max_files() -> None:
    events = [
        {"seq": i, "kind": "file_read", "payload": {"path": f"f{i}.py", "content": f"c{i}"}}
        for i in range(10)
    ]
    ctx = extract_file_context(events, turn_end=10, max_files=3)
    assert len(ctx) == 3
    assert ctx[0]["path"] == "f9.py"
    assert ctx[2]["path"] == "f7.py"


def test_extract_file_context_returns_reverse_chronological() -> None:
    events = [
        {"seq": 0, "kind": "file_read", "payload": {"path": "first.py", "content": "1"}},
        {"seq": 1, "kind": "file_read", "payload": {"path": "second.py", "content": "2"}},
        {"seq": 2, "kind": "file_read", "payload": {"path": "third.py", "content": "3"}},
    ]
    ctx = extract_file_context(events, turn_end=3)
    assert [c["path"] for c in ctx] == ["third.py", "second.py", "first.py"]


def test_extract_file_context_ignores_edits_by_default() -> None:
    events = [
        {"seq": 0, "kind": "file_read", "payload": {"path": "a.py", "content": "read"}},
        {"seq": 1, "kind": "file_edit", "payload": {"path": "b.py", "content": "edit"}},
    ]
    ctx = extract_file_context(events, turn_end=2)
    assert len(ctx) == 1
    assert ctx[0]["path"] == "a.py"


def test_extract_file_context_includes_edits_when_enabled() -> None:
    events = [
        {"seq": 0, "kind": "file_read", "payload": {"path": "a.py", "content": "read"}},
        {"seq": 1, "kind": "file_edit", "payload": {"path": "b.py", "content": "edit"}},
    ]
    ctx = extract_file_context(events, turn_end=2, include_edits=True)
    assert len(ctx) == 2
    paths = {c["path"] for c in ctx}
    assert paths == {"a.py", "b.py"}


def test_extract_file_context_empty_when_no_file_events() -> None:
    events = [
        {"seq": 0, "kind": "prompt", "payload": {"text": "Fix"}},
        {"seq": 1, "kind": "response", "payload": {"text": "Done"}},
    ]
    assert extract_file_context(events, turn_end=2) == []


def test_extract_file_context_skips_events_after_turn_end() -> None:
    events = [
        {"seq": 0, "kind": "file_read", "payload": {"path": "a.py", "content": "before"}},
        {"seq": 1, "kind": "prompt", "payload": {"text": "Fix"}},
        {"seq": 2, "kind": "file_read", "payload": {"path": "b.py", "content": "after"}},
    ]
    ctx = extract_file_context(events, turn_end=2)
    assert len(ctx) == 1
    assert ctx[0]["path"] == "a.py"


def test_extract_file_context_skips_missing_path() -> None:
    events = [
        {"seq": 0, "kind": "file_read", "payload": {"content": "no path"}},
    ]
    assert extract_file_context(events, turn_end=1) == []


def test_extract_file_context_skips_missing_content() -> None:
    events = [
        {"seq": 0, "kind": "file_read", "payload": {"path": "a.py"}},
    ]
    assert extract_file_context(events, turn_end=1) == []


def test_extract_file_context_uses_text_field_fallback() -> None:
    events = [
        {"seq": 0, "kind": "file_read", "payload": {"path": "a.py", "text": "via text"}},
    ]
    ctx = extract_file_context(events, turn_end=1)
    assert len(ctx) == 1
    assert ctx[0]["content"] == "via text"


def test_extract_file_context_prefers_content_over_text() -> None:
    events = [
        {
            "seq": 0,
            "kind": "file_read",
            "payload": {"path": "a.py", "content": "via content", "text": "via text"},
        },
    ]
    ctx = extract_file_context(events, turn_end=1)
    assert ctx[0]["content"] == "via content"


# ---------------------------------------------------------------------------
# truncate_content
# ---------------------------------------------------------------------------


def test_truncate_content_short_unchanged() -> None:
    assert truncate_content("hello", max_chars=100) == "hello"


def test_truncate_content_exact_boundary() -> None:
    text = "x" * 100
    assert truncate_content(text, max_chars=100) == text


def test_truncate_content_over_limit() -> None:
    text = "x" * 200
    result = truncate_content(text, max_chars=100)
    assert result.startswith("x" * 100)
    assert result.endswith("... (truncated)")
    assert len(result) < 200


def test_truncate_content_default_limit() -> None:
    short = "a" * 100
    assert truncate_content(short) == short
    long = "b" * (DEFAULT_MAX_FILE_CHARS + 1)
    result = truncate_content(long)
    assert "truncated" in result


# ---------------------------------------------------------------------------
# format_prompt_with_context
# ---------------------------------------------------------------------------


def test_format_prompt_empty_context_returns_original() -> None:
    assert format_prompt_with_context("Do the thing", []) == "Do the thing"


def test_format_prompt_with_single_file() -> None:
    ctx = [{"path": "cli.py", "content": "def main(): pass"}]
    result = format_prompt_with_context("Fix the CLI", ctx)
    assert result.startswith("Fix the CLI")
    assert "--- cli.py ---" in result
    assert "def main(): pass" in result
    assert "relevant code context" in result


def test_format_prompt_with_multiple_files() -> None:
    ctx = [
        {"path": "a.py", "content": "a = 1"},
        {"path": "b.py", "content": "b = 2"},
    ]
    result = format_prompt_with_context("Fix both", ctx)
    assert "--- a.py ---" in result
    assert "--- b.py ---" in result
    assert result.index("--- a.py ---") < result.index("--- b.py ---")


def test_format_prompt_truncates_large_files() -> None:
    large_content = "x" * 20_000
    ctx = [{"path": "big.py", "content": large_content}]
    result = format_prompt_with_context("Fix it", ctx, max_file_chars=500)
    assert "truncated" in result
    assert len(result) < 20_000


def test_format_prompt_respects_context_budget() -> None:
    ctx = [
        {"path": f"f{i}.py", "content": "y" * 5000}
        for i in range(20)
    ]
    result = format_prompt_with_context("Fix all", ctx, max_context_chars=10_000)
    assert "context budget exceeded" in result or len(result) <= 11_000


def test_format_prompt_structure_matches_example() -> None:
    ctx = [
        {"path": "pocket_tasks/cli.py", "content": "# cli code"},
        {"path": "pocket_tasks/storage.py", "content": "# storage code"},
    ]
    result = format_prompt_with_context(
        "Fix the regression in the list command.", ctx
    )
    assert result.startswith("Fix the regression in the list command.")
    assert "Here is the relevant code context:" in result
    assert "--- pocket_tasks/cli.py ---" in result
    assert "--- pocket_tasks/storage.py ---" in result


# ---------------------------------------------------------------------------
# extract_pairs integration with file context
# ---------------------------------------------------------------------------


def test_extract_pairs_without_file_context_unchanged() -> None:
    trace = {
        "events": [
            {"seq": 0, "kind": "file_read", "payload": {"path": "a.py", "content": "x"}},
            {"seq": 1, "kind": "prompt", "ts": "t0", "payload": {"text": "Fix it"}},
            {"seq": 2, "kind": "response", "payload": {"text": "Done"}},
        ],
    }
    pairs = extract_pairs(trace, "h1")
    assert len(pairs) == 1
    assert "file_context" not in pairs[0]


def test_extract_pairs_with_file_context_enabled() -> None:
    trace = {
        "events": [
            {"seq": 0, "kind": "file_read", "payload": {"path": "a.py", "content": "code"}},
            {"seq": 1, "kind": "prompt", "ts": "t0", "payload": {"text": "Fix it"}},
            {"seq": 2, "kind": "file_read", "payload": {"path": "b.py", "content": "more"}},
            {"seq": 3, "kind": "response", "payload": {"text": "Done"}},
        ],
    }
    pairs = extract_pairs(trace, "h1", include_file_context=True)
    assert len(pairs) == 1
    assert "file_context" in pairs[0]
    paths = {fc["path"] for fc in pairs[0]["file_context"]}
    assert paths == {"a.py", "b.py"}


def test_extract_pairs_file_context_multi_turn() -> None:
    trace = {
        "events": [
            {"seq": 0, "kind": "file_read", "payload": {"path": "a.py", "content": "v1"}},
            {"seq": 1, "kind": "user", "ts": "t0", "payload": {"text": "First task"}},
            {"seq": 2, "kind": "assistant", "payload": {"text": "Done first"}},
            {"seq": 3, "kind": "file_read", "payload": {"path": "b.py", "content": "v2"}},
            {"seq": 4, "kind": "user", "ts": "t1", "payload": {"text": "Second task"}},
            {"seq": 5, "kind": "assistant", "payload": {"text": "Done second"}},
        ],
    }
    pairs = extract_pairs(trace, "h", include_file_context=True)
    assert len(pairs) == 2
    # Turn 1 ends at index 4 (next user event), so it sees both a.py (seq 0) and b.py (seq 3).
    # Reverse-chronological: b.py first, a.py second.
    ctx1_paths = [fc["path"] for fc in pairs[0]["file_context"]]
    assert ctx1_paths == ["b.py", "a.py"]
    # Turn 2 ends at index 6 (end of trace), so it sees both files as well.
    ctx2_paths = {fc["path"] for fc in pairs[1]["file_context"]}
    assert ctx2_paths == {"a.py", "b.py"}


def test_extract_pairs_no_file_context_key_when_empty() -> None:
    trace = {
        "events": [
            {"seq": 0, "kind": "prompt", "ts": "t0", "payload": {"text": "Fix it"}},
            {"seq": 1, "kind": "response", "payload": {"text": "Done"}},
        ],
    }
    pairs = extract_pairs(trace, "h1", include_file_context=True)
    assert len(pairs) == 1
    assert "file_context" not in pairs[0]


# ---------------------------------------------------------------------------
# promptfoo config with file context
# ---------------------------------------------------------------------------


def test_promptfoo_config_includes_file_context_in_prompt() -> None:
    pairs = [
        {
            "prompt": "Fix the regression",
            "response": "Here is the fix with proper code_review handling",
            "timestamp": "2026-04-05T00:00:00Z",
            "trace_hash": "h1",
            "file_context": [
                {"path": "cli.py", "content": "def main(): pass"},
            ],
        },
    ]
    y = generate_promptfoo_config(pairs, [parse_provider("m=http://127.0.0.1:9/v1")])
    doc = yaml.safe_load(y)
    prompt = doc["tests"][0]["vars"]["prompt"]
    assert "Fix the regression" in prompt
    assert "--- cli.py ---" in prompt
    assert "def main(): pass" in prompt


def test_promptfoo_config_without_file_context_unchanged() -> None:
    pairs = [
        {
            "prompt": "Fix the regression",
            "response": "Done",
            "timestamp": "2026-04-05T00:00:00Z",
            "trace_hash": "h1",
        },
    ]
    y = generate_promptfoo_config(pairs, [parse_provider("m=http://127.0.0.1:9/v1")])
    doc = yaml.safe_load(y)
    assert doc["tests"][0]["vars"]["prompt"] == "Fix the regression"


# ---------------------------------------------------------------------------
# CLI integration
# ---------------------------------------------------------------------------


def test_extract_help_includes_file_context_flags() -> None:
    result = CliRunner().invoke(cli, ["extract", "--help"])
    assert result.exit_code == 0
    assert "--include-file-context" in result.output
    assert "--include-edits" in result.output
    assert "--max-context-files" in result.output


def test_extract_with_include_file_context_flag(tmp_path) -> None:
    out = tmp_path / "out.yaml"
    outcome = MorphCollectOutcome(
        run_hashes=["run1"],
        runs_with_trace=1,
        traces_loaded=1,
        traces_after_date_filter=1,
        skipped_runs=0,
        skipped_traces=0,
        trace_timestamps_utc=[],
        pairs_before_filter=[
            {
                "prompt": "Fix the regression in the list command with proper test coverage.",
                "response": "Here's the fix with refresh_token handling and tests.",
                "timestamp": "2026-04-05T00:03:28Z",
                "trace_hash": "h1",
                "file_context": [
                    {"path": "cli.py", "content": "def main(): pass"},
                ],
            }
        ],
    )
    with patch("tap.cli.ensure_morph_on_path", return_value=True), patch(
        "tap.cli.collect_morph_traces_and_pairs", return_value=outcome
    ):
        result = CliRunner().invoke(
            cli,
            [
                "extract",
                "--provider",
                "ollama:qwen3-coder:30b",
                "--output",
                str(out),
                "--min-length",
                "1",
                "--include-file-context",
            ],
        )
    assert result.exit_code == 0
    doc = yaml.safe_load(out.read_text())
    prompt = doc["tests"][0]["vars"]["prompt"]
    assert "--- cli.py ---" in prompt
    assert "def main(): pass" in prompt


def test_extract_without_flag_preserves_original_behavior(tmp_path) -> None:
    out = tmp_path / "out.yaml"
    outcome = MorphCollectOutcome(
        run_hashes=["run1"],
        runs_with_trace=1,
        traces_loaded=1,
        traces_after_date_filter=1,
        skipped_runs=0,
        skipped_traces=0,
        trace_timestamps_utc=[],
        pairs_before_filter=[
            {
                "prompt": "Fix the failing test in the auth module with proper error handling.",
                "response": "Applied fix with refresh_token approach.",
                "timestamp": "2026-04-05T00:03:28Z",
                "trace_hash": "h1",
            }
        ],
    )
    with patch("tap.cli.ensure_morph_on_path", return_value=True), patch(
        "tap.cli.collect_morph_traces_and_pairs", return_value=outcome
    ):
        result = CliRunner().invoke(
            cli,
            [
                "extract",
                "--provider",
                "ollama:qwen3-coder:30b",
                "--output",
                str(out),
                "--min-length",
                "1",
            ],
        )
    assert result.exit_code == 0
    doc = yaml.safe_load(out.read_text())
    prompt = doc["tests"][0]["vars"]["prompt"]
    assert prompt == "Fix the failing test in the auth module with proper error handling."
    assert "---" not in prompt
