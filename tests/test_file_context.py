"""Tests for file context extraction, formatting, and truncation."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from tap.cli import cli
from tap.extract import extract_pairs
from tap.file_context import (
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_MAX_FILE_CHARS,
    enrich_pairs_with_file_context,
    extract_file_context,
    extract_file_paths_from_text,
    format_prompt_with_context,
    read_files_from_workspace,
    truncate_content,
)
from tap.morph_adapter import CollectResult
from tap.promptfoo import generate_promptfoo_config, parse_provider


# ---------------------------------------------------------------------------
# extract_file_context (trace-event based, forward compatibility)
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
# extract_file_paths_from_text
# ---------------------------------------------------------------------------


def test_extract_paths_backtick_quoted() -> None:
    text = "Modified `tap/cli.py` and `tap/promptfoo.py` for the fix."
    paths = extract_file_paths_from_text(text)
    assert "tap/cli.py" in paths
    assert "tap/promptfoo.py" in paths


def test_extract_paths_backtick_without_slash() -> None:
    text = "Modified `README.md` and `test_tap.py`."
    paths = extract_file_paths_from_text(text)
    assert "README.md" in paths
    assert "test_tap.py" in paths


def test_extract_paths_bare_paths_require_slash() -> None:
    text = "Files: tap/cli.py, tap/extract.py, standalone.txt"
    paths = extract_file_paths_from_text(text)
    assert "tap/cli.py" in paths
    assert "tap/extract.py" in paths
    assert "standalone.txt" not in paths


def test_extract_paths_deduplicates() -> None:
    text = "Changed `tap/cli.py` and also `tap/cli.py` again."
    paths = extract_file_paths_from_text(text)
    assert paths.count("tap/cli.py") == 1


def test_extract_paths_skips_globs() -> None:
    text = "All `tap/*.py` and `test_*.py` files."
    paths = extract_file_paths_from_text(text)
    assert not any("*" in p for p in paths)


def test_extract_paths_skips_urls() -> None:
    text = "See `http://example.com/path.py` for details."
    paths = extract_file_paths_from_text(text)
    assert not any("http" in p for p in paths)


def test_extract_paths_skips_non_code_extensions() -> None:
    text = "Look at `image.png` and `font.woff` and `tap/cli.py`."
    paths = extract_file_paths_from_text(text)
    assert "tap/cli.py" in paths
    assert "image.png" not in paths
    assert "font.woff" not in paths


def test_extract_paths_empty_text() -> None:
    assert extract_file_paths_from_text("") == []
    assert extract_file_paths_from_text(None) == []


def test_extract_paths_realistic_response() -> None:
    text = (
        "Committed.\n\n"
        "- Commit: `c060217`\n"
        "- Message: `Fix typed provider parsing`\n"
        "- Included files: `README.md`, `tap/cli.py`, `tap/promptfoo.py`, "
        "`test_promptfoo_assertions.py`, `test_tap.py`\n"
    )
    paths = extract_file_paths_from_text(text)
    assert "tap/cli.py" in paths
    assert "tap/promptfoo.py" in paths
    assert "README.md" in paths
    assert "test_tap.py" in paths


def test_extract_paths_preserves_first_occurrence_order() -> None:
    text = "Changed `b.py`, `a.py`, `c.py`."
    paths = extract_file_paths_from_text(text)
    assert paths == ["b.py", "a.py", "c.py"]


# ---------------------------------------------------------------------------
# read_files_from_workspace
# ---------------------------------------------------------------------------


def test_read_files_basic(tmp_path) -> None:
    (tmp_path / "a.py").write_text("content_a")
    (tmp_path / "b.py").write_text("content_b")
    result = read_files_from_workspace(["a.py", "b.py"], str(tmp_path))
    assert len(result) == 2
    assert result[0] == {"path": "a.py", "content": "content_a"}
    assert result[1] == {"path": "b.py", "content": "content_b"}


def test_read_files_skips_missing(tmp_path) -> None:
    (tmp_path / "exists.py").write_text("ok")
    result = read_files_from_workspace(["exists.py", "missing.py"], str(tmp_path))
    assert len(result) == 1
    assert result[0]["path"] == "exists.py"


def test_read_files_respects_max_files(tmp_path) -> None:
    for i in range(10):
        (tmp_path / f"f{i}.py").write_text(f"content_{i}")
    paths = [f"f{i}.py" for i in range(10)]
    result = read_files_from_workspace(paths, str(tmp_path), max_files=3)
    assert len(result) == 3


def test_read_files_nested_paths(tmp_path) -> None:
    sub = tmp_path / "tap"
    sub.mkdir()
    (sub / "cli.py").write_text("cli code")
    result = read_files_from_workspace(["tap/cli.py"], str(tmp_path))
    assert len(result) == 1
    assert result[0]["content"] == "cli code"


def test_read_files_rejects_path_traversal(tmp_path) -> None:
    result = read_files_from_workspace(["../../etc/passwd"], str(tmp_path))
    assert result == []


def test_read_files_rejects_sibling_prefix_directory(tmp_path) -> None:
    """Regression: a sibling directory whose name starts with the workspace
    name must not be treated as inside the workspace.

    Previously ``read_files_from_workspace`` compared paths with
    ``str.startswith``, which would accept ``/tmp/ws-evil/f.py`` as
    "inside" ``/tmp/ws`` because the string prefix matched.
    """
    ws = tmp_path / "ws"
    ws.mkdir()
    evil = tmp_path / "ws-evil"
    evil.mkdir()
    (evil / "secret.py").write_text("pwned", encoding="utf-8")

    result = read_files_from_workspace(["../ws-evil/secret.py"], str(ws))
    assert result == []


def test_read_files_skips_directories(tmp_path) -> None:
    (tmp_path / "subdir").mkdir()
    result = read_files_from_workspace(["subdir"], str(tmp_path))
    assert result == []


# ---------------------------------------------------------------------------
# enrich_pairs_with_file_context
# ---------------------------------------------------------------------------


def test_enrich_pairs_reads_from_disk(tmp_path) -> None:
    (tmp_path / "tap").mkdir()
    (tmp_path / "tap" / "cli.py").write_text("def main(): pass")
    pairs = [
        {
            "prompt": "Fix the CLI",
            "response": "Modified `tap/cli.py` to fix the issue.",
            "timestamp": "t0",
            "trace_hash": "h1",
        }
    ]
    count = enrich_pairs_with_file_context(pairs, str(tmp_path))
    assert count == 1
    assert "file_context" in pairs[0]
    assert pairs[0]["file_context"][0]["path"] == "tap/cli.py"
    assert "def main(): pass" in pairs[0]["file_context"][0]["content"]


def test_enrich_pairs_skips_when_no_paths(tmp_path) -> None:
    pairs = [
        {
            "prompt": "Do something",
            "response": "Done, no files mentioned.",
            "timestamp": "t0",
            "trace_hash": "h1",
        }
    ]
    count = enrich_pairs_with_file_context(pairs, str(tmp_path))
    assert count == 0
    assert "file_context" not in pairs[0]


def test_enrich_pairs_preserves_existing_file_context() -> None:
    pairs = [
        {
            "prompt": "Fix it",
            "response": "Done.",
            "timestamp": "t0",
            "trace_hash": "h1",
            "file_context": [{"path": "already.py", "content": "existing"}],
        }
    ]
    count = enrich_pairs_with_file_context(pairs, "/nonexistent")
    assert count == 1
    assert pairs[0]["file_context"][0]["path"] == "already.py"


def test_enrich_pairs_no_workspace_returns_zero() -> None:
    pairs = [
        {
            "prompt": "Fix",
            "response": "Modified `tap/cli.py`.",
            "timestamp": "t0",
            "trace_hash": "h1",
        }
    ]
    count = enrich_pairs_with_file_context(pairs, None)
    assert count == 0


def test_enrich_pairs_extracts_from_both_prompt_and_response(tmp_path) -> None:
    (tmp_path / "a.py").write_text("aaa")
    (tmp_path / "b.py").write_text("bbb")
    pairs = [
        {
            "prompt": "Fix the bug in `a.py`",
            "response": "Also updated `b.py`.",
            "timestamp": "t0",
            "trace_hash": "h1",
        }
    ]
    count = enrich_pairs_with_file_context(pairs, str(tmp_path))
    assert count == 1
    ctx_paths = {fc["path"] for fc in pairs[0]["file_context"]}
    assert ctx_paths == {"a.py", "b.py"}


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


def test_extract_pairs_with_file_context_from_trace_events() -> None:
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
# End-to-end: enrichment fills context for traces without file_read events
# ---------------------------------------------------------------------------


def test_end_to_end_enrichment_from_response_text(tmp_path) -> None:
    (tmp_path / "tap").mkdir()
    (tmp_path / "tap" / "cli.py").write_text("import click\n\ndef main(): pass\n")
    (tmp_path / "tap" / "extract.py").write_text("def extract(): pass\n")

    trace = {
        "events": [
            {
                "seq": 0,
                "kind": "user",
                "ts": "2026-04-17T00:00:00Z",
                "payload": {"text": "Fix the CLI option parsing and add proper error handling."},
            },
            {
                "seq": 1,
                "kind": "assistant",
                "payload": {
                    "text": (
                        "Done. Modified `tap/cli.py` and `tap/extract.py` "
                        "to fix the option parsing."
                    )
                },
            },
        ],
    }
    pairs = extract_pairs(trace, "h1", include_file_context=True)
    assert len(pairs) == 1
    assert "file_context" not in pairs[0]

    count = enrich_pairs_with_file_context(pairs, str(tmp_path))
    assert count == 1
    assert "file_context" in pairs[0]
    ctx_paths = {fc["path"] for fc in pairs[0]["file_context"]}
    assert ctx_paths == {"tap/cli.py", "tap/extract.py"}
    assert "import click" in pairs[0]["file_context"][0]["content"]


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
    cr = CollectResult(
        run_hashes=["run1"], runs_with_trace=1, traces_loaded=1,
        traces_after_date_filter=1, skipped_runs=0, skipped_traces=0,
        trace_timestamps_utc=[],
        pairs=[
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
    with patch("tap.morph_adapter.MorphClient.ensure_available", return_value=True), patch(
        "tap.morph_adapter.MorphClient.collect_pairs", return_value=cr
    ):
        result = CliRunner().invoke(
            cli,
            [
                "extract",
                "--provider", "ollama:qwen3-coder:30b",
                "--output", str(out),
                "--min-length", "1",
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
    cr = CollectResult(
        run_hashes=["run1"], runs_with_trace=1, traces_loaded=1,
        traces_after_date_filter=1, skipped_runs=0, skipped_traces=0,
        trace_timestamps_utc=[],
        pairs=[
            {
                "prompt": "Fix the failing test in the auth module with proper error handling.",
                "response": "Applied fix with refresh_token approach.",
                "timestamp": "2026-04-05T00:03:28Z",
                "trace_hash": "h1",
            }
        ],
    )
    with patch("tap.morph_adapter.MorphClient.ensure_available", return_value=True), patch(
        "tap.morph_adapter.MorphClient.collect_pairs", return_value=cr
    ):
        result = CliRunner().invoke(
            cli,
            [
                "extract",
                "--provider", "ollama:qwen3-coder:30b",
                "--output", str(out),
                "--min-length", "1",
            ],
        )
    assert result.exit_code == 0
    doc = yaml.safe_load(out.read_text())
    prompt = doc["tests"][0]["vars"]["prompt"]
    assert prompt == "Fix the failing test in the auth module with proper error handling."
    assert "---" not in prompt


def test_extract_file_context_enriches_from_workspace(tmp_path) -> None:
    """End-to-end CLI test: --include-file-context reads files from disk."""
    out = tmp_path / "out.yaml"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    tap_dir = workspace / "tap"
    tap_dir.mkdir()
    (tap_dir / "cli.py").write_text("import click\n\ndef main(): pass\n")

    cr = CollectResult(
        run_hashes=["run1"], runs_with_trace=1, traces_loaded=1,
        traces_after_date_filter=1, skipped_runs=0, skipped_traces=0,
        trace_timestamps_utc=[],
        pairs=[
            {
                "prompt": "Fix the CLI option parsing and add tests for edge cases.",
                "response": "Modified `tap/cli.py` to fix the option parsing bug.",
                "timestamp": "2026-04-05T00:03:28Z",
                "trace_hash": "h1",
            }
        ],
    )
    with patch("tap.morph_adapter.MorphClient.ensure_available", return_value=True), patch(
        "tap.morph_adapter.MorphClient.collect_pairs", return_value=cr
    ):
        result = CliRunner().invoke(
            cli,
            [
                "--workspace", str(workspace),
                "extract",
                "--provider", "ollama:qwen3-coder:30b",
                "--output", str(out),
                "--min-length", "1",
                "--include-file-context",
            ],
        )
    assert result.exit_code == 0
    doc = yaml.safe_load(out.read_text())
    prompt = doc["tests"][0]["vars"]["prompt"]
    assert "--- tap/cli.py ---" in prompt
    assert "import click" in prompt
