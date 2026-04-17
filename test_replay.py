"""Tests for agentic replay mode: context extraction, formatting, and integration."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from tap.cli import cli
from tap.extract import extract_pairs
from tap.morph_collect import MorphCollectOutcome
from tap.promptfoo import generate_promptfoo_config, parse_provider
from tap.replay import (
    AGENTIC_PREFIX,
    extract_agentic_context,
    format_agentic_prompt,
)


# ---------------------------------------------------------------------------
# Fixtures: synthetic traces
# ---------------------------------------------------------------------------

def _agentic_trace() -> dict:
    """Multi-turn trace with file_read, tool_call, error, and assistant events."""
    return {
        "type": "trace",
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": "First task"}},
            {"seq": 1, "kind": "assistant", "payload": {"text": "Reading the code..."}},
            {"seq": 2, "kind": "file_read", "payload": {"path": "src/main.py", "content": "def main(): pass"}},
            {"seq": 3, "kind": "tool_call", "payload": {"name": "bash", "arguments": {"cmd": "pytest"}}},
            {"seq": 4, "kind": "tool_result", "payload": {"name": "bash", "output": "3 passed, 1 failed"}},
            {"seq": 5, "kind": "error", "payload": {"text": "SyntaxError: unexpected EOF"}},
            {"seq": 6, "kind": "assistant", "payload": {"text": "Found the issue, fixing now"}},
            {"seq": 7, "kind": "assistant", "payload": {"text": "Here is the fix:\n```python\ndef main():\n    return 0\n```"}},
            {"seq": 8, "kind": "user", "ts": "t1", "payload": {"text": "Now add tests"}},
            {"seq": 9, "kind": "file_read", "payload": {"path": "tests/test_main.py", "content": "# empty"}},
            {"seq": 10, "kind": "assistant", "payload": {"text": "Added comprehensive tests"}},
        ],
    }


def _simple_trace() -> dict:
    """Single-turn trace with no tool/file events."""
    return {
        "type": "trace",
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": "Explain recursion"}},
            {"seq": 1, "kind": "assistant", "payload": {"text": "Recursion is..."}},
        ],
    }


# ---------------------------------------------------------------------------
# extract_agentic_context
# ---------------------------------------------------------------------------


class TestExtractAgenticContext:

    def test_collects_file_reads_before_turn(self):
        events = [
            {"kind": "file_read", "payload": {"path": "a.py", "content": "code a"}},
            {"kind": "file_read", "payload": {"path": "b.py", "content": "code b"}},
            {"kind": "user", "payload": {"text": "Do something"}},
        ]
        ctx = extract_agentic_context(events, turn_start=2, prev_turn_start=None)
        assert len(ctx["file_reads"]) == 2
        assert ctx["file_reads"][0]["path"] == "a.py"
        assert ctx["file_reads"][1]["path"] == "b.py"

    def test_deduplicates_file_reads_by_path(self):
        events = [
            {"kind": "file_read", "payload": {"path": "a.py", "content": "v1"}},
            {"kind": "file_read", "payload": {"path": "a.py", "content": "v2"}},
            {"kind": "user", "payload": {"text": "task"}},
        ]
        ctx = extract_agentic_context(events, turn_start=2, prev_turn_start=None)
        assert len(ctx["file_reads"]) == 1
        assert ctx["file_reads"][0]["content"] == "v1"

    def test_collects_tool_outputs_in_window(self):
        events = [
            {"kind": "user", "payload": {"text": "first"}},
            {"kind": "tool_call", "payload": {"name": "bash", "arguments": "ls"}},
            {"kind": "tool_result", "payload": {"name": "bash", "output": "file.txt"}},
            {"kind": "user", "payload": {"text": "second"}},
        ]
        ctx = extract_agentic_context(events, turn_start=3, prev_turn_start=0)
        assert "tool_outputs" in ctx
        assert len(ctx["tool_outputs"]) == 2
        assert "bash" in ctx["tool_outputs"][0]

    def test_collects_prior_assistant_messages(self):
        events = [
            {"kind": "user", "payload": {"text": "first"}},
            {"kind": "assistant", "payload": {"text": "thinking..."}},
            {"kind": "assistant", "payload": {"text": "done with part 1"}},
            {"kind": "user", "payload": {"text": "second"}},
        ]
        ctx = extract_agentic_context(events, turn_start=3, prev_turn_start=0)
        assert "prior_assistant" in ctx
        assert len(ctx["prior_assistant"]) == 2
        assert ctx["prior_assistant"][0] == "thinking..."
        assert ctx["prior_assistant"][1] == "done with part 1"

    def test_limits_prior_assistant_turns(self):
        events = [
            {"kind": "user", "payload": {"text": "first"}},
            {"kind": "assistant", "payload": {"text": "msg1"}},
            {"kind": "assistant", "payload": {"text": "msg2"}},
            {"kind": "assistant", "payload": {"text": "msg3"}},
            {"kind": "assistant", "payload": {"text": "msg4"}},
            {"kind": "assistant", "payload": {"text": "msg5"}},
            {"kind": "user", "payload": {"text": "second"}},
        ]
        ctx = extract_agentic_context(
            events, turn_start=6, prev_turn_start=0, max_prior_turns=2
        )
        assert len(ctx["prior_assistant"]) == 2
        assert ctx["prior_assistant"][0] == "msg4"
        assert ctx["prior_assistant"][1] == "msg5"

    def test_collects_errors(self):
        events = [
            {"kind": "user", "payload": {"text": "first"}},
            {"kind": "error", "payload": {"text": "NameError: x is not defined"}},
            {"kind": "user", "payload": {"text": "second"}},
        ]
        ctx = extract_agentic_context(events, turn_start=2, prev_turn_start=0)
        assert "errors" in ctx
        assert "NameError" in ctx["errors"][0]

    def test_empty_context_for_first_turn_no_events(self):
        events = [
            {"kind": "user", "payload": {"text": "only turn"}},
            {"kind": "assistant", "payload": {"text": "response"}},
        ]
        ctx = extract_agentic_context(events, turn_start=0, prev_turn_start=None)
        assert ctx == {}

    def test_skips_non_dict_events(self):
        events = [
            "garbage",
            None,
            {"kind": "file_read", "payload": {"path": "ok.py", "content": "code"}},
            {"kind": "user", "payload": {"text": "task"}},
        ]
        ctx = extract_agentic_context(events, turn_start=3, prev_turn_start=None)
        assert len(ctx.get("file_reads", [])) == 1

    def test_file_reads_span_entire_trace(self):
        """file_reads are collected from [0, turn_start), not just the inter-turn window."""
        events = [
            {"kind": "file_read", "payload": {"path": "early.py", "content": "early"}},
            {"kind": "user", "payload": {"text": "first"}},
            {"kind": "assistant", "payload": {"text": "done"}},
            {"kind": "file_read", "payload": {"path": "mid.py", "content": "mid"}},
            {"kind": "user", "payload": {"text": "second"}},
        ]
        ctx = extract_agentic_context(events, turn_start=4, prev_turn_start=1)
        paths = [fr["path"] for fr in ctx["file_reads"]]
        assert "early.py" in paths
        assert "mid.py" in paths

    def test_max_tool_outputs_limit(self):
        events = [{"kind": "user", "payload": {"text": "first"}}]
        for i in range(20):
            events.append({"kind": "tool_call", "payload": {"name": f"tool_{i}"}})
        events.append({"kind": "user", "payload": {"text": "second"}})

        ctx = extract_agentic_context(
            events, turn_start=len(events) - 1, prev_turn_start=0,
            max_tool_outputs=5,
        )
        assert len(ctx["tool_outputs"]) == 5


# ---------------------------------------------------------------------------
# format_agentic_prompt
# ---------------------------------------------------------------------------


class TestFormatAgenticPrompt:

    def test_empty_context_returns_original(self):
        assert format_agentic_prompt("do the thing", {}) == "do the thing"

    def test_includes_file_reads(self):
        ctx = {"file_reads": [{"path": "a.py", "content": "print('hi')"}]}
        result = format_agentic_prompt("fix it", ctx)
        assert "## Original user request" in result
        assert "fix it" in result
        assert "## Files read during session" in result
        assert "--- a.py ---" in result
        assert "print('hi')" in result

    def test_includes_tool_outputs(self):
        ctx = {"tool_outputs": ["Tool call: bash(pytest)", "Tool output: 2 passed"]}
        result = format_agentic_prompt("add tests", ctx)
        assert "## Tool output from session" in result
        assert "bash(pytest)" in result
        assert "2 passed" in result

    def test_includes_prior_assistant(self):
        ctx = {"prior_assistant": ["I'll start by reading the code", "Found the bug"]}
        result = format_agentic_prompt("fix the bug", ctx)
        assert "## Recent assistant context" in result
        assert "reading the code" in result
        assert "Found the bug" in result

    def test_includes_errors(self):
        ctx = {"errors": ["TypeError: expected int"]}
        result = format_agentic_prompt("debug this", ctx)
        assert "## Errors encountered" in result
        assert "TypeError" in result

    def test_all_sections_present(self):
        ctx = {
            "file_reads": [{"path": "f.py", "content": "code"}],
            "tool_outputs": ["Tool call: run"],
            "prior_assistant": ["thinking"],
            "errors": ["NameError"],
        }
        result = format_agentic_prompt("task", ctx)
        assert "## Original user request" in result
        assert "## Files read during session" in result
        assert "## Tool output from session" in result
        assert "## Recent assistant context" in result
        assert "## Errors encountered" in result

    def test_section_ordering(self):
        ctx = {
            "file_reads": [{"path": "f.py", "content": "code"}],
            "tool_outputs": ["Tool call: x"],
            "prior_assistant": ["msg"],
            "errors": ["err"],
        }
        result = format_agentic_prompt("task", ctx)
        pos_request = result.index("Original user request")
        pos_files = result.index("Files read during session")
        pos_tools = result.index("Tool output from session")
        pos_assistant = result.index("Recent assistant context")
        pos_errors = result.index("Errors encountered")
        assert pos_request < pos_files < pos_tools < pos_assistant < pos_errors

    def test_truncates_large_file_content(self):
        ctx = {"file_reads": [{"path": "big.py", "content": "x" * 20_000}]}
        result = format_agentic_prompt("task", ctx)
        assert "... (truncated)" in result
        assert len(result) < 20_000 + 1000

    def test_budget_exceeded(self):
        large_content = "y" * 50_000
        ctx = {"file_reads": [{"path": "huge.py", "content": large_content}]}
        result = format_agentic_prompt("task", ctx, max_context_chars=1000)
        assert "context budget exceeded" in result


# ---------------------------------------------------------------------------
# extract_pairs with replay_mode="agentic"
# ---------------------------------------------------------------------------


class TestExtractPairsAgenticMode:

    def test_oneshot_default_no_agentic_context(self):
        pairs = extract_pairs(_simple_trace(), "h1")
        assert len(pairs) == 1
        assert "agentic_context" not in pairs[0]

    def test_agentic_mode_adds_context_when_available(self):
        pairs = extract_pairs(_agentic_trace(), "h2", replay_mode="agentic")
        assert len(pairs) == 2

        first = pairs[0]
        assert first["prompt"] == "First task"
        assert "agentic_context" not in first

        second = pairs[1]
        assert second["prompt"] == "Now add tests"
        ctx = second.get("agentic_context", {})
        assert "file_reads" in ctx
        assert any(fr["path"] == "src/main.py" for fr in ctx["file_reads"])
        assert "tool_outputs" in ctx
        assert "prior_assistant" in ctx
        assert "errors" in ctx

    def test_agentic_mode_on_simple_trace_has_no_context(self):
        pairs = extract_pairs(_simple_trace(), "h3", replay_mode="agentic")
        assert len(pairs) == 1
        assert "agentic_context" not in pairs[0]

    def test_oneshot_mode_ignores_tool_events(self):
        pairs = extract_pairs(_agentic_trace(), "h4", replay_mode="oneshot")
        assert len(pairs) == 2
        for p in pairs:
            assert "agentic_context" not in p

    def test_agentic_with_file_context_both_present(self):
        trace = {
            "type": "trace",
            "events": [
                {"seq": 0, "kind": "file_read", "payload": {"path": "a.py", "content": "code"}},
                {"seq": 1, "kind": "user", "ts": "t0", "payload": {"text": "Fix it"}},
                {"seq": 2, "kind": "assistant", "payload": {"text": "Fixed"}},
            ],
        }
        pairs = extract_pairs(
            trace, "h5",
            replay_mode="agentic",
            include_file_context=True,
        )
        assert len(pairs) == 1
        assert "agentic_context" in pairs[0]
        assert "file_context" in pairs[0]


# ---------------------------------------------------------------------------
# generate_promptfoo_config with replay_mode
# ---------------------------------------------------------------------------


class TestPromptfooAgenticConfig:

    def _make_pairs(self, with_agentic_context: bool = False):
        pair = {
            "prompt": "Add error handling to the API endpoint",
            "response": "Here is the implementation with try/except...",
            "timestamp": "2026-04-05T00:03:28Z",
            "trace_hash": "abc123",
        }
        if with_agentic_context:
            pair["agentic_context"] = {
                "file_reads": [{"path": "api.py", "content": "def handler(): pass"}],
                "tool_outputs": ["Tool call: bash(curl localhost)"],
                "prior_assistant": ["Reading the endpoint code"],
            }
        return [pair]

    def test_oneshot_uses_single_shot_prefix(self):
        pairs = self._make_pairs()
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(pairs, providers, replay_mode="oneshot")
        assert "complete, self-contained answer" in y
        assert "replaying an agentic coding session" not in y

    def test_agentic_uses_agentic_prefix(self):
        pairs = self._make_pairs(with_agentic_context=True)
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(pairs, providers, replay_mode="agentic")
        assert "replaying an agentic coding session" in y
        assert "complete, self-contained answer" not in y

    def test_agentic_includes_context_in_prompt_vars(self):
        pairs = self._make_pairs(with_agentic_context=True)
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(pairs, providers, replay_mode="agentic")
        doc = yaml.safe_load(y)
        prompt_text = doc["tests"][0]["vars"]["prompt"]
        assert "Original user request" in prompt_text
        assert "Files read during session" in prompt_text
        assert "api.py" in prompt_text
        assert "Tool output from session" in prompt_text

    def test_agentic_header_comment(self):
        pairs = self._make_pairs(with_agentic_context=True)
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(pairs, providers, replay_mode="agentic")
        assert "Replay mode: agentic" in y

    def test_agentic_metadata_includes_replay_mode(self):
        pairs = self._make_pairs(with_agentic_context=True)
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(pairs, providers, replay_mode="agentic")
        doc = yaml.safe_load(y)
        assert doc["tests"][0]["metadata"]["replay_mode"] == "agentic"

    def test_oneshot_metadata_includes_replay_mode(self):
        pairs = self._make_pairs()
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(pairs, providers, replay_mode="oneshot")
        doc = yaml.safe_load(y)
        assert doc["tests"][0]["metadata"]["replay_mode"] == "oneshot"

    def test_agentic_without_context_keeps_plain_prompt(self):
        pairs = self._make_pairs(with_agentic_context=False)
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(pairs, providers, replay_mode="agentic")
        doc = yaml.safe_load(y)
        prompt_text = doc["tests"][0]["vars"]["prompt"]
        assert prompt_text == "Add error handling to the API endpoint"


# ---------------------------------------------------------------------------
# CLI integration
# ---------------------------------------------------------------------------


class TestCLIReplayMode:

    def test_help_shows_replay_mode(self):
        result = CliRunner().invoke(cli, ["extract", "--help"])
        assert result.exit_code == 0
        assert "--replay-mode" in result.output
        assert "oneshot" in result.output
        assert "agentic" in result.output

    def test_extract_agentic_mode_writes_yaml(self, tmp_path):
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
                    "prompt": "Add error handling to the API endpoint with full coverage",
                    "response": "Here is the implementation...",
                    "timestamp": "2026-04-05T00:03:28Z",
                    "trace_hash": "h1",
                    "agentic_context": {
                        "file_reads": [{"path": "api.py", "content": "def handler(): pass"}],
                        "tool_outputs": ["Tool call: bash(pytest)"],
                        "prior_assistant": ["Reading the code first"],
                    },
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
                    "--provider", "m=http://127.0.0.1:1/v1",
                    "--output", str(out),
                    "--min-length", "1",
                    "--replay-mode", "agentic",
                ],
            )
        assert result.exit_code == 0
        doc = yaml.safe_load(out.read_text())
        assert "replaying an agentic coding session" in doc["prompts"][0]
        prompt_text = doc["tests"][0]["vars"]["prompt"]
        assert "Original user request" in prompt_text
        assert "api.py" in prompt_text

    def test_extract_default_is_oneshot(self, tmp_path):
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
                    "prompt": "Fix the flaky test in auth and explain changes in detail.",
                    "response": "Use refresh_token and add tests.",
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
                    "--provider", "m=http://127.0.0.1:1/v1",
                    "--output", str(out),
                    "--min-length", "1",
                ],
            )
        assert result.exit_code == 0
        doc = yaml.safe_load(out.read_text())
        assert "complete, self-contained answer" in doc["prompts"][0]

    def test_invalid_replay_mode_rejected(self):
        result = CliRunner().invoke(
            cli,
            ["extract", "--replay-mode", "invalid"],
        )
        assert result.exit_code != 0
        assert "Invalid value" in result.output or "invalid" in result.output.lower()

    def test_preview_with_agentic_mode(self):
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
                    "prompt": "Implement caching layer with TTL support and invalidation",
                    "response": "Here is the cache...",
                    "timestamp": "2026-04-05T00:03:28Z",
                    "trace_hash": "h1",
                    "agentic_context": {
                        "file_reads": [{"path": "cache.py", "content": "class Cache: pass"}],
                    },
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
                    "--preview",
                    "--min-length", "1",
                    "--replay-mode", "agentic",
                ],
            )
        assert result.exit_code == 0
        assert "--- Prompt ---" in result.output
