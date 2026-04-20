"""Regression tests for trace-to-pair extraction against real Morph trace shapes.

Ensures pair extraction stays robust and independent of agentic enrichment:

- traces with only user + assistant
- traces with reasoning / tool / file events interleaved
- single-user-turn traces resembling the real pocket-tasks traces
- multi-user-turn traces
- oneshot mode returns pairs even when agentic enrichment is off
- agentic mode returns the same base pairs, just richer

Date-filter-vs-parse skip counters are also tested here, since the reported
regression was actually a misleading "trace fetch/parse skip" count when the
real cause was the ``--since`` date window filtering traces out.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from click.testing import CliRunner

from tap.cli import cli
from tap.extract import extract_pairs
from tap.morph_adapter import CollectResult, MorphClient


# ---------------------------------------------------------------------------
# Real-shape trace fixtures
# ---------------------------------------------------------------------------


def _user_assistant_only() -> dict:
    return {
        "type": "trace",
        "events": [
            {"seq": 0, "kind": "user", "ts": "2026-04-18T18:00:00Z",
             "payload": {"text": "Explain recursion in one paragraph."}},
            {"seq": 1, "kind": "assistant",
             "payload": {"text": "Recursion is a function calling itself..."}},
        ],
    }


def _user_reasoning_assistant() -> dict:
    return {
        "type": "trace",
        "events": [
            {"seq": 0, "kind": "user", "ts": "2026-04-18T18:00:00Z",
             "payload": {"text": "Write a function to reverse a string."}},
            {"seq": 1, "kind": "reasoning",
             "payload": {"text": "I'll use slicing since it's idiomatic"}},
            {"seq": 2, "kind": "assistant",
             "payload": {"text": "def reverse(s): return s[::-1]"}},
        ],
    }


def _pocket_tasks_like() -> dict:
    """Shape of a real pocket-tasks trace: one user, then tool/file/reasoning/assistant."""
    return {
        "type": "trace",
        "events": [
            {"seq": 0, "kind": "user", "ts": "2026-04-18T18:03:24.984778+00:00",
             "payload": {"text": "Create a minimal Python CLI task manager."}},
            {"seq": 1, "kind": "reasoning",
             "payload": {"text": "I'll plan the package layout first"}},
            {"seq": 2, "kind": "assistant",
             "payload": {"text": "I'll create the package structure."}},
            {"seq": 3, "kind": "tool_call", "payload": {
                "call_id": "c1", "name": "bash",
                "input": '{"command":"mkdir -p pkg"}',
                "title": "Create package dir",
            }},
            {"seq": 4, "kind": "tool_result", "payload": {
                "call_id": "c1", "name": "bash", "text": "(no output)",
            }},
            {"seq": 5, "kind": "file_edit", "payload": {
                "path": "pkg/__main__.py",
                "new_content": "def main():\n    pass\n",
                "name": "write",
            }},
            {"seq": 6, "kind": "tool_call", "payload": {
                "call_id": "c2", "name": "bash",
                "input": '{"command":"pytest"}',
                "title": "Run tests",
            }},
            {"seq": 7, "kind": "tool_result", "payload": {
                "call_id": "c2", "name": "bash", "text": "3 passed",
            }},
            {"seq": 8, "kind": "assistant",
             "payload": {"text": "Done! Package created and tests pass."}},
            {"seq": 9, "kind": "usage", "payload": {
                "input_tokens": 670, "output_tokens": 113,
            }},
        ],
    }


def _multi_user_interleaved() -> dict:
    return {
        "type": "trace",
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0",
             "payload": {"text": "Add a login route."}},
            {"seq": 1, "kind": "reasoning", "payload": {"text": "Check existing routes"}},
            {"seq": 2, "kind": "file_read",
             "payload": {"path": "app.py", "content": "routes = []"}},
            {"seq": 3, "kind": "assistant", "payload": {"text": "Added /login."}},
            {"seq": 4, "kind": "user", "ts": "t1",
             "payload": {"text": "Now add logout."}},
            {"seq": 5, "kind": "tool_call", "payload": {
                "name": "bash", "input": '{"command":"ls"}'}},
            {"seq": 6, "kind": "tool_result",
             "payload": {"name": "bash", "text": "app.py"}},
            {"seq": 7, "kind": "assistant", "payload": {"text": "Added /logout."}},
        ],
    }


def _user_with_multiple_assistants() -> dict:
    """Final assistant comes after many tool events — must still produce a pair."""
    return {
        "type": "trace",
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0",
             "payload": {"text": "Fix the failing test."}},
            {"seq": 1, "kind": "assistant",
             "payload": {"text": "Let me investigate."}},
            {"seq": 2, "kind": "tool_call", "payload": {
                "name": "bash", "input": '{"command":"pytest"}'}},
            {"seq": 3, "kind": "tool_result",
             "payload": {"name": "bash", "text": "1 failed"}},
            {"seq": 4, "kind": "error", "payload": {"text": "AssertionError"}},
            {"seq": 5, "kind": "assistant",
             "payload": {"text": "Found it — fixing now."}},
            {"seq": 6, "kind": "file_edit", "payload": {
                "path": "test_x.py", "new_content": "assert True"}},
            {"seq": 7, "kind": "assistant",
             "payload": {"text": "Fixed. Tests should pass now."}},
        ],
    }


# ---------------------------------------------------------------------------
# Step A — pair extraction is robust and independent of agentic enrichment
# ---------------------------------------------------------------------------


class TestPairExtractionRobustness:

    def test_user_assistant_only_trace(self):
        pairs = extract_pairs(_user_assistant_only(), "h1")
        assert len(pairs) == 1
        assert pairs[0]["prompt"].startswith("Explain recursion")
        assert "Recursion" in pairs[0]["response"]

    def test_reasoning_between_user_and_assistant(self):
        pairs = extract_pairs(_user_reasoning_assistant(), "h2")
        assert len(pairs) == 1
        assert "reverse a string" in pairs[0]["prompt"]
        assert "return s[::-1]" in pairs[0]["response"]

    def test_pocket_tasks_like_single_turn(self):
        pairs = extract_pairs(_pocket_tasks_like(), "h3")
        assert len(pairs) == 1
        assert pairs[0]["prompt"].startswith("Create a minimal Python")
        assert "Package created" in pairs[0]["response"]

    def test_multiple_assistants_collapsed(self):
        pairs = extract_pairs(_user_with_multiple_assistants(), "h4")
        assert len(pairs) == 1
        response = pairs[0]["response"]
        assert "investigate" in response
        assert "Fixed" in response

    def test_multi_user_turns(self):
        pairs = extract_pairs(_multi_user_interleaved(), "h5")
        assert len(pairs) == 2
        assert pairs[0]["prompt"].startswith("Add a login")
        assert pairs[1]["prompt"].startswith("Now add logout")
        assert "/login" in pairs[0]["response"]
        assert "/logout" in pairs[1]["response"]

    def test_oneshot_does_not_require_agentic_enrichment(self):
        """Extraction must produce pairs in oneshot mode with no agentic context."""
        for trace in (
            _user_assistant_only(),
            _user_reasoning_assistant(),
            _pocket_tasks_like(),
            _user_with_multiple_assistants(),
        ):
            pairs = extract_pairs(trace, "x", replay_mode="oneshot")
            assert len(pairs) == 1
            assert "agentic_context" not in pairs[0]

    def test_agentic_mode_returns_same_base_pairs(self):
        """Agentic mode must produce the SAME pairs as oneshot, plus context."""
        for trace in (
            _user_assistant_only(),
            _user_reasoning_assistant(),
            _pocket_tasks_like(),
            _user_with_multiple_assistants(),
            _multi_user_interleaved(),
        ):
            oneshot = extract_pairs(trace, "x", replay_mode="oneshot")
            agentic = extract_pairs(trace, "x", replay_mode="agentic")
            assert len(oneshot) == len(agentic)
            for a, b in zip(oneshot, agentic):
                assert a["prompt"] == b["prompt"]
                assert a["response"] == b["response"]

    def test_pocket_tasks_like_agentic_is_richer(self):
        oneshot = extract_pairs(_pocket_tasks_like(), "x", replay_mode="oneshot")
        agentic = extract_pairs(_pocket_tasks_like(), "x", replay_mode="agentic")
        assert len(oneshot) == len(agentic) == 1
        assert "agentic_context" not in oneshot[0]
        ctx = agentic[0].get("agentic_context", {})
        assert ctx, "pocket-tasks-like trace must yield non-empty agentic context"
        assert "tool_outputs" in ctx
        assert "file_edits" in ctx
        assert "reasoning" in ctx


# ---------------------------------------------------------------------------
# Extraction must not be blocked by odd/broken events
# ---------------------------------------------------------------------------


class TestExtractionFailureModes:

    def test_missing_events_key(self):
        assert extract_pairs({}, "h") == []
        assert extract_pairs({"type": "trace"}, "h") == []

    def test_empty_events_list(self):
        assert extract_pairs({"events": []}, "h") == []

    def test_non_list_events(self):
        assert extract_pairs({"events": "not a list"}, "h") == []

    def test_no_user_events(self):
        trace = {"events": [
            {"kind": "assistant", "payload": {"text": "hi"}},
            {"kind": "reasoning", "payload": {"text": "thinking"}},
        ]}
        assert extract_pairs(trace, "h") == []

    def test_user_without_response(self):
        trace = {"events": [
            {"kind": "user", "payload": {"text": "do the thing"}},
            {"kind": "reasoning", "payload": {"text": "thinking"}},
            {"kind": "tool_call", "payload": {"name": "bash", "input": "ls"}},
        ]}
        assert extract_pairs(trace, "h") == []

    def test_empty_user_text(self):
        trace = {"events": [
            {"kind": "user", "payload": {"text": ""}},
            {"kind": "assistant", "payload": {"text": "anything"}},
        ]}
        assert extract_pairs(trace, "h") == []

    def test_continuation_prompt_filtered(self):
        trace = {"events": [
            {"kind": "user", "payload": {"text": "continue"}},
            {"kind": "assistant", "payload": {"text": "ok"}},
        ]}
        assert extract_pairs(trace, "h") == []

    def test_non_dict_events_tolerated(self):
        trace = {"events": [
            "garbage",
            None,
            {"kind": "user", "payload": {"text": "hello"}},
            42,
            {"kind": "assistant", "payload": {"text": "world"}},
        ]}
        pairs = extract_pairs(trace, "h")
        assert len(pairs) == 1


# ---------------------------------------------------------------------------
# Step B — date-filter skips must not be conflated with fetch/parse failures
# ---------------------------------------------------------------------------


def _make_trace_obj(ts: str, text: str = "hello world") -> dict:
    return {
        "type": "trace",
        "events": [
            {"seq": 0, "kind": "user", "ts": ts, "payload": {"text": text}},
            {"seq": 1, "kind": "assistant", "payload": {"text": "ok response"}},
        ],
    }


class TestSkipCounterSeparation:

    def _patched_client(self, trace_ts: str):
        def fake_list_runs(self):
            return ["run1"]

        def fake_get_run_json(self, run_hash):
            return {"trace": "trace1"}

        def fake_get_trace_json(self, trace_hash):
            return _make_trace_obj(trace_ts)

        return (
            patch.object(MorphClient, "list_runs", fake_list_runs),
            patch.object(MorphClient, "get_run_json", fake_get_run_json),
            patch.object(MorphClient, "get_trace_json", fake_get_trace_json),
        )

    def test_date_filter_uses_date_counter_not_fetch_parse(self):
        old_ts = "2020-01-01T00:00:00Z"
        patches = self._patched_client(old_ts)
        for p in patches:
            p.start()
        try:
            client = MorphClient()
            result = client.collect_pairs(
                since_dt=datetime.now(timezone.utc) - timedelta(minutes=30),
            )
        finally:
            for p in patches:
                p.stop()

        assert result is not None
        assert result.traces_loaded == 1
        assert result.skipped_traces_date_filter == 1
        assert result.skipped_traces_fetch_parse == 0
        assert result.skipped_traces == 1
        assert len(result.pairs) == 0

    def test_no_date_filter_still_extracts(self):
        old_ts = "2020-01-01T00:00:00Z"
        patches = self._patched_client(old_ts)
        for p in patches:
            p.start()
        try:
            client = MorphClient()
            result = client.collect_pairs()
        finally:
            for p in patches:
                p.stop()

        assert result is not None
        assert result.skipped_traces_date_filter == 0
        assert result.skipped_traces_fetch_parse == 0
        assert result.traces_without_pairs == 0
        assert len(result.pairs) == 1

    def test_trace_without_pairs_counted_separately(self):
        def fake_list_runs(self):
            return ["run1"]

        def fake_get_run_json(self, run_hash):
            return {"trace": "trace1"}

        def fake_get_trace_json(self, trace_hash):
            return {"events": [
                {"seq": 0, "kind": "user",
                 "ts": "2026-04-18T18:00:00Z",
                 "payload": {"text": "task"}},
                {"seq": 1, "kind": "reasoning",
                 "payload": {"text": "but no assistant response"}},
            ]}

        with patch.object(MorphClient, "list_runs", fake_list_runs), \
             patch.object(MorphClient, "get_run_json", fake_get_run_json), \
             patch.object(MorphClient, "get_trace_json", fake_get_trace_json):
            client = MorphClient()
            result = client.collect_pairs()

        assert result is not None
        assert result.skipped_traces_fetch_parse == 0
        assert result.skipped_traces_date_filter == 0
        assert result.traces_without_pairs == 1
        assert len(result.pairs) == 0


class TestPreviewSummaryWording:

    def _make_result(self, **overrides):
        base: dict = dict(
            run_hashes=["r1"], runs_with_trace=1, traces_loaded=1,
            traces_after_date_filter=0, skipped_runs=0, skipped_traces=1,
            trace_timestamps_utc=[], pairs=[],
            skipped_traces_date_filter=1, skipped_traces_fetch_parse=0,
            traces_without_pairs=0,
        )
        base.update(overrides)
        return CollectResult(**base)

    def test_summary_reports_date_window_separately_from_parse(self):
        cr = self._make_result()
        with patch("tap.morph_adapter.MorphClient.ensure_available", return_value=True), \
             patch("tap.morph_adapter.MorphClient.collect_pairs", return_value=cr):
            result = CliRunner().invoke(
                cli,
                ["extract", "--preview", "--min-length", "1", "--since", "30m"],
            )
        assert result.exit_code == 0
        assert "outside date window" in result.output
        assert "trace fetch/parse failure" in result.output

    def test_summary_reports_traces_without_pairs(self):
        cr = self._make_result(
            skipped_traces=0, skipped_traces_date_filter=0,
            skipped_traces_fetch_parse=0, traces_without_pairs=1,
            traces_after_date_filter=1,
        )
        with patch("tap.morph_adapter.MorphClient.ensure_available", return_value=True), \
             patch("tap.morph_adapter.MorphClient.collect_pairs", return_value=cr):
            result = CliRunner().invoke(
                cli,
                ["extract", "--preview", "--min-length", "1"],
            )
        assert result.exit_code == 0
        assert "no extractable pair" in result.output
