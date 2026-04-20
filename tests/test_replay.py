"""Tests for agentic replay mode: context extraction, formatting, and integration."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from tap.cli import cli
from tap.extract import extract_pairs
from tap.morph_adapter import CollectResult
from tap.promptfoo import generate_promptfoo_config, parse_provider
from tap.replay import (
    AGENTIC_PREFIX,
    REPLAY_TARGET_TOOL_AGENT,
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

    def test_collects_file_reads_in_current_turn(self):
        """file_reads are strictly scoped to the current turn's span — reads
        that happened BEFORE ``turn_start`` belong to an earlier turn and
        must NOT bleed forward.
        """
        events = [
            {"kind": "user", "payload": {"text": "Do something"}},
            {"kind": "file_read", "payload": {"path": "a.py", "content": "code a"}},
            {"kind": "file_read", "payload": {"path": "b.py", "content": "code b"}},
            {"kind": "assistant", "payload": {"text": "done"}},
        ]
        ctx = extract_agentic_context(
            events, turn_start=0, prev_turn_start=None, max_file_reads=2,
        )
        paths = [fr["path"] for fr in ctx["file_reads"]]
        assert "a.py" in paths
        assert "b.py" in paths

    def test_deduplicates_file_reads_by_path(self):
        """Repeated reads of the same path keep the EARLIEST content — the
        initial read is the pre-modification state of the file, which is
        the correct starting point for replay.  Later reads would reflect
        agent modifications and leak the solution.
        """
        events = [
            {"kind": "user", "payload": {"text": "task"}},
            {"kind": "file_read", "payload": {"path": "a.py", "content": "v1"}},
            {"kind": "file_read", "payload": {"path": "a.py", "content": "v2"}},
            {"kind": "assistant", "payload": {"text": "done"}},
        ]
        ctx = extract_agentic_context(events, turn_start=0, prev_turn_start=None)
        assert len(ctx["file_reads"]) == 1
        assert ctx["file_reads"][0]["content"] == "v1"

    def test_collects_tool_outputs_in_current_turn(self):
        """Tool outputs are strictly scoped to the current turn's span —
        events in an earlier turn must not leak forward.  Only
        ``tool_result``/``tool_output`` bodies pass the low-signal filter;
        bare ``tool_call`` payloads are dropped.
        """
        events = [
            {"kind": "user", "payload": {"text": "first"}},
            # Belongs to turn 0 — must NOT appear in turn 1's context.
            {"kind": "tool_result", "payload": {"name": "bash", "output": "old-stuff"}},
            {"kind": "assistant", "payload": {"text": "first done"}},
            {"kind": "user", "payload": {"text": "second"}},
            {"kind": "tool_call", "payload": {"name": "bash", "arguments": "ls"}},
            {"kind": "tool_result", "payload": {"name": "bash", "output": "file.txt"}},
            {"kind": "assistant", "payload": {"text": "second done"}},
        ]
        ctx = extract_agentic_context(events, turn_start=3, prev_turn_start=0)
        assert "tool_outputs" in ctx
        assert len(ctx["tool_outputs"]) == 1
        assert "file.txt" in ctx["tool_outputs"][0]
        assert "old-stuff" not in "".join(ctx["tool_outputs"])
        assert not any(t.startswith("Tool call:") for t in ctx["tool_outputs"])

    def test_collects_prior_assistant_messages(self):
        events = [
            {"kind": "user", "payload": {"text": "first"}},
            {"kind": "assistant", "payload": {"text": "thinking..."}},
            {"kind": "assistant", "payload": {"text": "done with part 1"}},
            {"kind": "user", "payload": {"text": "second"}},
        ]
        ctx = extract_agentic_context(
            events, turn_start=3, prev_turn_start=0, max_prior_turns=2,
        )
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

    def test_collects_errors_in_current_turn(self):
        """Errors are scoped to the current turn — an error raised during the
        previous turn's resolution must NOT bleed into the next turn's
        prompt.
        """
        events = [
            {"kind": "user", "payload": {"text": "first"}},
            {"kind": "error", "payload": {"text": "OldError: ignore me"}},
            {"kind": "assistant", "payload": {"text": "handled"}},
            {"kind": "user", "payload": {"text": "second"}},
            {"kind": "error", "payload": {"text": "NameError: x is not defined"}},
            {"kind": "assistant", "payload": {"text": "fixed"}},
        ]
        ctx = extract_agentic_context(events, turn_start=3, prev_turn_start=0)
        assert "errors" in ctx
        assert any("NameError" in e for e in ctx["errors"])
        assert not any("OldError" in e for e in ctx["errors"])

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
            {"kind": "user", "payload": {"text": "task"}},
            {"kind": "file_read", "payload": {"path": "ok.py", "content": "code"}},
            {"kind": "assistant", "payload": {"text": "done"}},
        ]
        ctx = extract_agentic_context(events, turn_start=2, prev_turn_start=None)
        assert len(ctx.get("file_reads", [])) == 1

    def test_file_reads_do_not_leak_across_turns(self):
        """Per-turn scoping: files read in turn 0 must not appear in turn 1's
        context, and vice versa.  Each turn's prompt sees only the files
        touched during its own resolution.
        """
        events = [
            {"kind": "user", "payload": {"text": "first"}},
            {"kind": "file_read", "payload": {"path": "early.py", "content": "early"}},
            {"kind": "assistant", "payload": {"text": "done"}},
            {"kind": "user", "payload": {"text": "second"}},
            {"kind": "file_read", "payload": {"path": "mid.py", "content": "mid"}},
            {"kind": "assistant", "payload": {"text": "done"}},
        ]
        # First-turn ctx should contain early.py only.
        ctx0 = extract_agentic_context(
            events, turn_start=0, prev_turn_start=None,
            turn_end=3, max_file_reads=2,
        )
        paths0 = [fr["path"] for fr in ctx0["file_reads"]]
        assert "early.py" in paths0
        assert "mid.py" not in paths0

        # Second-turn ctx should contain mid.py only — early.py is locked
        # inside the previous turn.
        ctx1 = extract_agentic_context(
            events, turn_start=3, prev_turn_start=0,
            turn_end=6, max_file_reads=2,
        )
        paths1 = [fr["path"] for fr in ctx1["file_reads"]]
        assert "mid.py" in paths1
        assert "early.py" not in paths1

    def test_collects_session_events_after_user_turn(self):
        """Single-turn traces: agent's work happens AFTER the user prompt.

        Because both a ``file_read`` and a ``file_edit`` exist for the same
        path, the heuristics prefer the edit and drop the read.
        """
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "build it"}},
            {"seq": 1, "kind": "reasoning", "payload": {"text": "I'll plan first"}},
            {"seq": 2, "kind": "file_read", "payload": {"path": "mod.py", "content": "x=1"}},
            {"seq": 3, "kind": "tool_call", "payload": {"name": "bash", "input": "pytest"}},
            {"seq": 4, "kind": "tool_result", "payload": {"name": "bash", "text": "all green"}},
            {"seq": 5, "kind": "error", "payload": {"text": "Warning: deprecated"}},
            {"seq": 6, "kind": "file_edit", "payload": {"path": "mod.py", "new_content": "x=2"}},
            {"seq": 7, "kind": "assistant", "payload": {"text": "done"}},
        ]
        ctx = extract_agentic_context(events, turn_start=0, prev_turn_start=None)
        # Pre-edit read content wins: it is the starting state the replay
        # model should work from. Post-edit new_content would leak the
        # solution.
        assert "file_reads" in ctx
        assert ctx["file_reads"][0]["path"] == "mod.py"
        assert ctx["file_reads"][0]["content"] == "x=1"
        assert "file_edits" not in ctx
        assert "tool_outputs" in ctx
        assert len(ctx["tool_outputs"]) == 1
        assert "all green" in ctx["tool_outputs"][0]
        assert "errors" in ctx
        assert "reasoning" in ctx
        assert ctx["reasoning"][0].strip() == "I'll plan first"
        assert "prior_assistant" not in ctx

    def test_reasoning_scoped_to_current_turn(self):
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "first"}},
            {"seq": 1, "kind": "reasoning", "payload": {"text": "early thought"}},
            {"seq": 2, "kind": "assistant", "payload": {"text": "answer1"}},
            {"seq": 3, "kind": "user", "payload": {"text": "second"}},
            {"seq": 4, "kind": "reasoning", "payload": {"text": "late thought"}},
            {"seq": 5, "kind": "assistant", "payload": {"text": "answer2"}},
        ]
        ctx = extract_agentic_context(
            events, turn_start=3, prev_turn_start=0, turn_end=6,
        )
        assert ctx.get("reasoning") == ["late thought"]

    def test_file_edit_content_truncated(self):
        huge = "a" * 20_000
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "t"}},
            {"seq": 1, "kind": "file_edit", "payload": {"path": "big.py", "new_content": huge}},
        ]
        ctx = extract_agentic_context(events, turn_start=0, prev_turn_start=None)
        assert len(ctx["file_edits"]) == 1
        assert "... (truncated)" in ctx["file_edits"][0]["content"]
        assert len(ctx["file_edits"][0]["content"]) < len(huge)

    def test_tool_call_formatting_uses_input_field(self):
        """Real Morph tool_call events carry `input` (JSON) and `title`, not `arguments`.

        Bare ``tool_call`` events without a matching ``tool_result`` are
        filtered out of extracted context, but the underlying ``_tool_summary``
        formatter still needs to handle the Morph payload shape correctly —
        this is exercised directly.
        """
        from tap.morph_adapter import _tool_summary

        ev = {
            "seq": 1, "kind": "tool_call", "payload": {
                "name": "bash",
                "input": '{"command": "pytest -v"}',
                "title": "Run tests",
            },
        }
        summary = _tool_summary(ev)
        assert summary is not None
        assert "bash" in summary
        assert "pytest -v" in summary
        assert "Run tests" in summary

    def test_bare_tool_call_dropped_from_context(self):
        """Bare tool_call events never reach the extracted context."""
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "t"}},
            {"seq": 1, "kind": "tool_call", "payload": {
                "name": "bash",
                "input": '{"command": "pytest -v"}',
                "title": "Run tests",
            }},
        ]
        ctx = extract_agentic_context(events, turn_start=0, prev_turn_start=None)
        assert "tool_outputs" not in ctx

    def test_tool_output_truncated(self):
        huge_output = "line\n" * 5000
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "t"}},
            {"seq": 1, "kind": "tool_result", "payload": {"name": "bash", "text": huge_output}},
        ]
        ctx = extract_agentic_context(events, turn_start=0, prev_turn_start=None)
        assert len(ctx["tool_outputs"]) == 1
        assert "truncated" in ctx["tool_outputs"][0]
        assert len(ctx["tool_outputs"][0]) < len(huge_output)

    def test_max_tool_outputs_limit(self):
        """Tool-output cap applies within the current turn's span."""
        events = [{"kind": "user", "payload": {"text": "fix it"}}]
        for i in range(20):
            events.append({
                "kind": "tool_result",
                "payload": {"name": f"tool_{i}", "output": f"result {i}"},
            })
        events.append({"kind": "assistant", "payload": {"text": "done"}})

        ctx = extract_agentic_context(
            events, turn_start=0, prev_turn_start=None,
            max_tool_outputs=5,
        )
        assert len(ctx["tool_outputs"]) == 5


# ---------------------------------------------------------------------------
# format_agentic_prompt
# ---------------------------------------------------------------------------


class TestFormatAgenticPrompt:
    """Legacy full-session render (``tool_agent`` target).

    These cases exercise the ``replay_target="tool_agent"`` path — every
    recorded context section is dumped into the prompt with a generic
    continuation footer.  Reserved for future tool-using evaluators;
    NOT the Promptfoo text-only default (see ``TestTextOnlyReplay``).
    """

    @staticmethod
    def _render(prompt: str, ctx: dict, **kw):
        return format_agentic_prompt(
            prompt, ctx, replay_target=REPLAY_TARGET_TOOL_AGENT, **kw,
        )

    def test_empty_context_returns_original(self):
        assert self._render("do the thing", {}) == "do the thing"

    def test_includes_file_reads(self):
        ctx = {"file_reads": [{"path": "a.py", "content": "print('hi')"}]}
        result = self._render("fix it", ctx)
        assert "## Original user request" in result
        assert "fix it" in result
        assert "## Files read during session" in result
        assert "--- a.py ---" in result
        assert "print('hi')" in result

    def test_includes_tool_outputs(self):
        ctx = {"tool_outputs": ["Tool call: bash(pytest)", "Tool output: 2 passed"]}
        result = self._render("add tests", ctx)
        assert "## Tool output from session" in result
        assert "bash(pytest)" in result
        assert "2 passed" in result

    def test_includes_prior_assistant(self):
        ctx = {"prior_assistant": ["I'll start by reading the code", "Found the bug"]}
        result = self._render("fix the bug", ctx)
        assert "## Recent assistant context" in result
        assert "reading the code" in result
        assert "Found the bug" in result

    def test_includes_errors(self):
        ctx = {"errors": ["TypeError: expected int"]}
        result = self._render("debug this", ctx)
        assert "## Errors encountered" in result
        assert "TypeError" in result

    def test_all_sections_present(self):
        ctx = {
            "file_reads": [{"path": "f.py", "content": "code"}],
            "tool_outputs": ["Tool call: run"],
            "prior_assistant": ["thinking"],
            "errors": ["NameError"],
        }
        result = self._render("task", ctx)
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
        result = self._render("task", ctx)
        pos_request = result.index("Original user request")
        pos_files = result.index("Files read during session")
        pos_tools = result.index("Tool output from session")
        pos_assistant = result.index("Recent assistant context")
        pos_errors = result.index("Errors encountered")
        assert pos_request < pos_files < pos_tools < pos_assistant < pos_errors

    def test_truncates_large_file_content(self):
        ctx = {"file_reads": [{"path": "big.py", "content": "x" * 20_000}]}
        result = self._render("task", ctx)
        assert "... (truncated)" in result
        assert len(result) < 20_000 + 1000

    def test_budget_exceeded(self):
        large_content = "y" * 50_000
        ctx = {"file_reads": [{"path": "huge.py", "content": large_content}]}
        result = self._render("task", ctx, max_context_chars=1000)
        assert "context budget exceeded" in result

    def test_includes_file_edits(self):
        ctx = {"file_edits": [{"path": "mod.py", "content": "x=2"}]}
        result = self._render("task", ctx)
        assert "Files modified during session" in result
        assert "mod.py" in result

    def test_file_edits_path_only_when_no_content(self):
        ctx = {"file_edits": [{"path": "mod.py", "content": ""}]}
        result = self._render("task", ctx)
        assert "Files modified during session" in result
        assert "- mod.py" in result

    def test_includes_reasoning(self):
        ctx = {"reasoning": ["I will start by inspecting the module"]}
        result = self._render("task", ctx)
        assert "Recent assistant reasoning" in result
        assert "inspecting the module" in result


# ---------------------------------------------------------------------------
# agentic vs oneshot divergence (real end-to-end check)
# ---------------------------------------------------------------------------


class TestAgenticVsOneshotDivergence:
    """The trace has rich events; agentic output must differ from oneshot."""

    def _rich_single_turn_trace(self) -> dict:
        return {
            "type": "trace",
            "events": [
                {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": "Build the CLI"}},
                {"seq": 1, "kind": "reasoning", "payload": {"text": "Plan the package layout"}},
                {"seq": 2, "kind": "tool_call", "payload": {
                    "name": "bash", "input": '{"command": "mkdir pkg"}', "title": "Make package dir",
                }},
                {"seq": 3, "kind": "tool_result", "payload": {"name": "bash", "text": "(no output)"}},
                {"seq": 4, "kind": "file_edit", "payload": {"path": "pkg/cli.py", "new_content": "def main():\n    pass\n"}},
                {"seq": 5, "kind": "tool_call", "payload": {
                    "name": "bash", "input": '{"command": "pytest"}', "title": "Run tests",
                }},
                {"seq": 6, "kind": "tool_result", "payload": {"name": "bash", "text": "3 passed"}},
                {"seq": 7, "kind": "assistant", "payload": {"text": "Here is the CLI..."}},
            ],
        }

    def test_agentic_prompt_richer_than_oneshot(self):
        trace = self._rich_single_turn_trace()
        oneshot = extract_pairs(trace, "h", replay_mode="oneshot")[0]
        agentic = extract_pairs(trace, "h", replay_mode="agentic")[0]

        assert "agentic_context" not in oneshot
        assert "agentic_context" in agentic
        ctx = agentic["agentic_context"]
        assert "tool_outputs" in ctx
        assert "reasoning" in ctx
        assert "file_edits" in ctx

        oneshot_rendered = oneshot["prompt"]
        agentic_rendered = format_agentic_prompt(
            agentic["prompt"],
            agentic["agentic_context"],
            replay_target=REPLAY_TARGET_TOOL_AGENT,
        )
        assert oneshot_rendered != agentic_rendered
        assert len(agentic_rendered) > len(oneshot_rendered)
        assert "Original user request" in agentic_rendered
        assert any(
            marker in agentic_rendered
            for marker in ("Tool output", "Files modified", "reasoning")
        )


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
        first_ctx = first.get("agentic_context", {})
        assert "file_reads" in first_ctx
        assert any(fr["path"] == "src/main.py" for fr in first_ctx["file_reads"])
        assert "tool_outputs" in first_ctx
        assert "errors" in first_ctx
        assert "prior_assistant" not in first_ctx

        second = pairs[1]
        assert second["prompt"] == "Now add tests"
        ctx = second.get("agentic_context", {})
        # Strict per-turn scoping: second turn only sees events in its own
        # span.  tests/test_main.py was read during turn 1.  Turn 0's
        # tool_outputs / errors / file_reads are NOT visible here — they
        # belong to an earlier turn that has already been resolved.
        assert "file_reads" in ctx
        assert any(fr["path"] == "tests/test_main.py" for fr in ctx["file_reads"])
        assert all(
            fr["path"] != "src/main.py" for fr in ctx["file_reads"]
        ), "src/main.py was read during turn 0 — must not leak to turn 1"
        assert "tool_outputs" not in ctx, "tool_outputs belonged to turn 0"
        assert "errors" not in ctx, "errors belonged to turn 0"
        # prior_assistant is the one cross-turn channel — the prior turn's
        # final assistant reply is carried forward on purpose.
        assert "prior_assistant" in ctx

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
                {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": "Fix it"}},
                {"seq": 1, "kind": "file_read", "payload": {"path": "a.py", "content": "code"}},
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
        assert "continuing an in-progress coding session" not in y

    def test_agentic_uses_artifact_specific_contract(self):
        """Text-only agentic replay (the default) no longer wraps every
        test in ``AGENTIC_PREFIX``.  The continuation contract lives in
        the per-test ``vars.prompt`` where it's paired with the strict
        artifact-specific output-format block; the top-level template
        is a bare passthrough.  See
        ``TestPromptfooConfigAlignsRubricAndMetadataByArtifact.
        test_top_level_prompts_template_is_bare_passthrough`` for the
        full rationale.
        """
        pairs = self._make_pairs(with_agentic_context=True)
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(pairs, providers, replay_mode="agentic")
        # Generic continuation header must be gone from the YAML.
        assert "continuing an in-progress coding session" not in y
        # Per-test contract is present.
        assert "## Required output format" in y
        assert "Do not say \"I'll\"" in y or "Do not say \\\"I'll\\\"" in y
        assert "complete, self-contained answer" not in y

    def test_agentic_includes_context_in_prompt_vars(self):
        """Text-only default: modify-style prompts include the pre-mod
        starting code and an explicit required output format, but drop
        tool outputs and prior-assistant narration (both are post-hoc
        signal that leaks the agent's own solution to the replay model).
        """
        pairs = self._make_pairs(with_agentic_context=True)
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(pairs, providers, replay_mode="agentic")
        doc = yaml.safe_load(y)
        prompt_text = doc["tests"][0]["vars"]["prompt"]
        assert "Original user request" in prompt_text
        assert "Starting code" in prompt_text
        assert "api.py" in prompt_text
        assert "Required output format" in prompt_text
        assert "Tool output from session" not in prompt_text

    def test_tool_agent_target_includes_full_session(self):
        """``replay_target="tool_agent"`` preserves the legacy full-session
        render so future tool-using evaluators can still get every
        recorded section.
        """
        pairs = self._make_pairs(with_agentic_context=True)
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            pairs, providers,
            replay_mode="agentic",
            replay_target="tool_agent",
        )
        doc = yaml.safe_load(y)
        prompt_text = doc["tests"][0]["vars"]["prompt"]
        assert "Original user request" in prompt_text
        assert "Files read during session" in prompt_text
        assert "Tool output from session" in prompt_text
        assert "Recent assistant context" in prompt_text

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
        cr = CollectResult(
            run_hashes=["run1"], runs_with_trace=1, traces_loaded=1,
            traces_after_date_filter=1, skipped_runs=0, skipped_traces=0,
            trace_timestamps_utc=[],
            pairs=[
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
        with patch("tap.morph_adapter.MorphClient.ensure_available", return_value=True), patch(
            "tap.morph_adapter.MorphClient.collect_pairs", return_value=cr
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
        # Text-only agentic replay renders the top-level template as a
        # bare passthrough — the continuation contract is in each test.
        assert doc["prompts"][0].strip() == "{{prompt}}"
        prompt_text = doc["tests"][0]["vars"]["prompt"]
        assert "Original user request" in prompt_text
        assert "api.py" in prompt_text
        assert "## Required output format" in prompt_text

    def test_extract_default_is_oneshot(self, tmp_path):
        out = tmp_path / "out.yaml"
        cr = CollectResult(
            run_hashes=["run1"], runs_with_trace=1, traces_loaded=1,
            traces_after_date_filter=1, skipped_runs=0, skipped_traces=0,
            trace_timestamps_utc=[],
            pairs=[
                {
                    "prompt": "Fix the flaky test in auth and explain changes in detail.",
                    "response": "Use refresh_token and add tests.",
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
        cr = CollectResult(
            run_hashes=["run1"], runs_with_trace=1, traces_loaded=1,
            traces_after_date_filter=1, skipped_runs=0, skipped_traces=0,
            trace_timestamps_utc=[],
            pairs=[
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
        with patch("tap.morph_adapter.MorphClient.ensure_available", return_value=True), patch(
            "tap.morph_adapter.MorphClient.collect_pairs", return_value=cr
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
