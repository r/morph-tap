"""Turn-boundary scoping and continuation-framed prompt regression tests.

These tests codify the agentic-replay contract:

1. Each turn's extracted context is strictly scoped to that turn's span —
   events from earlier or later turns never leak into a given turn's prompt.
2. The agentic replay prefix frames the task as a CONTINUATION of a recorded
   workspace state, not a fresh task to answer, and explicitly forbids
   restarting or narrating intent.
3. The rendered agentic prompt includes a concrete "produce the next result"
   task footer so the model knows to output code/fix/patch directly.
4. Oneshot mode is unchanged by any of these refinements.
"""

from __future__ import annotations

from unittest.mock import patch

from click.testing import CliRunner

from tap.cli import cli
from tap.extract import extract_pairs
from tap.morph_adapter import CollectResult, _extract_agentic_context_from_events
from tap.promptfoo import generate_promptfoo_config, parse_provider
from tap.replay import AGENTIC_PREFIX, format_agentic_prompt


# ---------------------------------------------------------------------------
# 1. Turn-boundary scoping
# ---------------------------------------------------------------------------


class TestCreateTurnDoesNotLeakLaterEvents:
    """The pocket-tasks create turn must not contain downstream bug/fix
    events that happened in a later session.
    """

    def _multi_turn_events(self) -> list[dict]:
        return [
            {"seq": 0, "kind": "user", "payload": {"text": "Create the task manager"}},
            {"seq": 1, "kind": "reasoning", "payload": {"text": "I'll scaffold a CLI"}},
            {"seq": 2, "kind": "file_edit", "payload": {
                "path": "pkg/__main__.py", "new_content": "def main():\n    pass\n",
            }},
            {"seq": 3, "kind": "tool_result", "payload": {
                "name": "bash", "output": "tests passed",
            }},
            {"seq": 4, "kind": "assistant", "payload": {"text": "Created the manager."}},
            # --- Next turn: a DIFFERENT task introduces a bug.
            {"seq": 5, "kind": "user", "payload": {"text": "Introduce a bug in list"}},
            {"seq": 6, "kind": "file_edit", "payload": {
                "path": "pkg/__main__.py", "new_content": "return  # BUG",
            }},
            {"seq": 7, "kind": "tool_result", "payload": {
                "name": "bash", "output": "FAILED: list returns nothing",
            }},
            {"seq": 8, "kind": "error", "payload": {"text": "ListError: empty output"}},
            {"seq": 9, "kind": "assistant", "payload": {"text": "Bug introduced."}},
            # --- Next turn: fix the bug.
            {"seq": 10, "kind": "user", "payload": {"text": "Fix the bug"}},
            {"seq": 11, "kind": "reasoning", "payload": {"text": "Remove early return"}},
            {"seq": 12, "kind": "file_edit", "payload": {
                "path": "pkg/__main__.py", "new_content": "for t in tasks: print(t)",
            }},
            {"seq": 13, "kind": "assistant", "payload": {"text": "Fixed."}},
        ]

    def test_create_turn_context_has_no_bug_or_fix_content(self):
        events = self._multi_turn_events()
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None, turn_end=5,
        )
        flat = repr(ctx)
        assert "BUG" not in flat, "create turn must not see the bug edit"
        assert "FAILED" not in flat, "create turn must not see the failing test output"
        assert "ListError" not in flat, "create turn must not see the bug error"
        assert "Remove early return" not in flat, "create turn must not see the fix reasoning"

    def test_bug_turn_context_has_no_fix_content(self):
        events = self._multi_turn_events()
        ctx = _extract_agentic_context_from_events(
            events, turn_start=5, prev_turn_start=0, turn_end=10,
        )
        flat = repr(ctx)
        assert "Remove early return" not in flat
        assert "for t in tasks" not in flat

    def test_fix_turn_context_includes_only_fix_events(self):
        events = self._multi_turn_events()
        ctx = _extract_agentic_context_from_events(
            events, turn_start=10, prev_turn_start=5, turn_end=14,
        )
        edits = ctx.get("file_edits", [])
        assert len(edits) == 1
        assert "for t in tasks" in edits[0]["content"]
        # Reasoning should be the fix-turn reasoning, not the bug-turn's.
        reasoning = ctx.get("reasoning", [])
        assert any("Remove early return" in r for r in reasoning)
        assert not any("scaffold" in r for r in reasoning)


class TestEventsAfterFinalAssistantDropped:
    """Events AFTER the final assistant reply inside a turn are post-hoc
    trailing activity and must not contaminate the prompt.
    """

    def test_post_final_assistant_reasoning_dropped(self):
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "fix it"}},
            {"seq": 1, "kind": "reasoning", "payload": {
                "text": "Root cause: handle closed before read.",
            }},
            {"seq": 2, "kind": "assistant", "payload": {"text": "done"}},
            {"seq": 3, "kind": "reasoning", "payload": {
                "text": "Let me provide a summary for the user.",
            }},
            {"seq": 4, "kind": "tool_result", "payload": {
                "name": "bash", "output": "stray-postamble-output",
            }},
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None,
        )
        reasoning = ctx.get("reasoning", [])
        assert any("Root cause" in r for r in reasoning)
        assert not any("summary" in r.lower() for r in reasoning)

        tools = ctx.get("tool_outputs", [])
        assert not any("stray-postamble" in t for t in tools), (
            "tool output AFTER the final assistant reply is trailing activity"
        )


# ---------------------------------------------------------------------------
# 2. Continuation-framed instruction
# ---------------------------------------------------------------------------


class TestAgenticPrefixContinuationFraming:

    def test_prefix_frames_as_continuation_not_fresh_task(self):
        assert "continuing an in-progress" in AGENTIC_PREFIX
        assert "recorded workspace state" in AGENTIC_PREFIX
        assert "replaying an agentic coding session" not in AGENTIC_PREFIX

    def test_prefix_forbids_restart_and_narration(self):
        assert "Do not restart the task from scratch" in AGENTIC_PREFIX
        assert "Do not describe what you plan to do" in AGENTIC_PREFIX
        assert "Do not say \"I'll\"" in AGENTIC_PREFIX

    def test_prefix_asks_for_concrete_output(self):
        assert "Produce the concrete next result directly" in AGENTIC_PREFIX
        assert "provide the code change directly" in AGENTIC_PREFIX
        assert "provide the fix directly" in AGENTIC_PREFIX

    def test_prefix_incorporates_tests_into_solution(self):
        assert "incorporate that into the solution" in AGENTIC_PREFIX
        assert "rather than restating the plan" in AGENTIC_PREFIX


# ---------------------------------------------------------------------------
# 3. Directive task footer
# ---------------------------------------------------------------------------


class TestAgenticTaskFooter:
    """Task footer contract.

    The footer codifies three requirements:

    1. The recorded state is framed as ``## Task`` (not as a fresh
       prompt), so the model can't miss that context exists.
    2. The original user request is quoted inline in the footer so the
       model doesn't drift into a generic answer.
    3. The footer explicitly forbids "I'll …" narration and clarifying
       questions, because a Qwen-class coder will otherwise reliably
       emit those and fail the downstream assertion.

    Under the text-only default the "concrete next result" phrasing is
    per-artifact (diff / full file / diagnosis + snippet).  The legacy
    ``tool_agent`` render keeps the generic
    "Continue from the recorded state" + "Produce the concrete next
    result directly" footer; we exercise both contracts here.
    """

    def test_text_only_footer_is_artifact_scoped(self):
        """Under the contract-first text-only rendering the strict
        "Return ONLY …" block opens the prompt and the original
        request + starting code follow it.  The artifact-specific
        contract (FIX_BUG → minimal unified diff) and the no-narration
        clauses live in that opening block.
        """
        ctx = {"file_edits": [{"path": "a.py", "content": "code"}]}
        out = format_agentic_prompt("Fix the bug in list", ctx)
        assert out.startswith("## Required output format")
        contract_end = out.index("## Original user request")
        contract = out[:contract_end]
        # Artifact classified as FIX_BUG → minimal-patch contract.
        assert "Return ONLY a unified diff" in contract
        assert "minimally fixes the bug" in contract
        assert "Do not narrate" in contract
        assert "Do not say \"I'll\"" in contract
        assert "Do not restart from scratch" in contract
        # The original user request is surfaced AFTER the contract,
        # not in a footer.
        assert "Fix the bug in list" in out[contract_end:]

    def test_tool_agent_footer_is_generic_continuation(self):
        ctx = {"file_edits": [{"path": "a.py", "content": "code"}]}
        out = format_agentic_prompt(
            "Fix the bug in list", ctx, replay_target="tool_agent",
        )
        assert "## Task" in out
        task_start = out.index("## Task")
        footer = out[task_start:]
        assert "Continue from the recorded state" in footer
        assert "Fix the bug in list" in footer
        assert "Produce the concrete next result directly" in footer
        assert "Do not narrate intent" in footer
        assert "do not restart from" in footer

    def test_footer_omitted_when_no_context(self):
        out = format_agentic_prompt("just a request", {})
        assert out == "just a request"


# ---------------------------------------------------------------------------
# 4. End-to-end: generated YAML reflects continuation framing
# ---------------------------------------------------------------------------


class TestAgenticYamlContinuationFraming:

    def _pair(self) -> dict:
        return {
            "prompt": "Fix the bug in the list command.",
            "response": "Fixed it.",
            "timestamp": "2026-04-18T12:00:00Z",
            "trace_hash": "abc",
            "agentic_context": {
                "file_edits": [{"path": "pkg/__main__.py", "content": "return"}],
                "tool_outputs": ["Tool output (bash): FAILED assertion"],
                "reasoning": ["Root cause is the early return statement."],
            },
        }

    def test_yaml_prefix_is_continuation_framed(self):
        """For text-only replay (the default) the generated YAML ships
        the artifact-specific contract in the per-test ``vars.prompt``
        and leaves the top-level ``prompts:`` template as a bare
        ``{{prompt}}`` passthrough.

        The old contract wrapped every test in ``AGENTIC_PREFIX``; that
        turned out to double-frame the prompt and weakened the strict
        per-artifact output contract below (the model saw a generic
        "continue the session" header first and drifted into narration
        despite the strict per-test instructions).  This test pins the
        new invariant: the generic continuation header is GONE from
        text-only YAML and the per-test prompts lead with the strict
        ``## Required output format`` contract, followed by
        ``## Original user request`` and the starting-code sections.
        """
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            [self._pair()], providers, replay_mode="agentic",
        )
        # Generic header is gone.
        assert "continuing an in-progress coding session" not in y
        assert "Produce the concrete next result directly" not in y
        # The per-test prompt leads with the strict output contract
        # and still includes the original user request.
        assert "## Required output format" in y
        assert "## Original user request" in y
        # No-narration language migrates into the per-artifact
        # contract block instead of the top-level prefix.
        assert "Do not restart from scratch" in y
        assert "Do not narrate" in y

    def test_yaml_does_not_invite_narration(self):
        """The generated YAML must not contain any phrasing that invites
        the model to narrate ("I'll...", "Let me..."). Under text-only
        replay the no-narration clauses live in the per-test Task block
        (``_task_block_for_artifact``) rather than the top-level
        continuation prefix.
        """
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            [self._pair()], providers, replay_mode="agentic",
        )
        assert "Do not say \"I'll\"" in y or "Do not say \\\"I'll\\\"" in y
        assert "Do not narrate" in y

    def test_yaml_oneshot_mode_unchanged(self):
        """Continuation framing must not affect oneshot output."""
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            [self._pair()], providers, replay_mode="oneshot",
        )
        assert "continuing an in-progress coding session" not in y
        assert "Do not restart the task from scratch" not in y


# ---------------------------------------------------------------------------
# 5. CLI integration check
# ---------------------------------------------------------------------------


class TestCLIAgenticBoundary:
    """A CLI invocation with an agentic pair produces a YAML whose rendered
    prompt obeys the continuation contract (prefix framing + task footer).
    """

    def _invoke_agentic(self, tmp_path, pair: dict):
        import yaml

        out = tmp_path / "agentic.yaml"
        cr = CollectResult(
            run_hashes=["run1"], runs_with_trace=1, traces_loaded=1,
            traces_after_date_filter=1, skipped_runs=0, skipped_traces=0,
            trace_timestamps_utc=[], pairs=[pair],
        )
        with patch(
            "tap.morph_adapter.MorphClient.ensure_available", return_value=True,
        ), patch(
            "tap.morph_adapter.MorphClient.collect_pairs", return_value=cr,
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
        assert result.exit_code == 0, result.output
        return yaml.safe_load(out.read_text())

    def test_cli_agentic_output_is_text_only_framed(self, tmp_path):
        """Default CLI invocation uses the text-only replay target.

        The system prefix still frames the session as a continuation
        (so the model doesn't restart from scratch), but the per-test
        prompt body adopts the artifact-specific text-only contract:
        buggy starting state, failure signal (when present), and an
        explicit unified-diff output format.
        """
        pair = {
            "prompt": "Fix the bug in list",
            "response": "Fixed.",
            "timestamp": "2026-04-18T10:00:00Z",
            "trace_hash": "h1",
            "agentic_context": {
                "file_edits": [{
                    "path": "pkg/__main__.py",
                    "content": "for t in tasks: print(t)",
                }],
                "tool_outputs": ["Tool output (bash): All tests passed."],
                "errors": ["AssertionError: expected 3 tasks, got 0"],
                "reasoning": ["The root cause is the early return statement."],
            },
        }
        doc = self._invoke_agentic(tmp_path, pair)
        template = doc["prompts"][0]
        # The top-level template for text-only replay is a bare
        # passthrough — every continuation cue lives in the per-test
        # prompt body where it is paired with the strict artifact
        # contract.
        assert template.strip() == "{{prompt}}"
        assert "continuing an in-progress coding session" not in template

        prompt = doc["tests"][0]["vars"]["prompt"]
        assert prompt.startswith("## Required output format")
        assert "## Original user request" in prompt
        assert "Fix the bug in list" in prompt
        assert "unified diff" in prompt
        # Reasoning is agent-internal leakage under text-only: it
        # contains the solution ("root cause is …") and must NOT ship
        # to the replay model.
        assert "root cause" not in prompt.lower()

    def test_cli_agentic_output_is_focused_not_fresh(self, tmp_path):
        """The rendered prompt must include recorded-state sections and
        an artifact-specific Task footer, not read like a fresh task
        statement.
        """
        pair = {
            "prompt": "Fix the bug",
            "response": "Fixed.",
            "timestamp": "2026-04-18T10:00:00Z",
            "trace_hash": "h1",
            "agentic_context": {
                "file_edits": [{"path": "pkg/__main__.py", "content": "fixed"}],
            },
        }
        doc = self._invoke_agentic(tmp_path, pair)
        prompt = doc["tests"][0]["vars"]["prompt"]
        assert prompt.startswith("## Required output format")
        assert "## Original user request" in prompt
        # Under text-only, file_edits for FIX_BUG render as "Starting
        # code (from recorded edit region)" — a deliberate rename so
        # the model understands this is the buggy state, not a
        # post-fix snapshot.
        assert "## Starting code" in prompt
        assert "pkg/__main__.py" in prompt
        # Generic "produce the next result" is a tool_agent-only line.
        assert "Produce the concrete next result" not in prompt


# ---------------------------------------------------------------------------
# 6. Oneshot preservation
# ---------------------------------------------------------------------------


class TestOneshotUnchanged:

    def test_oneshot_pair_extraction_unchanged(self):
        """Agentic changes must not affect oneshot extraction for a trace
        that contains rich agentic events."""
        events = [
            {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": "Fix it"}},
            {"seq": 1, "kind": "reasoning", "payload": {"text": "plan"}},
            {"seq": 2, "kind": "file_edit", "payload": {"path": "a.py", "new_content": "code"}},
            {"seq": 3, "kind": "tool_result", "payload": {"name": "bash", "output": "pass"}},
            {"seq": 4, "kind": "assistant", "payload": {"text": "done"}},
        ]
        trace = {"type": "trace", "events": events}
        pairs = extract_pairs(trace, "h", replay_mode="oneshot")
        assert len(pairs) == 1
        pair = pairs[0]
        assert pair["prompt"] == "Fix it"
        assert pair["response"] == "done"
        # Oneshot pairs never carry agentic_context.
        assert "agentic_context" not in pair
