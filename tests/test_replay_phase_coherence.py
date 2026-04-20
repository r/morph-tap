"""Regression tests for phase-aware agentic replay coherence.

Each user turn is classified as ``create`` / ``modify`` / ``fix`` /
``other`` from the original user prompt, and the generated replay
prompt must contain only the context appropriate for that single phase
(no mixing of clean state, edited state, demonstration output and
unrelated reasoning):

* ``create`` — shows new code; planning reasoning allowed.
* ``modify`` — shows ONLY clean pre-edit code + instruction.  No tool
  output, no multi-attempt edits, no reasoning.
* ``fix`` — shows buggy code + at most minimal failure signal; excludes
  demo / verification narration and test-fixture refactoring chatter.

These tests pin the contract that was broken by prior versions where
introduce-bug prompts leaked CLI demo output (``Added task 3...``) and
fix prompts included test-fixture rework reasoning.
"""

from __future__ import annotations

import json

from tap.morph_adapter import (
    _classify_turn_phase,
    _extract_agentic_context_from_events,
    _is_cli_demo_tool_output,
    _is_demo_reasoning,
    _is_file_listing_output,
    _is_test_refactor_reasoning,
)


# ---------------------------------------------------------------------------
# 1. Phase classification
# ---------------------------------------------------------------------------


class TestClassifyTurnPhase:

    def test_create_from_create_keyword(self):
        assert _classify_turn_phase(
            "Create a minimal Python CLI task manager package"
        ) == "create"

    def test_create_from_build_keyword(self):
        assert _classify_turn_phase("Build a small todo CLI.") == "create"

    def test_create_from_implement_keyword(self):
        assert _classify_turn_phase("Implement a JSON parser.") == "create"

    def test_modify_from_introduce_a_bug(self):
        assert _classify_turn_phase(
            "Introduce a bug in the `list` command so that it prints nothing"
        ) == "modify"

    def test_modify_from_break_the(self):
        assert _classify_turn_phase("Break the save function.") == "modify"

    def test_fix_from_fix_the(self):
        assert _classify_turn_phase("Fix the bug in the `list` command.") == "fix"

    def test_fix_from_debug_the(self):
        assert _classify_turn_phase("Debug the failing test.") == "fix"

    def test_fix_takes_priority_over_modify(self):
        # "Fix the bug" contains "the" but must NOT be classified as modify.
        assert _classify_turn_phase("Fix the bug.") == "fix"

    def test_other_for_vague_prompt(self):
        assert _classify_turn_phase("What does this codebase do?") == "other"

    def test_empty_prompt_is_other(self):
        assert _classify_turn_phase("") == "other"


# ---------------------------------------------------------------------------
# 2. Per-filter detection
# ---------------------------------------------------------------------------


class TestDemoReasoningDetection:

    def test_run_the_list_command_is_demo(self):
        assert _is_demo_reasoning(
            "Now I need to run the list command to demonstrate the failing "
            "behavior with the bug I just introduced."
        )

    def test_plain_diagnosis_is_not_demo(self):
        assert not _is_demo_reasoning(
            "Found the bug — the return statement at line 33 exits before "
            "the print loop."
        )


class TestTestRefactorDetection:

    def test_update_the_test_is_flagged(self):
        assert _is_test_refactor_reasoning(
            "The test failed because the output shows existing tasks from "
            "~/.pocket_tasks.json, so I need to update the test to use the "
            "test_file for both saving and loading tasks."
        )

    def test_plain_diagnosis_is_not_flagged(self):
        assert not _is_test_refactor_reasoning(
            "Found the bug — the early return exits before the print loop."
        )

    def test_add_a_test_for_is_flagged(self):
        # "Add a test for ..." is test-fixture work, not fix work.
        assert _is_test_refactor_reasoning(
            "Now I need to add a test for the list_tasks function to verify "
            "the fix works correctly."
        )


class TestCliDemoToolOutputDetection:

    def test_added_task_is_demo(self):
        assert _is_cli_demo_tool_output("Added task 3: Finish report")

    def test_list_output_is_demo(self):
        assert _is_cli_demo_tool_output("[ ] 1: Buy groceries\n[X] 2: Walk dog")

    def test_error_output_is_not_demo(self):
        assert not _is_cli_demo_tool_output(
            "Traceback (most recent call last):\n  File \"x.py\", line 1"
        )

    def test_test_failure_is_not_demo(self):
        # _TEST_RESULT_MARKERS includes "FAILED" / "passed"
        assert not _is_cli_demo_tool_output("FAILED test_list_tasks")


class TestFileListingDetection:

    def test_bare_listing_is_flagged(self):
        text = "/p/a.py\n/p/b.py\n/p/c.py"
        assert _is_file_listing_output(text)

    def test_tool_prefix_listing_is_flagged(self):
        # The agent's _tool_summary wraps the first line with a prefix —
        # we still need to recognise it as a file listing.
        text = (
            "Tool output (bash): /p/a.py\n/p/b.py\n/p/c.py"
        )
        assert _is_file_listing_output(text)

    def test_error_listing_is_not_flagged(self):
        text = "Traceback:\n  File \"/p/x.py\", line 1\nValueError: x"
        assert not _is_file_listing_output(text)

    def test_single_line_is_not_listing(self):
        assert not _is_file_listing_output("/p/a.py")


# ---------------------------------------------------------------------------
# 3. End-to-end phase coherence
# ---------------------------------------------------------------------------


def _read_result_event(path: str, content: str) -> dict:
    # Morph read tool_result shape: <path>...</path><content>\n1: line...
    lines = content.splitlines() or [""]
    numbered = "\n".join(f"{i + 1}: {ln}" for i, ln in enumerate(lines))
    return {
        "kind": "tool_result",
        "payload": {
            "text": f"<path>{path}</path><content>\n{numbered}\n</content>",
        },
    }


def _edit_event(path: str, old: str, new: str) -> dict:
    return {
        "kind": "file_edit",
        "payload": {
            "path": path,
            "new_content": new,
            "input": json.dumps({
                "filePath": path,
                "oldString": old,
                "newString": new,
            }),
        },
    }


def _reasoning_event(text: str) -> dict:
    return {"kind": "reasoning", "payload": {"text": text}}


def _tool_call_event(text: str) -> dict:
    return {"kind": "tool_call", "payload": {"text": text, "name": "bash"}}


def _assistant_event(text: str) -> dict:
    return {"kind": "assistant", "payload": {"text": text}}


def _user_event(text: str) -> dict:
    return {"kind": "user", "payload": {"text": text}}


# --- modify phase (introduce a bug) ---------------------------------------

_CLEAN = "def list_tasks():\n    for t in tasks:\n        print(t)\n"
_BUGGY = "def list_tasks():\n    return  # BUG\n    for t in tasks:\n        print(t)\n"


def _modify_trace() -> list[dict]:
    return [
        _user_event(
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist. Then: - add a task and show "
            "the failing behaviour."
        ),
        _reasoning_event("Let me read the file to find list_tasks."),
        _read_result_event("/p/app.py", _CLEAN),
        _edit_event("/p/app.py", _CLEAN, _BUGGY),
        _reasoning_event(
            "Now I need to run the list command to demonstrate the failing "
            "behavior with the bug I just introduced."
        ),
        _tool_call_event("Added task 1: Buy groceries"),
        _tool_call_event("[ ] 1: Buy groceries"),
        _assistant_event("Bug introduced; list prints nothing."),
    ]


class TestModifyPhaseCoherence:

    def test_modify_prompt_has_no_tool_output(self):
        ctx = _extract_agentic_context_from_events(_modify_trace(), turn_start=0, prev_turn_start=None)
        assert "tool_outputs" not in ctx, (
            "modify-phase prompts must not include CLI demo output"
        )

    def test_modify_prompt_has_no_reasoning(self):
        ctx = _extract_agentic_context_from_events(_modify_trace(), turn_start=0, prev_turn_start=None)
        assert "reasoning" not in ctx, (
            "modify-phase prompts should include ONLY clean code + instruction"
        )

    def test_modify_prompt_shows_clean_pre_bug_state(self):
        ctx = _extract_agentic_context_from_events(_modify_trace(), turn_start=0, prev_turn_start=None)
        all_file_content = json.dumps(
            ctx.get("file_reads", []) + ctx.get("file_edits", [])
        )
        assert "# BUG" not in all_file_content, (
            "modify-phase must show clean pre-edit state, not the buggy result"
        )
        assert "for t in tasks:" in all_file_content
        assert "print(t)" in all_file_content

    def test_modify_phase_is_recorded_in_context(self):
        ctx = _extract_agentic_context_from_events(_modify_trace(), turn_start=0, prev_turn_start=None)
        assert ctx.get("phase") == "modify"


# --- fix phase ------------------------------------------------------------


def _fix_trace() -> list[dict]:
    # The agent explores, finds the bug, fixes it, then drifts into test
    # refactoring rework.  Only the core fix context should survive.
    return [
        _user_event(
            "Fix the bug in the `list` command. Requirements: - identify "
            "the root cause - fix it with a minimal change."
        ),
        _reasoning_event("I need to find the bug in the `list` command."),
        _read_result_event("/p/app.py", _BUGGY),
        _reasoning_event(
            "Found the bug — the return statement at line 33 exits before "
            "the print loop."
        ),
        _reasoning_event(
            "Now I'll fix the bug by removing the early return statement."
        ),
        _edit_event("/p/app.py", _BUGGY, _CLEAN),
        # Drift into test-fixture rework (different path).
        _reasoning_event(
            "Now I need to add a test for the list_tasks function to "
            "verify the fix works correctly."
        ),
        _edit_event("/p/test_app.py", "", "def test_list_tasks(): ..."),
        _reasoning_event(
            "The test failed because the output shows existing tasks from "
            "~/.pocket_tasks.json, so I need to update the test to use the "
            "test_file for both saving and loading tasks."
        ),
        _tool_call_event("/p/app.py\n/p/test_app.py\n/p/__init__.py"),
        _assistant_event("All tests pass."),
    ]


class TestFixPhaseCoherence:

    def test_fix_prompt_phase_is_fix(self):
        ctx = _extract_agentic_context_from_events(_fix_trace(), turn_start=0, prev_turn_start=None)
        assert ctx.get("phase") == "fix"

    def test_fix_prompt_shows_buggy_code(self):
        ctx = _extract_agentic_context_from_events(_fix_trace(), turn_start=0, prev_turn_start=None)
        all_content = json.dumps(
            ctx.get("file_reads", []) + ctx.get("file_edits", [])
        )
        assert "# BUG" in all_content, (
            "fix-phase prompts must show the buggy pre-fix state"
        )

    def test_fix_prompt_excludes_test_refactor_reasoning(self):
        ctx = _extract_agentic_context_from_events(_fix_trace(), turn_start=0, prev_turn_start=None)
        reasoning_blob = "\n".join(ctx.get("reasoning", []))
        assert "update the test" not in reasoning_blob
        assert "add a test for" not in reasoning_blob
        assert "existing tasks from ~" not in reasoning_blob

    def test_fix_prompt_excludes_file_listing_tool_output(self):
        ctx = _extract_agentic_context_from_events(_fix_trace(), turn_start=0, prev_turn_start=None)
        tool_blob = "\n".join(ctx.get("tool_outputs", []))
        # File listing should not survive.
        assert "/p/test_app.py" not in tool_blob or "FAILED" in tool_blob, (
            "file-listing tool outputs must be dropped for fix-phase prompts"
        )

    def test_fix_prompt_does_not_extend_turn_into_test_rework(self):
        # The fix trace has a clear "verify the fix" boundary followed by
        # edits on a DIFFERENT path (test file).  The turn must NOT extend
        # past the boundary into that rework — the replay should scope to
        # the core fix edit on /p/app.py only.
        ctx = _extract_agentic_context_from_events(_fix_trace(), turn_start=0, prev_turn_start=None)
        edit_paths = {e["path"] for e in ctx.get("file_edits", [])}
        read_paths = {e["path"] for e in ctx.get("file_reads", [])}
        all_paths = edit_paths | read_paths
        assert "/p/test_app.py" not in all_paths, (
            "fix-phase turn must not extend into post-boundary test-fixture "
            "rework (different path signals drift, not iteration)"
        )


# --- bug iteration (modify phase that really is same-path rework) --------


_BUG_ATTEMPT_1 = "def list_tasks():\n    for t in tasks:\n        print(t)\n    return  # wrong\n"
_BUG_ATTEMPT_2 = "def list_tasks():\n    return  # BUG\n    for t in tasks:\n        print(t)\n"


def _modify_with_iteration_trace() -> list[dict]:
    # The agent introduces a bug, verifies, realises it's wrong, and
    # iterates — all on the SAME path.  Boundary skip should extend the
    # turn so the FINAL correct bug state is the one captured.
    return [
        _user_event("Introduce a bug in the list command."),
        _read_result_event("/p/app.py", _CLEAN),
        _edit_event("/p/app.py", _CLEAN, _BUG_ATTEMPT_1),
        _reasoning_event(
            "Let me verify the bug was introduced correctly by reading "
            "the modified file."
        ),
        _reasoning_event(
            "The bug I introduced doesn't actually prevent output; I need "
            "to re-introduce it properly."
        ),
        _edit_event("/p/app.py", _BUG_ATTEMPT_1, _BUG_ATTEMPT_2),
        _assistant_event("Bug now correctly introduced."),
    ]


class TestModifyPhaseSamePathIteration:

    def test_same_path_rework_still_extends_turn(self):
        ctx = _extract_agentic_context_from_events(
            _modify_with_iteration_trace(), turn_start=0, prev_turn_start=None,
        )
        assert ctx.get("phase") == "modify"
        # For modify, the snippet source should still be the PRE-edit read
        # state (clean code).  The fact that the turn extends past the
        # verify boundary for same-path iteration only matters for
        # choosing the RIGHT edit — but the starting-state priority still
        # wins over fallback new_content.
        all_content = json.dumps(
            ctx.get("file_reads", []) + ctx.get("file_edits", [])
        )
        assert "for t in tasks:" in all_content
        # And modify still suppresses reasoning entirely.
        assert "reasoning" not in ctx
