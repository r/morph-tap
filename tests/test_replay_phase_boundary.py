"""Intra-turn phase-boundary scoping regression tests.

These tests codify a second, stricter scoping contract on top of the turn
boundary: even within a single user turn, the agent's events can span two
phases — its CORE WORK (planning, edits, reads, initial diagnosis) and its
FOLLOW-UP (running tests to verify its own output, smoke-testing CLI
commands, cleanup, summarization).

For agentic replay to be a fair reproduction of the recorded workflow, only
the core-work events must end up in the prompt.  The follow-up events are
the agent validating ITS OWN output, not information the replay model needs
to produce the result.

This file was added in response to the pocket-tasks "create" prompt leaking
later outputs like ``Added task 3: Buy groceries`` and ``Marked task 1 as
done`` — smoke-tests the agent ran AFTER finishing the implementation.
"""

from __future__ import annotations

from tap.morph_adapter import (
    _extract_agentic_context_from_events,
    _is_phase_boundary_reasoning,
    _is_rework_reasoning,
)


# ---------------------------------------------------------------------------
# 1. Phase-boundary detector helper
# ---------------------------------------------------------------------------


class TestIsPhaseBoundaryReasoning:
    """Reasoning phrases that transition the agent from core work to
    verification/cleanup/summary must be detected.
    """

    def test_run_the_tests_marker(self):
        assert _is_phase_boundary_reasoning(
            "Now let me run the tests to verify everything works."
        )

    def test_let_me_test_marker(self):
        assert _is_phase_boundary_reasoning("Let me test the list command.")

    def test_let_me_also_test_marker(self):
        assert _is_phase_boundary_reasoning(
            "All tests pass. Let me also test the CLI commands "
            "to make sure they work end-to-end."
        )

    def test_verify_fix_marker(self):
        assert _is_phase_boundary_reasoning(
            "I need to verify the fix works correctly."
        )

    def test_verify_bug_marker(self):
        assert _is_phase_boundary_reasoning(
            "I need to verify the bug was introduced correctly by reading "
            "the modified file."
        )

    def test_summary_phrases_also_boundary(self):
        """Summary phrases are phase boundaries too (they signal completion)."""
        assert _is_phase_boundary_reasoning("All done. Let me provide a summary.")
        assert _is_phase_boundary_reasoning(
            "All CLI commands work correctly. Let me clean up the test tasks."
        )

    def test_primary_planning_not_a_boundary(self):
        """Primary planning reasoning is NOT a boundary — it's the core work."""
        assert not _is_phase_boundary_reasoning(
            "I need to create a minimal Python CLI task manager with add/list/done."
        )
        assert not _is_phase_boundary_reasoning(
            "Now I'll create the main module with the CLI commands."
        )

    def test_primary_diagnosis_not_a_boundary(self):
        """Diagnosis reasoning (finding the bug) is NOT a boundary."""
        assert not _is_phase_boundary_reasoning(
            "Found the bug - the return statement at line 33 exits before "
            "the print loop."
        )
        assert not _is_phase_boundary_reasoning(
            "Now I'll fix the bug by removing the early return statement."
        )

    def test_empty_text_not_a_boundary(self):
        assert not _is_phase_boundary_reasoning("")
        assert not _is_phase_boundary_reasoning("   ")


# ---------------------------------------------------------------------------
# 2. Rework-reasoning detector (demotes "let me refactor the test file")
# ---------------------------------------------------------------------------


class TestIsReworkReasoning:

    def test_let_me_refactor(self):
        assert _is_rework_reasoning(
            "I need to fix the test file - the load_tasks and save_tasks "
            "functions don't accept a file path parameter. "
            "Let me refactor the module to accept a file path and fix the tests."
        )

    def test_i_need_to_refactor(self):
        assert _is_rework_reasoning(
            "I need to refactor this function to take a file path argument."
        )

    def test_doesnt_accept(self):
        assert _is_rework_reasoning(
            "The function doesn't accept a path parameter, so I have to change it."
        )

    def test_update_the_test_file(self):
        """The exact phrase the pocket-tasks create trace used — reasoning
        about the agent's own just-written test file needing import fixes.
        """
        assert _is_rework_reasoning(
            "Now I need to update the test file to import the functions "
            "correctly and use the test file path."
        )

    def test_fix_the_test_file(self):
        assert _is_rework_reasoning(
            "I need to fix the test file because the load_tasks function "
            "doesn't accept a file path parameter."
        )

    def test_primary_diagnosis_not_rework(self):
        assert not _is_rework_reasoning(
            "Found the bug - the return statement at line 33 exits before the loop."
        )

    def test_primary_plan_not_rework(self):
        assert not _is_rework_reasoning(
            "I'll scaffold the CLI with commands add, list, and done."
        )


# ---------------------------------------------------------------------------
# 3. Intra-turn truncation in _extract_agentic_context_from_events
# ---------------------------------------------------------------------------


def _create_trace_events() -> list[dict]:
    """A synthetic trace that mirrors the pocket-tasks 'create' trace shape:
    core work (3 file edits) followed by a verification phase (run tests,
    smoke-test CLI, cleanup).  Only the core work should make it into the
    agentic context.
    """
    return [
        {"seq": 0, "kind": "user", "payload": {
            "text": "Create a minimal Python CLI task manager.",
        }},
        {"seq": 1, "kind": "reasoning", "payload": {
            "text": "I'll scaffold a CLI package with add/list/done commands.",
        }},
        {"seq": 2, "kind": "assistant", "payload": {
            "text": "I'll create a minimal Python CLI task manager package.",
        }},
        {"seq": 3, "kind": "file_edit", "payload": {
            "path": "pkg/__main__.py",
            "new_content": "def main():\n    print('core')\n",
        }},
        {"seq": 4, "kind": "file_edit", "payload": {
            "path": "pkg/__init__.py", "new_content": "",
        }},
        {"seq": 5, "kind": "file_edit", "payload": {
            "path": "pkg/test_task_manager.py",
            "new_content": "def test_something():\n    assert True\n",
        }},
        # --- Verification phase boundary: "Now let me run the tests ..."
        {"seq": 6, "kind": "reasoning", "payload": {
            "text": "Now let me run the tests to verify everything works.",
        }},
        {"seq": 7, "kind": "tool_result", "payload": {
            "name": "bash", "output": "zsh:1: command not found: python",
        }},
        {"seq": 8, "kind": "reasoning", "payload": {
            "text": "Let me also test the CLI commands end-to-end.",
        }},
        {"seq": 9, "kind": "tool_result", "payload": {
            "name": "bash", "output": "Added task 3: Buy groceries",
        }},
        {"seq": 10, "kind": "tool_result", "payload": {
            "name": "bash",
            "output": "[ ] 1: fix bug\n[ ] 2: Test task 1\n[ ] 3: Buy groceries",
        }},
        {"seq": 11, "kind": "tool_result", "payload": {
            "name": "bash",
            "output": ("Marked task 1 as done.\n[X] 1: fix bug\n"
                        "[ ] 2: Test task 1\n[ ] 3: Buy groceries"),
        }},
        {"seq": 12, "kind": "reasoning", "payload": {
            "text": "All done. Let me provide a summary.",
        }},
        {"seq": 13, "kind": "assistant", "payload": {
            "text": "Created the pocket_tasks package with commands add/list/done.",
        }},
    ]


class TestCreateTurnDoesNotIncludeSmokeTests:
    """Regression for the pocket-tasks 'create' prompt contamination."""

    def test_no_zsh_not_found_tool_output(self):
        ctx = _extract_agentic_context_from_events(
            _create_trace_events(), turn_start=0, prev_turn_start=None,
        )
        flat = repr(ctx)
        assert "command not found: python" not in flat, (
            "zsh not-found output is a verification-phase artifact"
        )

    def test_no_added_task_smoke_test(self):
        ctx = _extract_agentic_context_from_events(
            _create_trace_events(), turn_start=0, prev_turn_start=None,
        )
        flat = repr(ctx)
        assert "Added task 3" not in flat, (
            "'Added task 3: Buy groceries' is a smoke-test after core work"
        )

    def test_no_marked_done_smoke_test(self):
        ctx = _extract_agentic_context_from_events(
            _create_trace_events(), turn_start=0, prev_turn_start=None,
        )
        flat = repr(ctx)
        assert "Marked task 1 as done" not in flat
        assert "[X] 1: fix bug" not in flat

    def test_no_list_output_smoke_test(self):
        ctx = _extract_agentic_context_from_events(
            _create_trace_events(), turn_start=0, prev_turn_start=None,
        )
        flat = repr(ctx)
        assert "2: Test task 1" not in flat

    def test_core_file_edits_still_included(self):
        """The truncation must not also strip the core work."""
        ctx = _extract_agentic_context_from_events(
            _create_trace_events(),
            turn_start=0, prev_turn_start=None,
            max_file_edits=3,
        )
        paths = [e["path"] for e in ctx.get("file_edits", [])]
        assert "pkg/__main__.py" in paths, (
            "primary edit (__main__.py) must survive phase-boundary truncation"
        )
        assert "pkg/test_task_manager.py" in paths

    def test_verification_reasoning_excluded(self):
        """Reasoning AFTER the verification boundary must be dropped."""
        ctx = _extract_agentic_context_from_events(
            _create_trace_events(),
            turn_start=0, prev_turn_start=None,
            max_reasoning=3,
        )
        reasoning = ctx.get("reasoning", [])
        assert not any("run the tests to verify" in r.lower() for r in reasoning)
        assert not any("test the CLI commands" in r for r in reasoning)
        assert not any("provide a summary" in r for r in reasoning)


# ---------------------------------------------------------------------------
# 4. Bug/fix trace shapes should not leak verification loops either
# ---------------------------------------------------------------------------


def _bug_trace_events() -> list[dict]:
    """Mirrors the pocket-tasks 'introduce a bug' trace shape: the agent
    introduces a bug, then runs the CLI to demonstrate it.  The demonstration
    outputs (``Added task 1``, ``[ ] 1: ...``) must not end up in the prompt.
    """
    return [
        {"seq": 0, "kind": "user", "payload": {
            "text": "Introduce a bug in the `list` command.",
        }},
        {"seq": 1, "kind": "reasoning", "payload": {
            "text": "I'll introduce a bug by adding an early return statement.",
        }},
        {"seq": 2, "kind": "file_read", "payload": {
            "path": "pkg/__main__.py",
            "text": "def list_tasks():\n    for t in tasks: print(t)\n",
        }},
        {"seq": 3, "kind": "file_edit", "payload": {
            "path": "pkg/__main__.py",
            "new_content": "def list_tasks():\n    return  # BUG\n    for t in tasks: print(t)\n",
        }},
        # --- Verification boundary
        {"seq": 4, "kind": "reasoning", "payload": {
            "text": "I need to verify the bug was introduced correctly.",
        }},
        {"seq": 5, "kind": "tool_result", "payload": {
            "name": "bash", "output": "Added task 1: Buy groceries",
        }},
        {"seq": 6, "kind": "tool_result", "payload": {
            "name": "bash", "output": "[ ] 1: Buy groceries",
        }},
        {"seq": 7, "kind": "assistant", "payload": {"text": "Bug introduced."}},
    ]


class TestBugTurnDoesNotIncludeDemonstration:

    def test_no_cli_demo_tool_output(self):
        ctx = _extract_agentic_context_from_events(
            _bug_trace_events(), turn_start=0, prev_turn_start=None,
        )
        flat = repr(ctx)
        assert "Added task 1" not in flat
        assert "[ ] 1: Buy groceries" not in flat

    def test_pre_bug_clean_state_shown_not_post_bug_edit(self):
        """For an introduce-bug turn the replay prompt shows the CLEAN
        pre-bug state (what the agent started from), not the bug the
        agent introduced.  Showing the agent's bug would leak the
        expected solution to the replay model.
        """
        ctx = _extract_agentic_context_from_events(
            _bug_trace_events(), turn_start=0, prev_turn_start=None,
        )
        reads = ctx.get("file_reads", [])
        edits = ctx.get("file_edits", [])
        assert any(r["path"] == "pkg/__main__.py" for r in reads)
        read = next(r for r in reads if r["path"] == "pkg/__main__.py")
        # Clean pre-bug code appears.
        assert "for t in tasks" in read["content"]
        # The agent's bug must NOT leak into the prompt.
        assert "return  # BUG" not in read["content"]
        # And the post-bug new_content must not be picked up separately.
        for e in edits:
            assert "return  # BUG" not in e["content"]


def _fix_trace_events() -> list[dict]:
    """Mirrors the pocket-tasks 'fix the bug' trace shape: diagnose, fix,
    add tests, iterate on test fixture (in-turn rework), then a verification
    phase.  Rework reasoning should be demoted, and post-verification events
    should be truncated.
    """
    return [
        {"seq": 0, "kind": "user", "payload": {"text": "Fix the bug in the list command."}},
        {"seq": 1, "kind": "reasoning", "payload": {
            "text": ("Found the bug - the return statement at line 33 exits before "
                     "the print loop."),
        }},
        {"seq": 2, "kind": "file_read", "payload": {
            "path": "pkg/__main__.py",
            "text": "def list_tasks():\n    return\n    for t in tasks: print(t)\n",
        }},
        {"seq": 3, "kind": "assistant", "payload": {
            "text": "Found the bug in list_tasks().",
        }},
        {"seq": 4, "kind": "reasoning", "payload": {
            "text": "Now I'll fix the bug by removing the early return statement.",
        }},
        {"seq": 5, "kind": "file_edit", "payload": {
            "path": "pkg/__main__.py",
            "new_content": "def list_tasks():\n    for t in tasks: print(t)\n",
        }},
        # --- Verification boundary
        {"seq": 6, "kind": "reasoning", "payload": {
            "text": "Now I need to run the tests to verify the fix works correctly.",
        }},
        {"seq": 7, "kind": "tool_result", "payload": {
            "name": "bash", "output": "zsh:1: command not found: python",
        }},
        {"seq": 8, "kind": "tool_result", "payload": {
            "name": "bash", "output": "Added task 1: test",
        }},
        {"seq": 9, "kind": "assistant", "payload": {"text": "All 5 tests pass."}},
    ]


class TestFixTurnTruncatesAtVerification:

    def test_fix_turn_excludes_verification_tool_outputs(self):
        ctx = _extract_agentic_context_from_events(
            _fix_trace_events(), turn_start=0, prev_turn_start=None,
        )
        flat = repr(ctx)
        assert "command not found: python" not in flat
        assert "Added task 1" not in flat

    def test_fix_turn_includes_diagnosis_reasoning(self):
        ctx = _extract_agentic_context_from_events(
            _fix_trace_events(),
            turn_start=0, prev_turn_start=None, max_reasoning=2,
        )
        reasoning = ctx.get("reasoning", [])
        assert any("Found the bug" in r for r in reasoning)

    def test_fix_turn_shows_buggy_pre_fix_state(self):
        """For a fix-bug turn the replay prompt must show the BUGGY
        pre-fix state (what the model is supposed to fix), not the
        agent's already-applied fix.  The buggy early-return line must
        be present in the snippet.
        """
        ctx = _extract_agentic_context_from_events(
            _fix_trace_events(), turn_start=0, prev_turn_start=None,
        )
        reads = ctx.get("file_reads", [])
        edits = ctx.get("file_edits", [])
        assert any(r["path"] == "pkg/__main__.py" for r in reads)
        read = next(r for r in reads if r["path"] == "pkg/__main__.py")
        # Buggy early return is present — the model needs to see it.
        assert "return\n" in read["content"]
        assert "for t in tasks" in read["content"]
        # The agent's fix must not leak.
        assert "def list_tasks():\n    for t in tasks: print(t)\n" != read["content"]
        for e in edits:
            # No edit entry should shadow the pre-fix state for this path.
            assert e["path"] != "pkg/__main__.py"


# ---------------------------------------------------------------------------
# 5. Rework reasoning is demoted
# ---------------------------------------------------------------------------


class TestReworkReasoningDemoted:
    """When the top-scored reasoning would be an in-turn rework about the
    agent's OWN just-written code (e.g. "let me refactor the test file"),
    the scorer should prefer the initial plan/diagnosis instead.
    """

    def test_primary_plan_beats_rework(self):
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "Create the CLI"}},
            {"seq": 1, "kind": "reasoning", "payload": {
                "text": "I'll scaffold the CLI with add/list/done commands.",
            }},
            {"seq": 2, "kind": "file_edit", "payload": {
                "path": "pkg/main.py", "new_content": "print('x')",
            }},
            {"seq": 3, "kind": "reasoning", "payload": {
                "text": ("I need to fix the test file - the functions don't accept "
                         "a path parameter. Let me refactor the module."),
            }},
            {"seq": 4, "kind": "file_edit", "payload": {
                "path": "pkg/main.py", "new_content": "print('y')",
            }},
            {"seq": 5, "kind": "assistant", "payload": {"text": "done"}},
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None, max_reasoning=1,
        )
        reasoning = ctx.get("reasoning", [])
        assert len(reasoning) == 1
        assert "scaffold the CLI" in reasoning[0], (
            "primary plan should beat in-turn rework reasoning in scoring"
        )
        assert "refactor the module" not in reasoning[0]


# ---------------------------------------------------------------------------
# 6. file_edit recency selection picks latest edits, not insertion order
# ---------------------------------------------------------------------------


class TestFileEditRecencySelection:
    """With ``max_file_edits=2`` and 3 edited paths, the 2 most recently
    edited files must be kept — not the first 2 by dict insertion order.
    """

    def test_keeps_most_recently_edited_files(self):
        """Top-N edit selection uses last-seen index as the recency signal.
        When a path is re-edited later in the turn, it must bump into
        the top-N.  Subsequent re-edits carry an ``oldString`` pointing
        to the prior state — so the snippet shown for re-edited paths is
        the buggy PRE-re-edit content (starting point for that sub-turn).
        """
        import json as _json

        def _edit(path: str, old: str, new: str, seq: int) -> dict:
            return {
                "seq": seq, "kind": "file_edit",
                "payload": {
                    "path": path,
                    "new_content": new,
                    "input": _json.dumps({
                        "filePath": path,
                        "oldString": old,
                        "newString": new,
                    }),
                },
            }

        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "edit stuff"}},
            _edit("a.py", old="", new="a v1", seq=1),
            _edit("b.py", old="", new="b v1", seq=2),
            _edit("c.py", old="", new="c v1", seq=3),
            _edit("a.py", old="a v1", new="a v2", seq=4),
            {"seq": 5, "kind": "assistant", "payload": {"text": "done"}},
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None, max_file_edits=2,
        )
        paths = [e["path"] for e in ctx.get("file_edits", [])]
        assert set(paths) == {"a.py", "c.py"}, (
            f"expected top-2 by recency to be {{'a.py', 'c.py'}}, got {paths}"
        )
        a = next(e for e in ctx["file_edits"] if e["path"] == "a.py")
        # First creation content (v1) wins over the later oldString
        # "a v1" because new_content_creation has higher priority than
        # oldString.  The snippet shown is the file as first written.
        assert a["content"] == "a v1", (
            "first-creation new_content should win over later oldString "
            "for pure creation turns"
        )


# ---------------------------------------------------------------------------
# 7. Single-turn trace followed by later unrelated events
# ---------------------------------------------------------------------------


class TestLaterUnrelatedEventsDoNotLeak:
    """Callers that pass an explicit ``turn_end`` (e.g. the next user event)
    must never see events from after ``turn_end``, even when those events
    happen to be in the same flat trace list.
    """

    def test_events_after_turn_end_ignored(self):
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "do task A"}},
            {"seq": 1, "kind": "reasoning", "payload": {
                "text": "I'll do task A directly.",
            }},
            {"seq": 2, "kind": "file_edit", "payload": {
                "path": "a.py", "new_content": "A",
            }},
            {"seq": 3, "kind": "assistant", "payload": {"text": "A done"}},
            # These events are conceptually in a later turn — caller
            # passes turn_end=4 to scope to the first turn.
            {"seq": 4, "kind": "user", "payload": {"text": "do task B"}},
            {"seq": 5, "kind": "file_edit", "payload": {
                "path": "b.py", "new_content": "B LEAK",
            }},
            {"seq": 6, "kind": "tool_result", "payload": {
                "name": "bash", "output": "B SMOKE TEST OUTPUT",
            }},
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None, turn_end=4,
        )
        flat = repr(ctx)
        assert "B LEAK" not in flat, "later-turn edit must not leak"
        assert "B SMOKE TEST OUTPUT" not in flat, "later-turn output must not leak"
        paths = [e["path"] for e in ctx.get("file_edits", [])]
        assert paths == ["a.py"]
