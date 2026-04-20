"""Regression tests for file-snippet selection in agentic replay.

These tests pin down the contract for which content source supplies the
file snippet that ends up in the replay prompt.  Each test reflects a
real failure mode observed in generated ``eval-qwen.yaml`` files:

* A fix-bug prompt that stopped at ``for task in tasks:`` because we
  showed ``file_edit.new_content`` (a partial region of the fixed file)
  instead of the full buggy pre-fix state.
* An introduce-bug prompt that already contained the agent's bug
  because we picked the post-edit ``new_content`` instead of the clean
  pre-edit state.

The implementation is expected to consume Morph's real event payload
shape:

* ``file_edit.payload.input`` — a JSON string with ``oldString`` and
  ``newString`` pairs (the pre- and post-edit text, respectively).
* ``tool_result.payload.text`` — for read tool results, a wrapped
  ``<path>...</path><content>\n1: line1\n2: line2\n...</content>``
  block containing the full file content.
"""

from __future__ import annotations

import json

from tap.extract import extract_pairs
from tap.morph_adapter import (
    _extract_agentic_context_from_events,
    _extract_edit_input_strings,
    _extract_file_content_from_tool_result,
)
from tap.replay import format_agentic_prompt


# ---------------------------------------------------------------------------
# 1. Parsing primitives
# ---------------------------------------------------------------------------


class TestExtractEditInputStrings:

    def test_parses_oldstring_and_newstring(self):
        ev = {"payload": {"input": json.dumps({
            "filePath": "/p/x.py",
            "oldString": "return  # BUG",
            "newString": "pass",
        })}}
        out = _extract_edit_input_strings(ev)
        assert out is not None
        assert out["old_string"] == "return  # BUG"
        assert out["new_string"] == "pass"

    def test_tolerates_missing_input(self):
        assert _extract_edit_input_strings({"payload": {}}) is None

    def test_tolerates_non_json_input(self):
        assert _extract_edit_input_strings(
            {"payload": {"input": "not json at all"}},
        ) is None

    def test_empty_oldstring_on_pure_creation(self):
        ev = {"payload": {"input": json.dumps({
            "filePath": "/p/new.py",
            "oldString": "",
            "newString": "print('hello')",
        })}}
        out = _extract_edit_input_strings(ev)
        assert out is not None
        assert out["old_string"] == ""
        assert out["new_string"] == "print('hello')"


class TestExtractFileContentFromToolResult:

    def test_parses_path_and_numbered_content(self):
        text = (
            "<path>/p/x.py</path>\n<type>file</type>\n<content>\n"
            "1: import os\n"
            "2: \n"
            "3: def f():\n"
            "4:     return 42\n"
            "</content>"
        )
        ev = {"kind": "tool_result", "payload": {"text": text, "path": "/p/x.py"}}
        out = _extract_file_content_from_tool_result(ev)
        assert out is not None
        path, content = out
        assert path == "/p/x.py"
        assert content == "import os\n\ndef f():\n    return 42"

    def test_ignores_non_read_tool_results(self):
        ev = {"kind": "tool_result", "payload": {"text": "Edit applied."}}
        assert _extract_file_content_from_tool_result(ev) is None

    def test_ignores_non_toolresult_events(self):
        ev = {"kind": "file_read", "payload": {
            "text": "<path>/p/x.py</path>\n<content>\n1: a\n</content>",
        }}
        assert _extract_file_content_from_tool_result(ev) is None

    def test_handles_empty_lines_in_content(self):
        text = (
            "<path>/p/x.py</path>\n<content>\n"
            "1: \n"
            "2: line two\n"
            "</content>"
        )
        ev = {"kind": "tool_result", "payload": {"text": text}}
        path, content = _extract_file_content_from_tool_result(ev)
        assert path == "/p/x.py"
        assert content == "\nline two"


# ---------------------------------------------------------------------------
# 2. End-to-end snippet selection on Morph-shaped payloads
# ---------------------------------------------------------------------------


def _morph_fix_trace() -> dict:
    """Minimal Morph-shaped trace for a "fix the bug" turn.

    Mirrors the payload shape observed in real pocket-tasks traces:
    file_read with path-only ``text``, followed by a read tool_result
    carrying the full file content with numbered lines, followed by
    the agent's fix edit whose ``input`` has the buggy code as
    ``oldString`` and the fix as ``newString``.
    """
    buggy_full_file = (
        "<path>/proj/p/__main__.py</path>\n<type>file</type>\n<content>\n"
        "1: import argparse\n"
        "2: \n"
        "3: def list_tasks(args):\n"
        "4:     tasks = load_tasks()\n"
        "5:     if not tasks:\n"
        "6:         print(\"No tasks.\")\n"
        "7:         return\n"
        "8:     return  # BUG: exits before printing tasks\n"
        "9:     for task in tasks:\n"
        "10:        status = \"X\" if task[\"done\"] else \" \"\n"
        "11:        print(f\"[{status}] {task['id']}: {task['name']}\")\n"
        "</content>"
    )
    old_buggy_fn = (
        "def list_tasks(args):\n"
        "    tasks = load_tasks()\n"
        "    if not tasks:\n"
        "        print(\"No tasks.\")\n"
        "        return\n"
        "    return  # BUG: exits before printing tasks\n"
        "    for task in tasks:"
    )
    new_fixed_fn = (
        "def list_tasks(args):\n"
        "    tasks = load_tasks()\n"
        "    if not tasks:\n"
        "        print(\"No tasks.\")\n"
        "        return\n"
        "    for task in tasks:"
    )
    return {
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0",
             "payload": {"text": "Fix the bug in the `list` command."}},
            {"seq": 1, "kind": "reasoning",
             "payload": {"text": "Let me read the file to find the bug."}},
            {"seq": 2, "kind": "file_read", "payload": {
                "path": "/proj/p/__main__.py",
                "text": "/proj/p/__main__.py",
            }},
            {"seq": 3, "kind": "tool_result", "payload": {
                "name": "read", "path": "/proj/p/__main__.py",
                "text": buggy_full_file,
            }},
            {"seq": 4, "kind": "reasoning",
             "payload": {"text": "Found it - the early return at line 8."}},
            {"seq": 5, "kind": "file_edit", "payload": {
                "path": "/proj/p/__main__.py",
                "new_content": new_fixed_fn,
                "input": json.dumps({
                    "filePath": "/proj/p/__main__.py",
                    "oldString": old_buggy_fn,
                    "newString": new_fixed_fn,
                }),
            }},
            {"seq": 6, "kind": "assistant", "payload": {"text": "Fixed."}},
        ],
    }


def _morph_bug_trace() -> dict:
    """Minimal Morph-shaped trace for an "introduce the bug" turn.

    The agent iterates: makes a wrong bug attempt, verifies, then
    commits a working bug.  The replay prompt should show the CLEAN
    pre-bug state (from the initial read), not the agent's bug edits.
    """
    clean_full_file = (
        "<path>/proj/p/__main__.py</path>\n<type>file</type>\n<content>\n"
        "1: def list_tasks(args):\n"
        "2:     tasks = load_tasks()\n"
        "3:     for task in tasks:\n"
        "4:         print(f\"[{task['id']}] {task['name']}\")\n"
        "</content>"
    )
    clean_fn = (
        "def list_tasks(args):\n"
        "    tasks = load_tasks()\n"
        "    for task in tasks:\n"
        "        print(f\"[{task['id']}] {task['name']}\")"
    )
    wrong_bug_fn = clean_fn + "\n    return  # BUG (wrong, doesn't break)"
    final_bug_fn = (
        "def list_tasks(args):\n"
        "    tasks = load_tasks()\n"
        "    return  # BUG: exits before printing tasks\n"
        "    for task in tasks:\n"
        "        print(f\"[{task['id']}] {task['name']}\")"
    )
    return {
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0",
             "payload": {"text": "Introduce a bug in the `list` command."}},
            {"seq": 1, "kind": "reasoning",
             "payload": {"text": "I'll read the file first."}},
            {"seq": 2, "kind": "file_read", "payload": {
                "path": "/proj/p/__main__.py",
                "text": "/proj/p/__main__.py",
            }},
            {"seq": 3, "kind": "tool_result", "payload": {
                "name": "read", "path": "/proj/p/__main__.py",
                "text": clean_full_file,
            }},
            {"seq": 4, "kind": "reasoning",
             "payload": {"text": "Adding an early return at the end."}},
            {"seq": 5, "kind": "file_edit", "payload": {
                "path": "/proj/p/__main__.py",
                "new_content": wrong_bug_fn,
                "input": json.dumps({
                    "filePath": "/proj/p/__main__.py",
                    "oldString": clean_fn,
                    "newString": wrong_bug_fn,
                }),
            }},
            {"seq": 6, "kind": "reasoning",
             "payload": {"text": "Let me verify the bug works."}},
            {"seq": 7, "kind": "reasoning",
             "payload": {"text": "The trailing return doesn't actually prevent output."}},
            {"seq": 8, "kind": "file_edit", "payload": {
                "path": "/proj/p/__main__.py",
                "new_content": final_bug_fn,
                "input": json.dumps({
                    "filePath": "/proj/p/__main__.py",
                    "oldString": wrong_bug_fn,
                    "newString": final_bug_fn,
                }),
            }},
            {"seq": 9, "kind": "assistant", "payload": {"text": "Bug introduced."}},
        ],
    }


class TestFixTurnSnippetContainsBuggyLine:
    """Real user-reported failure: the fix prompt truncated mid-function
    at ``for task in tasks:`` and omitted the actual buggy line.
    """

    def test_buggy_line_is_present_contiguous(self):
        ctx = _extract_agentic_context_from_events(
            _morph_fix_trace()["events"], turn_start=0, prev_turn_start=None,
        )
        reads = ctx.get("file_reads", [])
        assert any(r["path"] == "/proj/p/__main__.py" for r in reads)
        snippet = next(r["content"] for r in reads
                       if r["path"] == "/proj/p/__main__.py")
        # The decisive buggy line must appear — this is the user's
        # specific regression.
        assert "return  # BUG: exits before printing tasks" in snippet
        # The contiguous function body must not be cut before the
        # buggy line.
        lines = snippet.splitlines()
        idx_for = next(i for i, ln in enumerate(lines)
                       if ln.strip().startswith("for task in tasks"))
        idx_bug = next(i for i, ln in enumerate(lines) if "# BUG" in ln)
        assert idx_bug < idx_for, (
            "buggy line must precede the for-loop line in the contiguous "
            "pre-fix state"
        )
        # No post-fix solution content leaks.
        assert snippet.count("for task in tasks") == 1

    def test_fix_new_content_does_not_leak(self):
        ctx = _extract_agentic_context_from_events(
            _morph_fix_trace()["events"], turn_start=0, prev_turn_start=None,
        )
        flat = json.dumps(ctx)
        # The fix removes the ``return  # BUG`` line; the post-fix
        # function body (clean-up) must never dominate the snippet.
        # The buggy line must still be the one shown.
        snippet = next(
            r["content"] for r in ctx["file_reads"]
            if r["path"] == "/proj/p/__main__.py"
        )
        assert "# BUG" in snippet

    def test_rendered_prompt_preserves_buggy_line(self):
        pairs = extract_pairs(_morph_fix_trace(), "h", replay_mode="agentic")
        rendered = format_agentic_prompt(
            pairs[0]["prompt"], pairs[0]["agentic_context"],
        )
        assert "return  # BUG: exits before printing tasks" in rendered


class TestBugTurnShowsPreEditCleanState:
    """Real user-reported failure: the introduce-bug prompt already
    contained the agent's bug, leaking the solution.
    """

    def test_clean_state_is_shown(self):
        ctx = _extract_agentic_context_from_events(
            _morph_bug_trace()["events"], turn_start=0, prev_turn_start=None,
        )
        reads = ctx.get("file_reads", [])
        assert any(r["path"] == "/proj/p/__main__.py" for r in reads)
        snippet = next(r["content"] for r in reads
                       if r["path"] == "/proj/p/__main__.py")
        assert "for task in tasks" in snippet
        # No bug must leak.
        assert "# BUG" not in snippet
        assert "return  # BUG" not in snippet

    def test_edit_new_content_does_not_appear(self):
        ctx = _extract_agentic_context_from_events(
            _morph_bug_trace()["events"], turn_start=0, prev_turn_start=None,
        )
        edits = ctx.get("file_edits", [])
        # When the pre-edit read state is available, file_edits must
        # not re-expose the same path with the post-edit content.
        edit_paths = [e["path"] for e in edits]
        assert "/proj/p/__main__.py" not in edit_paths

    def test_rendered_prompt_does_not_contain_bug(self):
        pairs = extract_pairs(_morph_bug_trace(), "h", replay_mode="agentic")
        rendered = format_agentic_prompt(
            pairs[0]["prompt"], pairs[0]["agentic_context"],
        )
        assert "# BUG" not in rendered
        assert "return  # BUG: exits before printing tasks" not in rendered


# ---------------------------------------------------------------------------
# 3. Contiguity: the snippet is one block, not spliced pieces
# ---------------------------------------------------------------------------


class TestSnippetContiguity:

    def test_read_snippet_is_single_contiguous_block(self):
        ctx = _extract_agentic_context_from_events(
            _morph_fix_trace()["events"], turn_start=0, prev_turn_start=None,
        )
        snippet = next(r["content"] for r in ctx["file_reads"])
        # No "... (truncated)" marker — the full function body fits.
        assert "(truncated)" not in snippet
        # No double-separator that would indicate splicing.
        assert "---" not in snippet

    def test_content_large_enough_default(self):
        """Default max_file_content_chars must accommodate realistic
        file sizes (e.g. pocket-tasks __main__.py at ~2KB — the old
        1KB budget truncated it mid-line).
        """
        big_content_text = (
            "<path>/p/big.py</path>\n<content>\n"
            + "\n".join(f"{i}: # line {i}" for i in range(1, 200))
            + "\n</content>"
        )
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "do it"}},
            {"seq": 1, "kind": "tool_result", "payload": {
                "path": "/p/big.py", "text": big_content_text,
            }},
            {"seq": 2, "kind": "assistant", "payload": {"text": "done"}},
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None,
        )
        snippet = ctx["file_reads"][0]["content"]
        # ~200 short lines fit comfortably within the new default.
        assert "(truncated)" not in snippet
        assert "# line 199" in snippet


# ---------------------------------------------------------------------------
# 4. Intra-turn verify-then-more-edits must NOT truncate before final edit
# ---------------------------------------------------------------------------


class TestVerifyThenMoreEditsDoesNotTruncate:
    """Regression for the bug trace: the agent says "let me verify the
    bug was introduced correctly" after a first weak attempt, then
    continues editing.  The phase-boundary truncation must not cut
    before the decisive final edit.
    """

    def test_final_edit_is_reachable_after_intra_step_verify(self):
        # No file_read here — snippet comes from the edits.
        # The FIRST creation is at seq 2, but later edits refine it.
        # We expect the first new_content_creation ("v0 scaffold") to
        # be the primary snippet (since it's the starting file state).
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "add a bug"}},
            {"seq": 1, "kind": "reasoning",
             "payload": {"text": "Start by creating the scaffold."}},
            {"seq": 2, "kind": "file_edit", "payload": {
                "path": "/p/main.py", "new_content": "def f():\n    return 0\n",
                "input": json.dumps({
                    "filePath": "/p/main.py",
                    "oldString": "",
                    "newString": "def f():\n    return 0\n",
                }),
            }},
            {"seq": 3, "kind": "reasoning",
             "payload": {"text": "I need to verify the bug was introduced correctly."}},
            {"seq": 4, "kind": "file_edit", "payload": {
                "path": "/p/main.py",
                "new_content": "def f():\n    raise RuntimeError('bug')\n",
                "input": json.dumps({
                    "filePath": "/p/main.py",
                    "oldString": "def f():\n    return 0\n",
                    "newString": "def f():\n    raise RuntimeError('bug')\n",
                }),
            }},
            {"seq": 5, "kind": "assistant", "payload": {"text": "Bug added."}},
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None,
        )
        # The first creation's new_content wins because no read exists.
        edits = ctx.get("file_edits", [])
        assert len(edits) == 1
        assert edits[0]["path"] == "/p/main.py"
        # The scaffold is the starting state shown — the bug solution
        # (``raise RuntimeError``) must not leak.
        assert "def f():\n    return 0" in edits[0]["content"]
        assert "RuntimeError" not in edits[0]["content"]
