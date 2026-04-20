"""File inclusion policy tests for agentic replay.

Contract: when the adapter has selected a file as relevant for a
replay turn, the rendered prompt must include the file in FULL when
it is below a reasonable small-file threshold.  Truncation is
reserved for large files, in which case a targeted window is
extracted around the edit anchor (the ``oldString`` of the
``file_edit``) so decisive lines aren't lost.

These tests lock in three regressions:

* The pocket-tasks ``__main__.py`` in the FIX prompt must still
  contain the buggy line ``return  # BUG: exits before printing
  tasks`` — truncation at 400 or 4000 chars must never clip it.
* A small scaffolded file in a CREATE prompt must render in FULL
  (previously truncated at 400 chars via ``max_item_chars`` in
  ``format_agentic_prompt``).
* A large (>16 KB) file with a known anchor must fall back to a
  windowed snippet that contains the anchor (not a head truncation).
"""

from __future__ import annotations

import json

from tap.morph_adapter import _extract_agentic_context_from_events
from tap.replay import (
    DEFAULT_MAX_FILE_CONTENT_CHARS,
    format_agentic_prompt,
)


def _read_result_event(path: str, content: str) -> dict:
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


def _user_event(text: str) -> dict:
    return {"kind": "user", "payload": {"text": text}}


def _assistant_event(text: str) -> dict:
    return {"kind": "assistant", "payload": {"text": text}}


# ---------------------------------------------------------------------------
# 1. Small files are included in full
# ---------------------------------------------------------------------------


_MAIN_BUGGY = """\
import argparse
import json
import os

TASKS_FILE = os.path.expanduser("~/.pocket_tasks.json")


def load_tasks():
    if os.path.exists(TASKS_FILE):
        with open(TASKS_FILE, "r") as f:
            return json.load(f)
    return []


def save_tasks(tasks):
    with open(TASKS_FILE, "w") as f:
        json.dump(tasks, f, indent=2)


def add_task(args):
    tasks = load_tasks()
    task = {"id": len(tasks) + 1, "name": args.task, "done": False}
    tasks.append(task)
    save_tasks(tasks)
    print(f"Added task {task['id']}: {task['name']}")


def list_tasks(args):
    tasks = load_tasks()
    if not tasks:
        print("No tasks.")
        return
    return  # BUG: exits before printing tasks
    for task in tasks:
        status = "X" if task["done"] else " "
        print(f"[{status}] {task['id']}: {task['name']}")


def done_task(args):
    tasks = load_tasks()
    for task in tasks:
        if task["id"] == args.id:
            task["done"] = True
            save_tasks(tasks)
            print(f"Marked task {args.id} as done.")
            return
    print(f"Task {args.id} not found.")


def main():
    parser = argparse.ArgumentParser(description="Minimal task manager")
    subparsers = parser.add_subparsers(dest="command", required=True)

    add_parser = subparsers.add_parser("add", help="Add a task")
    add_parser.add_argument("task", help="Task description")
    add_parser.set_defaults(func=add_task)

    list_parser = subparsers.add_parser("list", help="List all tasks")
    list_parser.set_defaults(func=list_tasks)

    done_parser = subparsers.add_parser("done", help="Mark a task as done")
    done_parser.add_argument("id", type=int, help="Task ID")
    done_parser.set_defaults(func=done_task)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
"""


class TestFixPromptPreservesBuggyLine:
    """The decisive bug line must reach the replay prompt in full."""

    def test_adapter_keeps_full_small_file(self):
        events = [
            _user_event("Fix the bug in the `list` command."),
            _read_result_event("/p/__main__.py", _MAIN_BUGGY),
            _edit_event(
                "/p/__main__.py",
                "    return  # BUG: exits before printing tasks\n",
                "",
            ),
            _assistant_event("Fix applied."),
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None
        )
        files = ctx.get("file_reads", []) + ctx.get("file_edits", [])
        assert files, "at least one relevant file must be attached"
        payload = next(
            f["content"] for f in files if f["path"] == "/p/__main__.py"
        )
        assert "return  # BUG: exits before printing tasks" in payload, (
            "small file must be rendered in FULL so the buggy line reaches "
            "the replay prompt"
        )
        assert "(truncated)" not in payload
        # And the tail of the file — main() / done_task — must also be
        # present, proving no head truncation happened.
        assert "def done_task" in payload
        assert 'if __name__ == "__main__"' in payload

    def test_format_agentic_prompt_renders_full_small_file(self):
        # The formatter must not re-truncate the content at the
        # per-item budget (which used to clip at 400 chars).
        ctx = {
            "phase": "fix",
            "file_reads": [{"path": "/p/__main__.py", "content": _MAIN_BUGGY}],
        }
        prompt = format_agentic_prompt("Fix the bug.", ctx)
        assert "return  # BUG: exits before printing tasks" in prompt
        assert "(truncated)" not in prompt
        assert "def done_task" in prompt

    def test_format_agentic_prompt_renders_full_file_edit(self):
        # Under text-only semantics CREATE_CODE drops file_edits (they
        # ARE the solution).  file_edits become the starting code only
        # for MODIFY / FIX turns, which is where the "full render, no
        # 400-char clip" budget guarantee actually matters.
        ctx = {
            "phase": "modify",
            "file_edits": [{"path": "/p/__main__.py", "content": _MAIN_BUGGY}],
        }
        prompt = format_agentic_prompt("Modify the CLI.", ctx)
        assert "def load_tasks" in prompt
        assert "def list_tasks" in prompt
        assert "def done_task" in prompt
        assert "(truncated)" not in prompt


# ---------------------------------------------------------------------------
# 2. Large files fall back to a targeted window around the edit anchor
# ---------------------------------------------------------------------------


def _build_large_file(bug_line: str, *, total_lines: int = 1200) -> str:
    """Build a synthetic file >16 KB that contains ``bug_line`` in the
    middle.  Each filler line is ~30 chars, so ~1200 lines ≈ 36 KB —
    well above the 16 KB small-file threshold."""
    filler = [f"# filler line {i} padded xxxxxxxxxxxxx" for i in range(total_lines)]
    mid = total_lines // 2
    filler[mid] = bug_line
    return "\n".join(filler) + "\n"


class TestLargeFileWindowedSnippet:

    def test_large_file_keeps_bug_line_via_anchor(self):
        bug = "    return  # BUG: exits before printing tasks"
        content = _build_large_file(bug)
        assert len(content) > DEFAULT_MAX_FILE_CONTENT_CHARS, (
            "test fixture must be larger than the small-file threshold"
        )
        events = [
            _user_event("Fix the bug in the `list` command."),
            _read_result_event("/p/huge.py", content),
            _edit_event("/p/huge.py", bug + "\n", ""),
            _assistant_event("Fix applied."),
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None
        )
        files = ctx.get("file_reads", []) + ctx.get("file_edits", [])
        payload = next(f["content"] for f in files if f["path"] == "/p/huge.py")
        # Anchor-based window must include the bug line even though the
        # file is >16 KB total.
        assert bug in payload, "windowed snippet must contain the edit anchor"
        # And the snippet should be bounded — not the whole file.
        assert len(payload) <= DEFAULT_MAX_FILE_CONTENT_CHARS + 200
        # Line elision markers prove we used the windowed fallback,
        # not a head truncation.
        assert "elided)" in payload or "... (truncated)" in payload

    def test_large_file_without_anchor_head_truncates_safely(self):
        # No matching anchor → head truncation is acceptable but must
        # never produce empty content.
        content = "X" * 20_000
        ctx = {
            "phase": "fix",
            "file_reads": [{"path": "/p/blob.txt", "content": content}],
        }
        prompt = format_agentic_prompt("task", ctx)
        assert "/p/blob.txt" in prompt
        assert "X" in prompt  # non-empty window


# ---------------------------------------------------------------------------
# 3. Threshold defaults
# ---------------------------------------------------------------------------


class TestDefaultThresholds:

    def test_default_file_budget_accommodates_400_line_files(self):
        # 400 lines of ~40 chars each ≈ 16 KB.  The default budget
        # must hold at least that.
        assert DEFAULT_MAX_FILE_CONTENT_CHARS >= 400 * 40

    def test_adapter_default_matches_replay_default(self):
        import inspect

        from tap.morph_adapter import _extract_agentic_context_from_events as fn

        sig = inspect.signature(fn)
        default = sig.parameters["max_file_content_chars"].default
        assert default >= DEFAULT_MAX_FILE_CONTENT_CHARS, (
            "adapter default must be >= replay formatter default so "
            "selected files aren't re-truncated by the formatter"
        )


# ---------------------------------------------------------------------------
# 4. Unrelated small files are NOT swept in just because they are small
# ---------------------------------------------------------------------------


class TestUnrelatedFilesNotIncluded:

    def test_unread_unedited_file_not_attached(self):
        # A file the agent never read or edited must not appear in the
        # context just because some other small file happens to be
        # included.
        events = [
            _user_event("Fix the bug in the list command."),
            _read_result_event("/p/main.py", "def x(): pass\n"),
            _edit_event("/p/main.py", "def x(): pass\n", "def x(): return 1\n"),
            _assistant_event("ok"),
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None
        )
        all_paths = {f["path"] for f in ctx.get("file_reads", []) + ctx.get("file_edits", [])}
        assert "/p/unrelated.py" not in all_paths
        assert all_paths.issubset({"/p/main.py"})
