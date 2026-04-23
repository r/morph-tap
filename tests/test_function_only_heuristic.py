"""Regression suite for the ``function_only`` auto-resolution heuristic.

These tests encode the user-facing contract spelled out in the
"small localized tasks prefer function_only" spec:

* Localized single-function ``FIX_BUG`` → ``function_only``.
* Localized single-function ``MODIFY_CODE`` → ``function_only``.
* Multi-region / cross-file tasks → ``unified_diff``.
* The function-only rubric distinguishes VALID vs INVALID constructs
  when the bug analyzer fires (pocket-tasks early-return case).
* The generated prompt contains ONLY the target function's source —
  not the whole file — so the model is not forced to reason about
  unrelated helpers.

The pocket-tasks ``__main__.py`` shape used below mirrors the real
six-function file that previously auto-resolved to ``unified_diff``
because of the old ``<= 3`` top-level-function cap.  The new
heuristic keys off "do we have a clear single target function" and
should pick ``function_only`` for both the introduce-bug and
fix-bug turns regardless of how many helper functions sit around
the target.
"""

from __future__ import annotations

import yaml

from tap.promptfoo import (
    build_judge_provider,
    generate_promptfoo_config,
    parse_provider,
)
from tap.rubric_builders import (
    OUTPUT_MODE_AUTO,
    OUTPUT_MODE_FUNCTION_ONLY,
    OUTPUT_MODE_UNIFIED_DIFF,
    argparse_command_to_function_map,
    detect_target_function,
    extract_function_source,
    resolve_output_mode,
)


_POCKET_TASKS_CLEAN_SOURCE = """\
import argparse
import json
import os

TASKS_FILE = os.path.expanduser("~/.pocket_tasks.json")


def load_tasks(tasks_file=TASKS_FILE):
    if os.path.exists(tasks_file):
        with open(tasks_file, "r") as f:
            return json.load(f)
    return []


def save_tasks(tasks, tasks_file=TASKS_FILE):
    with open(tasks_file, "w") as f:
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

_POCKET_TASKS_BUGGY_SOURCE = _POCKET_TASKS_CLEAN_SOURCE.replace(
    "    for task in tasks:\n"
    "        status = \"X\" if task[\"done\"] else \" \"\n"
    "        print(f\"[{status}] {task['id']}: {task['name']}\")",
    "    return  # BUG: exits before printing tasks\n"
    "    for task in tasks:\n"
    "        status = \"X\" if task[\"done\"] else \" \"\n"
    "        print(f\"[{status}] {task['id']}: {task['name']}\")",
)


def _pocket_tasks_fix_bug_ctx() -> dict:
    return {
        "file_reads": [
            {
                "path": "pocket_tasks/__main__.py",
                "content": _POCKET_TASKS_BUGGY_SOURCE,
            }
        ],
        "errors": ["AssertionError: expected 3 tasks, got 0"],
        "tool_outputs": [
            "Tool output (pytest): FAILED tests/test_task_manager.py::test_list",
        ],
    }


def _pocket_tasks_introduce_bug_ctx() -> dict:
    return {
        "file_reads": [
            {
                "path": "pocket_tasks/__main__.py",
                "content": _POCKET_TASKS_CLEAN_SOURCE,
            }
        ],
    }


def _build_config(
    pair: dict,
    *,
    fix_bug_output_mode: str = OUTPUT_MODE_AUTO,
    modify_code_output_mode: str = OUTPUT_MODE_AUTO,
) -> dict:
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
    y = generate_promptfoo_config(
        [pair],
        providers,
        judge_provider=judge,
        replay_mode="agentic",
        fix_bug_output_mode=fix_bug_output_mode,
        modify_code_output_mode=modify_code_output_mode,
        llm_refine_rubrics=False,
    )
    return yaml.safe_load(y)


# ---------------------------------------------------------------------------
# Detection helpers — exercised directly so regressions show up without
# paying for the full YAML generation round-trip.
# ---------------------------------------------------------------------------


class TestArgparseCommandMapping:
    def test_pocket_tasks_maps_commands_to_handlers(self):
        mapping = argparse_command_to_function_map(_POCKET_TASKS_CLEAN_SOURCE)
        assert mapping == {
            "add": "add_task",
            "list": "list_tasks",
            "done": "done_task",
        }

    def test_empty_for_non_argparse_code(self):
        assert argparse_command_to_function_map("def f(): pass") == {}

    def test_safe_on_syntax_error(self):
        assert argparse_command_to_function_map("def broken(") == {}

    def test_lambda_trampoline_resolves_to_inner_call(self):
        """Real pocket-tasks wires the ``list`` subcommand through a
        ``lambda args: list_tasks(args, TASKS_FILE)`` because
        ``list_tasks`` takes an extra positional arg.  The mapping must
        follow the lambda to the inner call target rather than stop at
        the anonymous wrapper — otherwise the prompt "fix the bug in
        the `list` command" cannot resolve to the real handler.
        """
        code = (
            "import argparse\n"
            "\n"
            "def list_tasks(args, tasks_file): pass\n"
            "\n"
            "def main():\n"
            "    parser = argparse.ArgumentParser()\n"
            "    subparsers = parser.add_subparsers(dest='command')\n"
            "    list_parser = subparsers.add_parser('list')\n"
            "    list_parser.set_defaults(\n"
            "        func=lambda args: list_tasks(args, 'path')\n"
            "    )\n"
        )
        assert argparse_command_to_function_map(code) == {"list": "list_tasks"}

    def test_ignores_morph_trace_annotations(self):
        """Morph's file-read tool decorates raw source with a trailing
        ``(End of file - total N lines)`` annotation that is not valid
        Python.  The argparse mapping must survive that by stripping
        the annotation before AST parsing — otherwise every localized
        repair in an agentic trace falls back to ``unified_diff``
        because the mapping silently returns ``{}``.
        """
        annotated = _POCKET_TASKS_CLEAN_SOURCE + "\n(End of file - total 32 lines)\n"
        mapping = argparse_command_to_function_map(annotated)
        assert mapping == {
            "add": "add_task",
            "list": "list_tasks",
            "done": "done_task",
        }

    def test_detect_target_function_survives_trace_annotations(self):
        """End-to-end check: a prompt referencing the ``list`` command
        still resolves to ``list_tasks`` even when the buggy source is
        padded with a Morph trace annotation on the last line.
        """
        annotated = (
            _POCKET_TASKS_CLEAN_SOURCE
            + "\n(End of file - total 32 lines)\n"
        )
        name, reason = detect_target_function(
            "Fix the bug in the `list` command.",
            annotated,
            artifact="fix_bug",
        )
        assert name == "list_tasks"
        assert reason == "command_dispatch_handler_resolution"


class TestDetectTargetFunction:
    def test_direct_prompt_name_wins(self):
        name, reason = detect_target_function(
            "fix the bug in `list_tasks`",
            _POCKET_TASKS_BUGGY_SOURCE,
            artifact="fix_bug",
        )
        assert name == "list_tasks"
        assert reason == "prompt_names_function"

    def test_argparse_command_mapping_resolves_list_command(self):
        """The real pocket-tasks prompt references the ``list`` CLI
        command, not the Python function name.  The detector maps
        the argparse subparser through to ``list_tasks``.
        """
        name, reason = detect_target_function(
            "Fix the bug in the `list` command.",
            _POCKET_TASKS_BUGGY_SOURCE,
            artifact="fix_bug",
        )
        assert name == "list_tasks"
        assert reason == "command_dispatch_handler_resolution"

    def test_bug_localized_to_function_for_fix_bug(self):
        """When the prompt gives no direct hint but the AST analyzer
        finds a known bug pattern in exactly one function, the
        detector picks that function with a ``bug_localized_to_function``
        reason so the metadata trail tells the full story.
        """
        name, reason = detect_target_function(
            "Fix the failing test.",
            _POCKET_TASKS_BUGGY_SOURCE,
            artifact="fix_bug",
        )
        assert name == "list_tasks"
        assert reason == "bug_localized_to_function"

    def test_single_top_level_function(self):
        code = "def only_fn():\n    return 1\n"
        name, reason = detect_target_function(
            "fix the bug",
            code,
            artifact="fix_bug",
        )
        assert name == "only_fn"
        assert reason == "single_top_level_function"

    def test_returns_none_for_multi_function_file_with_no_hint(self):
        name, reason = detect_target_function(
            "refactor the module",
            _POCKET_TASKS_CLEAN_SOURCE,
        )
        assert name is None
        assert reason is None


class TestExtractFunctionSource:
    def test_extracts_list_tasks_verbatim(self):
        src = extract_function_source(
            _POCKET_TASKS_BUGGY_SOURCE, "list_tasks"
        )
        assert src is not None
        assert src.startswith("def list_tasks(args):")
        assert "return  # BUG" in src
        # Must NOT drag in unrelated helpers.
        assert "def add_task" not in src
        assert "def done_task" not in src
        assert "def main" not in src

    def test_missing_function_returns_none(self):
        assert (
            extract_function_source(_POCKET_TASKS_BUGGY_SOURCE, "nope")
            is None
        )


# ---------------------------------------------------------------------------
# Resolver — pinning the auto-mode decision table the user specified.
# ---------------------------------------------------------------------------


class TestResolveOutputModeHeuristic:
    def test_auto_prefers_function_only_for_localized_single_function(self):
        mode = resolve_output_mode(
            OUTPUT_MODE_AUTO,
            buggy_code=_POCKET_TASKS_BUGGY_SOURCE,
            target_func="list_tasks",
            prompt="Fix the bug in the `list` command.",
            selected_file_count=1,
        )
        assert mode == OUTPUT_MODE_FUNCTION_ONLY

    def test_auto_keeps_function_only_past_the_old_three_function_cap(self):
        """The old ``<= 3`` cap vetoed pocket-tasks (6 helpers in
        the same file) and forced unified_diff.  The new heuristic
        keys off "we found a clear target function", so a six-helper
        module with a pinpointed target still resolves to
        function_only.
        """
        # Six top-level functions in the clean source — confirms the
        # fixture exercises the regression the cap used to hit.
        from tap.rubric_builders import top_level_function_names

        assert len(top_level_function_names(_POCKET_TASKS_CLEAN_SOURCE)) > 3
        mode = resolve_output_mode(
            OUTPUT_MODE_AUTO,
            buggy_code=_POCKET_TASKS_BUGGY_SOURCE,
            target_func="list_tasks",
            prompt="Fix the bug in the `list` command.",
            selected_file_count=1,
        )
        assert mode == OUTPUT_MODE_FUNCTION_ONLY

    def test_auto_falls_back_to_diff_for_multi_file_selection(self):
        mode = resolve_output_mode(
            OUTPUT_MODE_AUTO,
            buggy_code=_POCKET_TASKS_BUGGY_SOURCE,
            target_func="list_tasks",
            prompt="Fix the bug.",
            selected_file_count=3,
        )
        assert mode == OUTPUT_MODE_UNIFIED_DIFF

    def test_auto_falls_back_to_diff_for_multi_region_prompt(self):
        mode = resolve_output_mode(
            OUTPUT_MODE_AUTO,
            buggy_code=_POCKET_TASKS_BUGGY_SOURCE,
            target_func="list_tasks",
            prompt="Refactor the module and split into multiple files.",
            selected_file_count=1,
        )
        assert mode == OUTPUT_MODE_UNIFIED_DIFF

    def test_auto_falls_back_to_diff_without_a_target_function(self):
        mode = resolve_output_mode(
            OUTPUT_MODE_AUTO,
            buggy_code=_POCKET_TASKS_BUGGY_SOURCE,
            target_func=None,
            prompt="Fix the module.",
            selected_file_count=1,
        )
        assert mode == OUTPUT_MODE_UNIFIED_DIFF

    def test_explicit_mode_wins(self):
        assert (
            resolve_output_mode(
                OUTPUT_MODE_UNIFIED_DIFF,
                buggy_code=_POCKET_TASKS_BUGGY_SOURCE,
                target_func="list_tasks",
                prompt="Fix it.",
                selected_file_count=1,
            )
            == OUTPUT_MODE_UNIFIED_DIFF
        )
        assert (
            resolve_output_mode(
                OUTPUT_MODE_FUNCTION_ONLY,
                buggy_code=None,
                target_func=None,
                prompt="",
                selected_file_count=None,
            )
            == OUTPUT_MODE_FUNCTION_ONLY
        )


# ---------------------------------------------------------------------------
# End-to-end YAML shape — the user-facing contract.
# ---------------------------------------------------------------------------


class TestLocalizedFixBugResolvesToFunctionOnly:
    """Canonical pocket-tasks fix-bug turn: buggy six-helper module,
    prompt references the `list` command only.  Auto mode must now
    pick function_only and the rubric + prompt must follow."""

    def _test(self) -> dict:
        pair = {
            "prompt": "Fix the bug in the `list` command.",
            "response": "fixed",
            "timestamp": "2026-04-18T18:09:16Z",
            "trace_hash": "fix_multi_fn_hash",
            "agentic_context": _pocket_tasks_fix_bug_ctx(),
        }
        return _build_config(pair)["tests"][0]

    def test_output_format_is_function_only(self):
        meta = self._test()["metadata"]
        assert meta["required_output_format"] == "function_only"
        assert meta["rubric_type"] == "fix_bug"
        assert meta["target_function"] == "list_tasks"
        assert meta["output_mode_reason"].startswith("auto:")

    def test_prompt_names_list_tasks_and_forbids_diff(self):
        prompt = self._test()["vars"]["prompt"]
        assert "Return ONLY the complete, corrected `list_tasks`" in prompt
        assert "Do not return a unified diff." in prompt
        assert "Do not return the full file." in prompt

    def test_prompt_narrows_code_context_to_target_function(self):
        """Function-only prompts must NOT include the full file —
        only the target function's source.  Sibling helpers being
        dragged into the prompt is the regression this test pins.
        """
        prompt = self._test()["vars"]["prompt"]
        assert "def list_tasks(args):" in prompt
        # The target function's buggy body must be present verbatim.
        assert "return  # BUG" in prompt
        # But NONE of the unrelated helpers.
        for sibling in (
            "def add_task(args):",
            "def done_task(args):",
            "def save_tasks(",
            "def load_tasks(",
            "def main():",
        ):
            assert sibling not in prompt, (
                f"function_only prompt leaked unrelated helper: {sibling!r}"
            )

    def test_rubric_distinguishes_valid_and_invalid_constructs(self):
        rubric = self._test()["assert"][1]["value"]
        assert "VALID / may remain" in rubric
        assert "INVALID / must change" in rubric
        assert "`list_tasks`" in rubric
        # The bug analyzer detected the unconditional return and the
        # guard pattern, so the rubric must call out both shapes.
        assert "unconditional `return`" in rubric
        assert (
            "conditional early-exit" in rubric
            or "guard `if`" in rubric
        )
        # And it must NOT require diff structure.
        assert "unified diff" not in rubric
        assert "`---` / `+++` / `@@`" not in rubric


class TestLocalizedModifyCodeResolvesToFunctionOnly:
    """Introduce-bug turn on the clean six-helper module: prompt
    references the `list` command, auto mode should map through to
    the ``list_tasks`` handler and pick function_only."""

    def _test(self) -> dict:
        pair = {
            "prompt": (
                "Introduce a bug in the `list` command so that it "
                "prints nothing even when tasks exist."
            ),
            "response": "introduced",
            "timestamp": "2026-04-18T18:06:03Z",
            "trace_hash": "modify_multi_fn_hash",
            "agentic_context": _pocket_tasks_introduce_bug_ctx(),
        }
        return _build_config(pair)["tests"][0]

    def test_output_format_is_function_only(self):
        meta = self._test()["metadata"]
        assert meta["required_output_format"] == "function_only"
        assert meta["target_function"] == "list_tasks"
        assert meta["output_mode_reason"].startswith("auto:")

    def test_prompt_asks_for_updated_list_tasks(self):
        prompt = self._test()["vars"]["prompt"]
        assert "Return ONLY the complete `list_tasks`" in prompt
        assert "requested modification applied" in prompt
        assert "Do not return a unified diff." in prompt

    def test_prompt_narrows_to_target_function(self):
        prompt = self._test()["vars"]["prompt"]
        assert "def list_tasks(args):" in prompt
        assert "def add_task(args):" not in prompt
        assert "def main():" not in prompt


class TestBroaderTaskStillUsesUnifiedDiff:
    """Multi-region / cross-file prompt wording must NOT auto-resolve
    to function_only — those tasks are cleaner as patches."""

    def _test(self) -> dict:
        pair = {
            "prompt": (
                "Refactor the module — split it into multiple files "
                "and move the task persistence into a new module."
            ),
            "response": "refactored",
            "timestamp": "2026-04-18T18:06:03Z",
            "trace_hash": "refactor_hash",
            "agentic_context": _pocket_tasks_introduce_bug_ctx(),
        }
        return _build_config(pair)["tests"][0]

    def test_output_format_stays_unified_diff(self):
        meta = self._test()["metadata"]
        assert meta["required_output_format"] == "unified_diff"
        assert meta["rubric_type"] == "modify_code"
        assert "target_function" not in meta
        assert meta["output_mode_reason"] == "auto:patch_structure_required"

    def test_prompt_uses_diff_contract(self):
        prompt = self._test()["vars"]["prompt"]
        assert "Return ONLY a unified diff" in prompt
        # Full starting code survives in the diff path — the model
        # needs surrounding context to produce a useful patch.
        assert "def add_task(args):" in prompt


class TestExplicitOverrideBypassesHeuristic:
    def test_fix_bug_explicit_unified_diff_is_preserved(self):
        pair = {
            "prompt": "Fix the bug in the `list` command.",
            "response": "fixed",
            "timestamp": "2026-04-18T18:09:16Z",
            "trace_hash": "explicit_diff",
            "agentic_context": _pocket_tasks_fix_bug_ctx(),
        }
        doc = _build_config(pair, fix_bug_output_mode="unified_diff")
        meta = doc["tests"][0]["metadata"]
        assert meta["required_output_format"] == "unified_diff"
        assert meta["output_mode_reason"] == "explicit:unified_diff"

    def test_modify_code_explicit_function_only_is_preserved(self):
        pair = {
            "prompt": (
                "Introduce a bug in the `list` command so it prints "
                "nothing even when tasks exist."
            ),
            "response": "introduced",
            "timestamp": "2026-04-18T18:06:03Z",
            "trace_hash": "explicit_fn",
            "agentic_context": _pocket_tasks_introduce_bug_ctx(),
        }
        doc = _build_config(pair, modify_code_output_mode="function_only")
        meta = doc["tests"][0]["metadata"]
        assert meta["required_output_format"] == "function_only"
        assert meta["output_mode_reason"] == "explicit:function_only"
