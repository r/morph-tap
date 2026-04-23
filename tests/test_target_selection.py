"""Target-selection regression suite.

These tests encode the spec for :mod:`tap.target_selection`:

* handler/dispatcher-aware selection across four Python dispatch
  patterns (argparse, manual ``if/elif``, dict table, ``match``/``case``)
* "prompt names a command" beats "prompt names the dispatcher" whenever
  a mapping resolves the command to a handler
* explicit dispatcher-intent phrasing (``"the main function"``,
  ``"argument parsing"``, ``"entry point"``, ...) still wins over
  handler selection when the user really is asking about the wrapper
* ambiguity returns ``target_symbol=None`` so higher-level callers
  can fall back to diff-based / whole-file replay safely
* the ``PythonLanguageAdapter`` matches ``.py``/``.pyi`` paths and
  the ``adapter_for_path`` / ``default_adapter`` registry wires the
  selector end-to-end
* end-to-end Promptfoo YAML surfaces ``target_function``,
  ``target_selection_reason``, ``target_selection_confidence`` for
  a resolved target, and none of those fields when the selector
  punts

The pocket-tasks regression fixture (spec deliverable #10) lives at
the bottom so the "main-vs-list_tasks" failure mode is locked down
in the exact shape tap saw in the real trace.
"""

from __future__ import annotations

import yaml

from tap.promptfoo import (
    build_judge_provider,
    generate_promptfoo_config,
    parse_provider,
)
from tap.target_selection import (
    CONFIDENCE_HIGH,
    CONFIDENCE_LOW,
    CONFIDENCE_MEDIUM,
    DISPATCH_ARGPARSE,
    DISPATCH_DICT,
    DISPATCH_IF_ELIF,
    DISPATCH_MATCH,
    REASON_AMBIGUOUS,
    REASON_ARGPARSE_COMMAND_MAPPING,
    REASON_BUG_LOCALIZED_TO_FUNCTION,
    REASON_CROSS_FILE_COMMAND_DISPATCH,
    REASON_DICT_DISPATCH_COMMAND_MAPPING,
    REASON_MANUAL_DISPATCH_COMMAND_MAPPING,
    REASON_MATCH_DISPATCH_COMMAND_MAPPING,
    REASON_NO_CODE,
    REASON_PROMPT_NAMES_FUNCTION,
    REASON_PROMPT_TARGETS_DISPATCHER,
    REASON_SINGLE_TOP_LEVEL_FUNCTION,
    CommandMapping,
    LanguageAdapter,
    PythonLanguageAdapter,
    TargetSelection,
    adapter_for_path,
    default_adapter,
    select_replay_target,
)


# ---------------------------------------------------------------------------
# Source fixtures — each shape mirrors a real pocket-tasks-style CLI so
# the selector is exercised against code that could actually appear in
# a trace, not toy examples.
# ---------------------------------------------------------------------------


_ARGPARSE_SOURCE = """\
import argparse


def load_tasks():
    return []


def add_task(args):
    return


def list_tasks(args):
    tasks = load_tasks()
    for task in tasks:
        print(task)


def done_task(args):
    return


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    add_parser = subparsers.add_parser("add")
    add_parser.set_defaults(func=add_task)

    list_parser = subparsers.add_parser("list")
    list_parser.set_defaults(func=list_tasks)

    done_parser = subparsers.add_parser("done")
    done_parser.set_defaults(func=done_task)

    args = parser.parse_args()
    args.func(args)
"""


_IF_ELIF_SOURCE = """\
import sys


def add_task(args):
    return


def list_tasks(args):
    for t in []:
        print(t)


def done_task(args):
    return


def main():
    cmd = sys.argv[1]
    if cmd == "add":
        add_task(sys.argv[2:])
    elif cmd == "list":
        list_tasks(sys.argv[2:])
    elif cmd == "done":
        done_task(sys.argv[2:])
    else:
        print("unknown command")
"""


_DICT_DISPATCH_SOURCE = """\
import sys


def add_task(args):
    return


def list_tasks(args):
    for t in []:
        print(t)


def done_task(args):
    return


COMMANDS = {
    "add": add_task,
    "list": list_tasks,
    "done": done_task,
}


def main():
    cmd = sys.argv[1]
    handler = COMMANDS[cmd]
    handler(sys.argv[2:])
"""


_MATCH_CASE_SOURCE = """\
import sys


def add_task(args):
    return


def list_tasks(args):
    for t in []:
        print(t)


def done_task(args):
    return


def main():
    cmd = sys.argv[1]
    match cmd:
        case "add":
            add_task(sys.argv[2:])
        case "list":
            list_tasks(sys.argv[2:])
        case "done":
            done_task(sys.argv[2:])
"""


_SINGLE_FUNCTION_SOURCE = """\
def only_fn():
    return 1
"""


# ---------------------------------------------------------------------------
# PythonLanguageAdapter — cover the four dispatch patterns
# ---------------------------------------------------------------------------


class TestPythonLanguageAdapterMappings:

    def setup_method(self):
        self.adapter = PythonLanguageAdapter()

    def test_argparse_mapping(self):
        mappings = self.adapter.command_mappings(_ARGPARSE_SOURCE)
        kinds = {m.dispatch_kind for m in mappings}
        pairs = {(m.command, m.handler) for m in mappings}
        assert DISPATCH_ARGPARSE in kinds
        assert ("list", "list_tasks") in pairs
        assert ("add", "add_task") in pairs
        assert ("done", "done_task") in pairs

    def test_if_elif_mapping(self):
        mappings = self.adapter.command_mappings(_IF_ELIF_SOURCE)
        kinds = {m.dispatch_kind for m in mappings}
        pairs = {(m.command, m.handler) for m in mappings}
        assert DISPATCH_IF_ELIF in kinds
        assert ("list", "list_tasks") in pairs
        assert ("add", "add_task") in pairs
        assert ("done", "done_task") in pairs

    def test_if_elif_mapping_handles_boolop_guards(self):
        """Real-world pocket-tasks-style dispatch chains frequently
        combine the command comparison with an arity guard:
        ``if cmd == "add" and len(sys.argv) >= 3: ...``.  The detector
        must peel through ``ast.BoolOp(And, …)`` and still resolve the
        command → handler mapping.
        """
        source = (
            "import sys\n"
            "\n"
            "def add_task(n): pass\n"
            "def list_tasks(): pass\n"
            "def done_task(i): pass\n"
            "\n"
            "def main():\n"
            "    cmd = sys.argv[1]\n"
            "    if cmd == 'add' and len(sys.argv) >= 3:\n"
            "        add_task(sys.argv[2])\n"
            "    elif cmd == 'list':\n"
            "        list_tasks()\n"
            "    elif cmd == 'done' and len(sys.argv) >= 3:\n"
            "        done_task(int(sys.argv[2]))\n"
        )
        mappings = self.adapter.command_mappings(source)
        pairs = {(m.command, m.handler) for m in mappings}
        assert ("add", "add_task") in pairs
        assert ("list", "list_tasks") in pairs
        assert ("done", "done_task") in pairs

    def test_dict_dispatch_mapping(self):
        mappings = self.adapter.command_mappings(_DICT_DISPATCH_SOURCE)
        kinds = {m.dispatch_kind for m in mappings}
        pairs = {(m.command, m.handler) for m in mappings}
        assert DISPATCH_DICT in kinds
        assert ("list", "list_tasks") in pairs
        assert ("add", "add_task") in pairs
        assert ("done", "done_task") in pairs

    def test_match_case_mapping(self):
        mappings = self.adapter.command_mappings(_MATCH_CASE_SOURCE)
        kinds = {m.dispatch_kind for m in mappings}
        pairs = {(m.command, m.handler) for m in mappings}
        assert DISPATCH_MATCH in kinds
        assert ("list", "list_tasks") in pairs
        assert ("add", "add_task") in pairs
        assert ("done", "done_task") in pairs

    def test_no_mapping_for_plain_code(self):
        code = "def foo():\n    return 1\n"
        assert self.adapter.command_mappings(code) == []

    def test_syntax_error_is_safe(self):
        assert self.adapter.command_mappings("def broken(") == []

    def test_dispatcher_detection_argparse(self):
        dispatchers = self.adapter.likely_dispatcher_symbols(_ARGPARSE_SOURCE)
        assert "main" in dispatchers
        assert "list_tasks" not in dispatchers

    def test_dispatcher_detection_if_elif(self):
        dispatchers = self.adapter.likely_dispatcher_symbols(_IF_ELIF_SOURCE)
        assert "main" in dispatchers
        assert "list_tasks" not in dispatchers

    def test_dispatcher_detection_match(self):
        dispatchers = self.adapter.likely_dispatcher_symbols(_MATCH_CASE_SOURCE)
        assert "main" in dispatchers
        assert "list_tasks" not in dispatchers

    def test_top_level_symbols(self):
        names = self.adapter.top_level_symbols(_ARGPARSE_SOURCE)
        assert names == [
            "load_tasks",
            "add_task",
            "list_tasks",
            "done_task",
            "main",
        ]

    def test_extract_symbol_source(self):
        src = self.adapter.extract_symbol_source(_ARGPARSE_SOURCE, "list_tasks")
        assert src is not None
        assert src.startswith("def list_tasks(args):")
        assert "def main" not in src

    def test_matches_path_python(self):
        assert self.adapter.matches_path("src/foo.py")
        assert self.adapter.matches_path("stub.pyi")
        assert not self.adapter.matches_path("README.md")
        assert not self.adapter.matches_path("script.sh")


class TestAdapterRegistry:

    def test_python_path_routes_to_python_adapter(self):
        adapter = adapter_for_path("pocket_tasks/__main__.py")
        assert adapter is not None
        assert adapter.language == "python"

    def test_unknown_path_returns_none(self):
        assert adapter_for_path("bin/tool") is None
        assert adapter_for_path(None) is None

    def test_default_adapter_is_python(self):
        assert default_adapter().language == "python"

    def test_language_adapter_protocol_is_satisfied(self):
        """Regression: :class:`PythonLanguageAdapter` must satisfy the
        :class:`LanguageAdapter` runtime protocol so non-Python adapters
        can be added by shape alone, without subclassing."""
        assert isinstance(PythonLanguageAdapter(), LanguageAdapter)


# ---------------------------------------------------------------------------
# select_replay_target — the high-level selector
# ---------------------------------------------------------------------------


class TestSelectReplayTargetArgparse:

    def test_list_command_maps_to_handler(self):
        sel = select_replay_target(
            "Fix the bug in the `list` command.",
            _ARGPARSE_SOURCE,
            artifact="fix_bug",
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.reason == REASON_ARGPARSE_COMMAND_MAPPING
        assert sel.dispatch_kind == DISPATCH_ARGPARSE
        assert sel.confidence == CONFIDENCE_HIGH
        assert sel.is_dispatcher_target is False

    def test_command_mention_overrides_incidental_main_mention(self):
        """Regression for the canonical failure mode: the prompt says
        ``"in the `list` command"`` AND happens to name ``main`` too.
        The old selector returned ``main``; the new one must route
        the command through to ``list_tasks``.
        """
        sel = select_replay_target(
            "Fix the bug in `main()` where the `list` command does "
            "not print tasks.",
            _ARGPARSE_SOURCE,
            artifact="fix_bug",
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.reason == REASON_ARGPARSE_COMMAND_MAPPING


class TestSelectReplayTargetManualDispatch:

    def test_if_elif_maps_to_handler(self):
        sel = select_replay_target(
            "Introduce a bug in the `list` command so it prints nothing.",
            _IF_ELIF_SOURCE,
            artifact="modify_code",
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.reason == REASON_MANUAL_DISPATCH_COMMAND_MAPPING
        assert sel.dispatch_kind == DISPATCH_IF_ELIF
        assert sel.confidence == CONFIDENCE_HIGH

    def test_if_elif_even_when_main_is_in_prompt(self):
        sel = select_replay_target(
            "Inside `main()`, make sure the `list` command is broken.",
            _IF_ELIF_SOURCE,
            artifact="modify_code",
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.reason == REASON_MANUAL_DISPATCH_COMMAND_MAPPING


class TestSelectReplayTargetDictDispatch:

    def test_dict_maps_list_command_to_handler(self):
        sel = select_replay_target(
            "Fix the bug in the `list` command.",
            _DICT_DISPATCH_SOURCE,
            artifact="fix_bug",
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.reason == REASON_DICT_DISPATCH_COMMAND_MAPPING
        assert sel.dispatch_kind == DISPATCH_DICT
        assert sel.confidence == CONFIDENCE_HIGH


class TestSelectReplayTargetMatchCase:

    def test_match_case_maps_list_command_to_handler(self):
        sel = select_replay_target(
            "Fix the bug in the `list` command.",
            _MATCH_CASE_SOURCE,
            artifact="fix_bug",
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.reason == REASON_MATCH_DISPATCH_COMMAND_MAPPING
        assert sel.dispatch_kind == DISPATCH_MATCH
        assert sel.confidence == CONFIDENCE_HIGH


class TestSelectReplayTargetDirectMention:

    def test_direct_function_name_wins_over_single_top_level(self):
        sel = select_replay_target(
            "fix `list_tasks` directly",
            _ARGPARSE_SOURCE,
            artifact="fix_bug",
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.reason == REASON_PROMPT_NAMES_FUNCTION
        assert sel.confidence == CONFIDENCE_HIGH

    def test_direct_handler_mention_without_command_hint(self):
        """Prompt names the function directly, not the command — the
        selector still routes to the function but records the reason
        as ``prompt_names_function`` (not argparse_command_mapping)
        because the command string never appeared."""
        sel = select_replay_target(
            "update `add_task`'s validation",
            _ARGPARSE_SOURCE,
            artifact="modify_code",
        )
        assert sel.target_symbol == "add_task"
        assert sel.reason == REASON_PROMPT_NAMES_FUNCTION


class TestSelectReplayTargetDispatcherIntent:

    def test_main_function_intent_keeps_main_target(self):
        """When the prompt explicitly says ``"the main function"`` the
        selector returns ``main`` with a ``prompt_targets_dispatcher``
        reason — the user *really does* want to edit dispatch logic
        even though a ``list`` command would otherwise route to the
        handler."""
        sel = select_replay_target(
            "Refactor `main()` — the main function should support a "
            "global --verbose flag before dispatching any subcommand.",
            _ARGPARSE_SOURCE,
            artifact="modify_code",
        )
        assert sel.target_symbol == "main"
        assert sel.reason == REASON_PROMPT_TARGETS_DISPATCHER
        assert sel.is_dispatcher_target is True

    def test_argument_parsing_intent_selects_dispatcher(self):
        sel = select_replay_target(
            "Fix the argument parsing in the CLI — some flags are "
            "accepted but never forwarded.",
            _ARGPARSE_SOURCE,
            artifact="fix_bug",
        )
        assert sel.target_symbol == "main"
        assert sel.reason == REASON_PROMPT_TARGETS_DISPATCHER

    def test_entry_point_intent_selects_dispatcher(self):
        sel = select_replay_target(
            "Update the CLI entry point to default to the list command "
            "when none is provided.",
            _ARGPARSE_SOURCE,
            artifact="modify_code",
        )
        assert sel.target_symbol == "main"
        assert sel.reason == REASON_PROMPT_TARGETS_DISPATCHER

    def test_dispatcher_name_alone_targets_dispatcher_even_without_intent(self):
        """The prompt names ``main`` with no command mention — no
        handler mapping to override, so the dispatcher wins with
        ``prompt_names_function``."""
        sel = select_replay_target(
            "Change the exit code in `main()` when no command is given.",
            _ARGPARSE_SOURCE,
            artifact="modify_code",
        )
        assert sel.target_symbol == "main"
        assert sel.reason == REASON_PROMPT_NAMES_FUNCTION
        assert sel.is_dispatcher_target is True


class TestSelectReplayTargetFallbacks:

    def test_single_top_level_function(self):
        sel = select_replay_target(
            "fix the bug",
            _SINGLE_FUNCTION_SOURCE,
            artifact="fix_bug",
        )
        assert sel.target_symbol == "only_fn"
        assert sel.reason == REASON_SINGLE_TOP_LEVEL_FUNCTION
        assert sel.confidence == CONFIDENCE_MEDIUM

    def test_bug_localized_to_function(self):
        """When the prompt says nothing specific but the AST analyzer
        finds a known bug pattern in exactly one function, fall back
        to that function with medium confidence."""
        buggy = _ARGPARSE_SOURCE.replace(
            "def list_tasks(args):\n"
            "    tasks = load_tasks()\n"
            "    for task in tasks:\n"
            "        print(task)",
            "def list_tasks(args):\n"
            "    tasks = load_tasks()\n"
            "    return  # BUG: exits before printing\n"
            "    for task in tasks:\n"
            "        print(task)",
        )
        sel = select_replay_target(
            "Fix the failing test.",
            buggy,
            artifact="fix_bug",
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.reason == REASON_BUG_LOCALIZED_TO_FUNCTION
        assert sel.confidence == CONFIDENCE_MEDIUM

    def test_ambiguous_returns_none(self):
        sel = select_replay_target(
            "refactor the module",
            _ARGPARSE_SOURCE,
        )
        assert sel.target_symbol is None
        assert sel.reason == REASON_AMBIGUOUS
        assert sel.confidence == CONFIDENCE_LOW

    def test_no_code_returns_none(self):
        sel = select_replay_target("fix the bug", None)
        assert sel.target_symbol is None
        assert sel.reason == REASON_NO_CODE

    def test_empty_code_returns_none(self):
        sel = select_replay_target("fix the bug", "")
        assert sel.target_symbol is None
        assert sel.reason == REASON_NO_CODE


# ---------------------------------------------------------------------------
# Pocket-tasks regression fixture — spec deliverable #10
# ---------------------------------------------------------------------------


def _pocket_tasks_argparse_source(*, buggy: bool) -> str:
    clean_body = (
        "    tasks = load_tasks()\n"
        "    for task in tasks:\n"
        "        status = 'X' if task['done'] else ' '\n"
        "        print(f\"[{status}] {task['id']}: {task['name']}\")"
    )
    buggy_body = (
        "    tasks = load_tasks()\n"
        "    return  # BUG: exits before printing\n"
        "    for task in tasks:\n"
        "        print(task)"
    )
    body = buggy_body if buggy else clean_body
    return (
        "import argparse\n"
        "import json\n"
        "\n"
        "TASKS_FILE = \"/tmp/.pocket_tasks.json\"\n"
        "\n"
        "\n"
        "def load_tasks():\n"
        "    return []\n"
        "\n"
        "\n"
        "def save_tasks(tasks):\n"
        "    return\n"
        "\n"
        "\n"
        "def add_task(args):\n"
        "    return\n"
        "\n"
        "\n"
        "def list_tasks(args):\n"
        f"{body}\n"
        "\n"
        "\n"
        "def done_task(args):\n"
        "    return\n"
        "\n"
        "\n"
        "def main():\n"
        "    parser = argparse.ArgumentParser()\n"
        "    subparsers = parser.add_subparsers(dest=\"command\", required=True)\n"
        "\n"
        "    add_parser = subparsers.add_parser(\"add\")\n"
        "    add_parser.set_defaults(func=add_task)\n"
        "\n"
        "    list_parser = subparsers.add_parser(\"list\")\n"
        "    list_parser.set_defaults(func=list_tasks)\n"
        "\n"
        "    done_parser = subparsers.add_parser(\"done\")\n"
        "    done_parser.set_defaults(func=done_task)\n"
        "\n"
        "    args = parser.parse_args()\n"
        "    args.func(args)\n"
        "\n"
        "\n"
        "if __name__ == \"__main__\":\n"
        "    main()\n"
    )


_POCKET_TASKS_MAIN_MODULE = """\
\"\"\"Pocket Tasks - A minimal CLI task manager.\"\"\"
import sys

from . import add_task, done_task, list_tasks


def main() -> None:
    \"\"\"CLI entry point.\"\"\"
    if len(sys.argv) < 2:
        print("Usage: pocket <add|list|done> [args]")
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "add" and len(sys.argv) >= 3:
        add_task(" ".join(sys.argv[2:]))
    elif cmd == "list":
        list_tasks()
    elif cmd == "done" and len(sys.argv) >= 3:
        done_task(int(sys.argv[2]))
    else:
        print("Usage: pocket <add|list|done> [args]")
        sys.exit(1)


if __name__ == "__main__":
    main()
"""


_POCKET_TASKS_INIT_MODULE = """\
\"\"\"Pocket Tasks package.\"\"\"
import json
import sys
from pathlib import Path

TASKS_FILE = Path.home() / ".pocket_tasks.json"


def load_tasks() -> list[dict]:
    if not TASKS_FILE.exists():
        return []
    return json.loads(TASKS_FILE.read_text() or "[]")


def save_tasks(tasks):
    TASKS_FILE.write_text(json.dumps(tasks, indent=2))


def add_task(name: str) -> None:
    tasks = load_tasks()
    new_id = max((t["id"] for t in tasks), default=0) + 1
    tasks.append({"id": new_id, "name": name, "done": False})
    save_tasks(tasks)
    sys.stdout.write(f"Added task {new_id}: {name}\\n")


def list_tasks() -> None:
    tasks = load_tasks()
    for t in tasks:
        status = "X" if t["done"] else " "
        sys.stdout.write(f"[{status}] {t['id']}: {t['name']}\\n")


def done_task(task_id: int) -> None:
    tasks = load_tasks()
    for t in tasks:
        if t["id"] == task_id:
            t["done"] = True
            save_tasks(tasks)
            return
"""


class TestCrossFileHandlerResolution:
    """Spec deliverable: when the primary buggy file is a dispatcher
    wrapper (pocket-tasks ``__main__.py``) and the handler lives in
    a sibling file that was also read during the agent turn
    (``__init__.py``), the selector follows the dispatch arrow across
    files and picks the handler symbol + handler file as the target.

    Before this fix, the selector stopped at ``single_top_level_function``
    and targeted ``main`` for the ``"Introduce a bug in the list
    command"`` prompt — see :class:`TestPocketTasksRegressionFixture`
    for the same failure-mode in its simpler single-file shape.
    """

    _MAIN_PATH = "/proj/pocket_tasks/__main__.py"
    _INIT_PATH = "/proj/pocket_tasks/__init__.py"

    def _secondary(self, include_init: bool = True) -> list[tuple[str, str]]:
        if not include_init:
            return []
        return [(self._INIT_PATH, _POCKET_TASKS_INIT_MODULE)]

    def test_cross_file_resolves_list_command_to_handler_in_init(self):
        sel = select_replay_target(
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist.",
            _POCKET_TASKS_MAIN_MODULE,
            target_file=self._MAIN_PATH,
            artifact="modify_code",
            secondary_sources=self._secondary(),
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.target_file == self._INIT_PATH
        assert sel.reason == REASON_CROSS_FILE_COMMAND_DISPATCH
        assert sel.confidence == CONFIDENCE_HIGH
        assert sel.dispatcher_symbol == "main"
        assert sel.dispatch_kind == DISPATCH_IF_ELIF
        assert sel.resolution_path == (
            'main -> command "list" -> list_tasks'
        )

    def test_cross_file_resolves_add_command_to_handler_in_init(self):
        sel = select_replay_target(
            "Fix the bug in the `add` command.",
            _POCKET_TASKS_MAIN_MODULE,
            target_file=self._MAIN_PATH,
            artifact="fix_bug",
            secondary_sources=self._secondary(),
        )
        assert sel.target_symbol == "add_task"
        assert sel.target_file == self._INIT_PATH
        assert sel.reason == REASON_CROSS_FILE_COMMAND_DISPATCH
        assert sel.resolution_path == (
            'main -> command "add" -> add_task'
        )

    def test_cross_file_resolves_done_command_to_handler_in_init(self):
        sel = select_replay_target(
            "Fix the bug in the `done` command.",
            _POCKET_TASKS_MAIN_MODULE,
            target_file=self._MAIN_PATH,
            artifact="fix_bug",
            secondary_sources=self._secondary(),
        )
        assert sel.target_symbol == "done_task"
        assert sel.target_file == self._INIT_PATH
        assert sel.reason == REASON_CROSS_FILE_COMMAND_DISPATCH

    def test_without_secondary_falls_back_to_single_top_level_dispatcher(self):
        """Conservative fallback: no secondary sources → can't resolve
        the handler → return ``main`` with medium confidence and mark
        it as a dispatcher target so downstream tools can downgrade
        the claim."""
        sel = select_replay_target(
            "Introduce a bug in the `list` command.",
            _POCKET_TASKS_MAIN_MODULE,
            target_file=self._MAIN_PATH,
            artifact="modify_code",
            secondary_sources=[],
        )
        assert sel.target_symbol == "main"
        assert sel.reason == REASON_SINGLE_TOP_LEVEL_FUNCTION
        assert sel.confidence == CONFIDENCE_MEDIUM
        assert sel.is_dispatcher_target is True

    def test_handler_missing_from_secondary_stays_on_dispatcher(self):
        """If the secondary file exists but does NOT define the named
        handler (e.g. the handler is exported from yet another
        module), resolution fails and we fall back to the single-
        top-level dispatcher rather than hallucinating a target."""
        unrelated_sibling = (
            "\"\"\"Unrelated helpers.\"\"\"\n\n"
            "def util():\n    return 42\n"
        )
        sel = select_replay_target(
            "Introduce a bug in the `list` command.",
            _POCKET_TASKS_MAIN_MODULE,
            target_file=self._MAIN_PATH,
            artifact="modify_code",
            secondary_sources=[
                ("/proj/pocket_tasks/util.py", unrelated_sibling)
            ],
        )
        assert sel.target_symbol == "main"
        assert sel.reason == REASON_SINGLE_TOP_LEVEL_FUNCTION

    def test_explicit_dispatcher_intent_beats_cross_file_resolution(self):
        """When the prompt is explicitly about the dispatcher itself
        (``"argument parsing"``, ``"the main function"``, ...) we keep
        ``main`` even though the secondary file would let us follow
        the arrow to a handler."""
        sel = select_replay_target(
            "Refactor the main function — argument parsing should "
            "support a global --verbose flag before dispatching any "
            "command.",
            _POCKET_TASKS_MAIN_MODULE,
            target_file=self._MAIN_PATH,
            artifact="modify_code",
            secondary_sources=self._secondary(),
        )
        assert sel.target_symbol == "main"
        assert sel.reason == REASON_PROMPT_TARGETS_DISPATCHER
        assert sel.is_dispatcher_target is True

    def test_cross_file_when_primary_is_handler_file(self):
        """Case (c): the primary buggy file IS the handler module
        (``__init__.py`` with ``list_tasks`` defined at top level).
        The dispatcher — ``main`` with ``if cmd == "list":
        list_tasks()`` — lives in a *secondary* file (``__main__.py``).

        The selector must still resolve ``list`` → ``list_tasks``
        because the handler is a local top-level symbol; target_file
        stays on the primary file so the rendered prompt simply shows
        the local handler.  This is the exact pocket-tasks shape
        where the trace's oldest read was ``__init__.py`` and
        ``__main__.py`` was read later.
        """
        sel = select_replay_target(
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist.",
            _POCKET_TASKS_INIT_MODULE,
            target_file=self._INIT_PATH,
            artifact="modify_code",
            secondary_sources=[(self._MAIN_PATH, _POCKET_TASKS_MAIN_MODULE)],
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.target_file == self._INIT_PATH
        assert sel.reason == REASON_CROSS_FILE_COMMAND_DISPATCH
        assert sel.confidence == CONFIDENCE_HIGH
        assert sel.dispatcher_symbol == "main"
        assert sel.dispatch_kind == DISPATCH_IF_ELIF
        assert sel.resolution_path == (
            'main -> command "list" -> list_tasks'
        )
        assert sel.metadata.get("dispatcher_file") == self._MAIN_PATH

    def test_corrupt_preview_regex_fallback(self):
        """Morph's file-content preview occasionally drops a single
        leading space on a body line, producing ``IndentationError``
        when Python's AST tries to parse it.  We've seen this exact
        shape for pocket-tasks ``__main__.py`` in live traces.  The
        selector must still resolve the dispatch arrow because the
        if-chain is still unambiguous to the eye — we rely on the
        regex fallback in :func:`_regex_if_chain_mappings` for that.
        """
        corrupted_main = _POCKET_TASKS_MAIN_MODULE.replace(
            "    cmd = sys.argv[1]",
            "   cmd = sys.argv[1]",  # 3 spaces — real Morph corruption
        )
        assert "   cmd = sys.argv[1]" in corrupted_main
        # Sanity: ast.parse really does refuse this file, so we're
        # genuinely exercising the regex path and not the AST path.
        import ast
        try:
            ast.parse(corrupted_main)
        except SyntaxError:
            pass
        else:
            raise AssertionError("precondition: corrupted_main should fail ast.parse")
        sel = select_replay_target(
            "Introduce a bug in the `list` command.",
            _POCKET_TASKS_INIT_MODULE,
            target_file=self._INIT_PATH,
            artifact="modify_code",
            secondary_sources=[(self._MAIN_PATH, corrupted_main)],
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.reason == REASON_CROSS_FILE_COMMAND_DISPATCH
        assert sel.dispatch_kind == DISPATCH_IF_ELIF

    def test_local_handler_beats_cross_file_resolution(self):
        """Sanity check: when the handler IS local to the buggy file,
        the local match wins — cross-file resolution should never
        fire when we can resolve within the primary file."""
        local_source = (
            "import sys\n\n"
            "def list_tasks():\n"
            "    pass\n\n"
            "def main():\n"
            "    cmd = sys.argv[1]\n"
            "    if cmd == 'list':\n"
            "        list_tasks()\n"
        )
        sel = select_replay_target(
            "Fix the bug in the `list` command.",
            local_source,
            target_file=self._MAIN_PATH,
            artifact="fix_bug",
            secondary_sources=self._secondary(),
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.target_file == self._MAIN_PATH
        assert sel.reason == REASON_MANUAL_DISPATCH_COMMAND_MAPPING


class TestPromptfooCrossFileResolutionMetadata:
    """End-to-end: the generated YAML carries the cross-file dispatch
    metadata fields (``dispatcher_function``, ``resolved_handler_function``,
    ``resolution_path``) and the rendered prompt shows the HANDLER
    file's code, not the dispatcher's."""

    def _pair(self) -> dict:
        return {
            "prompt": (
                "Introduce a bug in the `list` command so that it prints "
                "nothing even when tasks exist."
            ),
            "response": "done",
            "timestamp": "2026-04-22T19:01:28Z",
            "trace_hash": "cross_file_hash",
            "agentic_context": {
                "file_reads": [
                    {
                        "path": "pocket_tasks/__main__.py",
                        "content": _POCKET_TASKS_MAIN_MODULE,
                    },
                    {
                        "path": "pocket_tasks/__init__.py",
                        "content": _POCKET_TASKS_INIT_MODULE,
                    },
                ],
            },
        }

    def test_metadata_includes_cross_file_fields(self):
        meta = _build_yaml(self._pair())["tests"][0]["metadata"]
        assert meta["required_output_format"] == "function_only"
        assert meta["target_function"] == "list_tasks"
        assert meta["target_selection_reason"] == (
            REASON_CROSS_FILE_COMMAND_DISPATCH
        )
        assert meta["target_selection_confidence"] == CONFIDENCE_HIGH
        assert meta["target_dispatch_kind"] == DISPATCH_IF_ELIF
        assert meta["dispatcher_function"] == "main"
        assert meta["resolved_handler_function"] == "list_tasks"
        assert meta["resolution_path"] == (
            'main -> command "list" -> list_tasks'
        )

    def test_prompt_shows_handler_file_not_dispatcher(self):
        test = _build_yaml(self._pair())["tests"][0]
        rendered = test["vars"]["prompt"]
        assert "def list_tasks()" in rendered
        assert "Return ONLY the complete `list_tasks`" in rendered
        # The dispatcher wrapper from __main__.py must NOT leak into
        # the ``## Starting code`` block — the model should only see
        # the function it must edit.
        assert "def main()" not in rendered
        assert 'elif cmd == "list"' not in rendered

    def test_rubric_targets_handler(self):
        test = _build_yaml(self._pair())["tests"][0]
        rubric = test["assert"][1]["value"]
        assert "`list_tasks`" in rubric
        assert "`main`" not in rubric


class TestPocketTasksRegressionFixture:
    """Spec deliverable #10: the exact failure mode we observed in the
    pocket-tasks trace — six helper functions including ``main``,
    argparse routing ``list → list_tasks``, and a prompt that refers
    to the ``list`` command.  Selecting ``main`` is the regression we
    must never let regress."""

    def test_introduce_bug_list_command_selects_list_tasks(self):
        sel = select_replay_target(
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist.",
            _pocket_tasks_argparse_source(buggy=False),
            target_file="/proj/pocket_tasks/__main__.py",
            artifact="modify_code",
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.target_symbol != "main"
        assert sel.reason == REASON_ARGPARSE_COMMAND_MAPPING
        assert sel.dispatch_kind == DISPATCH_ARGPARSE
        assert sel.confidence == CONFIDENCE_HIGH
        assert sel.language == "python"

    def test_fix_bug_list_command_selects_list_tasks(self):
        sel = select_replay_target(
            "Fix the bug in the `list` command.",
            _pocket_tasks_argparse_source(buggy=True),
            target_file="/proj/pocket_tasks/__main__.py",
            artifact="fix_bug",
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.target_symbol != "main"
        assert sel.reason == REASON_ARGPARSE_COMMAND_MAPPING


# ---------------------------------------------------------------------------
# End-to-end Promptfoo YAML — metadata wiring
# ---------------------------------------------------------------------------


def _build_yaml(pair: dict) -> dict:
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
    y = generate_promptfoo_config(
        [pair],
        providers,
        judge_provider=judge,
        replay_mode="agentic",
        llm_refine_rubrics=False,
    )
    return yaml.safe_load(y)


class TestPromptfooMetadataSurfacesSelection:

    def _pair(self, *, source: str, prompt: str, trace: str) -> dict:
        return {
            "prompt": prompt,
            "response": "ok",
            "timestamp": "2026-04-22T00:00:00Z",
            "trace_hash": trace,
            "agentic_context": {
                "file_reads": [
                    {
                        "path": "pocket_tasks/__main__.py",
                        "content": source,
                    },
                ],
            },
        }

    def test_argparse_list_command_metadata(self):
        pair = self._pair(
            source=_ARGPARSE_SOURCE,
            prompt="Introduce a bug in the `list` command.",
            trace="argparse_list_hash",
        )
        meta = _build_yaml(pair)["tests"][0]["metadata"]
        assert meta["target_function"] == "list_tasks"
        assert meta["target_selection_reason"] == REASON_ARGPARSE_COMMAND_MAPPING
        assert meta["target_selection_confidence"] == CONFIDENCE_HIGH
        assert meta["target_dispatch_kind"] == DISPATCH_ARGPARSE
        assert meta.get("target_is_dispatcher") is not True

    def test_if_elif_list_command_metadata(self):
        pair = self._pair(
            source=_IF_ELIF_SOURCE,
            prompt="Introduce a bug in the `list` command.",
            trace="if_elif_list_hash",
        )
        meta = _build_yaml(pair)["tests"][0]["metadata"]
        assert meta["target_function"] == "list_tasks"
        assert meta["target_selection_reason"] == (
            REASON_MANUAL_DISPATCH_COMMAND_MAPPING
        )
        assert meta["target_dispatch_kind"] == DISPATCH_IF_ELIF

    def test_dict_dispatch_list_command_metadata(self):
        pair = self._pair(
            source=_DICT_DISPATCH_SOURCE,
            prompt="Introduce a bug in the `list` command.",
            trace="dict_list_hash",
        )
        meta = _build_yaml(pair)["tests"][0]["metadata"]
        assert meta["target_function"] == "list_tasks"
        assert meta["target_selection_reason"] == (
            REASON_DICT_DISPATCH_COMMAND_MAPPING
        )
        assert meta["target_dispatch_kind"] == DISPATCH_DICT

    def test_match_case_list_command_metadata(self):
        pair = self._pair(
            source=_MATCH_CASE_SOURCE,
            prompt="Introduce a bug in the `list` command.",
            trace="match_list_hash",
        )
        meta = _build_yaml(pair)["tests"][0]["metadata"]
        assert meta["target_function"] == "list_tasks"
        assert meta["target_selection_reason"] == (
            REASON_MATCH_DISPATCH_COMMAND_MAPPING
        )
        assert meta["target_dispatch_kind"] == DISPATCH_MATCH

    def test_dispatcher_intent_metadata_flags_dispatcher(self):
        pair = self._pair(
            source=_ARGPARSE_SOURCE,
            prompt=(
                "Refactor the main function — argument parsing should "
                "support a global --verbose flag."
            ),
            trace="dispatcher_hash",
        )
        meta = _build_yaml(pair)["tests"][0]["metadata"]
        assert meta["target_function"] == "main"
        assert meta["target_selection_reason"] == (
            REASON_PROMPT_TARGETS_DISPATCHER
        )
        assert meta["target_is_dispatcher"] is True

    def test_ambiguous_prompt_omits_selection_metadata(self):
        """Multi-region wording resolves to unified_diff with no
        target — the metadata block must NOT carry a stale
        ``target_selection_reason`` or ``target_function`` field."""
        pair = self._pair(
            source=_ARGPARSE_SOURCE,
            prompt=(
                "Refactor the module — split it into multiple files "
                "and move persistence into a new module."
            ),
            trace="ambiguous_hash",
        )
        meta = _build_yaml(pair)["tests"][0]["metadata"]
        assert meta["required_output_format"] == "unified_diff"
        assert "target_function" not in meta
        assert "target_selection_reason" not in meta
        assert "target_selection_confidence" not in meta

    def test_end_to_end_uses_selected_target_in_prompt_and_rubric(self):
        """Integration check: once the selector picks ``list_tasks``
        the function-only contract and the rubric BOTH name that
        function, so the eval target agrees with the selection."""
        pair = self._pair(
            source=_IF_ELIF_SOURCE,
            prompt="Introduce a bug in the `list` command.",
            trace="integration_hash",
        )
        test = _build_yaml(pair)["tests"][0]
        assert test["metadata"]["target_function"] == "list_tasks"
        rendered_prompt = test["vars"]["prompt"]
        assert "Return ONLY the complete `list_tasks`" in rendered_prompt
        assert "def list_tasks(args):" in rendered_prompt
        assert "def main():" not in rendered_prompt
        rubric = test["assert"][1]["value"]
        assert "`list_tasks`" in rubric
        assert "`main`" not in rubric


# ---------------------------------------------------------------------------
# Language-adapter extensibility — a tiny fake adapter
# ---------------------------------------------------------------------------


class TestLanguageAdapterExtensibility:
    """Show that a non-Python language adapter can plug into the
    selector by duck-typing the protocol.  This locks in the
    architecture deliverable from the spec: Python support ships
    first, but the selector is not tied to Python internals.
    """

    class _FakeAdapter:
        language = "fake"

        def matches_path(self, path: str) -> bool:
            return isinstance(path, str) and path.endswith(".fake")

        def top_level_symbols(self, code: str) -> list[str]:
            return [
                line.split()[1]
                for line in code.splitlines()
                if line.startswith("func ")
            ]

        def command_mappings(self, code: str) -> list[CommandMapping]:
            mappings: list[CommandMapping] = []
            for line in code.splitlines():
                # Fake DSL: ``route "list" -> list_tasks``.
                if line.startswith("route "):
                    parts = line.split()
                    if len(parts) == 4 and parts[2] == "->":
                        mappings.append(
                            CommandMapping(
                                command=parts[1].strip('"'),
                                handler=parts[3],
                                dispatch_kind="fake_router",
                            )
                        )
            return mappings

        def likely_dispatcher_symbols(self, code: str) -> set[str]:
            return {"main"} if "func main" in code else set()

        def extract_symbol_source(self, code: str, symbol: str) -> str | None:
            return None

        def has_localized_bug(self, code: str, symbol: str) -> bool:
            return False

    def test_fake_adapter_satisfies_protocol(self):
        assert isinstance(self._FakeAdapter(), LanguageAdapter)

    def test_selector_consumes_fake_adapter_command_mapping(self):
        code = (
            "func main\n"
            "func list_tasks\n"
            'route "list" -> list_tasks\n'
        )
        sel = select_replay_target(
            "Fix the bug in the `list` command.",
            code,
            target_file="app.fake",
            adapter=self._FakeAdapter(),
            artifact="fix_bug",
        )
        assert sel.target_symbol == "list_tasks"
        assert sel.language == "fake"
        assert sel.dispatch_kind == "fake_router"
        assert isinstance(sel, TargetSelection)
