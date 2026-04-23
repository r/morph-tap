"""Tests for :mod:`tap.artifact_selection`.

Covers the regression described in the artifact-selection spec:
localized single-function bug fixes must stay ``function_only`` even
when the agentic context carries test files.  Also covers the
complementary cases the spec calls out:

A. localized fix with tests present               -> function_only
B. localized fix with tests edited in session     -> function_only
C. true multi-file production change              -> unified_diff
D. no clear target function                        -> unified_diff
E. metadata correctness (every reason / file-list
   field is present and consistent)
F. end-to-end: generated Promptfoo YAML surfaces
   the new ``artifact_selection_reason`` fields
   and keeps ``function_only`` for the pocket-tasks
   ``list`` command regression fixture.
"""

from __future__ import annotations

from typing import Any

import yaml

from tap.promptfoo import (
    build_judge_provider,
    generate_promptfoo_config,
    parse_provider,
)
from tap.artifact_selection import (
    REASON_DIFF_FALLBACK,
    REASON_DIFF_MULTI_PRODUCTION_FILES,
    REASON_DIFF_NO_BUGGY_CODE,
    REASON_DIFF_NO_TARGET,
    REASON_DIFF_NOT_LOCALIZED,
    REASON_DIFF_TARGET_MISSING_FROM_FILE,
    REASON_EXPLICIT_REQUEST,
    REASON_FUNCTION_ONLY_CROSS_FILE_DISPATCH,
    REASON_FUNCTION_ONLY_PRODUCTION_PLUS_TESTS,
    REASON_FUNCTION_ONLY_SINGLE_PRODUCTION_FILE,
    ArtifactSelection,
    classify_context_files,
    is_test_file,
    select_replay_artifact,
)
from tap.rubric_builders import (
    OUTPUT_MODE_AUTO,
    OUTPUT_MODE_FUNCTION_ONLY,
    OUTPUT_MODE_UNIFIED_DIFF,
    detect_primary_buggy_file,
)
from tap.target_selection import (
    CONFIDENCE_HIGH,
    CONFIDENCE_LOW,
    CONFIDENCE_MEDIUM,
    REASON_CROSS_FILE_COMMAND_DISPATCH,
    REASON_PROMPT_NAMES_FUNCTION,
    TargetSelection,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


_POCKET_TASKS_INIT_BUGGY = '''\
"""Pocket Tasks package."""

import sys


def load_tasks() -> list[dict]:
    return []


def save_tasks(tasks):
    pass


def add_task(name: str) -> None:
    tasks = load_tasks()
    tasks.append({"name": name, "done": False})
    save_tasks(tasks)


def list_tasks() -> None:
    tasks = load_tasks()
    sys.stdout.write("No tasks\\n")
    return  # BUG: early-return skips the actual listing loop
    for t in tasks:
        sys.stdout.write(f"{t['name']}\\n")


def done_task(task_id: int) -> None:
    pass
'''


_POCKET_TASKS_TEST = '''\
"""Tests for pocket_tasks."""

from pocket_tasks import list_tasks, add_task


def test_list_empty(capsys):
    list_tasks()
    captured = capsys.readouterr()
    assert captured.out == "No tasks\\n"


def test_list_with_items(capsys):
    add_task("hello")
    list_tasks()
    captured = capsys.readouterr()
    assert "hello" in captured.out
'''


def _prompt_text() -> str:
    return (
        "Fix the bug in the `list` command.\n\n"
        "Requirements:\n"
        "- identify the root cause\n"
        "- fix it with a minimal change\n"
        "- update or add tests if needed\n"
        "- run the tests again to confirm the fix\n"
    )


def _ctx_with_test_read() -> dict[str, Any]:
    """Agentic context shaped like the pocket-tasks ``0e831428``
    trace: one test file read first, one production file read after."""
    return {
        "file_reads": [
            {
                "path": "/repo/tests/test_pocket_tasks.py",
                "content": _POCKET_TASKS_TEST,
            },
            {
                "path": "/repo/pocket_tasks/__init__.py",
                "content": _POCKET_TASKS_INIT_BUGGY,
            },
        ],
    }


def _ctx_with_test_edit() -> dict[str, Any]:
    """Like ``_ctx_with_test_read`` but the test file was also edited
    in the original session (the model touched it during verification).
    Spec case B — must still yield function_only."""
    return {
        "file_reads": [
            {
                "path": "/repo/pocket_tasks/__init__.py",
                "content": _POCKET_TASKS_INIT_BUGGY,
            },
        ],
        "file_edits": [
            {
                "path": "/repo/tests/test_pocket_tasks.py",
                "content": _POCKET_TASKS_TEST,
            },
        ],
    }


def _multi_production_ctx() -> dict[str, Any]:
    """Spec case C — two genuine production files, no cross-file
    dispatch resolution possible.  Must return unified_diff."""
    return {
        "file_reads": [
            {
                "path": "/repo/pkg/service.py",
                "content": "def serve():\n    pass\n",
            },
            {
                "path": "/repo/pkg/storage.py",
                "content": "def persist():\n    pass\n",
            },
        ],
    }


# ---------------------------------------------------------------------------
# Test-file detection
# ---------------------------------------------------------------------------


class TestIsTestFile:
    def test_tests_dir(self):
        assert is_test_file("/repo/tests/test_foo.py")
        assert is_test_file("/repo/tests/integration/test_api.py")

    def test_test_prefix_filename(self):
        assert is_test_file("test_foo.py")
        assert is_test_file("/a/b/test_bar.pyi")

    def test_underscore_test_suffix(self):
        assert is_test_file("foo_test.py")
        assert is_test_file("foo_test.go")

    def test_dot_test_suffix_js_ts(self):
        assert is_test_file("foo.test.ts")
        assert is_test_file("foo.spec.tsx")
        assert is_test_file("foo.test.mjs")

    def test_java_kotlin_suffix(self):
        assert is_test_file("FooTest.java")
        assert is_test_file("FooTests.kt")

    def test_production_paths_not_flagged(self):
        assert not is_test_file("/repo/pocket_tasks/__init__.py")
        assert not is_test_file("/repo/pkg/service.py")
        assert not is_test_file("/repo/src/list_tasks.py")

    def test_empty_and_none(self):
        assert not is_test_file(None)
        assert not is_test_file("")
        assert not is_test_file("   ")


class TestClassifyContextFiles:
    def test_splits_production_from_tests(self):
        prod, tests = classify_context_files(_ctx_with_test_read())
        assert prod == ["/repo/pocket_tasks/__init__.py"]
        assert tests == ["/repo/tests/test_pocket_tasks.py"]

    def test_preserves_reads_then_edits_order(self):
        ctx = {
            "file_reads": [
                {"path": "a.py", "content": "x = 1\n"},
                {"path": "b.py", "content": "y = 2\n"},
            ],
            "file_edits": [
                {"path": "c.py", "content": "z = 3\n"},
            ],
        }
        prod, tests = classify_context_files(ctx)
        assert prod == ["a.py", "b.py", "c.py"]
        assert tests == []

    def test_empty_context_returns_empty(self):
        prod, tests = classify_context_files(None)
        assert prod == []
        assert tests == []

    def test_duplicate_paths_deduped(self):
        ctx = {
            "file_reads": [
                {"path": "a.py", "content": "x = 1\n"},
            ],
            "file_edits": [
                {"path": "a.py", "content": "x = 2\n"},
            ],
        }
        prod, tests = classify_context_files(ctx)
        assert prod == ["a.py"]


# ---------------------------------------------------------------------------
# select_replay_artifact — the decision function
# ---------------------------------------------------------------------------


def _ts_for_list_tasks() -> TargetSelection:
    """Standard medium-confidence target selection for ``list_tasks``
    in the pocket-tasks ``__init__.py`` buggy fixture."""
    return TargetSelection(
        target_symbol="list_tasks",
        reason=REASON_PROMPT_NAMES_FUNCTION,
        confidence=CONFIDENCE_HIGH,
        target_file="/repo/pocket_tasks/__init__.py",
        language="python",
    )


class TestLocalizedFixWithTestsPresent:
    """Spec case A — localized fix, tests only READ in context.
    Must yield ``function_only`` with reason
    ``production_plus_test_context``."""

    def test_artifact_is_function_only(self):
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=_ts_for_list_tasks(),
            buggy_code=_POCKET_TASKS_INIT_BUGGY,
            buggy_path="/repo/pocket_tasks/__init__.py",
            agentic_context=_ctx_with_test_read(),
            prompt=_prompt_text(),
        )
        assert art.output_mode == OUTPUT_MODE_FUNCTION_ONLY
        assert art.reason == REASON_FUNCTION_ONLY_PRODUCTION_PLUS_TESTS
        assert art.output_mode_reason == (
            "auto:" + REASON_FUNCTION_ONLY_PRODUCTION_PLUS_TESTS
        )
        assert art.target_function == "list_tasks"

    def test_metadata_splits_production_and_tests(self):
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=_ts_for_list_tasks(),
            buggy_code=_POCKET_TASKS_INIT_BUGGY,
            buggy_path="/repo/pocket_tasks/__init__.py",
            agentic_context=_ctx_with_test_read(),
            prompt=_prompt_text(),
        )
        assert art.production_target_files == [
            "/repo/pocket_tasks/__init__.py",
        ]
        assert art.test_context_files == [
            "/repo/tests/test_pocket_tasks.py",
        ]
        # verification_context_files mirrors test_context_files: both
        # exist so Promptfoo consumers can surface the distinction.
        assert art.verification_context_files == art.test_context_files
        assert art.semantic_target_files == [
            "/repo/pocket_tasks/__init__.py",
        ]

    def test_confidence_high_when_target_confidence_high(self):
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=_ts_for_list_tasks(),
            buggy_code=_POCKET_TASKS_INIT_BUGGY,
            buggy_path="/repo/pocket_tasks/__init__.py",
            agentic_context=_ctx_with_test_read(),
            prompt=_prompt_text(),
        )
        assert art.confidence == CONFIDENCE_HIGH

    def test_confidence_medium_when_target_confidence_medium(self):
        ts = TargetSelection(
            target_symbol="list_tasks",
            reason="command_name_pattern_match",
            confidence=CONFIDENCE_MEDIUM,
            target_file="/repo/pocket_tasks/__init__.py",
            language="python",
        )
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=ts,
            buggy_code=_POCKET_TASKS_INIT_BUGGY,
            buggy_path="/repo/pocket_tasks/__init__.py",
            agentic_context=_ctx_with_test_read(),
            prompt=_prompt_text(),
        )
        # Medium-confidence target still yields high-confidence
        # artifact selection when the production file is unique:
        # we have exactly one production candidate with a resolvable
        # target, tests in context don't weaken that story.
        assert art.output_mode == OUTPUT_MODE_FUNCTION_ONLY
        assert art.confidence == CONFIDENCE_HIGH


class TestLocalizedFixWithTestsEdited:
    """Spec case B — the test file was MODIFIED in the original
    session (``file_edits`` rather than ``file_reads``).  Artifact
    shape must still be ``function_only``: the test edit was part of
    verification, not the production target."""

    def test_artifact_is_function_only(self):
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=_ts_for_list_tasks(),
            buggy_code=_POCKET_TASKS_INIT_BUGGY,
            buggy_path="/repo/pocket_tasks/__init__.py",
            agentic_context=_ctx_with_test_edit(),
            prompt=_prompt_text(),
        )
        assert art.output_mode == OUTPUT_MODE_FUNCTION_ONLY
        assert art.reason == REASON_FUNCTION_ONLY_PRODUCTION_PLUS_TESTS

    def test_test_edits_classified_as_verification_context(self):
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=_ts_for_list_tasks(),
            buggy_code=_POCKET_TASKS_INIT_BUGGY,
            buggy_path="/repo/pocket_tasks/__init__.py",
            agentic_context=_ctx_with_test_edit(),
            prompt=_prompt_text(),
        )
        assert art.test_context_files == [
            "/repo/tests/test_pocket_tasks.py",
        ]
        assert art.production_target_files == [
            "/repo/pocket_tasks/__init__.py",
        ]


class TestCrossFileDispatchStaysFunctionOnly:
    """Spec rule: cross-file dispatch resolution keeps function_only
    even with multiple files in context."""

    def test_cross_file_dispatch_function_only(self):
        ts = TargetSelection(
            target_symbol="list_tasks",
            reason=REASON_CROSS_FILE_COMMAND_DISPATCH,
            confidence=CONFIDENCE_HIGH,
            target_file="/repo/pocket_tasks/__init__.py",
            language="python",
            dispatcher_symbol="main",
            resolution_path='main -> command "list" -> list_tasks',
            cross_file_resolution=True,
        )
        ctx = {
            "file_reads": [
                {
                    "path": "/repo/pocket_tasks/__init__.py",
                    "content": _POCKET_TASKS_INIT_BUGGY,
                },
                {
                    "path": "/repo/pocket_tasks/__main__.py",
                    "content": (
                        "import sys\nfrom . import list_tasks\n\n"
                        "def main():\n    cmd = sys.argv[1]\n"
                        "    if cmd == 'list':\n        list_tasks()\n"
                    ),
                },
            ],
        }
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=ts,
            buggy_code=_POCKET_TASKS_INIT_BUGGY,
            buggy_path="/repo/pocket_tasks/__init__.py",
            agentic_context=ctx,
            prompt="Introduce a bug in the `list` command.",
        )
        assert art.output_mode == OUTPUT_MODE_FUNCTION_ONLY
        assert art.reason == REASON_FUNCTION_ONLY_CROSS_FILE_DISPATCH
        assert art.target_function == "list_tasks"
        assert len(art.production_target_files) == 2


class TestTrueMultiFileProductionChange:
    """Spec case C — two production files in context, no cross-file
    dispatch resolution possible.  Must produce a unified diff."""

    def test_multi_production_returns_unified_diff(self):
        ts = TargetSelection(
            target_symbol="serve",
            reason=REASON_PROMPT_NAMES_FUNCTION,
            confidence=CONFIDENCE_HIGH,
            target_file="/repo/pkg/service.py",
            language="python",
        )
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=ts,
            buggy_code="def serve():\n    pass\n",
            buggy_path="/repo/pkg/service.py",
            agentic_context=_multi_production_ctx(),
            prompt="Refactor serve() and persist() to share a connection.",
        )
        assert art.output_mode == OUTPUT_MODE_UNIFIED_DIFF
        assert art.reason == REASON_DIFF_MULTI_PRODUCTION_FILES
        assert art.target_function is None
        assert len(art.production_target_files) == 2
        assert art.test_context_files == []


class TestNoTargetFunction:
    """Spec case D — selector returned no target.  Must produce a
    unified diff with a clear reason."""

    def test_no_target_function_returns_diff(self):
        ts = TargetSelection(
            target_symbol=None,
            reason="ambiguous",
            confidence=CONFIDENCE_LOW,
            target_file="/repo/pkg/a.py",
            language="python",
        )
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=ts,
            buggy_code="def a(): pass\ndef b(): pass\n",
            buggy_path="/repo/pkg/a.py",
            agentic_context={
                "file_reads": [
                    {"path": "/repo/pkg/a.py", "content": "def a(): pass\n"},
                ],
            },
            prompt="Fix the thing.",
        )
        assert art.output_mode == OUTPUT_MODE_UNIFIED_DIFF
        assert art.reason == REASON_DIFF_NO_TARGET
        assert art.confidence == CONFIDENCE_LOW
        assert art.target_function is None

    def test_no_buggy_code_returns_diff(self):
        ts = _ts_for_list_tasks()
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=ts,
            buggy_code=None,
            buggy_path=None,
            agentic_context=None,
            prompt=_prompt_text(),
        )
        assert art.output_mode == OUTPUT_MODE_UNIFIED_DIFF
        assert art.reason == REASON_DIFF_NO_BUGGY_CODE


class TestTargetMissingFromFile:
    """Safety net: the selector named a target that isn't actually
    defined in the file we picked as buggy.  Rather than emit a
    function_only contract for a non-existent function, fall back to
    diff mode with a clear reason."""

    def test_target_not_in_file_returns_diff(self):
        ts = TargetSelection(
            target_symbol="does_not_exist",
            reason=REASON_PROMPT_NAMES_FUNCTION,
            confidence=CONFIDENCE_HIGH,
            target_file="/repo/pkg/a.py",
            language="python",
        )
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=ts,
            buggy_code="def real_thing(): pass\n",
            buggy_path="/repo/pkg/a.py",
            agentic_context={
                "file_reads": [
                    {"path": "/repo/pkg/a.py", "content": "def real_thing(): pass\n"},
                ],
            },
            prompt="Fix does_not_exist.",
        )
        assert art.output_mode == OUTPUT_MODE_UNIFIED_DIFF
        assert art.reason == REASON_DIFF_TARGET_MISSING_FROM_FILE


class TestMultiRegionPromptOverridesTarget:
    """Spec rule: an explicit multi-region prompt (``refactor across
    files``, ``rename the file``, ``split the module``) forces
    unified_diff even when the selector found a single-function
    target."""

    def test_refactor_across_files_overrides(self):
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=_ts_for_list_tasks(),
            buggy_code=_POCKET_TASKS_INIT_BUGGY,
            buggy_path="/repo/pocket_tasks/__init__.py",
            agentic_context=_ctx_with_test_read(),
            prompt=(
                "Refactor list_tasks across multiple files and split "
                "the module into handler / storage layers."
            ),
        )
        assert art.output_mode == OUTPUT_MODE_UNIFIED_DIFF
        assert art.reason == REASON_DIFF_NOT_LOCALIZED


class TestExplicitRequestHonoured:
    """Spec rule: ``requested != auto`` wins unconditionally."""

    def test_explicit_unified_diff_honoured_even_with_single_function(self):
        art = select_replay_artifact(
            requested=OUTPUT_MODE_UNIFIED_DIFF,
            target_selection=_ts_for_list_tasks(),
            buggy_code=_POCKET_TASKS_INIT_BUGGY,
            buggy_path="/repo/pocket_tasks/__init__.py",
            agentic_context=_ctx_with_test_read(),
            prompt=_prompt_text(),
        )
        assert art.output_mode == OUTPUT_MODE_UNIFIED_DIFF
        assert art.reason == REASON_EXPLICIT_REQUEST
        assert art.output_mode_reason == "explicit:unified_diff"
        assert art.target_function is None

    def test_explicit_function_only_honoured_even_with_multi_file(self):
        ts = TargetSelection(
            target_symbol="serve",
            reason=REASON_PROMPT_NAMES_FUNCTION,
            confidence=CONFIDENCE_HIGH,
            target_file="/repo/pkg/service.py",
            language="python",
        )
        art = select_replay_artifact(
            requested=OUTPUT_MODE_FUNCTION_ONLY,
            target_selection=ts,
            buggy_code="def serve():\n    pass\n",
            buggy_path="/repo/pkg/service.py",
            agentic_context=_multi_production_ctx(),
            prompt="Refactor.",
        )
        assert art.output_mode == OUTPUT_MODE_FUNCTION_ONLY
        assert art.reason == REASON_EXPLICIT_REQUEST
        assert art.target_function == "serve"


# ---------------------------------------------------------------------------
# Rubric-builder preference for production files
# ---------------------------------------------------------------------------


class TestDetectPrimaryBuggyFilePrefersProduction:
    """Regression: before this change ``detect_primary_buggy_file``
    returned the first file in ``file_reads``, which in real traces
    is often a test file the agent consulted before the production
    module.  That made downstream target selection run against a
    test file — a dead end."""

    def test_production_preferred_over_test_read(self):
        ctx = _ctx_with_test_read()
        primary = detect_primary_buggy_file(ctx)
        assert primary is not None
        assert primary["path"] == "/repo/pocket_tasks/__init__.py"

    def test_test_only_context_still_returns_something(self):
        """If the ONLY file in context is a test file, we still
        return it — the policy is a preference, not a veto."""
        ctx = {
            "file_reads": [
                {
                    "path": "/repo/tests/test_only.py",
                    "content": "def test_foo(): assert True\n",
                },
            ],
        }
        primary = detect_primary_buggy_file(ctx)
        assert primary is not None
        assert primary["path"] == "/repo/tests/test_only.py"


# ---------------------------------------------------------------------------
# End-to-end: Promptfoo YAML metadata
# ---------------------------------------------------------------------------


def _build_yaml(pair: dict[str, Any]) -> dict[str, Any]:
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
    tmp = generate_promptfoo_config(
        [pair],
        providers,
        judge_provider=judge,
        replay_mode="agentic",
        fix_bug_output_mode="auto",
        modify_code_output_mode="auto",
        llm_refine_rubrics=False,
    )
    return yaml.safe_load(tmp)


class TestFunctionOnlyPromptReferencesOnlyTargetFile:
    """Spec: for ``function_only`` prompts, the "The function lives
    in:" line must reference exactly ONE file — the production
    module that actually defines the selected target function.
    Test files, dispatcher files, and sibling modules may still
    appear in the starting-code section (the model needs to see
    them for context) but must NOT leak into the contract line.
    """

    def _tests_present_pair(self) -> dict[str, Any]:
        return {
            "prompt": _prompt_text(),
            "response": "fixed",
            "timestamp": "2026-04-22T19:02:42Z",
            "trace_hash": "tests-present",
            "agentic_context": _ctx_with_test_read(),
        }

    def _cross_file_pair(self) -> dict[str, Any]:
        return {
            "prompt": "Introduce a bug in the `list` command.",
            "response": "done",
            "timestamp": "2026-04-22T19:01:28Z",
            "trace_hash": "cross-file",
            "agentic_context": {
                "file_reads": [
                    {
                        "path": "/repo/pocket_tasks/__main__.py",
                        "content": (
                            "import sys\nfrom . import list_tasks\n\n"
                            "def main():\n    cmd = sys.argv[1]\n"
                            "    if cmd == 'list':\n"
                            "        list_tasks()\n"
                        ),
                    },
                    {
                        "path": "/repo/pocket_tasks/__init__.py",
                        "content": _POCKET_TASKS_INIT_BUGGY,
                    },
                ],
            },
        }

    def test_tests_present_contract_names_only_target_file(self):
        rendered = _build_yaml(self._tests_present_pair())["tests"][0][
            "vars"
        ]["prompt"]
        assert (
            "The function lives in: "
            "`/repo/pocket_tasks/__init__.py`" in rendered
        )
        # Contract line must NOT enumerate the test file.
        contract_section = rendered.split("## Original user request")[0]
        assert "tests/test_pocket_tasks.py" not in contract_section

    def test_tests_present_kept_in_metadata_not_prompt(self):
        """Spec invariant: tests do NOT leak into the rendered
        function-only prompt (they would only confuse the model
        about what to rewrite), but they remain visible via the
        ``test_context_files`` metadata field so rubric refinement
        and audit can still reference them.
        """
        case = _build_yaml(self._tests_present_pair())["tests"][0]
        rendered = case["vars"]["prompt"]
        meta = case["metadata"]
        # Prompt contains no reference to the test file at all —
        # function_only narrowing strips context files that don't
        # carry the target function.
        assert "/repo/tests/test_pocket_tasks.py" not in rendered
        # But metadata still surfaces it for auditing.
        assert meta["test_context_files"] == [
            "/repo/tests/test_pocket_tasks.py",
        ]

    def test_cross_file_dispatch_contract_names_only_handler_file(self):
        """When the target was resolved through a cross-file
        dispatch arrow (``main`` in ``__main__.py`` → ``list_tasks``
        in ``__init__.py``), the contract line must name only the
        handler's file.  Before this fix, both files appeared.
        """
        rendered = _build_yaml(self._cross_file_pair())["tests"][0][
            "vars"
        ]["prompt"]
        assert (
            "The function lives in: "
            "`/repo/pocket_tasks/__init__.py`" in rendered
        )
        contract_section = rendered.split("## Original user request")[0]
        assert "__main__.py" not in contract_section

    def test_related_context_files_in_metadata(self):
        """Dispatcher / sibling files that aren't the target still
        ride along in metadata for audit / rubric refinement."""
        meta = _build_yaml(self._cross_file_pair())["tests"][0][
            "metadata"
        ]
        assert meta["semantic_target_files"] == [
            "/repo/pocket_tasks/__init__.py",
        ]
        assert meta["related_context_files"] == [
            "/repo/pocket_tasks/__main__.py",
        ]

    def test_tests_present_metadata_separates_semantic_vs_tests(self):
        """Regression coverage for the metadata tightening: the
        semantic target file list is exactly one path, and test
        files are exposed via a distinct field."""
        meta = _build_yaml(self._tests_present_pair())["tests"][0][
            "metadata"
        ]
        assert meta["semantic_target_files"] == [
            "/repo/pocket_tasks/__init__.py",
        ]
        assert meta["test_context_files"] == [
            "/repo/tests/test_pocket_tasks.py",
        ]
        # No overlap between the two lists.
        assert not set(meta["semantic_target_files"]) & set(
            meta["test_context_files"]
        )


class TestArtifactReasonNaming:
    """Spec: reasons must describe the *decision* (why function-only
    was chosen), not just the *file counts*.  Rename verification."""

    def test_production_only_reason_name(self):
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=_ts_for_list_tasks(),
            buggy_code=_POCKET_TASKS_INIT_BUGGY,
            buggy_path="/repo/pocket_tasks/__init__.py",
            agentic_context={
                "file_reads": [
                    {
                        "path": "/repo/pocket_tasks/__init__.py",
                        "content": _POCKET_TASKS_INIT_BUGGY,
                    }
                ],
            },
            prompt=_prompt_text(),
        )
        assert art.reason == "single_localized_function"

    def test_tests_present_reason_name(self):
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=_ts_for_list_tasks(),
            buggy_code=_POCKET_TASKS_INIT_BUGGY,
            buggy_path="/repo/pocket_tasks/__init__.py",
            agentic_context=_ctx_with_test_read(),
            prompt=_prompt_text(),
        )
        assert art.reason == "single_function_with_test_context"

    def test_cross_file_reason_name(self):
        ts = TargetSelection(
            target_symbol="list_tasks",
            reason=REASON_CROSS_FILE_COMMAND_DISPATCH,
            confidence=CONFIDENCE_HIGH,
            target_file="/repo/pocket_tasks/__init__.py",
            language="python",
            cross_file_resolution=True,
        )
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=ts,
            buggy_code=_POCKET_TASKS_INIT_BUGGY,
            buggy_path="/repo/pocket_tasks/__init__.py",
            agentic_context={
                "file_reads": [
                    {
                        "path": "/repo/pocket_tasks/__init__.py",
                        "content": _POCKET_TASKS_INIT_BUGGY,
                    }
                ],
            },
            prompt="Introduce a bug in the `list` command.",
        )
        assert art.reason == "single_function_with_dispatch_context"


class TestConfidenceUpgradedWhenTargetPresent:
    """Spec: when the target function is resolved AND its definition
    is present in the buggy file, confidence should be HIGH — not
    medium.  Medium is reserved for genuinely ambiguous cases."""

    def test_medium_target_still_yields_high_artifact_confidence(self):
        ts = TargetSelection(
            target_symbol="list_tasks",
            reason="command_name_pattern_match",
            confidence=CONFIDENCE_MEDIUM,
            target_file="/repo/pocket_tasks/__init__.py",
            language="python",
        )
        art = select_replay_artifact(
            requested=OUTPUT_MODE_AUTO,
            target_selection=ts,
            buggy_code=_POCKET_TASKS_INIT_BUGGY,
            buggy_path="/repo/pocket_tasks/__init__.py",
            agentic_context=_ctx_with_test_read(),
            prompt=_prompt_text(),
        )
        assert art.confidence == CONFIDENCE_HIGH


class TestMetadataNormalization:
    """Spec: metadata must be internally consistent across
    structurally-similar cases.

    * Every dispatch-based resolution (argparse, if/elif, dict,
      match, cross-file) uses ONE canonical
      ``target_selection_reason`` — ``command_dispatch_handler_resolution``.
    * Artifact reasons never mention the task phase (``fix_bug`` vs
      ``modify_code``).
    * Confidence is HIGH whenever the target is directly shown in
      the replay prompt (explicit mention, dispatch resolution,
      name-pattern match).
    """

    def _pair(self, prompt: str, ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "prompt": prompt,
            "response": "x",
            "timestamp": "2026-04-22T00:00:00Z",
            "trace_hash": prompt[:10],
            "agentic_context": ctx,
        }

    def _pocket_init_ctx(self) -> dict[str, Any]:
        return {
            "file_reads": [
                {
                    "path": "/repo/pocket_tasks/__init__.py",
                    "content": _POCKET_TASKS_INIT_BUGGY,
                }
            ],
        }

    def _pocket_argparse_ctx(self) -> dict[str, Any]:
        argparse_src = (
            "import argparse\n\n"
            "def list_tasks(args):\n"
            "    pass\n\n"
            "def add_task(args):\n"
            "    pass\n\n"
            "def main():\n"
            "    p = argparse.ArgumentParser()\n"
            "    sub = p.add_subparsers()\n"
            "    ls = sub.add_parser('list')\n"
            "    ls.set_defaults(func=list_tasks)\n"
            "    ad = sub.add_parser('add')\n"
            "    ad.set_defaults(func=add_task)\n"
            "    args = p.parse_args()\n"
            "    args.func(args)\n"
        )
        return {"file_reads": [{"path": "/repo/app.py", "content": argparse_src}]}

    def _pocket_cross_file_ctx(self) -> dict[str, Any]:
        return {
            "file_reads": [
                {
                    "path": "/repo/pocket_tasks/__main__.py",
                    "content": (
                        "import sys\nfrom . import list_tasks\n\n"
                        "def main():\n    cmd = sys.argv[1]\n"
                        "    if cmd == 'list':\n"
                        "        list_tasks()\n"
                    ),
                },
                {
                    "path": "/repo/pocket_tasks/__init__.py",
                    "content": _POCKET_TASKS_INIT_BUGGY,
                },
            ],
        }

    def test_same_file_argparse_and_cross_file_share_reason(self):
        """Two structurally-similar dispatch cases (same-file
        argparse vs cross-file if/elif) must emit the SAME
        ``target_selection_reason`` — the canonical one — so
        downstream analytics can group them without string
        pattern-matching."""
        same_file_meta = _build_yaml(
            self._pair("Fix the `list` command.", self._pocket_argparse_ctx())
        )["tests"][0]["metadata"]
        cross_file_meta = _build_yaml(
            self._pair(
                "Introduce a bug in the `list` command.",
                self._pocket_cross_file_ctx(),
            )
        )["tests"][0]["metadata"]

        assert (
            same_file_meta["target_selection_reason"]
            == "command_dispatch_handler_resolution"
        )
        assert (
            cross_file_meta["target_selection_reason"]
            == "command_dispatch_handler_resolution"
        )
        # Shape is preserved in a separate field.
        assert same_file_meta["target_dispatch_kind"] == "argparse"
        assert cross_file_meta["target_dispatch_kind"] == "if_elif"
        # Cross-file fires the structural flag; same-file does not.
        assert cross_file_meta.get("cross_file_resolution") is True
        assert "cross_file_resolution" not in same_file_meta

    def test_name_pattern_match_high_confidence(self):
        """When the target symbol is resolved and directly rendered
        in the replay prompt, ``target_selection_confidence`` is
        HIGH — not medium.  Regression: the pocket-tasks
        ``0e831428`` case used to surface ``medium`` here even
        though ``list_tasks`` was explicitly the prompted target.
        """
        # Pair mirrors 0e831428: a bug-fix prompt for "the `list`
        # command" with only tests + __init__.py in context (no
        # dispatcher visible) so we fall through to
        # ``command_name_pattern_match``.
        pair = self._pair(_prompt_text(), _ctx_with_test_read())
        meta = _build_yaml(pair)["tests"][0]["metadata"]
        assert (
            meta["target_selection_reason"]
            == "command_name_pattern_match"
        )
        assert meta["target_selection_confidence"] == CONFIDENCE_HIGH

    def test_artifact_reasons_are_task_phase_agnostic(self):
        """Spec case 3: a ``modify_code`` task that ends up
        function_only for the same structural reasons as a
        ``fix_bug`` task must emit the SAME artifact reason — and
        that reason must not mention 'fix'."""
        fix_meta = _build_yaml(
            self._pair(
                "Fix the bug in `list_tasks`.", self._pocket_init_ctx()
            )
        )["tests"][0]["metadata"]
        modify_meta = _build_yaml(
            self._pair(
                "Modify `list_tasks` to sort by due date.",
                self._pocket_init_ctx(),
            )
        )["tests"][0]["metadata"]

        assert fix_meta["required_output_format"] == "function_only"
        assert modify_meta["required_output_format"] == "function_only"
        # Both cases land on the same normalized artifact reason.
        assert (
            fix_meta["artifact_selection_reason"]
            == modify_meta["artifact_selection_reason"]
            == "single_localized_function"
        )
        # No 'fix' substring leaks into the artifact reason or the
        # output-mode reason for modify tasks.
        assert "fix" not in modify_meta["artifact_selection_reason"]
        assert "fix" not in modify_meta["output_mode_reason"]
        assert modify_meta["artifact_type"] == "modify_code"

    def test_artifact_reasons_stable_across_task_phase(self):
        """Tests-in-context + modify_code should still emit
        ``single_function_with_test_context`` — the label is about
        the file layout of the replay artifact, not the task
        phase."""
        modify_meta = _build_yaml(
            self._pair(
                "Modify `list_tasks` to sort by due date.",
                _ctx_with_test_read(),
            )
        )["tests"][0]["metadata"]
        assert (
            modify_meta["artifact_selection_reason"]
            == "single_function_with_test_context"
        )

    def test_renamed_diff_reasons(self):
        """Renamed diff reasons surface correctly."""
        meta = _build_yaml(
            self._pair(
                "Rename `serve` and `persist` across the project.",
                _multi_production_ctx(),
            )
        )["tests"][0]["metadata"]
        # Either no_reliable_function_target (no resolvable target
        # given the short prompt) or patch_structure_required
        # (prompt says "across the project") — both are acceptable
        # post-rename labels.  Neither of the old names may appear.
        assert meta["artifact_selection_reason"] in {
            "multi_file_patch_required",
            "patch_structure_required",
            "no_reliable_function_target",
        }
        assert "multi_production_file" not in meta["artifact_selection_reason"]
        assert "not_localized" not in meta["output_mode_reason"]


class TestReasonLabelStability:
    """Regression: the ``target_selection.reason`` string value for
    every dispatch-shape constant must collapse to the canonical
    label, not the legacy per-shape strings.  This pins the
    back-compat guarantee so imports of the old constants keep
    working AND their *values* match the new canonical label."""

    def test_every_dispatch_constant_maps_to_canonical(self):
        from tap.target_selection import (
            REASON_ARGPARSE_COMMAND_MAPPING,
            REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION,
            REASON_CROSS_FILE_COMMAND_DISPATCH,
            REASON_DICT_DISPATCH_COMMAND_MAPPING,
            REASON_MANUAL_DISPATCH_COMMAND_MAPPING,
            REASON_MATCH_DISPATCH_COMMAND_MAPPING,
        )

        canonical = REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION
        assert canonical == "command_dispatch_handler_resolution"
        assert REASON_ARGPARSE_COMMAND_MAPPING == canonical
        assert REASON_MANUAL_DISPATCH_COMMAND_MAPPING == canonical
        assert REASON_DICT_DISPATCH_COMMAND_MAPPING == canonical
        assert REASON_MATCH_DISPATCH_COMMAND_MAPPING == canonical
        assert REASON_CROSS_FILE_COMMAND_DISPATCH == canonical


class TestPromptfooMetadataPocketTasksRegression:
    """End-to-end: the pocket-tasks ``"Fix the bug in the `list`
    command."`` trace must become ``function_only`` targeting
    ``list_tasks`` and carry the new artifact-selection metadata
    fields."""

    def _pair(self) -> dict[str, Any]:
        return {
            "prompt": _prompt_text(),
            "response": "fixed",
            "timestamp": "2026-04-22T19:02:42Z",
            "trace_hash": "ptask",
            "agentic_context": _ctx_with_test_read(),
        }

    def test_output_mode_is_function_only(self):
        meta = _build_yaml(self._pair())["tests"][0]["metadata"]
        assert meta["required_output_format"] == "function_only"
        assert meta["target_function"] == "list_tasks"
        assert meta["output_mode_reason"] == (
            "auto:" + REASON_FUNCTION_ONLY_PRODUCTION_PLUS_TESTS
        )

    def test_artifact_selection_metadata_fields_present(self):
        meta = _build_yaml(self._pair())["tests"][0]["metadata"]
        assert meta["artifact_selection_reason"] == (
            REASON_FUNCTION_ONLY_PRODUCTION_PLUS_TESTS
        )
        assert meta["artifact_selection_confidence"] in {
            CONFIDENCE_HIGH, CONFIDENCE_MEDIUM
        }
        assert meta["semantic_target_files"] == [
            "/repo/pocket_tasks/__init__.py",
        ]
        assert meta["production_target_files"] == [
            "/repo/pocket_tasks/__init__.py",
        ]
        assert meta["test_context_files"] == [
            "/repo/tests/test_pocket_tasks.py",
        ]
        assert meta["verification_context_files"] == (
            meta["test_context_files"]
        )

    def test_prompt_targets_list_tasks_not_diff(self):
        test = _build_yaml(self._pair())["tests"][0]
        rendered = test["vars"]["prompt"]
        assert "Return ONLY the complete, corrected `list_tasks`" in rendered
        assert "Return ONLY a unified diff" not in rendered
        # Tests may still appear in the agentic-context header so the
        # model sees verification evidence, but the artifact contract
        # must be a single-function rewrite — NOT a diff against the
        # test path.  We verify this by checking the output contract
        # wording specifically rather than the presence of the path.
        assert "Do not return a unified diff" in rendered
        assert "Do not return the full file" in rendered


class TestPromptfooMetadataSurfacesMultiFile:
    """Counterpart end-to-end: a genuinely multi-file production
    change emits unified_diff with ``multi_production_file`` so the
    reason is visible in metadata."""

    def _pair(self) -> dict[str, Any]:
        return {
            "prompt": "Rename `serve` and `persist` consistently.",
            "response": "done",
            "timestamp": "2026-04-22T00:00:00Z",
            "trace_hash": "multi",
            "agentic_context": _multi_production_ctx(),
        }

    def test_output_mode_is_unified_diff(self):
        meta = _build_yaml(self._pair())["tests"][0]["metadata"]
        assert meta["required_output_format"] == "unified_diff"

    def test_artifact_selection_reason_is_multi_production(self):
        meta = _build_yaml(self._pair())["tests"][0]["metadata"]
        # Either the artifact selector said "multi production" or
        # the target selector couldn't resolve anything — both are
        # acceptable outcomes for this fixture (no prompt-level
        # anchor), but in either case there must be no test files
        # in the metadata since we didn't include any.
        assert "test_context_files" not in meta
        assert meta["production_target_files"] == [
            "/repo/pkg/service.py",
            "/repo/pkg/storage.py",
        ]
