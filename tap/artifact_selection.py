"""Replay-artifact / output-mode selection policy.

This module decides what **shape** of replay artifact a Morph trace
should be exported as (``function_only`` vs ``unified_diff``) and
*why*.  It sits one level above :func:`tap.target_selection.
select_replay_target`: the target selector answers "which function?",
this module answers "now what output format do we ask the replay
model to produce?".

The separation matters because the two decisions have different
inputs:

* target selection looks at prompt semantics + the code itself
  (dispatcher/handler structure, direct mentions, AST signals);
* **artifact selection** looks at the agentic context as a whole —
  how many *production* files were touched, whether tests tagged
  along, whether the prompt hints at a patch-shaped change — and
  decides whether we can still pin the replay to a single function
  or whether the model needs to produce a multi-file diff.

Policy (see the spec in the surrounding commit):

1. A resolved single-function semantic target with buggy code that
   actually contains that function is a strong signal for
   ``function_only``.
2. Test files in the agentic context are **verification context**,
   not a reason to escalate the artifact — they may shape the
   rubric but do not force the output mode.
3. Multi-region prompt hints (rename, split, cross-file refactor,
   multi-file patch phrasing) short-circuit back to
   ``unified_diff`` regardless of target confidence.
4. An explicit requested mode (anything other than ``auto``) wins.

The decision is returned as a plain :class:`ArtifactSelection` so
callers (``tap.promptfoo``) can surface every reason field in the
exported YAML.  That gives a human reader a straight line from
"why did this task become function-only?" back to the file
classification and target-selection signals.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

from tap.rubric_builders import (
    OUTPUT_MODE_AUTO,
    OUTPUT_MODE_FUNCTION_ONLY,
    OUTPUT_MODE_UNIFIED_DIFF,
    _prompt_suggests_multi_region_change,
    top_level_function_names,
)
from tap.target_selection import (
    CONFIDENCE_HIGH,
    CONFIDENCE_LOW,
    CONFIDENCE_MEDIUM,
    REASON_CROSS_FILE_COMMAND_DISPATCH,
    TargetSelection,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Artifact-selection reasons
# ---------------------------------------------------------------------------
#
# These strings are the payload of ``artifact_selection_reason`` and
# ``output_mode_reason`` metadata fields in the generated Promptfoo
# YAML.  ``auto:`` prefix means the ``auto`` resolver picked it;
# ``explicit:`` means the user pinned the mode.

REASON_EXPLICIT_REQUEST = "explicit"
# Naming policy: every label describes the *artifact decision*
# (why function_only or unified_diff was selected) without leaking
# the original task phase (fix / modify / create).  A
# ``modify_code`` task that ends up as function_only for the same
# structural reasons as a ``fix_bug`` task uses the SAME reason
# label — the task phase is already recorded separately in
# ``artifact_type`` metadata.
REASON_FUNCTION_ONLY_SINGLE_PRODUCTION_FILE = "single_localized_function"
REASON_FUNCTION_ONLY_PRODUCTION_PLUS_TESTS = (
    "single_function_with_test_context"
)
REASON_FUNCTION_ONLY_CROSS_FILE_DISPATCH = (
    "single_function_with_dispatch_context"
)
REASON_DIFF_MULTI_PRODUCTION_FILES = "multi_file_patch_required"
REASON_DIFF_NOT_LOCALIZED = "patch_structure_required"
REASON_DIFF_NO_BUGGY_CODE = "no_buggy_code"
REASON_DIFF_NO_TARGET = "no_reliable_function_target"
REASON_DIFF_TARGET_MISSING_FROM_FILE = "target_missing_from_file"
REASON_DIFF_FALLBACK = "unified_diff"


# ---------------------------------------------------------------------------
# Test-file detection
# ---------------------------------------------------------------------------
#
# The heuristic is deliberately loose: anything under a ``tests/``
# directory OR any filename that looks like a test module counts as
# a test file.  This covers the common Python / JS / TS / Go / Java
# conventions without hardcoding project-specific layouts.  We still
# treat the signal as a heuristic — a secondary file that matches
# these patterns is classified as "test context", not forbidden from
# artifact selection.  The policy lives in :func:`select_replay_artifact`.

_TEST_DIR_FRAGMENTS: tuple[str, ...] = (
    "/tests/",
    "/test/",
    "/__tests__/",
    "/spec/",
    "/specs/",
)

_TEST_FILENAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|[/\\])test_[^/\\]+\.(?:py|pyi)$", re.IGNORECASE),
    re.compile(r"(?:^|[/\\])[^/\\]+_test\.(?:py|pyi|go)$", re.IGNORECASE),
    re.compile(r"(?:^|[/\\])[^/\\]+\.test\.(?:js|jsx|ts|tsx|mjs|cjs)$", re.IGNORECASE),
    re.compile(r"(?:^|[/\\])[^/\\]+\.spec\.(?:js|jsx|ts|tsx|mjs|cjs)$", re.IGNORECASE),
    re.compile(r"(?:^|[/\\])[^/\\]+Test\.(?:java|kt)$"),
    re.compile(r"(?:^|[/\\])[^/\\]+Tests\.(?:java|kt|cs)$"),
)


def is_test_file(path: str | None) -> bool:
    """Heuristically classify ``path`` as a test file.

    Returns ``False`` for unknown / empty paths so non-file-backed
    contexts (synthetic snippets, stdin, etc.) never trigger test-
    file policy accidentally.  The check is purely lexical — we do
    not open the file.
    """
    if not path or not isinstance(path, str):
        return False
    norm = path.replace(os.sep, "/").lower()
    for frag in _TEST_DIR_FRAGMENTS:
        if frag in norm:
            return True
    for pat in _TEST_FILENAME_PATTERNS:
        if pat.search(path):
            return True
    return False


def classify_context_files(
    agentic_context: dict[str, Any] | None,
) -> tuple[list[str], list[str]]:
    """Split the agentic context's file paths into (production, test).

    The input is the same ``agentic_context`` shape that is stored in
    Morph turns — dict with ``file_reads`` / ``file_edits`` lists of
    ``{"path", "content"}`` entries.  Ordering is preserved:
    production files come in the order they appear across reads and
    then edits; test files likewise.  Duplicates are dropped.
    """
    production: list[str] = []
    tests: list[str] = []
    seen: set[str] = set()
    if not agentic_context:
        return production, tests
    for key in ("file_reads", "file_edits"):
        for entry in agentic_context.get(key) or []:
            if not isinstance(entry, dict):
                continue
            path = entry.get("path")
            if not isinstance(path, str) or not path or path in seen:
                continue
            seen.add(path)
            if is_test_file(path):
                tests.append(path)
            else:
                production.append(path)
    return production, tests


# ---------------------------------------------------------------------------
# Decision record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArtifactSelection:
    """Result of :func:`select_replay_artifact`.

    All fields are part of the metadata the caller should emit in
    the exported Promptfoo test case.  The split between
    ``semantic_target_files`` (where the actual fix lives) and
    ``verification_context_files`` (tests that were read but are not
    the artifact target) makes it easy to audit why a task became
    ``function_only`` vs ``unified_diff``.

    ``related_context_files`` holds every other production file in
    the agentic context that is NOT the semantic target (dispatcher
    modules, sibling helpers read for context, etc.).  Keeping this
    separate from ``semantic_target_files`` makes it safe to say
    "the function lives in: <semantic_target_files[0]>" in the
    rendered prompt while still preserving the broader context for
    rubric refinement and audit.
    """

    output_mode: str
    reason: str
    confidence: str
    target_function: str | None = None
    semantic_target_files: list[str] = field(default_factory=list)
    production_target_files: list[str] = field(default_factory=list)
    related_context_files: list[str] = field(default_factory=list)
    test_context_files: list[str] = field(default_factory=list)
    verification_context_files: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def output_mode_reason(self) -> str:
        """Promptfoo-YAML-friendly reason string (``auto:…`` /
        ``explicit:…``) for the ``output_mode_reason`` metadata
        field.  Mirrors the old ``_explain_auto_diff_fallback``
        strings so existing consumers don't need to change.
        """
        if self.reason == REASON_EXPLICIT_REQUEST:
            return f"explicit:{self.output_mode}"
        return f"auto:{self.reason}"


# ---------------------------------------------------------------------------
# Core decision
# ---------------------------------------------------------------------------


def select_replay_artifact(
    *,
    requested: str,
    target_selection: TargetSelection | None,
    buggy_code: str | None,
    buggy_path: str | None,
    agentic_context: dict[str, Any] | None,
    prompt: str | None,
) -> ArtifactSelection:
    """Decide the output-mode + reason for a single replay task.

    The policy is the one the user spec'd:

    * An explicit request (anything other than ``auto``) wins with
      ``REASON_EXPLICIT_REQUEST``; test-file counts and target
      confidence are recorded but not used to override the caller.
    * Multi-region prompt hints ("rename across files", "split into
      two modules", explicit "unified diff", …) force
      ``unified_diff`` regardless of target — the prompt's own
      shape says patch.
    * If the target selector resolved a handler through a
      cross-file dispatch arrow, the task is still localized to one
      function (just in the handler's file) and we return
      ``function_only``.
    * If exactly one **production** file carries the target and the
      target function is top-level in that file, we return
      ``function_only`` — even when test files tagged along in the
      agentic context.  This is the regression fix.
    * More than one production file with a target that can't be
      narrowed → ``unified_diff`` with ``multi_production_file``.
    * Anything else (no target, missing buggy code, target not
      found in file) → ``unified_diff`` with a specific reason so
      the failure mode is visible in YAML metadata.

    Tests in the agentic context are **never** the sole reason to
    escalate artifact shape.  They show up in
    :attr:`ArtifactSelection.test_context_files` so reviewers can
    see them, and downstream rubric builders may still reference
    them — but ``select_replay_artifact`` never treats them as
    artifact-defining on their own.
    """
    production_files, test_files = classify_context_files(agentic_context)

    # The "semantic target file" is the single production file the
    # target selector settled on.  If it's in our production list,
    # surface it as the semantic target; otherwise fall back to the
    # original buggy_path so metadata always names something real.
    semantic_target_files: list[str] = []
    target_file = (
        target_selection.target_file if target_selection is not None else None
    )
    if target_file and target_file in production_files:
        semantic_target_files = [target_file]
    elif buggy_path and not is_test_file(buggy_path):
        semantic_target_files = [buggy_path]

    # Everything else production-side is "related context" — sibling
    # modules, dispatcher files, helper modules the agent read to
    # understand the change.  They are tracked separately so the
    # function-only prompt can say "the function lives in: <one
    # file>" without pretending the function spans the whole
    # production tree.
    related_context_files = [
        p for p in production_files if p not in semantic_target_files
    ]

    target_func = (
        target_selection.target_symbol if target_selection is not None else None
    )

    base_metadata: dict[str, Any] = {}
    if target_selection is not None:
        base_metadata["target_selection_reason"] = target_selection.reason
        base_metadata["target_selection_confidence"] = target_selection.confidence

    def _build(
        output_mode: str,
        reason: str,
        confidence: str,
        *,
        target_function: str | None = None,
    ) -> ArtifactSelection:
        return ArtifactSelection(
            output_mode=output_mode,
            reason=reason,
            confidence=confidence,
            target_function=target_function,
            semantic_target_files=list(semantic_target_files),
            production_target_files=list(production_files),
            related_context_files=list(related_context_files),
            test_context_files=list(test_files),
            verification_context_files=list(test_files),
            metadata=dict(base_metadata),
        )

    # 1. Explicit requests win unconditionally.
    if requested != OUTPUT_MODE_AUTO:
        return _build(
            requested,
            REASON_EXPLICIT_REQUEST,
            CONFIDENCE_HIGH,
            target_function=(
                target_func if requested == OUTPUT_MODE_FUNCTION_ONLY else None
            ),
        )

    # 2. Prompt explicitly signals a multi-region / patch-shaped task.
    if _prompt_suggests_multi_region_change(prompt or ""):
        return _build(
            OUTPUT_MODE_UNIFIED_DIFF,
            REASON_DIFF_NOT_LOCALIZED,
            CONFIDENCE_HIGH,
        )

    # 3. No buggy code available at all — nothing to anchor to.
    if buggy_code is None or not buggy_code.strip():
        return _build(
            OUTPUT_MODE_UNIFIED_DIFF,
            REASON_DIFF_NO_BUGGY_CODE,
            CONFIDENCE_LOW,
        )

    # 4. No target function resolved — diff fallback.
    if not target_func:
        return _build(
            OUTPUT_MODE_UNIFIED_DIFF,
            REASON_DIFF_NO_TARGET,
            CONFIDENCE_LOW,
        )

    # 5. Target was resolved cross-file through a dispatch arrow.
    #    Artifact is still localized to one function, just in a
    #    different file than the original buggy pick.  Key off the
    #    structural ``cross_file_resolution`` flag rather than the
    #    (now-normalized) reason string — the reason label is the
    #    same whether dispatch was local or cross-file.
    if (
        target_selection is not None
        and target_selection.cross_file_resolution
    ):
        names = top_level_function_names(buggy_code)
        if target_func in names:
            return _build(
                OUTPUT_MODE_FUNCTION_ONLY,
                REASON_FUNCTION_ONLY_CROSS_FILE_DISPATCH,
                CONFIDENCE_HIGH,
                target_function=target_func,
            )

    names = top_level_function_names(buggy_code)
    if target_func not in names:
        return _build(
            OUTPUT_MODE_UNIFIED_DIFF,
            REASON_DIFF_TARGET_MISSING_FROM_FILE,
            CONFIDENCE_LOW,
        )

    # 6. The heart of this change: decide based on PRODUCTION files
    #    only.  Tests come along for the rubric but never escalate
    #    the artifact shape.  Confidence is HIGH whenever the target
    #    was resolved AND its body is present in the file — the old
    #    medium fallback only happened when the selector's own
    #    confidence was low, but a function we can actually see in
    #    the file is about as certain as artifact selection gets.
    if len(production_files) <= 1:
        reason = (
            REASON_FUNCTION_ONLY_PRODUCTION_PLUS_TESTS
            if test_files
            else REASON_FUNCTION_ONLY_SINGLE_PRODUCTION_FILE
        )
        return _build(
            OUTPUT_MODE_FUNCTION_ONLY,
            reason,
            CONFIDENCE_HIGH,
            target_function=target_func,
        )

    # 7. Multiple production files in context AND no cross-file
    #    dispatch resolution could localize us → this is genuinely
    #    a multi-file task; produce a diff.
    return _build(
        OUTPUT_MODE_UNIFIED_DIFF,
        REASON_DIFF_MULTI_PRODUCTION_FILES,
        CONFIDENCE_MEDIUM,
    )
