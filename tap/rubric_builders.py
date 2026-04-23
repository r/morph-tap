"""Code-specific rubric generation for text-only replay evaluations.

The default `_FIX_BUG_RUBRIC` / `_MODIFY_CODE_RUBRIC` in :mod:`tap.promptfoo`
are deliberately generic: they describe the pass/fail contract for any
fix-bug or modify-code task but do not synthesize a rubric for a
specific buggy snippet.  When the same rubric text is attached to every
fix-bug turn the judge has no concrete anchor — it cannot tell which
construct in the starting code is the bug and which is the intended
behavior that must be preserved.

This module builds **artifact- and code-specific** rubrics by inspecting
the buggy starting code (when available) and emitting an explicit
``VALID / may remain`` vs ``INVALID / must change`` breakdown plus a
``restored_behavior`` description.  It is the rubric equivalent of the
per-artifact output contract in :mod:`tap.replay` — the aim is to give
GPT-5.4-as-judge the concrete distinctions it needs to score a
localized code repair fairly.

Rubric builder entry points
---------------------------

* :func:`build_function_repair_rubric` — for ``function_only`` output
  contracts; the judge compares the response to a corrected version of
  the named function.
* :func:`build_diff_repair_rubric` — for ``unified_diff`` output
  contracts; the judge compares the response to a patch that removes
  the invalid construct while preserving valid ones.
* :func:`build_fix_bug_rubric` / :func:`build_modify_code_rubric` —
  high-level entry points that pick between function / diff variants
  based on the resolved output mode.

These builders are pure (no I/O, no network) and always return a tuple
of ``(rubric_text, rubric_metadata)``.  The metadata is surfaced in the
Promptfoo test case so a human reader of the generated YAML can tell
at a glance what the rubric claims about the buggy code.
"""

from __future__ import annotations

import ast
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# Output modes for localized repair tasks.  These control the rubric
# shape and the output contract the model sees in the prompt.
OUTPUT_MODE_FUNCTION_ONLY = "function_only"
OUTPUT_MODE_UNIFIED_DIFF = "unified_diff"
OUTPUT_MODE_AUTO = "auto"
_VALID_OUTPUT_MODES: frozenset[str] = frozenset(
    {OUTPUT_MODE_FUNCTION_ONLY, OUTPUT_MODE_UNIFIED_DIFF, OUTPUT_MODE_AUTO}
)


# ---------------------------------------------------------------------------
# Code normalization
# ---------------------------------------------------------------------------


_TRACE_ANNOTATION_RE = re.compile(
    r"""^\s*\(
        (?:End\ of\ file
          |(?:Note|Showing)\b
          |[0-9]+\ lines?\ (?:omitted|truncated|elided)
        )
        [^)]*
    \)\s*$""",
    re.VERBOSE,
)


def _strip_trace_annotations(code: str) -> str:
    """Drop Morph-injected file-view annotations that break Python parsers.

    Morph's file-read tool output decorates raw source with parenthetical
    notes such as ``(End of file - total 70 lines)`` or
    ``(Note: 12 lines omitted)``.  They are not valid Python, so
    :func:`ast.parse` raises ``SyntaxError`` and our AST-based detectors
    (argparse command mapping, target-function detection, function
    extraction) silently return empty.  That in turn forces the output
    mode resolver to fall back to ``unified_diff`` even for single-file,
    single-function repairs.

    Stripping these annotations is safe because they always appear on
    their own line and are structurally distinct from real source code
    (a lone ``(...)`` expression statement at module scope is vanishingly
    rare in real code).
    """
    if not code or "(" not in code:
        return code
    kept: list[str] = []
    for line in code.splitlines():
        if _TRACE_ANNOTATION_RE.match(line):
            continue
        kept.append(line)
    stripped = "\n".join(kept)
    if code.endswith("\n"):
        stripped += "\n"
    return stripped


def _safe_ast_parse(code: str) -> ast.Module | None:
    """Best-effort :func:`ast.parse` that first strips Morph annotations.

    Returns ``None`` when the code is still not valid Python after
    normalization.  Callers treat ``None`` as "no AST-visible target".
    """
    if not code:
        return None
    normalized = _strip_trace_annotations(code)
    try:
        tree = ast.parse(normalized)
    except SyntaxError:
        return None
    return tree if isinstance(tree, ast.Module) else None


# ---------------------------------------------------------------------------
# Bug-construct analysis
# ---------------------------------------------------------------------------


def _top_level_function(tree: ast.AST, func_name: str | None) -> ast.FunctionDef | None:
    """Return the AST node for ``func_name`` (first top-level if None)."""
    if not isinstance(tree, ast.Module):
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if func_name is None or node.name == func_name:
                return node
    # Fall back to any nested function if the target is not top-level.
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if func_name is None or node.name == func_name:
                return node
    return None


def _contains_print_call(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Name) and func.id == "print":
                return True
    return False


def _bare_return_in_if(stmt: ast.If) -> bool:
    for sub in stmt.body:
        if isinstance(sub, ast.Return):
            return True
    return False


def _source_segment(code: str, node: ast.AST) -> str | None:
    try:
        segment = ast.get_source_segment(code, node)
    except Exception:
        return None
    if isinstance(segment, str) and segment.strip():
        return segment.strip()
    return None


def analyze_early_return_bug(
    code: str, func_name: str | None = None
) -> dict[str, Any] | None:
    """Detect an early-``return`` bug in ``func_name``.

    Returns a structured description when the pattern matches::

        def f(...):
            ...                         # setup
            if not X:                   # valid guard — may remain
                ...
                return
            return  # <-- INVALID: unconditional, swallows the rest
            for ... in ...:             # intended behavior
                print(...)

    Heuristic:

    * at least one bare ``return`` at the function-body level
      (i.e. directly in ``fn.body``),
    * at least one loop at the function-body level that contains a
      ``print`` call (or any other observable effect) AFTER the bare
      ``return``,
    * optionally an ``if`` block at the function-body level with its
      own ``return`` (the valid guard that must be preserved).

    Returns ``None`` when no clean match.  Callers should fall back to
    the generic code-specific rubric in that case.
    """
    tree = _safe_ast_parse(code)
    if tree is None:
        return None

    fn = _top_level_function(tree, func_name)
    if fn is None:
        return None

    bare_returns: list[ast.Return] = []
    guard_if: ast.If | None = None
    observable_loops: list[ast.AST] = []

    for stmt in fn.body:
        if isinstance(stmt, ast.Return) and stmt.value is None:
            bare_returns.append(stmt)
        elif isinstance(stmt, ast.If) and _bare_return_in_if(stmt) and guard_if is None:
            guard_if = stmt
        elif isinstance(stmt, (ast.For, ast.While)) and _contains_print_call(stmt):
            observable_loops.append(stmt)

    if not bare_returns or not observable_loops:
        return None

    invalid_return = bare_returns[0]
    first_loop = observable_loops[0]
    if invalid_return.lineno > first_loop.lineno:
        return None

    valid_guard_src = _source_segment(code, guard_if) if guard_if is not None else None
    invalid_src = _source_segment(code, invalid_return) or "return"
    loop_src = _source_segment(code, first_loop) or ""

    description: dict[str, Any] = {
        "func_name": fn.name,
        "bug_kind": "unconditional_early_return",
        "invalid_construct": invalid_src,
        "invalid_description": (
            f"the unconditional `return` on line ~{invalid_return.lineno} "
            f"of `{fn.name}`, which exits the function before the rest "
            "of the body runs"
        ),
        "valid_constructs": [],
        "loop_snippet": loop_src,
        "restored_behavior": (
            f"after the fix, `{fn.name}` must execute the body that "
            "follows the invalid `return` again"
        ),
    }

    if valid_guard_src is not None:
        description["valid_constructs"].append(
            {
                "description": (
                    "the conditional early-exit inside the guard `if` "
                    "block (correct empty-input handling)"
                ),
                "snippet": valid_guard_src,
            }
        )
    description["valid_constructs"].append(
        {
            "description": (
                "the loop and the `print(...)` calls inside it — this "
                "is the intended observable behavior"
            ),
            "snippet": loop_src,
        }
    )

    if _contains_print_call(first_loop):
        description["restored_behavior"] = (
            f"after the fix, `{fn.name}` must print each item in the "
            "collection when the collection is non-empty"
        )

    return description


# ---------------------------------------------------------------------------
# Helpers for locating the target function and output mode resolution
# ---------------------------------------------------------------------------


_DEF_RE = re.compile(r"^def\s+(\w+)\s*\(", re.MULTILINE)


def top_level_function_names(code: str) -> list[str]:
    """Return the names of every top-level ``def`` in ``code``."""
    tree = _safe_ast_parse(code)
    if tree is None:
        return _DEF_RE.findall(code)
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            names.append(node.name)
    return names


def target_function_from_prompt(prompt: str, candidates: list[str]) -> str | None:
    """Pick the function named in the prompt out of ``candidates``.

    Looks for ``function_name`` tokens wrapped in backticks or adjacent
    to ``()``; falls back to a plain word match.  Returns ``None`` when
    the prompt does not name any candidate explicitly.
    """
    if not prompt or not candidates:
        return None

    for name in candidates:
        patterns = (
            rf"`{re.escape(name)}`",
            rf"\b{re.escape(name)}\s*\(",
            rf"\b{re.escape(name)}\b",
        )
        for pat in patterns:
            if re.search(pat, prompt):
                return name
    return None


def _extract_handler_name(node: ast.AST) -> str | None:
    """Pull the handler function name out of a ``func=...`` expression.

    Handles three shapes commonly seen in argparse code:

    * ``func=handler`` — a plain :class:`ast.Name` reference.
    * ``func=module.handler`` — an :class:`ast.Attribute` chain; we
      return the final attribute.
    * ``func=lambda args: handler(args, ...)`` — a lambda that
      delegates to a single named callable; we return that callable's
      name so the command mapping points at the real worker function
      instead of the anonymous trampoline.
    """
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Lambda):
        body = node.body
        if isinstance(body, ast.Call):
            target = body.func
            if isinstance(target, ast.Name):
                return target.id
            if isinstance(target, ast.Attribute):
                return target.attr
    return None


def argparse_command_to_function_map(code: str) -> dict[str, str]:
    """Best-effort mapping from argparse subcommand name to handler function.

    Parses the two-line pattern argparse-based CLIs commonly use::

        sub = subparsers.add_parser("X", help="...")
        sub.set_defaults(func=handle_X)

    and returns ``{"X": "handle_X", ...}``.  Returns an empty dict
    when the source does not parse or no subparser pattern is found —
    callers treat an empty map as "no command mapping available" and
    fall back to other detection strategies.

    The mapping lets us resolve prompts that reference a *command* name
    (e.g. "fix the bug in the `X` command") to the concrete handler
    function in the source without requiring the prompt author to know
    the handler's exact Python name.
    """
    tree = _safe_ast_parse(code)
    if tree is None:
        return {}

    parser_var_to_command: dict[str, str] = {}
    parser_var_to_func: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            call = node.value
            func_attr = call.func
            if (
                isinstance(func_attr, ast.Attribute)
                and func_attr.attr == "add_parser"
                and call.args
                and isinstance(call.args[0], ast.Constant)
                and isinstance(call.args[0].value, str)
            ):
                command = call.args[0].value
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        parser_var_to_command[tgt.id] = command
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            func_attr = call.func
            if (
                isinstance(func_attr, ast.Attribute)
                and func_attr.attr == "set_defaults"
                and isinstance(func_attr.value, ast.Name)
            ):
                handler: str | None = None
                for kw in call.keywords:
                    if kw.arg == "func":
                        handler = _extract_handler_name(kw.value)
                        if handler is not None:
                            break
                if handler is not None:
                    parser_var_to_func[func_attr.value.id] = handler

    out: dict[str, str] = {}
    for var, command in parser_var_to_command.items():
        handler = parser_var_to_func.get(var)
        if handler:
            out[command] = handler
    return out


def _bug_localized_to_function(code: str, func_name: str) -> bool:
    """Return True if an AST-detectable bug pattern lives in ``func_name``."""
    analysis = analyze_early_return_bug(code, func_name)
    return analysis is not None


def detect_target_function(
    prompt: str,
    code: str | None,
    *,
    artifact: str | None = None,
) -> tuple[str | None, str | None]:
    """Locate the single target function for a localized repair task.

    Returns ``(function_name, detection_reason)`` — the reason string
    is surfaced as ``output_mode_reason`` metadata so a reader of the
    generated YAML can see WHY a given test used function-only mode.

    This function is now a thin wrapper over
    :func:`tap.target_selection.select_replay_target`, which
    implements a language-agnostic selector backed by a pluggable
    :class:`~tap.target_selection.LanguageAdapter`.  The adapter layer
    extends dispatch detection beyond argparse to include manual
    ``if/elif`` command chains, dict-based dispatch tables, and
    ``match``/``case`` statements — so prompts that reference a
    command resolve to the concrete handler regardless of how the
    CLI routes it.  See
    :mod:`tap.target_selection` for the new architecture.

    The ``None, None`` return shape (no resolved target) is preserved
    so existing callers and tests continue to work.  The reason
    strings used by the original implementation
    (``prompt_names_function`` / ``argparse_command_mapping`` /
    ``bug_localized_to_function`` / ``single_top_level_function``)
    are still emitted; new dispatch kinds emit
    ``manual_dispatch_command_mapping`` /
    ``dict_dispatch_command_mapping`` /
    ``match_dispatch_command_mapping``.
    """
    from tap.target_selection import (
        REASON_AMBIGUOUS,
        REASON_FALLBACK_WHOLE_FILE,
        REASON_NO_CODE,
        select_replay_target,
    )

    selection = select_replay_target(
        prompt or "", code, artifact=artifact
    )
    if selection.target_symbol is None:
        if selection.reason in {
            REASON_AMBIGUOUS, REASON_FALLBACK_WHOLE_FILE, REASON_NO_CODE,
        }:
            return None, None
        return None, selection.reason
    return selection.target_symbol, selection.reason


def extract_function_source(code: str, func_name: str) -> str | None:
    """Return the verbatim source of ``func_name`` from ``code`` via AST.

    Returns ``None`` when the function is not found or when the source
    fails to parse.  Preserves the original indentation and decorators
    using :func:`ast.get_source_segment`.
    """
    if not code or not func_name:
        return None
    normalized = _strip_trace_annotations(code)
    try:
        tree = ast.parse(normalized)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            segment = ast.get_source_segment(normalized, node)
            if isinstance(segment, str) and segment.strip():
                return segment
    return None


def detect_primary_buggy_file(
    agentic_context: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Pick the most likely buggy file from the agentic context.

    Returns ``{"path": ..., "content": ...}`` from ``file_reads`` when
    present, else from ``file_edits``.  Returns ``None`` when no
    usable file content is available.

    Preference order within each section is **production first**,
    then test — so a bug-fix turn that read ``tests/test_foo.py``
    before the production module it was repairing still anchors
    replay on the production file.  Before this rule landed, tests
    read first accidentally became the "buggy file" and the target
    selector went hunting for the handler symbol inside a test
    module that never defined it.
    """
    if not agentic_context:
        return None
    # Late import: ``tap.artifact_selection`` depends on
    # ``rubric_builders``, and this helper is a narrow leaf — a
    # module-level import would invert the layering.
    from tap.artifact_selection import is_test_file

    for key in ("file_reads", "file_edits"):
        entries = agentic_context.get(key) or []
        valid: list[tuple[str, str]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            path = entry.get("path")
            content = entry.get("content")
            if (
                isinstance(path, str)
                and path
                and isinstance(content, str)
                and content.strip()
            ):
                valid.append((path, content))
        if not valid:
            continue
        for path, content in valid:
            if not is_test_file(path):
                return {"path": path, "content": content}
        path, content = valid[0]
        return {"path": path, "content": content}
    return None


_MULTI_FILE_PROMPT_HINTS: tuple[str, ...] = (
    "across files",
    "across multiple files",
    "multiple files",
    "both files",
    "each of the files",
    "split the file",
    "split into",
    "extract a new module",
    "extract into a new module",
    "move ",
    "refactor the module",
    "refactor this module",
    "refactor the package",
    "rename the file",
)


def _prompt_suggests_multi_region_change(prompt: str) -> bool:
    """Return True if the prompt's wording suggests a non-localized change.

    Used by the auto output-mode resolver to force ``unified_diff`` when
    the task is clearly not confined to a single function — cross-file
    refactors, splits, renames, or module reshuffles all read far more
    cleanly as a patch than as a function replacement.
    """
    if not prompt:
        return False
    low = prompt.lower()
    return any(hint in low for hint in _MULTI_FILE_PROMPT_HINTS)


def resolve_output_mode(
    requested: str,
    *,
    buggy_code: str | None,
    target_func: str | None,
    prompt: str | None = None,
    selected_file_count: int | None = None,
) -> str:
    """Resolve ``auto`` to a concrete output mode.

    Auto rules (per the user-spec heuristic):

    * If ``requested`` is explicit (``function_only`` / ``unified_diff``)
      it wins — no auto-resolution.
    * Otherwise ``function_only`` is chosen when ALL of:
      - exactly one relevant file is selected (``selected_file_count``
        is ``None`` or ``1``),
      - the caller resolved a concrete ``target_func`` in that file,
      - the target function exists as a top-level ``def`` in the
        buggy source,
      - the prompt wording does not flag a multi-region change
        (cross-file refactor, rename, split, etc.).
    * Otherwise fall back to ``unified_diff`` — broad or ambiguous
      tasks are still graded as patches.

    The old ``len(names) <= 3`` cap was removed: real codebases
    ship many top-level helpers in the same file and a task can
    still be a clean single-function repair once we know which
    function to target, so counting helpers around the target
    punished the exact localized tasks this mode exists to serve.
    """
    if requested not in _VALID_OUTPUT_MODES:
        raise ValueError(
            f"Invalid output mode {requested!r}; must be one of "
            f"{sorted(_VALID_OUTPUT_MODES)}"
        )
    if requested != OUTPUT_MODE_AUTO:
        return requested

    if buggy_code is None or not target_func:
        return OUTPUT_MODE_UNIFIED_DIFF

    if selected_file_count is not None and selected_file_count != 1:
        return OUTPUT_MODE_UNIFIED_DIFF

    if _prompt_suggests_multi_region_change(prompt or ""):
        return OUTPUT_MODE_UNIFIED_DIFF

    names = top_level_function_names(buggy_code)
    if target_func in names:
        return OUTPUT_MODE_FUNCTION_ONLY
    return OUTPUT_MODE_UNIFIED_DIFF


# ---------------------------------------------------------------------------
# Rubric synthesis
# ---------------------------------------------------------------------------


_DO_NOT_REQUIRE = (
    "Do NOT require:\n"
    "- an explanation or commentary\n"
    "- exact formatting or identical wording\n"
    "- exact line numbers\n"
    "- the full file\n"
)


def _format_valid_constructs(valid_constructs: list[dict[str, str]]) -> str:
    if not valid_constructs:
        return (
            "VALID / may remain:\n"
            "- any construct in the starting code that is not the bug.\n"
        )
    parts = ["VALID / may remain:\n"]
    for vc in valid_constructs:
        desc = vc.get("description", "").strip()
        snippet = vc.get("snippet", "").strip()
        if desc:
            parts.append(f"- {desc}")
        if snippet:
            indented = "\n".join(f"    {line}" for line in snippet.splitlines())
            parts.append(indented)
    return "\n".join(parts) + "\n"


def _format_invalid_construct(
    invalid_description: str, invalid_construct: str | None
) -> str:
    parts = ["INVALID / must change:\n"]
    if invalid_description:
        parts.append(f"- {invalid_description.strip()}")
    if invalid_construct:
        indented = "\n".join(
            f"    {line}" for line in invalid_construct.strip().splitlines()
        )
        parts.append(indented)
    return "\n".join(parts) + "\n"


def build_function_repair_rubric(
    *,
    func_name: str,
    buggy_code: str | None = None,
    invalid_description: str,
    invalid_construct: str | None = None,
    valid_constructs: list[dict[str, str]] | None = None,
    restored_behavior: str,
    extra_reject_conditions: list[str] | None = None,
) -> str:
    """Build an llm-rubric for a ``function_only`` repair task.

    The rubric explicitly enumerates VALID vs INVALID constructs so the
    judge cannot confuse the two (this is the distinction that made the
    manual ``fix-only-function.yml`` grade correctly).

    ``extra_reject_conditions`` lets callers append artifact-specific
    FAIL clauses — e.g. modify_code passes schema-drift conditions
    (invented keys, attribute-for-dict substitution, data-structure
    changes) so the judge can fail those deterministically without
    relying on the INVALID construct description.
    """
    valid_block = _format_valid_constructs(valid_constructs or [])
    invalid_block = _format_invalid_construct(
        invalid_description, invalid_construct
    )

    buggy_block = ""
    if buggy_code and buggy_code.strip():
        buggy_block = (
            "Buggy starting code:\n\n"
            f"```python\n{buggy_code.rstrip()}\n```\n\n"
        )

    extra_clauses = "".join(
        f"- {c.strip()}.\n" for c in (extra_reject_conditions or [])
    )

    return (
        f"You are grading a function repair task for `{func_name}`.\n\n"
        f"{buggy_block}"
        f"{valid_block}\n"
        f"{invalid_block}\n"
        "PASS if ALL of the following hold:\n"
        f"1. The response is a (corrected) `{func_name}` function.\n"
        "2. The INVALID construct listed above is removed or corrected.\n"
        "3. Every construct listed as VALID is preserved "
        "(it may be reformatted but not removed).\n"
        f"4. The function restores the intended behavior: "
        f"{restored_behavior.strip()}.\n\n"
        f"{_DO_NOT_REQUIRE}\n"
        "Reject ONLY if ANY of the following hold:\n"
        "- the INVALID construct still remains (the bug survives the edit),\n"
        "- a construct listed as VALID has been removed,\n"
        f"- the response is not a corrected `{func_name}` function "
        "(e.g. unrelated code, prose only, or a wholly different function).\n"
        f"{extra_clauses}"
    )


def build_diff_repair_rubric(
    *,
    func_name: str,
    buggy_code: str | None = None,
    invalid_description: str,
    invalid_construct: str | None = None,
    valid_constructs: list[dict[str, str]] | None = None,
    restored_behavior: str,
    extra_reject_conditions: list[str] | None = None,
) -> str:
    """Build an llm-rubric for a localized ``unified_diff`` repair task.

    Same VALID / INVALID / PASS IF / Reject ONLY structure as
    :func:`build_function_repair_rubric`, but judges the patch rather
    than a whole function.  Explicitly tolerates path / line-number /
    code-fence quirks so a correct diff is not penalised for wrapper
    formatting.
    """
    valid_block = _format_valid_constructs(valid_constructs or [])
    invalid_block = _format_invalid_construct(
        invalid_description, invalid_construct
    )

    buggy_block = ""
    if buggy_code and buggy_code.strip():
        buggy_block = (
            "Buggy starting code:\n\n"
            f"```python\n{buggy_code.rstrip()}\n```\n\n"
        )

    return (
        f"You are grading a localized unified-diff repair task "
        f"targeting `{func_name}`.\n\n"
        f"{buggy_block}"
        f"{valid_block}\n"
        f"{invalid_block}\n"
        "PASS if ALL of the following hold:\n"
        "1. The response is a unified diff (or clearly intended as one) — "
        "`---` / `+++` / `@@` headers, or obvious diff structure. A "
        "code fence such as ```diff around the patch is fine.\n"
        f"2. The diff targets `{func_name}` (or the clear equivalent "
        "entry point).\n"
        "3. The diff removes or corrects the INVALID construct listed "
        "above. The specific shape of the edit does not matter — only "
        "the behavioral effect.\n"
        "4. Every construct listed as VALID survives the diff (it must "
        "not be deleted).\n"
        f"5. After the diff applies, the behavior is: "
        f"{restored_behavior.strip()}.\n\n"
        f"{_DO_NOT_REQUIRE}"
        "- exact path string match (the `a/` / `b/` and absolute "
        "forms are equivalent)\n"
        "- identical patch shape to any reference solution\n"
        "- a prose explanation around the diff\n\n"
        "Reject ONLY if ANY of the following hold:\n"
        "- the response is not a patch/diff at all (plain prose only, "
        "a rewritten full file with no diff structure, or a bare "
        "code block with no diff markers),\n"
        "- the diff leaves the INVALID construct in place,\n"
        "- the diff only touches unrelated code "
        f"(it does not target `{func_name}`).\n"
        + "".join(
            f"- {c.strip()}.\n" for c in (extra_reject_conditions or [])
        )
    )


def _fallback_constructs(
    buggy_code: str,
) -> tuple[str, list[dict[str, str]], str, str | None]:
    """Build a generic VALID/INVALID description when no pattern matches.

    Emits a code-specific rubric that embeds the buggy code verbatim
    and asks the judge to use the prompt's natural-language task
    description to identify the bug.  This is strictly better than the
    old generic rubric: the judge sees the actual code, not just the
    artifact class.
    """
    preserved_snippet = buggy_code.strip()
    valid = [
        {
            "description": (
                "every construct in the starting code that is not "
                "explicitly identified as the bug by the task above"
            ),
            "snippet": preserved_snippet if len(preserved_snippet) <= 600 else "",
        }
    ]
    invalid_description = (
        "the construct the task identifies as the bug (read the "
        "`## Original user request` block in the prompt to identify it)"
    )
    restored_behavior = (
        "the behavior the task asks the model to restore"
    )
    return invalid_description, valid, restored_behavior, None


def build_fix_bug_rubric(
    *,
    prompt: str,
    agentic_context: dict[str, Any] | None,
    output_mode: str,
    file_info: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """High-level entry point for FIX_BUG artifact rubrics.

    Returns ``(rubric_text, metadata)`` where ``metadata`` surfaces
    debugging info (``changed_construct_summary``,
    ``preserved_construct_summary``, ``restored_behavior_summary``) in
    the Promptfoo test case.
    """
    file_info = file_info or detect_primary_buggy_file(agentic_context)
    buggy_code = file_info["content"] if file_info else None

    target_func, _ = detect_target_function(
        prompt, buggy_code, artifact="fix_bug"
    )

    analysis: dict[str, Any] | None = None
    if buggy_code and target_func:
        analysis = analyze_early_return_bug(buggy_code, target_func)

    if analysis is not None:
        invalid_description = analysis["invalid_description"]
        invalid_construct = analysis.get("invalid_construct")
        valid_constructs = analysis["valid_constructs"]
        restored_behavior = analysis["restored_behavior"]
        func_name = analysis["func_name"]
    else:
        if buggy_code is not None and target_func:
            (
                invalid_description,
                valid_constructs,
                restored_behavior,
                invalid_construct,
            ) = _fallback_constructs(buggy_code)
            func_name = target_func
        else:
            return _generic_fix_bug_rubric()

    if output_mode == OUTPUT_MODE_FUNCTION_ONLY:
        rubric = build_function_repair_rubric(
            func_name=func_name,
            buggy_code=buggy_code,
            invalid_description=invalid_description,
            invalid_construct=invalid_construct,
            valid_constructs=valid_constructs,
            restored_behavior=restored_behavior,
        )
    else:
        rubric = build_diff_repair_rubric(
            func_name=func_name,
            buggy_code=buggy_code,
            invalid_description=invalid_description,
            invalid_construct=invalid_construct,
            valid_constructs=valid_constructs,
            restored_behavior=restored_behavior,
        )

    summary = {
        "changed_construct_summary": invalid_description,
        "preserved_construct_summary": "; ".join(
            vc["description"] for vc in valid_constructs if vc.get("description")
        ),
        "restored_behavior_summary": restored_behavior,
        "rubric_target_function": func_name,
    }
    return rubric, summary


def build_modify_code_rubric(
    *,
    prompt: str,
    agentic_context: dict[str, Any] | None,
    output_mode: str,
    file_info: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """High-level entry point for MODIFY_CODE artifact rubrics.

    Mirrors :func:`build_fix_bug_rubric` but the "restored behavior"
    framing is replaced with "intended changed behavior" — a modify
    task INTRODUCES a behavior (e.g. "introduce a bug so the `list`
    command prints nothing"), it does not restore one.
    """
    file_info = file_info or detect_primary_buggy_file(agentic_context)
    starting_code = file_info["content"] if file_info else None

    target_func, _ = detect_target_function(
        prompt, starting_code, artifact="modify_code"
    )

    if not starting_code or not target_func:
        return _generic_modify_code_rubric()

    # Intentional-regression reframing: when the original request is
    # phrased as "introduce a bug", "make it fail", etc., pivot the
    # rubric from "implement the behavior change from the prompt" to
    # an explicit end-state assertion ("zero per-item output in the
    # non-empty branch").  Keeps the rubric grading the *behavioral*
    # end-state rather than the sabotage phrasing from the trace.
    from tap.intentional_regression import (
        detect_intentional_regression,
        regression_end_state_summary,
        regression_reject_conditions,
    )
    regression_intent = detect_intentional_regression(prompt)

    invalid_description = (
        "any construct that the task asks to change — identified by "
        f"the task in the prompt, most likely inside `{target_func}` "
        "(read the `## Original user request` block in the prompt)"
    )
    valid_constructs = [
        {
            "description": (
                "every other construct in the starting code; the task "
                "is a localized modification and unrelated code must "
                "survive the edit"
            ),
            "snippet": "",
        }
    ]
    if regression_intent is not None:
        restored_behavior = regression_end_state_summary(regression_intent)
    else:
        restored_behavior = (
            "the intended changed behavior described in the task — the "
            "model must implement exactly that behavior change, no more, "
            "no less"
        )

    # Schema anchoring: extract concrete dict keys / loop shape from
    # the target function's body so the rubric can fail schema drift
    # (``t.completed`` when the code uses ``t["done"]``,
    # invented keys, dict → attribute substitution) deterministically.
    # Scoped to modify_code on purpose — fix_bug rubrics are left
    # unchanged because their eval behavior is already stable.
    #
    # We pass the FULL module source (not just the extracted function
    # snippet) so transitive extraction — helper calls like
    # ``_format_task(t)`` and sibling iterators iterating the same
    # collection — can see the helpers' bodies.  Without this the
    # rubric metadata disagrees with the rendered prompt whenever a
    # target function delegates record formatting to a helper.
    from tap.schema_anchor import (
        extract_schema_hints,
        schema_fail_conditions,
    )
    hints = extract_schema_hints(starting_code, target_func)
    extra_rejects = schema_fail_conditions(
        target_function=target_func, hints=hints
    )
    # Regression end-state reject conditions land FIRST (before
    # schema-drift conditions) so a judge reading the rubric sees the
    # behavioral FAIL surface ahead of the structural one.
    if regression_intent is not None:
        extra_rejects = (
            regression_reject_conditions(regression_intent) + extra_rejects
        )

    if output_mode == OUTPUT_MODE_FUNCTION_ONLY:
        rubric = build_function_repair_rubric(
            func_name=target_func,
            buggy_code=starting_code,
            invalid_description=invalid_description,
            invalid_construct=None,
            valid_constructs=valid_constructs,
            restored_behavior=restored_behavior,
            extra_reject_conditions=extra_rejects,
        )
    else:
        rubric = build_diff_repair_rubric(
            func_name=target_func,
            buggy_code=starting_code,
            invalid_description=invalid_description,
            invalid_construct=None,
            valid_constructs=valid_constructs,
            restored_behavior=restored_behavior,
            extra_reject_conditions=extra_rejects,
        )

    summary = {
        "changed_construct_summary": invalid_description,
        "preserved_construct_summary": (
            "every construct in the starting code that is not the "
            "explicit target of the task"
        ),
        "restored_behavior_summary": restored_behavior,
        "rubric_target_function": target_func,
        "schema_anchor_has_hints": hints.has_any_hints,
        "schema_anchor_has_strong_schema": hints.has_strong_schema,
        "schema_anchor_subscript_keys": dict(hints.subscript_keys),
        "schema_anchor_loop_variable": hints.loop_variable,
        "schema_anchor_iterable_variable": hints.iterable_variable,
        "schema_anchor_source_functions": list(hints.source_functions),
        "schema_fail_conditions": extra_rejects,
        "regression_intent_detected": regression_intent is not None,
        "regression_intent_category": (
            regression_intent.category
            if regression_intent is not None
            else None
        ),
        "regression_intent_trigger_reason": (
            regression_intent.trigger_reason
            if regression_intent is not None
            else None
        ),
        "regression_intent_matched_phrase": (
            regression_intent.matched_phrase
            if regression_intent is not None
            else None
        ),
        "regression_intent_preserved_subject": (
            regression_intent.preserved_subject
            if regression_intent is not None
            else None
        ),
    }
    return rubric, summary


def _generic_fix_bug_rubric() -> tuple[str, dict[str, Any]]:
    """Return the generic rubric when no buggy code / target is available."""
    from tap.promptfoo import _FIX_BUG_RUBRIC  # avoid import cycle at module load

    return _FIX_BUG_RUBRIC, {
        "changed_construct_summary": "the bug identified by the prompt",
        "preserved_construct_summary": "all other constructs in the starting code",
        "restored_behavior_summary": (
            "the intended behavior the prompt asks the model to restore"
        ),
        "rubric_target_function": None,
    }


def _generic_modify_code_rubric() -> tuple[str, dict[str, Any]]:
    from tap.promptfoo import _MODIFY_CODE_RUBRIC

    return _MODIFY_CODE_RUBRIC, {
        "changed_construct_summary": (
            "the construct the prompt asks the model to change"
        ),
        "preserved_construct_summary": "all unrelated constructs in the starting code",
        "restored_behavior_summary": (
            "the intended changed behavior described in the prompt"
        ),
        "rubric_target_function": None,
    }
