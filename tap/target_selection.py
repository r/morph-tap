"""Semantic target selection for replay artifacts.

When tap turns a Morph trace into a replay prompt it has to answer one
question: *which symbol in the buggy file is the task actually about?*
That symbol drives the ``function_only`` contract, the function-scoped
rubric, and the ``## Starting code`` snippet.

The old pipeline's heuristic was thin: direct prompt mention, then
argparse subparser mapping, then "the only top-level function".  That
missed a broad class of CLI dispatchers — manual ``if/elif`` on
``sys.argv[1]``, dictionary dispatch tables, ``match`` / ``case``
statements — and it had no way to prefer a downstream handler over
the dispatcher function even when the prompt named a command the
dispatcher obviously routes.

This module introduces a language-agnostic :class:`TargetSelector`
that consumes a small :class:`LanguageAdapter` protocol; a
:class:`PythonLanguageAdapter` ships here for Python-first coverage.
Adding another language is a matter of implementing the same
protocol — the selection logic itself never references Python-specific
constructs.

Result objects (:class:`TargetSelection`) carry a structured
``reason`` and ``confidence`` so downstream metadata can tell a
reader exactly *why* a given target was chosen — and, equally
important, *why not* the dispatcher.
"""

from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reason strings
# ---------------------------------------------------------------------------
#
# Every selection emits one of these strings.  They are deliberately
# stable — downstream tooling (metadata in the generated YAML, log
# grepping, analytics over past runs) key off them.  When adding a new
# strategy, add a new constant here and document it.

REASON_PROMPT_NAMES_FUNCTION = "prompt_names_function"
REASON_PROMPT_TARGETS_DISPATCHER = "prompt_targets_dispatcher"

# Canonical reason for any command/action prompt that resolves
# through a dispatcher to a semantic handler — same-file OR
# cross-file, any dispatch shape (argparse, if/elif, dict, match).
# The dispatch specifics live in separate metadata fields
# (``target_dispatch_kind``, ``dispatcher_function``,
# ``resolved_handler_function``, ``resolution_path``,
# ``cross_file_resolution``) so the reason label stays stable
# across structurally-similar cases.
REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION = (
    "command_dispatch_handler_resolution"
)

# Back-compat aliases — every dispatch shape is the same semantic
# decision now, so every alias resolves to the canonical label.
# Kept as named constants so callers can key off "argparse vs
# match" in code without re-deriving it from
# ``TargetSelection.dispatch_kind``; all five compare equal as
# strings and all five round-trip through the confidence table.
REASON_ARGPARSE_COMMAND_MAPPING = REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION
REASON_MANUAL_DISPATCH_COMMAND_MAPPING = REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION
REASON_DICT_DISPATCH_COMMAND_MAPPING = REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION
REASON_MATCH_DISPATCH_COMMAND_MAPPING = REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION
REASON_CROSS_FILE_COMMAND_DISPATCH = REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION

# Name-pattern fallback: prompt says "the `list` command", candidate
# ``list_tasks`` exists but no dispatcher was visible in any
# available file.  High-signal heuristic — we only fire when
# exactly one candidate matches a small set of handler-naming
# conventions (``list_*``, ``do_list``, ``handle_list``, …) and
# the resolved symbol is what the replay prompt will reference
# directly; per the metadata policy this is HIGH confidence
# (the model sees the exact target name rendered in the prompt).
REASON_COMMAND_NAME_PATTERN_MATCH = "command_name_pattern_match"
REASON_BUG_LOCALIZED_TO_FUNCTION = "bug_localized_to_function"
REASON_SINGLE_TOP_LEVEL_FUNCTION = "single_top_level_function"
REASON_FALLBACK_WHOLE_FILE = "fallback_whole_file"
REASON_AMBIGUOUS = "ambiguous"
REASON_NO_CODE = "no_code"


# Confidence buckets — kept deliberately coarse.  Callers that want
# finer granularity can key off the reason itself.
CONFIDENCE_HIGH = "high"
CONFIDENCE_MEDIUM = "medium"
CONFIDENCE_LOW = "low"


_REASON_CONFIDENCE: dict[str, str] = {
    REASON_PROMPT_NAMES_FUNCTION: CONFIDENCE_HIGH,
    REASON_PROMPT_TARGETS_DISPATCHER: CONFIDENCE_HIGH,
    # Every command→handler dispatch is high confidence — we saw a
    # concrete arrow from the prompt-named command to the handler,
    # whether via argparse, if/elif, dict, match, or a cross-file
    # sibling.  The dispatch shape is recorded separately in
    # ``target_dispatch_kind`` / ``resolution_path`` so reviewers
    # can audit without the reason label having to carry it.
    REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION: CONFIDENCE_HIGH,
    # High confidence: name-pattern match is a structural-arrow
    # substitute, but the resolved symbol is definitively the one
    # rendered in the replay prompt — per the metadata policy,
    # "the selected target symbol is directly shown in the replay
    # prompt" is a high-confidence signal.  Uniqueness and
    # handler-convention gating prevent false positives.
    REASON_COMMAND_NAME_PATTERN_MATCH: CONFIDENCE_HIGH,
    REASON_BUG_LOCALIZED_TO_FUNCTION: CONFIDENCE_MEDIUM,
    REASON_SINGLE_TOP_LEVEL_FUNCTION: CONFIDENCE_MEDIUM,
    REASON_FALLBACK_WHOLE_FILE: CONFIDENCE_LOW,
    REASON_AMBIGUOUS: CONFIDENCE_LOW,
    REASON_NO_CODE: CONFIDENCE_LOW,
}


# Dispatch-kind labels, stable for metadata purposes.
DISPATCH_ARGPARSE = "argparse"
DISPATCH_IF_ELIF = "if_elif"
DISPATCH_DICT = "dict"
DISPATCH_MATCH = "match"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CommandMapping:
    """A single ``command name → handler symbol`` binding extracted
    from source.  ``dispatch_kind`` identifies the source shape so
    downstream logging can distinguish (e.g.) argparse from manual
    ``if/elif``.
    """

    command: str
    handler: str
    dispatch_kind: str


@dataclass(frozen=True)
class TargetSelection:
    """Result of :func:`select_replay_target`.

    ``target_symbol`` is ``None`` when no confident target was found —
    callers should fall back to whole-file / diff-based replay in
    that case.  ``reason`` is always populated so the metadata trail
    explains the decision either way.

    ``dispatcher_symbol`` + ``resolution_path`` are populated when
    the selector *follows a dispatch arrow* to pick the handler — the
    reviewer can inspect the resolution step (``main -> command
    "list" -> list_tasks``) without re-running analysis.  For
    cross-file resolutions ``target_file`` points at the resolved
    *handler* file rather than the original buggy file, so the
    ``## Starting code`` section of the rendered prompt shows the
    code the model actually needs to edit.
    """

    target_symbol: str | None
    reason: str
    confidence: str
    target_file: str | None = None
    language: str | None = None
    dispatch_kind: str | None = None
    is_dispatcher_target: bool = False
    dispatcher_symbol: str | None = None
    resolution_path: str | None = None
    # True when the selector followed a dispatch arrow across files
    # (dispatcher in the primary buggy file, handler in a secondary
    # source, or vice versa).  Downstream consumers inspect this
    # flag directly instead of string-comparing the reason label —
    # that keeps structural checks stable after reason labels got
    # collapsed into a single ``command_dispatch_handler_resolution``
    # string.
    cross_file_resolution: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Language adapter protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class LanguageAdapter(Protocol):
    """Narrow protocol every language adapter must satisfy.

    Adapter methods are deliberately small and purely structural — the
    selection logic in :func:`select_replay_target` never inspects
    language-specific AST nodes directly, it only consumes the
    adapter's structured output.  This keeps the Python implementation
    swappable for (e.g.) a TypeScript or Go adapter without touching
    the selector.
    """

    language: str

    def matches_path(self, path: str) -> bool: ...

    def top_level_symbols(self, code: str) -> list[str]: ...

    def command_mappings(self, code: str) -> list[CommandMapping]: ...

    def likely_dispatcher_symbols(self, code: str) -> set[str]: ...

    def extract_symbol_source(self, code: str, symbol: str) -> str | None: ...

    def has_localized_bug(
        self, code: str, symbol: str
    ) -> bool:  # pragma: no cover - adapter-optional
        ...


# ---------------------------------------------------------------------------
# Prompt analysis — shared across adapters
# ---------------------------------------------------------------------------


# Words that strongly indicate the prompt is actually *about* the CLI
# entry point / dispatcher itself, not about a command routed through
# it.  Presence of any of these means: if the prompt also names the
# dispatcher symbol, trust the prompt.  These are language-agnostic.
_DISPATCHER_INTENT_PHRASES: tuple[str, ...] = (
    "entry point",
    "entry-point",
    "argument parsing",
    "argument parser",
    "argparse setup",
    "command parsing",
    "command dispatcher",
    "the dispatcher",
    "the router",
    "main function",
    "subparser setup",
    "sub-parser setup",
    "cli parser",
    "cli entry point",
    "wire up the commands",
    "register the commands",
    "register subcommands",
)


def _prompt_targets_dispatcher(prompt: str) -> bool:
    """True when the prompt is explicitly about dispatcher logic itself.

    We require an actual phrase match — the bare word ``main`` is not
    enough because real prompts mention ``main`` in passing (``"run
    the main test suite"``, ``"the main case is ..."``).
    """
    if not prompt:
        return False
    low = prompt.lower()
    return any(phrase in low for phrase in _DISPATCHER_INTENT_PHRASES)


_COMMAND_CONTEXT_SUFFIXES: tuple[str, ...] = (
    "command",
    "subcommand",
    "sub-command",
    "action",
    "verb",
    "subroute",
    "route",
    "endpoint",
    "handler",
)


def _command_mentions_in_prompt(
    prompt: str, commands: list[str]
) -> list[str]:
    """Return commands from ``commands`` that the prompt clearly names.

    A command is considered "clearly named" when it appears either in
    backticks (``` `list` ```) or immediately before a noun that
    implies CLI dispatch (``list command``, ``list subcommand``,
    ``list action``, ``list route``, ``list endpoint``, ...).  This
    keeps bare-word false positives out: a prompt that says "make a
    list of bugs" must not match the ``list`` command.
    """
    if not prompt or not commands:
        return []
    suffix_pattern = "|".join(_COMMAND_CONTEXT_SUFFIXES)
    hits: list[str] = []
    for cmd in commands:
        esc = re.escape(cmd)
        patterns = (
            rf"`{esc}`",
            rf"\b{esc}\s+(?:{suffix_pattern})\b",
        )
        for pat in patterns:
            if re.search(pat, prompt, re.IGNORECASE):
                hits.append(cmd)
                break
    return hits


_HANDLER_NAME_PATTERNS: tuple[str, ...] = (
    "{cmd}_handler",
    "{cmd}_action",
    "{cmd}_cmd",
    "{cmd}_command",
    "{cmd}_route",
    "do_{cmd}",
    "handle_{cmd}",
    "cmd_{cmd}",
    "on_{cmd}",
    "run_{cmd}",
    "perform_{cmd}",
    "execute_{cmd}",
)


def _name_pattern_command_match(
    command: str, candidates: list[str]
) -> str | None:
    """Match a command name to a handler by naming convention.

    Applies the :data:`_HANDLER_NAME_PATTERNS` templates plus a
    case-insensitive camelCase form (``listTasks`` / ``doList``).
    Returns the handler name only when EXACTLY ONE candidate matches
    — if two or more candidates would qualify (``list_tasks`` AND
    ``list_all``, say), the match is ambiguous and we stay silent so
    the selector can fall through to a safer fallback.

    Also requires the command be at least 3 characters long to avoid
    one- or two-letter false positives (``go`` matching ``goto`` in
    unrelated code, etc.).
    """
    if not command or len(command) < 3 or not candidates:
        return None
    lc = command.lower()
    expected: set[str] = set()
    for tmpl in _HANDLER_NAME_PATTERNS:
        expected.add(tmpl.format(cmd=lc))
    # Add a minimal camelCase form (``list`` + ``Tasks`` suffix-style
    # candidates are rare in Python but common in JS/TS; we still
    # generate them since this module is language-agnostic).
    cap = lc[:1].upper() + lc[1:]
    expected.update({
        f"do{cap}", f"handle{cap}", f"on{cap}",
        f"run{cap}", f"execute{cap}",
    })
    hits: list[str] = []
    for name in candidates:
        if name.lower() in {e.lower() for e in expected}:
            hits.append(name)
            continue
        # Prefix form: ``{cmd}_something`` where ``something`` is
        # non-empty.  Guarded by the uniqueness gate below.
        if name.lower().startswith(lc + "_") and len(name) > len(lc) + 1:
            hits.append(name)
    if len(hits) == 1:
        return hits[0]
    return None


def _direct_symbol_mention(
    prompt: str, candidates: list[str]
) -> str | None:
    """Return the first ``candidates`` symbol the prompt names.

    Matching is three-tiered (in priority): backticked (`` `foo` ``),
    call-shape (``foo(...)``), bare word boundary (``foo``).  We walk
    candidates in source order so the first defined symbol wins when
    two are referenced with identical strength.
    """
    if not prompt or not candidates:
        return None
    for name in candidates:
        esc = re.escape(name)
        patterns = (
            rf"`{esc}`",
            rf"\b{esc}\s*\(",
            rf"\b{esc}\b",
        )
        for pat in patterns:
            if re.search(pat, prompt):
                return name
    return None


# ---------------------------------------------------------------------------
# Python adapter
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
    """Strip Morph-injected file-view annotations that break ``ast.parse``.

    See :func:`tap.rubric_builders._strip_trace_annotations` — this is
    the same logic, duplicated here so :mod:`tap.target_selection`
    stays standalone and does not import from ``rubric_builders`` (which
    would create a cycle: ``rubric_builders`` now imports from this
    module).
    """
    if not code or "(" not in code:
        return code
    kept = [
        ln for ln in code.splitlines()
        if not _TRACE_ANNOTATION_RE.match(ln)
    ]
    out = "\n".join(kept)
    if code.endswith("\n"):
        out += "\n"
    return out


def _safe_ast_parse(code: str) -> ast.Module | None:
    if not code:
        return None
    try:
        tree = ast.parse(_strip_trace_annotations(code))
    except SyntaxError:
        return None
    return tree if isinstance(tree, ast.Module) else None


# ---------------------------------------------------------------------------
# Regex fallbacks for corrupt Morph previews
# ---------------------------------------------------------------------------
#
# Morph's file-content preview sometimes drops a leading space on a
# random line (we've seen ``   cmd = sys.argv[1]`` — 3 spaces where
# every other body line is 4).  That's an ``IndentationError`` and
# :func:`ast.parse` returns ``None`` → every AST-based detector in
# this module goes silent even though the dispatch pattern is still
# perfectly readable to a human.  These regex fallbacks let us keep
# the command→handler arrow when the preview is slightly corrupt.
#
# They are intentionally cheap and narrow.  They never replace the
# AST path — they only run when the AST path returned nothing AND
# the code is recognizably Python (has ``def`` blocks).  If the
# regex picks up a false positive the cross-file resolver will
# validate the handler name exists as a top-level symbol in a
# secondary file before returning it.

_REGEX_IF_CHAIN = re.compile(
    r"""(?mi)^\s*(?:if|elif)\s+
        (?:\w+\s*==\s*)?
        (['"])(?P<cmd>[\w\-.:]+)\1
        [^:]*:\s*\n
        \s+(?P<handler>[A-Za-z_]\w*)\s*\(
    """,
    re.VERBOSE,
)


def _regex_if_chain_mappings(code: str) -> list[CommandMapping]:
    """Last-resort regex extractor for ``if cmd == "foo": bar(…)`` chains.

    Looks for a quoted command literal on an ``if`` / ``elif`` line
    followed on the next indented line by a ``handler(`` call.  The
    matcher is deliberately loose about the comparison variable name
    and the guard's right-hand extras (``and len(sys.argv) >= 3``) —
    we only care about the pair ``(quoted string, next-line call
    target)``.
    """
    if not code or "def " not in code:
        return []
    out: list[CommandMapping] = []
    seen: set[tuple[str, str]] = set()
    for m in _REGEX_IF_CHAIN.finditer(code):
        key = (m.group("cmd"), m.group("handler"))
        if key in seen:
            continue
        seen.add(key)
        out.append(
            CommandMapping(
                command=m.group("cmd"),
                handler=m.group("handler"),
                dispatch_kind=DISPATCH_IF_ELIF,
            )
        )
    return out


_REGEX_TOP_LEVEL_DEF = re.compile(
    r"(?m)^def\s+([A-Za-z_]\w*)\s*\("
)


def _regex_top_level_symbols(code: str) -> list[str]:
    """Fallback top-level function extractor.

    Finds every ``^def NAME(`` line in the source — column-0
    ``def`` is always a top-level definition in Python, corrupt
    indent or not, so this is a safe approximation when
    :func:`ast.parse` refused the file.
    """
    if not code or "def " not in code:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for m in _REGEX_TOP_LEVEL_DEF.finditer(code):
        name = m.group(1)
        if name in seen:
            continue
        seen.add(name)
        out.append(name)
    return out


def _extract_handler_name(node: ast.AST) -> str | None:
    """Pull a handler function name out of a ``func=…`` expression.

    Handles three shapes:
    * plain ``Name`` (``func=handler``),
    * ``Attribute`` (``func=mod.handler``),
    * one-line ``lambda`` that delegates to a single named callable
      (``func=lambda args: handler(args, ...)``).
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


def _argparse_mappings(tree: ast.Module) -> list[CommandMapping]:
    """Detect ``subparsers.add_parser(name).set_defaults(func=handler)``."""
    parser_var_to_command: dict[str, str] = {}
    parser_var_to_func: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            call = node.value
            if (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == "add_parser"
                and call.args
                and isinstance(call.args[0], ast.Constant)
                and isinstance(call.args[0].value, str)
            ):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        parser_var_to_command[tgt.id] = call.args[0].value
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == "set_defaults"
                and isinstance(call.func.value, ast.Name)
            ):
                for kw in call.keywords:
                    if kw.arg == "func":
                        handler = _extract_handler_name(kw.value)
                        if handler is not None:
                            parser_var_to_func[call.func.value.id] = handler
                            break
    mappings: list[CommandMapping] = []
    for var, cmd in parser_var_to_command.items():
        handler = parser_var_to_func.get(var)
        if handler:
            mappings.append(
                CommandMapping(
                    command=cmd,
                    handler=handler,
                    dispatch_kind=DISPATCH_ARGPARSE,
                )
            )
    return mappings


def _call_target_name(call: ast.Call) -> str | None:
    """Return the callee name of a call, handling ``mod.fn(...)`` too."""
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def _constant_strings(node: ast.AST) -> list[str]:
    """Return every string literal inside a comparison/test expression."""
    out: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.append(sub.value)
    return out


def _if_chain_mappings(tree: ast.Module) -> list[CommandMapping]:
    """Detect ``if cmd == "list": list_tasks()`` style dispatch chains.

    We accept any ``if`` whose test is an ``==`` comparison against a
    string literal (or an ``in`` test against a string literal tuple)
    and whose body is a single call to a named function.  The chain
    may be arbitrarily long — ``elif`` branches are picked up by the
    same traversal because :mod:`ast` models them as nested ``If``
    nodes in ``orelse``.
    """
    mappings: list[CommandMapping] = []

    def _commands_from_test(test: ast.AST) -> list[str]:
        # Unwrap ``and``-chained guards such as
        # ``if cmd == "add" and len(sys.argv) >= 3:`` — keep commands
        # from any sub-comparison that binds a string literal.
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
            collected: list[str] = []
            for sub in test.values:
                collected.extend(_commands_from_test(sub))
            return collected
        if isinstance(test, ast.Compare) and len(test.ops) == 1:
            op = test.ops[0]
            if isinstance(op, ast.Eq):
                hits = _constant_strings(test.comparators[0])
                return hits or _constant_strings(test.left)
            if isinstance(op, ast.In):
                return _constant_strings(test.comparators[0])
        return []

    def _walk_if_chain(if_node: ast.If) -> None:
        commands = _commands_from_test(if_node.test)
        if commands and len(if_node.body) >= 1:
            first = if_node.body[0]
            call_node: ast.Call | None = None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Call):
                call_node = first.value
            elif isinstance(first, ast.Return) and isinstance(
                first.value, ast.Call
            ):
                call_node = first.value
            if call_node is not None:
                handler = _call_target_name(call_node)
                if handler:
                    for cmd in commands:
                        mappings.append(
                            CommandMapping(
                                command=cmd,
                                handler=handler,
                                dispatch_kind=DISPATCH_IF_ELIF,
                            )
                        )
        for sub in if_node.orelse:
            if isinstance(sub, ast.If):
                _walk_if_chain(sub)

    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            _walk_if_chain(node)
    return mappings


def _dict_dispatch_mappings(tree: ast.Module) -> list[CommandMapping]:
    """Detect ``DISPATCH = {"list": list_tasks, ...}`` style tables.

    Only string→Name entries are captured; lambdas / attribute chains
    fall back to the argparse-style handler extractor so callers still
    get a real function name.  The dict may appear at module scope or
    inside a function body — both are walked.
    """
    mappings: list[CommandMapping] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            pairs: list[tuple[str, str]] = []
            for k, v in zip(node.keys, node.values):
                if (
                    isinstance(k, ast.Constant)
                    and isinstance(k.value, str)
                ):
                    handler = _extract_handler_name(v)
                    if handler:
                        pairs.append((k.value, handler))
            # A dict of all string→callable with at least two entries
            # is strong evidence of a dispatch table.  We also accept
            # a single entry when the enclosing assignment name is
            # something like ``COMMANDS`` / ``DISPATCH`` / ``HANDLERS``
            # / ``ROUTES`` — but that shape is caught naturally by
            # the len≥2 heuristic in every real command-dispatch CLI
            # (they always have multiple commands).
            if len(pairs) >= 2:
                for cmd, handler in pairs:
                    mappings.append(
                        CommandMapping(
                            command=cmd,
                            handler=handler,
                            dispatch_kind=DISPATCH_DICT,
                        )
                    )
    return mappings


def _match_case_mappings(tree: ast.Module) -> list[CommandMapping]:
    """Detect ``match cmd: case "list": list_tasks()`` style dispatch."""
    mappings: list[CommandMapping] = []
    Match = getattr(ast, "Match", None)
    MatchValue = getattr(ast, "MatchValue", None)
    MatchSingleton = getattr(ast, "MatchSingleton", None)
    if Match is None or MatchValue is None:
        return mappings
    for node in ast.walk(tree):
        if not isinstance(node, Match):
            continue
        for case in node.cases:
            commands: list[str] = []
            pattern = case.pattern
            stack = [pattern]
            while stack:
                p = stack.pop()
                if isinstance(p, MatchValue) and isinstance(
                    p.value, ast.Constant
                ) and isinstance(p.value.value, str):
                    commands.append(p.value.value)
                elif MatchSingleton is not None and isinstance(p, MatchSingleton):
                    continue
                elif hasattr(p, "patterns") and isinstance(
                    getattr(p, "patterns"), list
                ):
                    stack.extend(p.patterns)
            if not commands or not case.body:
                continue
            first = case.body[0]
            call_node: ast.Call | None = None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Call):
                call_node = first.value
            elif isinstance(first, ast.Return) and isinstance(
                first.value, ast.Call
            ):
                call_node = first.value
            if call_node is None:
                continue
            handler = _call_target_name(call_node)
            if not handler:
                continue
            for cmd in commands:
                mappings.append(
                    CommandMapping(
                        command=cmd,
                        handler=handler,
                        dispatch_kind=DISPATCH_MATCH,
                    )
                )
    return mappings


def _dedupe_mappings(mappings: list[CommandMapping]) -> list[CommandMapping]:
    """Keep the first mapping per ``(command, handler)`` pair.

    A single command can legitimately map to the same handler through
    more than one surface pattern (e.g. argparse subparser *and* a
    dict dispatch table used by tests).  We surface each distinct
    ``(cmd, handler)`` pair once; conflicting ``cmd → different
    handler`` pairs survive as separate :class:`CommandMapping`
    entries so downstream logging can spot the ambiguity.
    """
    seen: set[tuple[str, str]] = set()
    out: list[CommandMapping] = []
    for m in mappings:
        key = (m.command, m.handler)
        if key in seen:
            continue
        seen.add(key)
        out.append(m)
    return out


class PythonLanguageAdapter:
    """Python-first :class:`LanguageAdapter` implementation.

    Covers the four dispatch patterns the selector needs to distinguish
    handler functions from dispatcher wrappers: argparse subparsers,
    manual ``if/elif`` on a command string, dict-based dispatch tables,
    and ``match``/``case`` statements.  Extending to another language
    is a matter of writing a sibling class that emits
    :class:`CommandMapping` objects with the same semantics.
    """

    language = "python"

    _PATH_SUFFIXES = (".py", ".pyi")

    def matches_path(self, path: str) -> bool:
        if not isinstance(path, str):
            return False
        low = path.lower()
        return any(low.endswith(suf) for suf in self._PATH_SUFFIXES)

    def top_level_symbols(self, code: str) -> list[str]:
        tree = _safe_ast_parse(code)
        if tree is None:
            return _regex_top_level_symbols(code)
        out: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                out.append(node.name)
        return out

    def command_mappings(self, code: str) -> list[CommandMapping]:
        tree = _safe_ast_parse(code)
        if tree is None:
            # Corrupt file preview (e.g. Morph dropped a leading space
            # on one line): try a regex fallback so we still surface
            # the dispatch arrows a human would spot instantly.
            return _dedupe_mappings(_regex_if_chain_mappings(code))
        mappings: list[CommandMapping] = []
        mappings.extend(_argparse_mappings(tree))
        mappings.extend(_if_chain_mappings(tree))
        mappings.extend(_dict_dispatch_mappings(tree))
        mappings.extend(_match_case_mappings(tree))
        return _dedupe_mappings(mappings)

    def likely_dispatcher_symbols(self, code: str) -> set[str]:
        """Symbols whose body contains a command dispatch construct.

        A function qualifies when it uses argparse subparsers, contains
        a manual ``if/elif`` dispatch chain on string comparisons, or
        indexes into a dict-based dispatch table.  The selector uses
        this set to recognise "this is the wrapper, not the handler"
        when a prompt names one of these symbols directly.
        """
        tree = _safe_ast_parse(code)
        if tree is None:
            # AST parse failed → regex-recover dispatcher-ness by
            # checking whether any regex-extracted command mapping
            # lives within a top-level def in this file.  We can't
            # accurately associate mappings with functions without a
            # tree, so we approximate: if any dispatch line exists,
            # assume the *first* top-level symbol is the dispatcher.
            if _regex_if_chain_mappings(code):
                syms = _regex_top_level_symbols(code)
                return {syms[0]} if syms else set()
            return set()
        out: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(
                    sub.func, ast.Attribute
                ) and sub.func.attr in {"add_subparsers", "add_parser"}:
                    out.add(node.name)
                    break
                if isinstance(sub, ast.If):
                    test = sub.test
                    if (
                        isinstance(test, ast.Compare)
                        and len(test.ops) == 1
                        and isinstance(test.ops[0], (ast.Eq, ast.In))
                        and _constant_strings(test)
                    ):
                        out.add(node.name)
                        break
                Match = getattr(ast, "Match", None)
                if Match is not None and isinstance(sub, Match):
                    out.add(node.name)
                    break
        return out

    def extract_symbol_source(self, code: str, symbol: str) -> str | None:
        if not code or not symbol:
            return None
        normalized = _strip_trace_annotations(code)
        try:
            tree = ast.parse(normalized)
        except SyntaxError:
            return None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == symbol:
                seg = ast.get_source_segment(normalized, node)
                if isinstance(seg, str) and seg.strip():
                    return seg
        return None

    def has_localized_bug(self, code: str, symbol: str) -> bool:
        # Delegated to rubric_builders so the two paths never drift.
        from tap.rubric_builders import analyze_early_return_bug

        return analyze_early_return_bug(code, symbol) is not None


_ADAPTERS: list[LanguageAdapter] = [PythonLanguageAdapter()]


def adapter_for_path(path: str | None) -> LanguageAdapter | None:
    """Pick an adapter for ``path`` (by extension).  Returns ``None``
    when no registered adapter matches — callers may still fall back
    to the default Python adapter for code-like strings that lack a
    recognisable path.
    """
    if not isinstance(path, str) or not path:
        return None
    for adapter in _ADAPTERS:
        if adapter.matches_path(path):
            return adapter
    return None


def default_adapter() -> LanguageAdapter:
    """Return the process-wide default adapter (Python).

    Useful when a caller has no file path to key off — e.g. a raw
    ``code`` string extracted from a trace ``file_edit`` payload.
    """
    return _ADAPTERS[0]


# ---------------------------------------------------------------------------
# The selector itself — language-agnostic
# ---------------------------------------------------------------------------


def select_replay_target(
    prompt: str,
    buggy_code: str | None,
    *,
    target_file: str | None = None,
    artifact: str | None = None,
    adapter: LanguageAdapter | None = None,
    secondary_sources: list[tuple[str, str]] | None = None,
) -> TargetSelection:
    """Resolve the concrete ``(file, symbol)`` for a replay task.

    ``secondary_sources`` is an optional list of ``(path, content)``
    pairs for every *other* file in the agentic context — typically
    sibling modules the trace also read or edited.  The selector uses
    them for **cross-file handler resolution**: when the chosen buggy
    file is a wrapper (e.g. a ``__main__.py`` whose ``main()``
    dispatches ``cmd == "list"`` to ``list_tasks``), and the handler
    is defined in one of the secondary files, we follow the dispatch
    arrow across files and return the handler's file + symbol as the
    target.  Without this step the selector would stop at the
    dispatcher (single-top-level-function fallback) and the replay
    prompt would aim at the wrong function.

    The algorithm, in priority order:

    1. **Dispatcher intent first.**  If the prompt explicitly calls
       out the entry point (``"the main function"``, ``"argument
       parsing"``, …) AND the code has a dispatcher-like symbol,
       return that — the user is actually asking to edit dispatch
       logic.
    2. **Command mapping wins over dispatcher name.**  If the prompt
       names a command (via backticks or the ``X command`` noun
       context) AND that command maps to a handler in the source,
       return the handler.  This is the regression fix: the prompt
       ``"fix the bug in the `list` command"`` must resolve to
       ``list_tasks``, not ``main``, even when ``main`` also appears
       in the prompt by coincidence.
    3. **Cross-file command mapping.**  Same as (2) but the handler
       is not local to the buggy file — look it up in
       ``secondary_sources`` and return that file + symbol.
    4. **Direct symbol mention.**  If the prompt names a non-dispatcher
       symbol directly, return it.
    5. **Direct mention of dispatcher, no command mapping.**  The
       prompt explicitly names the dispatcher symbol and no command
       mapping was found — return the dispatcher with high confidence.
    6. **Localized-bug AST heuristic** (``fix_bug`` artifact only).
    7. **Single top-level function, handler resolvable cross-file.**
       If the only local symbol is a dispatcher that routes a
       command named in the prompt, follow the arrow cross-file.
       Covers the common ``__main__.py``-only / entry-point-only
       case where the handler body lives in a sibling module.
    8. **Single top-level function.**
    9. **Ambiguous** — return ``target_symbol=None``.
    """
    adapter = adapter or adapter_for_path(target_file) or default_adapter()
    secondary_sources = secondary_sources or []

    if not buggy_code or not buggy_code.strip():
        return TargetSelection(
            target_symbol=None,
            reason=REASON_NO_CODE,
            confidence=_REASON_CONFIDENCE[REASON_NO_CODE],
            target_file=target_file,
            language=adapter.language,
        )

    candidates = adapter.top_level_symbols(buggy_code)
    if not candidates:
        return TargetSelection(
            target_symbol=None,
            reason=REASON_FALLBACK_WHOLE_FILE,
            confidence=_REASON_CONFIDENCE[REASON_FALLBACK_WHOLE_FILE],
            target_file=target_file,
            language=adapter.language,
        )

    mappings = adapter.command_mappings(buggy_code)
    dispatcher_syms = adapter.likely_dispatcher_symbols(buggy_code)

    # Cross-file dispatcher discovery: when the primary buggy file
    # does not itself contain a dispatcher (e.g. it's the handler
    # module — a package's ``__init__.py`` that defines
    # ``list_tasks`` — while ``__main__.py`` holds the
    # ``if cmd == "list": list_tasks()`` routing), search secondary
    # files too.  The matched command's handler must still exist as
    # a local candidate here for us to pick it; otherwise we fall
    # through to the cross-file resolution step 3 below, which
    # swaps ``target_file`` over to the handler's file.
    secondary_mappings: list[tuple[CommandMapping, str]] = []
    for sec_path, sec_content in secondary_sources:
        if not isinstance(sec_path, str) or not isinstance(sec_content, str):
            continue
        sec_adapter = adapter_for_path(sec_path) or adapter
        if sec_adapter.language != adapter.language:
            continue
        for m in sec_adapter.command_mappings(sec_content):
            secondary_mappings.append((m, sec_path))

    dispatcher_intent = _prompt_targets_dispatcher(prompt or "")
    direct_symbol = _direct_symbol_mention(prompt or "", candidates)

    # 1. Explicit dispatcher intent: honour the prompt, pick the first
    #    candidate that looks like a dispatcher.
    if dispatcher_intent:
        picked: str | None = None
        if direct_symbol is not None and direct_symbol in dispatcher_syms:
            picked = direct_symbol
        elif dispatcher_syms:
            for name in candidates:
                if name in dispatcher_syms:
                    picked = name
                    break
        if picked is not None:
            return TargetSelection(
                target_symbol=picked,
                reason=REASON_PROMPT_TARGETS_DISPATCHER,
                confidence=_REASON_CONFIDENCE[REASON_PROMPT_TARGETS_DISPATCHER],
                target_file=target_file,
                language=adapter.language,
                is_dispatcher_target=True,
                metadata={"dispatcher_candidates": sorted(dispatcher_syms)},
            )

    # 2 + 3.  Command-mapping resolution.  Three sub-cases, considered
    # in priority order for each command the prompt actually mentions:
    #
    #   (a) primary-file mapping with local handler  — perfect match,
    #       ``REASON_<dispatch>_COMMAND_MAPPING``;
    #   (b) primary-file mapping with handler in a secondary file
    #       — dispatcher lives in the buggy file, handler body lives
    #       next door; ``REASON_CROSS_FILE_COMMAND_DISPATCH``;
    #   (c) secondary-file mapping with handler local to the primary
    #       file — the buggy file IS the handler module; the
    #       dispatcher that names it sits in a sibling we read
    #       earlier (``__main__.py`` calling a function defined in
    #       ``__init__.py``).  Still high-confidence because we can
    #       point at a concrete ``if cmd == "list": list_tasks()``
    #       line in the agentic context.
    all_mappings: list[tuple[CommandMapping, str | None]] = [
        (m, None) for m in mappings
    ]
    all_mappings.extend(secondary_mappings)
    if all_mappings:
        command_names = [m.command for m, _src in all_mappings]
        mentioned_cmds = _command_mentions_in_prompt(prompt or "", command_names)
        for cmd in mentioned_cmds:
            # (a) — primary file has the mapping AND the handler locally.
            for m in mappings:
                if m.command == cmd and m.handler in candidates:
                    return TargetSelection(
                        target_symbol=m.handler,
                        reason=_mapping_reason_for(m.dispatch_kind),
                        confidence=_REASON_CONFIDENCE[
                            _mapping_reason_for(m.dispatch_kind)
                        ],
                        target_file=target_file,
                        language=adapter.language,
                        dispatch_kind=m.dispatch_kind,
                        metadata={"matched_command": cmd},
                    )
            # (c) — secondary-file mapping, handler local to primary.
            #      (Checked before (b) so when the buggy file IS the
            #      handler file, we stay on it — rubric + rendered
            #      prompt only need the primary, no file swap
            #      required.)
            for m, src_path in secondary_mappings:
                if m.command != cmd:
                    continue
                if m.handler not in candidates:
                    continue
                dispatcher = _guess_dispatcher_in(src_path, secondary_sources, adapter)
                return TargetSelection(
                    target_symbol=m.handler,
                    reason=REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION,
                    confidence=_REASON_CONFIDENCE[
                        REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION
                    ],
                    target_file=target_file,
                    language=adapter.language,
                    dispatch_kind=m.dispatch_kind,
                    dispatcher_symbol=dispatcher,
                    resolution_path=_format_resolution_path(
                        dispatcher, cmd, m.handler
                    ),
                    cross_file_resolution=True,
                    metadata={
                        "matched_command": cmd,
                        "dispatcher_file": src_path,
                    },
                )
            # (b) — primary-file mapping, handler in a secondary file.
            for m in mappings:
                if m.command != cmd:
                    continue
                cross = _resolve_handler_cross_file(
                    handler=m.handler,
                    secondary_sources=secondary_sources,
                    adapter=adapter,
                )
                if cross is not None:
                    handler_path, _handler_src = cross
                    dispatcher = _pick_dispatcher_from_candidates(
                        candidates, dispatcher_syms
                    )
                    return TargetSelection(
                        target_symbol=m.handler,
                        reason=REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION,
                        confidence=_REASON_CONFIDENCE[
                            REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION
                        ],
                        target_file=handler_path,
                        language=adapter.language,
                        dispatch_kind=m.dispatch_kind,
                        dispatcher_symbol=dispatcher,
                        resolution_path=_format_resolution_path(
                            dispatcher, cmd, m.handler
                        ),
                        cross_file_resolution=True,
                        metadata={
                            "matched_command": cmd,
                            "dispatcher_file": target_file,
                        },
                    )

    # 4. Direct, non-dispatcher symbol mention.
    if direct_symbol is not None and direct_symbol not in dispatcher_syms:
        return TargetSelection(
            target_symbol=direct_symbol,
            reason=REASON_PROMPT_NAMES_FUNCTION,
            confidence=_REASON_CONFIDENCE[REASON_PROMPT_NAMES_FUNCTION],
            target_file=target_file,
            language=adapter.language,
        )

    # 5. Dispatcher symbol mentioned without a command mapping to
    #    override it — honour the prompt even without explicit intent
    #    phrasing: the user named it, and there's no cleaner handler.
    if direct_symbol is not None and direct_symbol in dispatcher_syms:
        return TargetSelection(
            target_symbol=direct_symbol,
            reason=REASON_PROMPT_NAMES_FUNCTION,
            confidence=_REASON_CONFIDENCE[REASON_PROMPT_NAMES_FUNCTION],
            target_file=target_file,
            language=adapter.language,
            is_dispatcher_target=True,
        )

    # 6. Localized-bug AST heuristic.
    if artifact == "fix_bug":
        buggy_syms = [
            n for n in candidates
            if _safe_has_localized_bug(adapter, buggy_code, n)
        ]
        if len(buggy_syms) == 1:
            return TargetSelection(
                target_symbol=buggy_syms[0],
                reason=REASON_BUG_LOCALIZED_TO_FUNCTION,
                confidence=_REASON_CONFIDENCE[REASON_BUG_LOCALIZED_TO_FUNCTION],
                target_file=target_file,
                language=adapter.language,
            )

    # 6.5. Name-pattern command match.  When no dispatcher was
    #       visible in any available file but the prompt names a
    #       command (``"the `list` command"``) AND exactly one
    #       candidate matches a handler-naming convention for that
    #       command (``list_tasks``, ``do_list``, …), accept it as
    #       the semantic target.  Confidence is medium — we have no
    #       structural arrow, only a naming coincidence — but it's
    #       still far better than forcing unified-diff fallback.
    #
    #       Ordering note: this step runs AFTER the bug-localization
    #       heuristic so a concrete buggy function beats naming
    #       luck, and BEFORE single-top-level so we don't pick an
    #       unrelated solo function when the prompt is really about
    #       a multi-function file.
    all_known_commands = [m.command for m in mappings]
    all_known_commands.extend(m.command for m, _src in secondary_mappings)
    # If the prompt's "`foo` command"-shape mention never matched a
    # concrete mapping above, we still want to try name-patterns on
    # the raw command noun.  Use the same context matcher but seed
    # with *candidate*-derived command stems so we aren't limited to
    # the structural dispatch mappings.
    candidate_stems: list[str] = []
    for name in candidates:
        stem = name.split("_", 1)[0]
        if stem and stem not in candidate_stems:
            candidate_stems.append(stem)
    extra_mentions = _command_mentions_in_prompt(prompt or "", candidate_stems)
    for cmd in extra_mentions:
        picked = _name_pattern_command_match(cmd, candidates)
        if picked is not None and picked not in dispatcher_syms:
            return TargetSelection(
                target_symbol=picked,
                reason=REASON_COMMAND_NAME_PATTERN_MATCH,
                confidence=_REASON_CONFIDENCE[REASON_COMMAND_NAME_PATTERN_MATCH],
                target_file=target_file,
                language=adapter.language,
                metadata={"matched_command": cmd},
            )

    # 8. Single top-level function — no ambiguity possible.
    #    (Step 7 — "single top-level + cross-file resolution" — is
    #    implicitly covered by step 3 above: when the only candidate
    #    is a dispatcher with command mappings that mention a handler
    #    resolvable in secondary_sources, step 3 returns before we
    #    get here.  This branch handles the genuinely-single-function
    #    case.)
    if len(candidates) == 1:
        return TargetSelection(
            target_symbol=candidates[0],
            reason=REASON_SINGLE_TOP_LEVEL_FUNCTION,
            confidence=_REASON_CONFIDENCE[REASON_SINGLE_TOP_LEVEL_FUNCTION],
            target_file=target_file,
            language=adapter.language,
            is_dispatcher_target=candidates[0] in dispatcher_syms,
        )

    # 9. Ambiguous — leave target_symbol=None so the caller falls back
    #    to diff-mode / whole-file replay.
    return TargetSelection(
        target_symbol=None,
        reason=REASON_AMBIGUOUS,
        confidence=_REASON_CONFIDENCE[REASON_AMBIGUOUS],
        target_file=target_file,
        language=adapter.language,
    )


def _guess_dispatcher_in(
    src_path: str | None,
    secondary_sources: list[tuple[str, str]],
    adapter: LanguageAdapter,
) -> str | None:
    """For case (c) — secondary-file mapping — return a likely
    dispatcher symbol from that sibling file so the
    ``resolution_path`` metadata still reads ``main -> command "list"
    -> list_tasks`` rather than losing the dispatcher end of the
    arrow.  Best-effort; returns ``None`` if we can't identify one.
    """
    if src_path is None:
        return None
    for path, content in secondary_sources:
        if path != src_path:
            continue
        sec_adapter = adapter_for_path(path) or adapter
        if sec_adapter.language != adapter.language:
            continue
        dispatcher_syms = sec_adapter.likely_dispatcher_symbols(content)
        top = sec_adapter.top_level_symbols(content)
        for name in top:
            if name in dispatcher_syms:
                return name
        if top:
            return top[0]
    return None


def _pick_dispatcher_from_candidates(
    candidates: list[str], dispatcher_syms: set[str]
) -> str | None:
    """Return the first candidate that looks like a dispatcher.

    Used to fill ``TargetSelection.dispatcher_symbol`` on cross-file
    resolution — the reviewer wants to know *which* dispatcher we
    followed, not just "some dispatcher".
    """
    for name in candidates:
        if name in dispatcher_syms:
            return name
    return candidates[0] if candidates else None


def _format_resolution_path(
    dispatcher: str | None, command: str, handler: str
) -> str:
    """Human-readable one-liner for ``resolution_path`` metadata.

    Shape: ``main -> command "list" -> list_tasks``.  ``main`` is
    omitted if no dispatcher symbol was resolved (degrades to
    ``command "list" -> list_tasks``).
    """
    head = f"{dispatcher} -> " if dispatcher else ""
    return f'{head}command "{command}" -> {handler}'


def _resolve_handler_cross_file(
    *,
    handler: str,
    secondary_sources: list[tuple[str, str]],
    adapter: LanguageAdapter,
) -> tuple[str, str] | None:
    """Find ``handler`` defined as a top-level symbol in any secondary
    source.  Returns ``(path, handler_source)`` for the first match.

    The match is strict: we only accept a file where the handler
    appears as a proper top-level definition (not, e.g., a
    ``from ... import handler`` re-export), because the replay
    prompt must show a function body the model can edit.
    """
    for path, content in secondary_sources:
        if not isinstance(path, str) or not isinstance(content, str):
            continue
        if not content.strip():
            continue
        try:
            adapter_for_secondary = adapter_for_path(path) or adapter
        except Exception:  # noqa: BLE001 - adapter lookup is best-effort
            adapter_for_secondary = adapter
        symbols = adapter_for_secondary.top_level_symbols(content)
        if handler not in symbols:
            continue
        src = adapter_for_secondary.extract_symbol_source(content, handler)
        if not src:
            continue
        return path, src
    return None


def _mapping_reason_for(dispatch_kind: str) -> str:
    """Return the canonical target-selection reason for any dispatch
    shape.  Every dispatch kind collapses to the same reason label
    — the specific shape lives in ``target_dispatch_kind`` so the
    reason string stays stable across structurally-similar cases.
    ``REASON_AMBIGUOUS`` is the fallback for unrecognised kinds so
    callers never silently invent reason strings.
    """
    if dispatch_kind in {
        DISPATCH_ARGPARSE,
        DISPATCH_IF_ELIF,
        DISPATCH_DICT,
        DISPATCH_MATCH,
    }:
        return REASON_COMMAND_DISPATCH_HANDLER_RESOLUTION
    return REASON_AMBIGUOUS


def _safe_has_localized_bug(
    adapter: LanguageAdapter, code: str, symbol: str
) -> bool:
    """Swallow ``AttributeError`` / import cycles from optional hooks.

    An adapter is free to omit :meth:`LanguageAdapter.has_localized_bug`
    (the protocol marks it optional); we want the selector to degrade
    gracefully instead of erroring out when that happens.
    """
    try:
        return bool(adapter.has_localized_bug(code, symbol))
    except (AttributeError, ImportError, Exception) as exc:  # noqa: BLE001
        logger.debug(
            "event=target_selection_has_localized_bug_failed "
            "lang=%s symbol=%s error=%r",
            getattr(adapter, "language", "?"), symbol, exc,
        )
        return False
