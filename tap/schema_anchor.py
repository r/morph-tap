"""Schema anchoring for ``modify_code`` replay prompts.

``modify_code`` replay prompts are fragile: models frequently drift the
data schema (e.g. rewrite ``t["done"]`` as ``t.completed``) or invent
new keys, because the prompt does not tell them what the existing
schema is.  The rubric then fires "unknown attribute" FAILs that
reflect prompt ambiguity, not real model misunderstanding.

This module inspects the *target function's source* — plus its
transitive helper calls and sibling iterators in the same module — and
extracts the concrete schema every such path relies on (loop
variables, dict-subscript keys, ``.get("…")`` access, iteration shape)
so the replay prompt and rubric can both anchor on the same
observable facts.

Why transitive resolution?  Real code frequently refactors record
handling into helpers: ``for t in tasks: sys.stdout.write(_format_task(t))``.
The target function is structurally a loop over a collection, but
the actual dict keys live in ``_format_task``.  Extracting only from
the target's body produces a *weak* schema block — loop shape only,
no keys — which is exactly the inconsistency this module now closes.

The extraction is deliberately conservative: it only reports what the
AST shows verbatim.  No inference, no guessing, no LLM involvement.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

__all__ = [
    "SchemaHints",
    "extract_schema_hints",
    "format_modify_code_constraints_section",
    "schema_fail_conditions",
]


# ---------------------------------------------------------------------------
# SchemaHints dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SchemaHints:
    """Observable schema facts extracted from a target function's body.

    All fields are optional; ``has_any_hints`` is True when the
    extractor found enough to anchor a prompt.  The fields are
    deliberately narrow:

    * ``loop_variable`` / ``iterable_variable`` — the loop shape, e.g.
      ``for t in tasks:`` becomes ``loop_variable="t"`` and
      ``iterable_variable="tasks"``.  Used for the reference snippet.
    * ``subscript_keys`` — dict-subscript access grouped by variable
      name, e.g. ``{"t": ["done", "id", "name"]}``.  Drives the
      "only these keys exist" constraint.  Always keyed by the
      *target's* loop-variable name even when the key was discovered
      in a helper (where the parameter might be named differently).
    * ``attribute_accesses`` — attribute names read off the
      ``loop_variable`` in the original function.  Usually empty; if
      present we surface them so the prompt explicitly says "existing
      attribute access ``t.x`` is not schema drift".
    * ``source_functions`` — names of the functions that contributed
      keys (the target itself, helpers, sibling iterators).  Surfaced
      in metadata so a human can see *why* the schema looks the way
      it does.

    The extractor focuses on the first function named ``target_function``
    it finds, including methods nested inside classes, and extends
    discovery transitively across helpers called with the loop
    variable and sibling functions iterating the same collection.
    """

    loop_variable: str | None = None
    iterable_variable: str | None = None
    subscript_keys: dict[str, list[str]] = field(default_factory=dict)
    attribute_accesses: dict[str, list[str]] = field(default_factory=dict)
    source_functions: list[str] = field(default_factory=list)

    @property
    def has_any_hints(self) -> bool:
        return bool(
            self.subscript_keys
            or self.attribute_accesses
            or (self.loop_variable and self.iterable_variable)
        )

    @property
    def has_strong_schema(self) -> bool:
        """True when at least one concrete dict key is known.

        ``has_any_hints`` is true whenever we know the loop shape, even
        without keys; ``has_strong_schema`` requires at least one
        named key so a prompt can actually say ``t["done"]`` verbatim.
        Callers that want the full "Schema (do not drift)" block
        should guard on this; callers that just want to surface loop
        shape can use ``has_any_hints``.
        """
        return bool(self.subscript_keys)

    def keys_for(self, var: str) -> list[str]:
        return list(self.subscript_keys.get(var, ()))


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def _find_function_node(
    source: str, target_function: str
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """Return the AST node for ``target_function`` in ``source``.

    Walks the whole tree so methods inside classes are discovered too.
    Returns ``None`` when parsing fails or the function is absent;
    callers must handle the fallback (no hints).

    Strips Morph's trace annotations (``(End of file - total N lines)``,
    ``(Note: N lines omitted)``) before parsing — those footers are
    legal-looking `(...)` expression statements that are injected on
    their own line and will syntactically parse, but the preceding
    indentation is often preserved inconsistently and breaks parsing
    on real traces.  We defer to the same normalization used by
    :func:`tap.rubric_builders._safe_ast_parse` to stay consistent
    with the rest of the codebase.
    """
    from tap.rubric_builders import _safe_ast_parse

    tree = _safe_ast_parse(source)
    if tree is None:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == target_function:
                return node
    return None


def _collect_loop_shape(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[str | None, str | None]:
    """Return ``(loop_variable, iterable_variable)`` for the first for-loop.

    Only reports when both sides are simple names: ``for t in tasks:``
    is captured, ``for t in load_tasks():`` is not.  Tuple unpacking
    (``for a, b in items:``) is ignored on purpose — the reference
    snippet we emit downstream relies on a single loop variable.
    """
    for node in ast.walk(func):
        if isinstance(node, ast.For):
            target = node.target
            iter_ = node.iter
            if (
                isinstance(target, ast.Name)
                and isinstance(iter_, ast.Name)
            ):
                return target.id, iter_.id
            if isinstance(target, ast.Name) and isinstance(
                iter_, ast.Attribute
            ):
                # Still useful — surface the loop variable even if we
                # cannot pretty-print the iterable source as a bare name.
                return target.id, None
            break
    return None, None


def _collect_subscript_keys(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
) -> dict[str, list[str]]:
    """Return variable → ordered list of constant string subscript keys.

    Finds accesses like ``t["done"]`` **and** ``t.get("done")`` and
    records ``"done"`` under ``"t"``.  Preserves discovery order,
    deduplicates, and ignores non-string subscripts (numeric indices,
    slices, dynamic keys).  ``.get`` is recognised because it is the
    idiomatic "optional dict field" accessor and code commonly mixes
    ``t["id"]`` with ``t.get("done", False)`` on the same record.
    """
    keys: dict[str, list[str]] = {}

    def _add(var: str, key: str) -> None:
        bucket = keys.setdefault(var, [])
        if key not in bucket:
            bucket.append(key)

    for node in ast.walk(func):
        if isinstance(node, ast.Subscript):
            if not isinstance(node.value, ast.Name):
                continue
            slice_node = node.slice
            if isinstance(slice_node, ast.Constant) and isinstance(
                slice_node.value, str
            ):
                _add(node.value.id, slice_node.value)
            continue
        if isinstance(node, ast.Call):
            call_func = node.func
            if (
                isinstance(call_func, ast.Attribute)
                and call_func.attr == "get"
                and isinstance(call_func.value, ast.Name)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                _add(call_func.value.id, node.args[0].value)

    return keys


def _collect_attribute_accesses(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    vars_of_interest: set[str],
) -> dict[str, list[str]]:
    """Return variable → ordered list of attribute names on that variable.

    Only inspects variables in ``vars_of_interest`` — usually the loop
    variable and the variables already seen as dict-subscripted — so
    unrelated ``sys.stdout.write`` attribute chains are ignored.
    """
    out: dict[str, list[str]] = {}
    for node in ast.walk(func):
        if not isinstance(node, ast.Attribute):
            continue
        if not isinstance(node.value, ast.Name):
            continue
        var = node.value.id
        if var not in vars_of_interest:
            continue
        bucket = out.setdefault(var, [])
        if node.attr not in bucket:
            bucket.append(node.attr)
    return out


def _index_module_functions(
    tree: ast.Module,
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """Return a name → FunctionDef map for every top-level function.

    Only walks the module's direct body (not nested classes or nested
    functions) because only module-level helpers are reachable via a
    bare ``Name`` call inside the target function.  If the target
    itself is a method, the caller still gets its node via
    :func:`_find_function_node` but transitive resolution will not
    chase method sends — that is intentional, since method resolution
    requires type information we do not have.
    """
    out: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = node
    return out


def _helper_calls_with_variable(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    variable: str,
) -> list[tuple[str, int]]:
    """Return ``(helper_name, arg_index)`` for every call that passes
    ``variable`` positionally.

    Only records ``Call(func=Name(helper), args=[..., Name(variable), ...])``
    — attribute calls like ``self._format_task(t)`` are skipped because
    we cannot resolve the method without type info.  Preserves
    discovery order so the metadata lists helpers in the order they
    appear in the target's body.
    """
    out: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for node in ast.walk(func):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name):
            continue
        helper = node.func.id
        for idx, arg in enumerate(node.args):
            if isinstance(arg, ast.Name) and arg.id == variable:
                sig = (helper, idx)
                if sig not in seen:
                    seen.add(sig)
                    out.append(sig)
    return out


def _parameter_name_at(
    func: ast.FunctionDef | ast.AsyncFunctionDef, index: int
) -> str | None:
    """Return the positional parameter name at ``index`` in ``func``.

    Skips ``self``/``cls`` for method-shaped signatures by NOT special-
    casing them: the caller passes the same positional index it saw
    at the call site, so a method signature ``def f(self, task)`` on
    a call ``obj.f(t)`` would need special handling — but we only
    resolve bare-name calls, where ``self``/``cls`` are not part of
    the positional index.
    """
    all_args = list(func.args.posonlyargs) + list(func.args.args)
    if 0 <= index < len(all_args):
        return all_args[index].arg
    return None


def _merge_keys(
    target: dict[str, list[str]], source_keys: list[str], var: str
) -> None:
    bucket = target.setdefault(var, [])
    for key in source_keys:
        if key not in bucket:
            bucket.append(key)


def _extend_via_helper_calls(
    tree: ast.Module,
    target_func: ast.FunctionDef | ast.AsyncFunctionDef,
    loop_variable: str,
    subscript_keys: dict[str, list[str]],
    source_functions: list[str],
) -> None:
    """Follow helper calls that receive ``loop_variable`` and merge
    the helper's subscript keys under the target's loop variable name.

    Example:  target body contains ``_format_task(t)``; helper
    ``_format_task(task)`` subscripts ``task["done"]`` and
    ``task["id"]``.  We rename those keys onto ``t`` (the caller-side
    variable) and merge into ``subscript_keys["t"]`` so prompts and
    rubrics talk about the variable the model will actually see.
    """
    module_funcs = _index_module_functions(tree)
    for helper_name, arg_index in _helper_calls_with_variable(
        target_func, loop_variable
    ):
        helper = module_funcs.get(helper_name)
        if helper is None or helper is target_func:
            continue
        param_name = _parameter_name_at(helper, arg_index)
        if param_name is None:
            continue
        helper_keys = _collect_subscript_keys(helper)
        inherited = helper_keys.get(param_name) or []
        if inherited:
            _merge_keys(subscript_keys, inherited, loop_variable)
            if helper_name not in source_functions:
                source_functions.append(helper_name)


def _extend_via_sibling_iterators(
    tree: ast.Module,
    target_func: ast.FunctionDef | ast.AsyncFunctionDef,
    loop_variable: str,
    iterable_variable: str | None,
    subscript_keys: dict[str, list[str]],
    source_functions: list[str],
) -> None:
    """Merge subscript keys from sibling functions iterating the same
    collection name.

    Heuristic: if another module-level function contains a
    ``for <x> in <iterable_variable>:`` loop, the keys it accesses on
    ``<x>`` describe the same record type.  This catches the common
    case where the target function is a simple printer that delegates
    formatting, but sibling functions (e.g. CRUD helpers over the
    same collection) subscript the same dict keys directly.

    Guard: only fires when ``iterable_variable`` is known — otherwise
    we have no anchor for "same collection" and would risk pulling
    keys from unrelated loops.
    """
    if not iterable_variable:
        return
    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if fn is target_func:
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.For):
                continue
            if not (
                isinstance(node.target, ast.Name)
                and isinstance(node.iter, ast.Name)
                and node.iter.id == iterable_variable
            ):
                continue
            sibling_var = node.target.id
            # Collect keys on sibling_var within this single loop body
            # (not the whole function) — we want keys tied to this
            # iteration, not unrelated subscripts elsewhere in fn.
            keys_here: list[str] = []
            for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                if isinstance(sub, ast.Subscript):
                    if (
                        isinstance(sub.value, ast.Name)
                        and sub.value.id == sibling_var
                        and isinstance(sub.slice, ast.Constant)
                        and isinstance(sub.slice.value, str)
                    ):
                        if sub.slice.value not in keys_here:
                            keys_here.append(sub.slice.value)
                elif isinstance(sub, ast.Call):
                    cf = sub.func
                    if (
                        isinstance(cf, ast.Attribute)
                        and cf.attr == "get"
                        and isinstance(cf.value, ast.Name)
                        and cf.value.id == sibling_var
                        and sub.args
                        and isinstance(sub.args[0], ast.Constant)
                        and isinstance(sub.args[0].value, str)
                    ):
                        if sub.args[0].value not in keys_here:
                            keys_here.append(sub.args[0].value)
            if keys_here:
                _merge_keys(subscript_keys, keys_here, loop_variable)
                if fn.name not in source_functions:
                    source_functions.append(fn.name)


def extract_schema_hints(source: str, target_function: str) -> SchemaHints:
    """Extract schema facts from ``target_function`` defined in ``source``.

    Performs three passes, in order:

    1. **Direct** — walk ``target_function``'s body for dict subscripts,
       ``.get("…")`` calls, and the first loop's shape.  This always
       runs and is sufficient for self-contained functions.
    2. **Helper-call transitive** — when the target passes its loop
       variable into a module-level helper (``_format_record(t)``),
       merge the helper's subscript keys into the target's loop
       variable.  This covers refactored code where the loop lives
       in one function but the record access lives in a helper.
    3. **Sibling-iterator transitive** — when another function in the
       same module iterates over the same collection name
       (``for x in records:``), merge the keys that function accesses
       on its loop variable.  This picks up sibling CRUD helpers that
       access the same record type.

    Returns an empty :class:`SchemaHints` (``has_any_hints=False``) when
    the source does not parse, the function is not present, or no pass
    produced observable facts.  Always returns a ``SchemaHints`` —
    never ``None`` — so callers can guard on ``has_any_hints`` without
    a null check.
    """
    if not source or not target_function:
        return SchemaHints()

    from tap.rubric_builders import _safe_ast_parse

    tree = _safe_ast_parse(source)
    if tree is None:
        return SchemaHints()

    func: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == target_function:
                func = node
                break
    if func is None:
        return SchemaHints()

    loop_var, iter_var = _collect_loop_shape(func)
    subscript_keys = _collect_subscript_keys(func)

    source_functions: list[str] = []
    if subscript_keys or loop_var:
        source_functions.append(target_function)

    if loop_var:
        _extend_via_helper_calls(
            tree, func, loop_var, subscript_keys, source_functions
        )
        _extend_via_sibling_iterators(
            tree, func, loop_var, iter_var, subscript_keys, source_functions
        )

    vars_of_interest: set[str] = set(subscript_keys)
    if loop_var:
        vars_of_interest.add(loop_var)
    attribute_accesses = _collect_attribute_accesses(func, vars_of_interest)

    return SchemaHints(
        loop_variable=loop_var,
        iterable_variable=iter_var,
        subscript_keys=subscript_keys,
        attribute_accesses=attribute_accesses,
        source_functions=source_functions,
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _format_keys(keys: list[str]) -> str:
    return ", ".join(f"`\"{k}\"`" for k in keys)


def format_modify_code_constraints_section(
    *,
    target_function: str,
    hints: SchemaHints,
) -> str:
    """Render the ``## Important — constraints`` section for modify_code.

    The section encodes the schema anchoring, allowed/disallowed
    changes, and the required-transformation framing prescribed by the
    modify_code eval-generation policy.  Always emits the allowed /
    disallowed / transformation blocks; the schema block is included
    only when :attr:`SchemaHints.has_any_hints` is True so we never
    hallucinate schema that the target function does not actually use.

    This section is inserted between ``## Original user request`` and
    ``## Starting code`` for modify_code prompts only.  fix_bug and
    create_code prompts are unchanged — the policy explicitly scopes
    this refinement to modify_code.
    """
    lines: list[str] = [
        "## Important — constraints",
        "",
    ]

    primary_var = hints.loop_variable
    if primary_var is None and hints.subscript_keys:
        primary_var = next(iter(hints.subscript_keys))

    if hints.has_any_hints and primary_var is not None:
        lines.append("Schema (do not drift):")
        if hints.loop_variable and hints.iterable_variable:
            lines.append(
                f"- The function iterates `for {hints.loop_variable} in "
                f"{hints.iterable_variable}:`, where each "
                f"`{hints.loop_variable}` is a dictionary."
            )
        elif hints.loop_variable:
            lines.append(
                f"- The function iterates over each `{hints.loop_variable}`, "
                "which is a dictionary."
            )
        keys = hints.keys_for(primary_var)
        if keys:
            lines.append(
                f"- `{primary_var}` has these exact dict keys: "
                f"{_format_keys(keys)}. Use these field names verbatim."
            )
            lines.append(
                f"- Access fields with bracket keys (e.g. "
                f"`{primary_var}[\"{keys[0]}\"]`). Do NOT use attribute "
                f"access (e.g. `{primary_var}.{keys[0]}`) or invented "
                "keys."
            )
        lines.append("")

    lines.extend(
        [
            "Allowed changes:",
            f"- You may ONLY modify logic inside `{target_function}`.",
            "- You may change control flow, conditionals, and values "
            "passed to existing calls.",
            "",
            "Disallowed changes (hard failures):",
            "- Do NOT introduce new dict fields.",
            "- Do NOT change the data structure (tuples, dataclasses, "
            "objects, etc.).",
            "- Do NOT rename existing dict keys.",
        ]
    )
    if primary_var is not None:
        lines.append(
            f"- Do NOT use attribute access on dict items (e.g. "
            f"`{primary_var}.x`)."
        )
    else:
        lines.append(
            "- Do NOT replace dict-subscript access with attribute "
            "access or vice-versa."
        )
    lines.extend(
        [
            f"- Do NOT rewrite unrelated functions or add logic outside "
            f"`{target_function}`.",
            "- Do NOT remove existing formatting, prefix/suffix strings, "
            "or output conventions unless the task explicitly demands it.",
            "",
            "Required transformation:",
            f"- Apply the modification described above to `{target_function}` "
            "as a deterministic behavior change.",
            "- The modified function must produce the described behavior "
            "on every input, not sometimes.",
            "- Emit only the modified function body; do not narrate, do "
            "not say what you will do.",
        ]
    )

    return "\n".join(lines)


def schema_fail_conditions(
    *,
    target_function: str,
    hints: SchemaHints,
) -> list[str]:
    """Return schema-drift FAIL conditions for a modify_code rubric.

    Each returned string is a single Reject clause suitable for
    appending to a function-repair or diff-repair rubric's
    "Reject ONLY if" section.  Always returns the structural
    conditions (invented fields, renamed keys, attribute-for-dict
    substitution); adds a key-whitelist condition only when the
    extractor observed at least one subscript key, otherwise the
    judge would have nothing concrete to check against.
    """
    primary_var = hints.loop_variable
    if primary_var is None and hints.subscript_keys:
        primary_var = next(iter(hints.subscript_keys))

    conditions: list[str] = []

    if primary_var and hints.keys_for(primary_var):
        keys = hints.keys_for(primary_var)
        key_list = _format_keys(keys)
        conditions.append(
            f"the response uses any dict key on `{primary_var}` other "
            f"than {key_list} (schema drift: inventing or renaming keys)"
        )
        # Anchor the drift example on a key the extractor actually
        # observed in the target function, so the rubric's "dict →
        # attribute" warning names a field that real code uses
        # instead of a hardcoded example.
        example_attr = keys[0]
        conditions.append(
            f"the response replaces `{primary_var}[\"…\"]` with "
            f"attribute access like `{primary_var}.{example_attr}` "
            f"(schema drift: dict → attribute)"
        )
    else:
        conditions.append(
            "the response introduces new dict keys, renames existing "
            "keys, or replaces dict-subscript access with attribute "
            "access (schema drift)"
        )

    conditions.append(
        "the response changes the underlying data structure "
        "(dict → object / dataclass / tuple)"
    )
    conditions.append(
        f"the response modifies code outside `{target_function}` "
        "(unrelated edits)"
    )
    return conditions
