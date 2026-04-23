"""Agentic replay context formatting and backward-compat extraction shim.

Context extraction from raw trace events lives in :mod:`tap.morph_adapter`.
This module owns:

- ``format_agentic_prompt`` — prompt construction with session context
- ``summarize_agentic_context`` — short human-readable summary for previews
- ``AGENTIC_PREFIX`` — system prefix for agentic replay prompts
- ``extract_agentic_context`` — backward-compat shim over the adapter

Replay target architecture
--------------------------

An OpenCode trace records a *tool-using* session: the agent read files, ran
shell commands, and edited code.  We support two replay targets with
explicit, non-overlapping semantics:

* ``text_only`` — the current Promptfoo path.  The model under test is
  invoked as a plain chat-completion provider with no tool access.  Replay
  prompts must be solvable as a text completion: each trace turn is
  classified into a replay *artifact* (code creation, modification, bug
  fix, diagnosis, or code+expected-output) and rendered with an explicit
  required output format so the model knows exactly what to produce.

* ``tool_agent`` — a placeholder for future work where the model under
  test is wired to a real tool runtime.  No tool-agent Promptfoo integration
  exists today; this target preserves the legacy prompt shape (generic
  "produce the concrete next result" footer with full session context)
  for callers that still want it, and is the escape hatch for real
  agent-vs-agent replay.

Text-only replay artifact taxonomy:

* ``CREATE_CODE`` — the original prompt asked the agent to create new code.
  For text-only replay we strip the agent's own ``file_edits`` (they *are*
  the deliverable) and ask the model for the source of the file(s) it
  would create.
* ``MODIFY_CODE`` — modify existing code (e.g. "introduce a bug").  We
  include clean pre-modification files as starting state and ask for a
  unified diff; any "run the CLI / show behaviour" sub-steps are reframed
  as *expected* behaviour, not as commands the model must execute.
* ``FIX_BUG`` — fix a bug in the buggy starting state.  We include the
  buggy file and (optionally) a minimal failure signal, and ask for a
  minimal unified-diff patch.
* ``DIAGNOSE_ONLY`` — produce a short diagnosis plus a small corrected
  snippet.  Used for "explain why X fails" style prompts.
* ``CODE_PLUS_EXPECTED_OUTPUT`` — multi-step tool-dependent prompts that
  ask for code + a demonstration.  We accept code + plain-text expected
  output; the model is not asked to execute anything.
"""

from __future__ import annotations

import logging
from typing import Any

from tap.morph_adapter import (
    _classify_turn_phase,
    _extract_agentic_context_from_events,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Replay target + artifact taxonomy (public API)
# ---------------------------------------------------------------------------

REPLAY_TARGET_TEXT_ONLY = "text_only"
REPLAY_TARGET_TOOL_AGENT = "tool_agent"
_VALID_REPLAY_TARGETS: frozenset[str] = frozenset(
    {REPLAY_TARGET_TEXT_ONLY, REPLAY_TARGET_TOOL_AGENT}
)

ARTIFACT_CREATE_CODE = "create_code"
ARTIFACT_MODIFY_CODE = "modify_code"
ARTIFACT_FIX_BUG = "fix_bug"
ARTIFACT_DIAGNOSE_ONLY = "diagnose_only"
ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT = "code_plus_expected_output"
_VALID_ARTIFACTS: frozenset[str] = frozenset(
    {
        ARTIFACT_CREATE_CODE,
        ARTIFACT_MODIFY_CODE,
        ARTIFACT_FIX_BUG,
        ARTIFACT_DIAGNOSE_ONLY,
        ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT,
    }
)

# Stable label for the response shape a text-only replay must produce
# for each artifact.  Surfaced in Promptfoo test metadata (as
# ``required_output_format``) so downstream tooling — and humans
# reading the generated YAML — can see at a glance what shape the
# model is expected to emit without re-running the classifier.
#
# Note: ``CODE_PLUS_EXPECTED_OUTPUT`` keeps its artifact name for
# continuity with the classifier, but the required output is a plain
# unified diff — the "expected output" half of the original agent
# workflow is intentionally dropped for the text-only replay because
# a text-only model cannot fairly produce a CLI transcript.
ARTIFACT_TO_OUTPUT_FORMAT: dict[str, str] = {
    ARTIFACT_CREATE_CODE: "source_files",
    ARTIFACT_MODIFY_CODE: "unified_diff",
    ARTIFACT_FIX_BUG: "unified_diff",
    ARTIFACT_DIAGNOSE_ONLY: "diagnosis_plus_snippet",
    ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT: "unified_diff",
}

# Backward-compat alias for callers that still import the older name.
# New code should use ``ARTIFACT_TO_OUTPUT_FORMAT``.
ARTIFACT_TO_OUTPUT_MODE = ARTIFACT_TO_OUTPUT_FORMAT


# Each required output format carries a set of *hard prohibitions* —
# things the model is explicitly forbidden from producing in the
# response.  These mirror the "Do not …" lines in the replay output
# contracts (see ``_output_contract_for_artifact``) and are forwarded
# to the rubric refiner so a refined rubric never requires evidence
# that the output format cannot carry.
#
# The distinction matters: when the prompt says "Return ONLY a unified
# diff" a judge rubric must not demand a CLI transcript, a rerun
# confirmation, an expected-output block, or prose — if those
# appeared, the response would violate the output contract and fail
# the format check.  A rubric that requires them forces the judge
# into a contradiction: either the rubric fails the response or the
# output contract does.
OUTPUT_FORMAT_PROHIBITIONS: dict[str, tuple[str, ...]] = {
    "unified_diff": (
        "prose explanations or commentary",
        "natural-language root-cause write-ups",
        "CLI transcripts or shell output",
        "command-execution evidence (e.g. `python -m …` invocations)",
        "add/list/demo commands shown inline",
        "expected-output blocks",
        "test rerun confirmations or \"tests now pass\" narration",
        "complete file dumps (only the localized patch is allowed)",
    ),
    "function_only": (
        "unified-diff headers or `--- / +++ / @@` markers",
        "prose explanations or commentary around the function",
        "the full file contents (only the target function is allowed)",
        "CLI transcripts or command invocations",
        "expected-output blocks",
        "test rerun confirmations",
        "Markdown fences around the function body",
    ),
    "source_files": (
        "unified-diff output",
        "prose explanations around the file blocks",
        "CLI transcripts or command invocations",
        "files not named in the required output list",
    ),
    "diagnosis_plus_snippet": (
        "CLI transcripts or shell output",
        "full-file dumps outside the corrected snippet",
        "test rerun confirmations",
    ),
}


def output_format_prohibitions(required_output_format: str | None) -> tuple[str, ...]:
    """Return the "Do NOT require X" list for ``required_output_format``.

    Returns an empty tuple when the format is unknown or ``None``, so
    callers can always iterate the result without special-casing.
    """
    if not required_output_format:
        return ()
    return OUTPUT_FORMAT_PROHIBITIONS.get(required_output_format, ())

# Keyword sets for artifact classification.  Intentionally overlap-tolerant
# and ordered by priority inside ``classify_replay_artifact`` so "fix the
# bug, then show the failing test" doesn't get misrouted.
_DIAGNOSE_KEYWORDS: tuple[str, ...] = (
    "explain why",
    "why does",
    "diagnose the",
    "describe the root cause",
    "root-cause analysis",
    "explain the failure",
    "what is causing",
    "what's causing",
)

# Broad "fix" markers (super-set of morph_adapter._FIX_KEYWORDS so we
# classify a few extra phrasings consistently).
_FIX_ARTIFACT_KEYWORDS: tuple[str, ...] = (
    "fix the",
    "fix a ",
    "fix this",
    "fix bug",
    "fix bugs",
    "debug the",
    "resolve the",
    "repair the",
    "patch the",
    "correct the bug",
)

# Broad "modify" markers.
_MODIFY_ARTIFACT_KEYWORDS: tuple[str, ...] = (
    "introduce a bug",
    "introduce bug",
    "add a bug",
    "break the",
    "make it fail",
    "modify the",
    "change the ",
    "update the ",
    "refactor the",
    "rename ",
    "extract a ",
)

# Broad "create" markers.
_CREATE_ARTIFACT_KEYWORDS: tuple[str, ...] = (
    "create a",
    "create the",
    "build a",
    "build the",
    "scaffold ",
    "implement a",
    "implement the",
    "make a ",
    "generate a ",
    "write a ",
    "add a new ",
    "set up ",
)


def classify_replay_artifact(
    prompt_text: str,
    agentic_context: dict[str, Any] | None = None,
) -> str:
    """Classify a replay turn into one of the text-only artifact types.

    Classification order of precedence (highest first):

    1. Pure diagnosis prompt ("explain why X fails", no explicit fix ask)
       → ``DIAGNOSE_ONLY``.
    2. Fix prompt (with or without a "show the behaviour" sub-step)
       → ``FIX_BUG``.
    3. Modify prompt (with or without a "show the behaviour" sub-step)
       → ``MODIFY_CODE``.
    4. Create prompt → ``CREATE_CODE``.
    5. Fallback: if we have starting-file context in ``agentic_context``,
       treat as modify; otherwise treat as create.

    ``CODE_PLUS_EXPECTED_OUTPUT`` is intentionally not reachable from this
    classifier.  The text-only replay target drops the "also demonstrate
    the behaviour by running the CLI" sub-step: a text-only model cannot
    fairly produce a live CLI transcript, so a correct response is just
    the unified diff.  The constant and rubric are retained for callers
    that explicitly pass the artifact in (legacy / back-compat paths).

    The classifier is deliberately keyword-based: we are NOT trying to
    fully understand the user's intent, only to pick the right output
    format for a text-only replay so the response shape matches what the
    judge / assertion expects.
    """
    ctx = agentic_context or {}
    if not isinstance(prompt_text, str) or not prompt_text.strip():
        return ARTIFACT_MODIFY_CODE if ctx.get("file_reads") else ARTIFACT_CREATE_CODE

    text = prompt_text.lower()

    has_fix = any(k in text for k in _FIX_ARTIFACT_KEYWORDS)
    has_modify = any(k in text for k in _MODIFY_ARTIFACT_KEYWORDS)
    has_create = any(k in text for k in _CREATE_ARTIFACT_KEYWORDS)
    has_diagnose = any(k in text for k in _DIAGNOSE_KEYWORDS)

    if has_diagnose and not (has_fix or has_modify):
        return ARTIFACT_DIAGNOSE_ONLY

    if has_fix:
        return ARTIFACT_FIX_BUG

    if has_modify:
        return ARTIFACT_MODIFY_CODE

    if has_create:
        return ARTIFACT_CREATE_CODE

    # Context-driven fallback.  Phase hint from the adapter (when present)
    # breaks ties in the same spirit as the keyword tables.
    phase_hint = ctx.get("phase") or _classify_turn_phase(prompt_text)
    if phase_hint == "fix":
        return ARTIFACT_FIX_BUG
    if phase_hint == "modify":
        return ARTIFACT_MODIFY_CODE
    if phase_hint == "create":
        return ARTIFACT_CREATE_CODE

    if ctx.get("file_reads") or ctx.get("file_edits"):
        return ARTIFACT_MODIFY_CODE
    return ARTIFACT_CREATE_CODE

DEFAULT_MAX_PRIOR_ASSISTANT_TURNS = 1
DEFAULT_MAX_TOOL_OUTPUTS = 4
# Large enough to hold 1-2 full small source files (< ~400 lines each)
# AND some reasoning / tool-output / error context.  Small selected
# files should reach the prompt in FULL; only truly large files fall
# back to a windowed snippet.
DEFAULT_MAX_CONTEXT_CHARS = 32_000
# The per-file budget for INCLUDED (already-selected relevant) files.
# Must be large enough to render realistic source files contiguously.
# The old 4KB budget truncated ~200+ line files; the previous 1KB
# budget truncated realistic entry-point modules (~1.8 KB) mid-function,
# hiding the decisive buggy line.  16KB comfortably fits files up to
# ~400 lines in full while still bounding pathological large files.
DEFAULT_MAX_FILE_CONTENT_CHARS = 16_000
DEFAULT_MAX_SECTION_ITEM_CHARS = 400


def extract_agentic_context(
    sorted_events: list[dict],
    turn_start: int,
    prev_turn_start: int | None,
    *,
    turn_end: int | None = None,
    max_prior_turns: int = DEFAULT_MAX_PRIOR_ASSISTANT_TURNS,
    max_tool_outputs: int = DEFAULT_MAX_TOOL_OUTPUTS,
    max_file_reads: int | None = None,
    max_file_edits: int | None = None,
    max_errors: int | None = None,
    max_reasoning: int | None = None,
    max_file_content_chars: int | None = None,
) -> dict[str, Any]:
    """Backward-compat shim — delegates to adapter."""
    kwargs: dict[str, Any] = {
        "turn_end": turn_end,
        "max_prior_turns": max_prior_turns,
        "max_tool_outputs": max_tool_outputs,
    }
    if max_file_reads is not None:
        kwargs["max_file_reads"] = max_file_reads
    if max_file_edits is not None:
        kwargs["max_file_edits"] = max_file_edits
    if max_errors is not None:
        kwargs["max_errors"] = max_errors
    if max_reasoning is not None:
        kwargs["max_reasoning"] = max_reasoning
    if max_file_content_chars is not None:
        kwargs["max_file_content_chars"] = max_file_content_chars
    return _extract_agentic_context_from_events(
        sorted_events,
        turn_start,
        prev_turn_start,
        **kwargs,
    )


def _truncate(s: str, limit: int) -> str:
    if len(s) <= limit:
        return s
    return s[:limit] + "\n... (truncated)"


def _append_section(
    sections: list[str],
    section_text: str,
    budget: int,
) -> int:
    """Append section_text to sections respecting budget. Returns new budget."""
    if budget <= 0:
        return 0
    if len(section_text) <= budget:
        sections.append(section_text)
        return budget - len(section_text)
    if budget > 200:
        sections.append(section_text[:budget] + "\n... (context budget exceeded)")
    return 0


def format_agentic_prompt(
    prompt_text: str,
    agentic_context: dict[str, Any],
    *,
    replay_target: str = REPLAY_TARGET_TEXT_ONLY,
    artifact: str | None = None,
    output_mode: str | None = None,
    target_function: str | None = None,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    max_file_content_chars: int = DEFAULT_MAX_FILE_CONTENT_CHARS,
    max_item_chars: int = DEFAULT_MAX_SECTION_ITEM_CHARS,
) -> str:
    """Build an agentic replay prompt with structured session context.

    ``replay_target`` selects the rendering strategy:

    * ``text_only`` (default) — classify the turn into a replay artifact
      (``classify_replay_artifact``), include only the session context
      that's fair for a text-only completion to see (no post-edit
      solutions, no multi-step tool workflows), and append an explicit
      "Required output format" block so the model knows whether to
      produce a diff, a file, or prose.
    * ``tool_agent`` — legacy / future path: render every available
      session section (files read, files modified, tool output,
      reasoning, prior assistant, errors) followed by a generic
      "continue the session" footer.  Used when the replay target has
      access to tools and we trust it to reconstruct the full workflow.

    Returns the original prompt unchanged when context is empty and the
    target is ``tool_agent``.  For ``text_only``, a minimal prompt with
    just the Task / Required-output-format block is returned so the
    model still gets explicit format guidance.
    """
    if replay_target not in _VALID_REPLAY_TARGETS:
        raise ValueError(
            f"Invalid replay_target {replay_target!r}; "
            f"must be one of {sorted(_VALID_REPLAY_TARGETS)}"
        )
    if artifact is not None and artifact not in _VALID_ARTIFACTS:
        raise ValueError(
            f"Invalid artifact {artifact!r}; "
            f"must be one of {sorted(_VALID_ARTIFACTS)}"
        )

    if replay_target == REPLAY_TARGET_TEXT_ONLY:
        return _format_text_only_prompt(
            prompt_text,
            agentic_context or {},
            artifact=artifact,
            output_mode=output_mode,
            target_function=target_function,
            max_context_chars=max_context_chars,
            max_file_content_chars=max_file_content_chars,
            max_item_chars=max_item_chars,
        )

    return _format_tool_agent_prompt(
        prompt_text,
        agentic_context or {},
        max_context_chars=max_context_chars,
        max_file_content_chars=max_file_content_chars,
        max_item_chars=max_item_chars,
    )


# ---------------------------------------------------------------------------
# Legacy / tool-agent rendering (preserves existing behaviour for the
# non-Promptfoo path)
# ---------------------------------------------------------------------------


def _format_tool_agent_prompt(
    prompt_text: str,
    agentic_context: dict[str, Any],
    *,
    max_context_chars: int,
    max_file_content_chars: int,
    max_item_chars: int,
) -> str:
    """Render the full session context and a generic continuation footer.

    This is the legacy agentic prompt shape — it's preserved intact for
    callers that want the raw OpenCode workflow dumped to the model.  It
    is NOT suitable for the current Promptfoo path because it includes
    tool outputs / post-edit state / multi-step narration that a
    text-only model cannot fairly act on.
    """
    if not agentic_context:
        return prompt_text

    sections: list[str] = []
    budget = max_context_chars

    file_reads = agentic_context.get("file_reads") or []
    if file_reads:
        parts = ["## Files read during session\n"]
        for fr in file_reads:
            path = fr.get("path", "unknown")
            content = _truncate(fr.get("content", ""), max_file_content_chars)
            parts.append(f"--- {path} ---\n{content}")
        budget = _append_section(sections, "\n\n".join(parts), budget)

    file_edits = agentic_context.get("file_edits") or []
    if file_edits and budget > 0:
        parts = ["## Files modified during session\n"]
        for fe in file_edits:
            path = fe.get("path", "unknown")
            content = fe.get("content", "")
            if content:
                excerpt = _truncate(content, max_file_content_chars)
                parts.append(f"--- {path} ---\n{excerpt}")
            else:
                parts.append(f"- {path}")
        budget = _append_section(sections, "\n\n".join(parts), budget)

    tool_outputs = agentic_context.get("tool_outputs") or []
    if tool_outputs and budget > 0:
        parts = ["## Tool output from session\n"]
        for to in tool_outputs:
            parts.append(f"- {_truncate(to, max_item_chars)}")
        budget = _append_section(sections, "\n".join(parts), budget)

    reasoning = agentic_context.get("reasoning") or []
    if reasoning and budget > 0:
        parts = ["## Recent assistant reasoning\n"]
        for r in reasoning:
            parts.append(_truncate(r, max_item_chars))
        budget = _append_section(sections, "\n\n".join(parts), budget)

    prior_assistant = agentic_context.get("prior_assistant") or []
    if prior_assistant and budget > 0:
        parts = ["## Recent assistant context\n"]
        for pa in prior_assistant:
            parts.append(_truncate(pa, max_item_chars))
        budget = _append_section(sections, "\n\n".join(parts), budget)

    errors = agentic_context.get("errors") or []
    if errors and budget > 0:
        parts = ["## Errors encountered\n"]
        for err in errors:
            parts.append(f"- {_truncate(err, max_item_chars)}")
        budget = _append_section(sections, "\n".join(parts), budget)

    if not sections:
        logger.debug("event=agentic_format_fallback reason=no_sections_rendered")
        return prompt_text

    context_block = "\n\n".join(sections)
    task_block = (
        "## Task\n\n"
        "Continue from the recorded state above for the original request:\n\n"
        f"> {prompt_text}\n\n"
        "Produce the concrete next result directly (code, fix, or patch). "
        "Do not narrate intent, do not say \"I'll\", do not restart from "
        "scratch."
    )
    return (
        f"## Original user request\n\n{prompt_text}"
        f"\n\n{context_block}"
        f"\n\n{task_block}"
    )


# ---------------------------------------------------------------------------
# Text-only rendering (the Promptfoo path)
# ---------------------------------------------------------------------------


_FAILURE_SIGNAL_MARKERS: tuple[str, ...] = (
    "error",
    "Error",
    "ERROR",
    "Traceback",
    "exception",
    "Exception",
    "failed",
    "FAILED",
    "Failed",
    "AssertionError",
    "TypeError",
    "NameError",
    "SyntaxError",
    "ValueError",
    "stderr",
)


def _failure_signals_from_tool_outputs(
    tool_outputs: list[str], *, max_signals: int
) -> list[str]:
    """Pick the tool_outputs most likely to be the minimal failure signal.

    A *failure signal* is an error traceback, a test-failure line, or an
    assertion diff.  For a text-only FIX_BUG replay we want exactly
    those — CLI demo output ("Added task 3", "No tasks.") is leakage.

    Matches ``_FAILURE_SIGNAL_MARKERS`` and preserves arrival order so
    the earliest recorded failure wins.
    """
    if max_signals <= 0:
        return []
    picked: list[str] = []
    for item in tool_outputs:
        if not isinstance(item, str) or not item:
            continue
        if any(marker in item for marker in _FAILURE_SIGNAL_MARKERS):
            picked.append(item)
            if len(picked) >= max_signals:
                break
    return picked


def _select_text_only_context(
    artifact: str,
    agentic_context: dict[str, Any],
) -> dict[str, list[Any]]:
    """Pick exactly the context sections a text-only replay should see.

    The returned dict may contain any of ``file_reads``, ``file_edits``,
    ``errors``, ``failure_signals``.  Anything not returned is dropped
    on purpose — either because it would leak the agent's own solution
    into the prompt, or because it only makes sense when the replay
    target has live tools.

    Per-artifact policy (text-only target):

    * ``CREATE_CODE`` — DROP every file section's *content* (the agent's
      own edits ARE the solution; the read-back is typically the
      post-edit file too).  We DO keep the edited file *paths* under a
      ``required_paths`` key so the downstream Task block can surface
      "Return the contents of exactly these files" — this is the
      missing constraint that made Qwen produce one-file answers to
      two-file tasks before.  No tool output or reasoning is included;
      the original prompt + the required-paths list is fair context.
    * ``MODIFY_CODE`` — keep ``file_reads`` (pre-modification state).
      Fall back to ``file_edits`` only if no reads survived.  Drop
      tool outputs and reasoning: for introduce-a-bug turns those are
      the demonstration of the already-introduced bug.
    * ``FIX_BUG`` — keep ``file_reads`` (buggy starting state), plus up
      to one ``errors`` entry AND up to one failure-signal tool output
      (pytest traceback / assertion mismatch) as the minimal failure
      signal.  CLI demo outputs are excluded.
    * ``DIAGNOSE_ONLY`` — same as FIX_BUG but with up to two entries
      for each signal stream.
    * ``CODE_PLUS_EXPECTED_OUTPUT`` — same as FIX_BUG.
    """
    reads = agentic_context.get("file_reads") or []
    edits = agentic_context.get("file_edits") or []
    errors = agentic_context.get("errors") or []
    tool_outputs = agentic_context.get("tool_outputs") or []

    if artifact == ARTIFACT_CREATE_CODE:
        paths: list[str] = []
        for entry in edits:
            p = entry.get("path") if isinstance(entry, dict) else None
            if isinstance(p, str) and p and p not in paths:
                paths.append(p)
        for entry in reads:
            p = entry.get("path") if isinstance(entry, dict) else None
            if isinstance(p, str) and p and p not in paths:
                paths.append(p)
        if paths:
            return {"required_paths": paths}
        return {}

    if artifact == ARTIFACT_MODIFY_CODE:
        if reads:
            return {"file_reads": list(reads)}
        if edits:
            return {"file_edits": list(edits)}
        return {}

    if artifact == ARTIFACT_FIX_BUG:
        out: dict[str, list[Any]] = {}
        if reads:
            out["file_reads"] = list(reads)
        elif edits:
            out["file_edits"] = list(edits)
        if errors:
            out["errors"] = list(errors[:1])
        signals = _failure_signals_from_tool_outputs(
            tool_outputs, max_signals=1
        )
        if signals:
            out["failure_signals"] = signals
        return out

    if artifact == ARTIFACT_DIAGNOSE_ONLY:
        out = {}
        if reads:
            out["file_reads"] = list(reads)
        elif edits:
            out["file_edits"] = list(edits)
        if errors:
            out["errors"] = list(errors[:2])
        signals = _failure_signals_from_tool_outputs(
            tool_outputs, max_signals=2
        )
        if signals:
            out["failure_signals"] = signals
        return out

    if artifact == ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT:
        out = {}
        if reads:
            out["file_reads"] = list(reads)
        elif edits:
            out["file_edits"] = list(edits)
        if errors:
            out["errors"] = list(errors[:1])
        signals = _failure_signals_from_tool_outputs(
            tool_outputs, max_signals=1
        )
        if signals:
            out["failure_signals"] = signals
        return out

    return {}


def _render_file_section(
    header: str,
    entries: list[dict[str, Any]],
    *,
    max_file_content_chars: int,
) -> str:
    parts = [f"{header}\n"]
    for entry in entries:
        path = entry.get("path", "unknown")
        content = entry.get("content", "")
        if content:
            parts.append(
                f"--- {path} ---\n{_truncate(content, max_file_content_chars)}"
            )
        else:
            parts.append(f"- {path}")
    return "\n\n".join(parts)


def _render_function_only_section(
    header: str,
    entries: list[dict[str, Any]],
    target_function: str,
) -> str:
    """Render starting-code as ONLY the target function's source.

    Used for ``function_only`` output-mode prompts: the model does not
    need to see the whole file, and surrounding unrelated code made
    Qwen-class models produce noisy diffs.  Each entry that contains
    the target function contributes just that function, preceded by a
    short note naming the file.  Falls back to the full file body
    when the function cannot be extracted so the prompt is never
    silently emptied.
    """
    from tap.rubric_builders import extract_function_source

    parts = [f"{header}\n"]
    emitted = False
    for entry in entries:
        path = entry.get("path", "unknown")
        content = entry.get("content", "")
        if not isinstance(content, str) or not content:
            continue
        source = extract_function_source(content, target_function)
        if source is None:
            continue
        parts.append(
            f"The target function `{target_function}` lives in "
            f"`{path}`:\n\n{source.rstrip()}"
        )
        emitted = True
    if emitted:
        return "\n\n".join(parts)
    # Fallback: render the entries normally so we never ship a blank
    # starting-code section just because extraction failed.
    return _render_file_section(
        header, entries, max_file_content_chars=DEFAULT_MAX_FILE_CONTENT_CHARS
    )


# Shared no-narration clause appended to every contract so Qwen-class
# coder models don't open the response with "I'll start by ..." prose.
_NO_NARRATION_CLAUSE = (
    "Do not narrate what you are about to do.\n"
    "Do not say \"I'll\" or describe steps.\n"
    "Do not ask clarifying questions.\n"
    "Do not restart from scratch."
)


def _find_target_function_file(
    agentic_context: dict[str, Any] | None,
    target_function: str,
) -> str | None:
    """Return the single path in ``agentic_context`` whose source
    defines ``target_function``, or ``None`` if nothing matches.

    Production files are preferred over test files so that a
    reliably-resolved target defined in the production module wins
    even when the agent happened to read ``tests/test_foo.py``
    first.  This is the same preference policy
    :func:`tap.rubric_builders.detect_primary_buggy_file` applies,
    and it keeps the function-only contract from naming a test
    module as the "target function file" on the rare occasion a
    test helper happens to share the target's name.

    Falls back to AST extraction via
    :func:`tap.rubric_builders.extract_function_source` — the same
    helper the function-only rendering already uses — so a file's
    treatment here is consistent with how the starting-code
    section selects it.
    """
    if not agentic_context or not target_function:
        return None
    from tap.rubric_builders import extract_function_source
    from tap.artifact_selection import is_test_file

    candidates: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for key in ("file_reads", "file_edits"):
        for entry in agentic_context.get(key) or []:
            if not isinstance(entry, dict):
                continue
            path = entry.get("path")
            content = entry.get("content")
            if (
                not isinstance(path, str)
                or not path
                or path in seen
                or not isinstance(content, str)
            ):
                continue
            seen.add(path)
            if extract_function_source(content, target_function) is not None:
                candidates.append((path, is_test_file(path)))

    for path, is_test in candidates:
        if not is_test:
            return path
    if candidates:
        return candidates[0][0]
    return None


def _function_only_contract(
    artifact: str,
    target_function: str | None,
    selected_paths: list[str],
) -> str:
    """Contract for a ``function_only`` output mode.

    Emitted when the caller resolved the fix-bug / modify-code artifact
    to a localized function repair: the model returns the full source
    of the corrected function and nothing else.  This is the shape of
    the manually-authored ``fix-only-function.yml`` eval that graded
    correctly.
    """
    func_clause = f"`{target_function}`" if target_function else "the target function"
    where = ""
    if selected_paths:
        where = (
            f"\n\nThe function lives in: "
            + ", ".join(f"`{p}`" for p in selected_paths)
        )

    if artifact == ARTIFACT_FIX_BUG:
        action_clause = (
            f"Return ONLY the complete, corrected {func_clause} function."
        )
    else:
        action_clause = (
            f"Return ONLY the complete {func_clause} function with the "
            "requested modification applied."
        )

    return (
        f"{action_clause}{where}\n\n"
        "Do not return a unified diff.\n"
        "Do not return the full file.\n"
        "Do not include explanations.\n"
        "Do not include Markdown prose around the function.\n"
        "Do not include Markdown fences (```) around the function.\n"
        "Do not rewrite unrelated functions.\n"
        f"{_NO_NARRATION_CLAUSE}"
    )


def _output_contract_for_artifact(
    artifact: str,
    selected_paths: list[str],
    *,
    output_mode: str | None = None,
    target_function: str | None = None,
) -> str:
    """Return the strict, top-of-prompt "Return ONLY …" contract block.

    This block is what the model sees FIRST in every text-only replay
    prompt.  Anchoring on the contract — not on the original request or
    the recorded session context — is what stopped Qwen-class models
    from producing prose or mixed responses.

    Every contract:

    * opens with an imperative "Return ONLY …" line,
    * enumerates explicit "Do not …" constraints that match the rubric's
      hard FAIL conditions,
    * ends with the shared no-narration clause.

    The contract is format-only; the original user request and any
    starting code live in sections that follow it in the final prompt.
    """
    # Function-only mode short-circuits the diff contracts for
    # localized fix-bug / modify-code repair tasks.
    if (
        output_mode == "function_only"
        and artifact in {ARTIFACT_FIX_BUG, ARTIFACT_MODIFY_CODE}
    ):
        return _function_only_contract(artifact, target_function, selected_paths)

    path_list_backticked = ", ".join(f"`{p}`" for p in selected_paths)
    target_clause = (
        f"against {path_list_backticked}"
        if path_list_backticked
        else "against the provided file(s)"
    )

    if artifact == ARTIFACT_CREATE_CODE:
        if selected_paths:
            files_block = (
                "Return ONLY the complete contents of ALL of the "
                "following files (every one is required):\n\n"
                + "\n".join(f"* {p}" for p in selected_paths)
            )
        else:
            files_block = (
                "Return ONLY the complete contents of the file(s) the "
                "task requires."
            )
        return (
            f"{files_block}\n\n"
            "Use this per-file format (one block per file, separated "
            "by a blank line):\n\n"
            "    --- <relative/path/to/file> ---\n"
            "    <complete file contents>\n\n"
            "Do not include explanations.\n"
            "Do not include Markdown prose around the file blocks.\n"
            "Do not emit any file that is not in the list above.\n"
            f"{_NO_NARRATION_CLAUSE}"
        )

    if artifact == ARTIFACT_MODIFY_CODE:
        return (
            f"Return ONLY a unified diff {target_clause} with standard "
            "`--- / +++ / @@` headers, containing the minimal change.\n\n"
            "Do not include explanations.\n"
            "Do not include expected CLI output.\n"
            "Do not include a CLI transcript.\n"
            "Do not include prose.\n"
            "Do not return the complete file.\n"
            f"{_NO_NARRATION_CLAUSE}"
        )

    if artifact == ARTIFACT_FIX_BUG:
        return (
            f"Return ONLY a unified diff {target_clause} with standard "
            "`--- / +++ / @@` headers that minimally fixes the bug.\n\n"
            "Do not include explanations.\n"
            "Do not include prose around the diff.\n"
            "Do not return the complete file.\n"
            "Do not rewrite unrelated functions.\n"
            "Include a minimal related test change only if strictly needed.\n"
            f"{_NO_NARRATION_CLAUSE}"
        )

    if artifact == ARTIFACT_DIAGNOSE_ONLY:
        return (
            "Return exactly two parts, in this order:\n\n"
            "1. A 2-6 sentence diagnosis identifying the root cause.\n"
            "2. A single fenced code block containing the minimal "
            "corrected snippet (diff or rewritten function body).\n\n"
            "Do not include additional sections.\n"
            f"{_NO_NARRATION_CLAUSE}"
        )

    if artifact == ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT:
        # Retained for back-compat callers that pass this artifact in
        # explicitly.  The classifier no longer routes here — text-only
        # "introduce a bug and show the behaviour" turns are just
        # MODIFY_CODE — but the legacy contract still enforces a
        # diff-only response with explicit anti-leakage clauses.
        return (
            f"Return ONLY a unified diff {target_clause} with standard "
            "`--- / +++ / @@` headers, containing the minimal change "
            "that introduces the requested behaviour.\n\n"
            "Do not include explanations.\n"
            "Do not include CLI transcripts.\n"
            "Do not claim to have executed anything.\n"
            "Do not include an `Expected output:` block.\n"
            "Do not return the complete file.\n"
            f"{_NO_NARRATION_CLAUSE}"
        )

    return (
        "Return ONLY the concrete deliverable (code, unified diff, or "
        "short answer).\n\n"
        "Do not include explanations.\n"
        f"{_NO_NARRATION_CLAUSE}"
    )


def _first_n_nonblank_lines(text: str, n: int) -> list[str]:
    """Return the first *n* non-blank lines of *text* (stripped)."""
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        out.append(stripped)
        if len(out) >= n:
            break
    return out


def _format_text_only_prompt(
    prompt_text: str,
    agentic_context: dict[str, Any],
    *,
    artifact: str | None,
    output_mode: str | None = None,
    target_function: str | None = None,
    max_context_chars: int,
    max_file_content_chars: int,
    max_item_chars: int,
) -> str:
    """Render a text-only replay prompt for a single turn.

    Section order is contract-first:

    1. The strict "Return ONLY …" output contract — the FIRST thing the
       model sees.  Anchoring on this instead of on the original user
       request is what stopped Qwen-class models from producing prose
       or mixed responses.
    2. ``## Original user request`` — the raw user prompt, quoted.
    3. ``## Starting code`` — pre-modification / buggy file content.
    4. ``## Failure signal`` — minimal traceback / assertion output
       (FIX_BUG / DIAGNOSE_ONLY only).

    When no agentic context is available the raw prompt is returned
    unchanged, matching the legacy ``tool_agent`` passthrough behaviour.
    """
    if not agentic_context:
        return prompt_text

    resolved_artifact = artifact or classify_replay_artifact(
        prompt_text, agentic_context
    )

    selected = _select_text_only_context(resolved_artifact, agentic_context)

    file_reads = selected.get("file_reads") or []
    file_edits = selected.get("file_edits") or []

    selected_paths: list[str] = []
    for entry in file_reads + file_edits:
        p = entry.get("path") if isinstance(entry, dict) else None
        if isinstance(p, str) and p and p not in selected_paths:
            selected_paths.append(p)
    for p in selected.get("required_paths") or []:
        if isinstance(p, str) and p and p not in selected_paths:
            selected_paths.append(p)

    # Auto-infer the target function for the function_only contract
    # when the caller did not supply one.  Uses the same multi-strategy
    # detector (:func:`tap.rubric_builders.detect_target_function`) as
    # the promptfoo wiring so prompt and metadata always agree on the
    # resolved target.
    resolved_target_function = target_function
    if output_mode == "function_only" and resolved_target_function is None:
        from tap.rubric_builders import detect_target_function
        for section_name in ("file_reads", "file_edits"):
            for entry in agentic_context.get(section_name) or []:
                if not isinstance(entry, dict):
                    continue
                content = entry.get("content")
                if not isinstance(content, str):
                    continue
                picked, _ = detect_target_function(
                    prompt_text, content, artifact=resolved_artifact
                )
                if picked is not None:
                    resolved_target_function = picked
                    break
            if resolved_target_function is not None:
                break

    # For function_only prompts, narrow the contract's file list to
    # the SINGLE file that actually defines the target function.
    # Otherwise the "The function lives in:" line lists every file
    # that happened to be in the agentic context — test files,
    # dispatcher files, sibling modules — which falsely implies the
    # function spans multiple files.  Tests and dispatchers still
    # ride along in the rendered ``## Starting code`` section below
    # (and in the per-turn metadata) so the rubric can reference
    # them; they just don't leak into the contract's file line.
    contract_paths = selected_paths
    if (
        output_mode == "function_only"
        and resolved_target_function is not None
        and resolved_artifact in {ARTIFACT_FIX_BUG, ARTIFACT_MODIFY_CODE}
    ):
        target_file = _find_target_function_file(
            agentic_context, resolved_target_function
        )
        if target_file is not None:
            contract_paths = [target_file]

    contract_body = _output_contract_for_artifact(
        resolved_artifact,
        contract_paths,
        output_mode=output_mode,
        target_function=resolved_target_function,
    )

    sections: list[str] = [
        f"## Required output format\n\n{contract_body}",
    ]

    # Intentional-regression reframing: traces like "Introduce a bug
    # in the `<command>` so that it prints nothing even when records
    # exist" are the hardest cases for same-model replay — the model
    # routinely hedges or partially complies with sabotage framing.
    # For these, insert a deterministic ``## Required transformation``
    # block BEFORE the original request so the model sees the
    # end-state framing first.  The original request is still emitted
    # verbatim below as ``## Original user request`` for provenance.
    regression_intent = None
    if (
        resolved_artifact == ARTIFACT_MODIFY_CODE
        and resolved_target_function
    ):
        from tap.intentional_regression import (
            detect_intentional_regression,
            format_required_transformation_block,
        )
        regression_intent = detect_intentional_regression(prompt_text)
        if regression_intent is not None:
            sections.append(
                format_required_transformation_block(
                    target_function=resolved_target_function,
                    intent=regression_intent,
                )
            )

    sections.append(f"## Original user request\n\n{prompt_text}")
    budget = max_context_chars

    narrow_to_function = (
        output_mode == "function_only"
        and resolved_target_function is not None
        and resolved_artifact in {ARTIFACT_FIX_BUG, ARTIFACT_MODIFY_CODE}
    )

    # modify_code-only: inject a constraints section (schema anchor +
    # allowed/disallowed changes + required transformation framing)
    # between the user request and the starting code.  Prevents schema
    # drift like ``t.completed`` when the function actually uses
    # ``t["done"]``.  fix_bug and create_code are intentionally skipped
    # so their stable eval behavior is preserved.
    if resolved_artifact == ARTIFACT_MODIFY_CODE and resolved_target_function:
        from tap.schema_anchor import (
            extract_schema_hints,
            format_modify_code_constraints_section,
        )
        target_source: str | None = None
        for section_name in ("file_reads", "file_edits"):
            for entry in agentic_context.get(section_name) or []:
                if not isinstance(entry, dict):
                    continue
                content = entry.get("content")
                if not isinstance(content, str):
                    continue
                if f"def {resolved_target_function}" in content:
                    target_source = content
                    break
            if target_source is not None:
                break
        hints = extract_schema_hints(
            target_source or "", resolved_target_function
        )
        constraints = format_modify_code_constraints_section(
            target_function=resolved_target_function,
            hints=hints,
        )
        sections.append(constraints)

    if file_reads:
        header = (
            "## Starting code (buggy state)"
            if resolved_artifact
            in {ARTIFACT_FIX_BUG, ARTIFACT_DIAGNOSE_ONLY}
            else "## Starting code"
        )
        rendered_reads = (
            _render_function_only_section(
                header, file_reads, resolved_target_function or ""
            )
            if narrow_to_function
            else _render_file_section(
                header, file_reads, max_file_content_chars=max_file_content_chars
            )
        )
        budget = _append_section(sections, rendered_reads, budget)

    if file_edits and budget > 0:
        header = (
            "## Starting code (from recorded edit region)"
            if resolved_artifact != ARTIFACT_CREATE_CODE
            else "## Files modified during session"
        )
        rendered_edits = (
            _render_function_only_section(
                header, file_edits, resolved_target_function or ""
            )
            if narrow_to_function
            else _render_file_section(
                header, file_edits, max_file_content_chars=max_file_content_chars
            )
        )
        budget = _append_section(sections, rendered_edits, budget)

    errors = selected.get("errors") or []
    signals = selected.get("failure_signals") or []
    if (errors or signals) and budget > 0:
        parts = ["## Failure signal\n"]
        for err in errors:
            parts.append(f"- {_truncate(err, max_item_chars)}")
        for sig in signals:
            parts.append(f"- {_truncate(sig, max_item_chars)}")
        budget = _append_section(sections, "\n".join(parts), budget)

    rendered = "\n\n".join(sections)

    # Observable proof-point that the contract is the first thing the
    # model sees.  Emits the first 3 non-blank lines of the final
    # rendered prompt so a log reader can verify the contract lands at
    # the top without re-running the classifier or re-rendering the
    # prompt.  Callers (promptfoo) log the rubric separately.
    head = _first_n_nonblank_lines(rendered, 3)
    logger.info(
        "event=text_only_replay_classified artifact=%s first_lines=%r",
        resolved_artifact,
        head,
    )

    return rendered


def summarize_agentic_context(
    agentic_context: dict[str, Any],
    *,
    max_line_chars: int = 120,
) -> list[str]:
    """Render a compact per-category summary suitable for a preview block.

    Each returned string is one line starting with a section label, e.g.::

        Files: src/main.py, tests/test_main.py
        Tool output: Tool call: bash(pytest) | Tool output (bash): 3 passed...
        Errors: SyntaxError: unexpected EOF
        Recent context: Reading the code first
    """
    if not agentic_context:
        return []

    lines: list[str] = []

    reads = agentic_context.get("file_reads") or []
    edits = agentic_context.get("file_edits") or []
    file_paths: list[str] = []
    for entry in reads:
        p = entry.get("path")
        if isinstance(p, str) and p not in file_paths:
            file_paths.append(p)
    for entry in edits:
        p = entry.get("path")
        if isinstance(p, str) and p not in file_paths:
            file_paths.append(p)
    if file_paths:
        joined = ", ".join(file_paths[:4])
        if len(file_paths) > 4:
            joined += f" (+{len(file_paths) - 4} more)"
        lines.append(_truncate(f"Files: {joined}", max_line_chars))

    tools = agentic_context.get("tool_outputs") or []
    if tools:
        joined = " | ".join(t.splitlines()[0] for t in tools[:3] if t)
        if len(tools) > 3:
            joined += f" (+{len(tools) - 3} more)"
        lines.append(_truncate(f"Tool output: {joined}", max_line_chars))

    errors = agentic_context.get("errors") or []
    if errors:
        joined = " | ".join(e.splitlines()[0] for e in errors[:2] if e)
        lines.append(_truncate(f"Errors: {joined}", max_line_chars))

    reasoning = agentic_context.get("reasoning") or []
    prior = agentic_context.get("prior_assistant") or []
    context_snippet: str | None = None
    if reasoning:
        context_snippet = reasoning[-1].splitlines()[0] if reasoning[-1] else None
    elif prior:
        context_snippet = prior[-1].splitlines()[0] if prior[-1] else None
    if context_snippet:
        lines.append(_truncate(f"Recent context: {context_snippet}", max_line_chars))

    return lines


AGENTIC_PREFIX = (
    "You are continuing an in-progress coding session from a recorded "
    "workspace state.\n\n"
    "Use the provided files, tool outputs, and recent reasoning as the "
    "current state of the session.\n\n"
    "Do not restart the task from scratch.\n"
    "Do not describe what you plan to do.\n"
    "Do not say \"I'll\" or narrate intentions.\n"
    "Produce the concrete next result directly.\n\n"
    "If the task implies code changes, provide the code change directly.\n"
    "If the task implies a fix, provide the fix directly.\n"
    "If tests are mentioned, incorporate that into the solution rather than "
    "restating the plan.\n\n"
)
