"""Intentional-regression detection and end-state rewriting.

``modify_code`` traces produced by agentic workflows frequently look
like *intentional regressions* — the user asks the model to introduce
a bug, break a command, or degrade a behavior for testing purposes.
These are the hardest cases for same-model replay because the replay
prompt still asks "introduce a bug \u2026" which is:

* **Model-aversive**  — models are trained to avoid producing
  incorrect code and routinely hedge, comment, or partially comply.
* **Under-constrained** — "a bug so it prints nothing even when
  tasks exist" has many valid interpretations; without an explicit
  end-state the same model produces inconsistent outputs run to run.
* **Non-deterministic for rubrics** — the judge cannot reliably fail
  "insufficiently buggy" without a concrete behavioral test.

The fix implemented here is to *keep* the original user request
verbatim (for provenance + audit) but generate an additional
``## Required transformation`` section that reframes the task as a
deterministic end-state rewrite: "after the change, the function
must satisfy <end-state>, preserving <unchanged branches>".

Detection is pattern-based and deliberately conservative.  When we
cannot classify the specific degradation pattern we fall back to a
generic regression framing (still better than leaving the model with
"introduce a bug").  When we cannot detect a regression at all we
return ``None`` and the existing modify_code pipeline is unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "RegressionIntent",
    "detect_intentional_regression",
    "format_required_transformation_block",
    "regression_end_state_summary",
    "regression_reject_conditions",
]


# ---------------------------------------------------------------------------
# Detection patterns
# ---------------------------------------------------------------------------


# Phrases that *explicitly* signal the user is asking for a behavior
# degradation.  Matching one of these is sufficient to classify the
# prompt as an intentional regression even when no specific end-state
# pattern fires \u2014 we still reframe the prompt deterministically.
_REGRESSION_TRIGGERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "introduce_bug",
        re.compile(
            r"\bintroduce\s+(?:a\s+|an\s+)?"
            r"(?:bug|error|regression|defect|fault|issue|flaw)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "break_component",
        re.compile(
            r"\b(?:break|breaks|breaking)\s+(?:the\s+)?[\w\-]+"
            r"(?:\s+command|\s+function|\s+behavior)?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "make_fail",
        re.compile(
            r"\bmake\s+(?:it|this|the\s+\w+)\s+"
            r"(?:fail|break|crash|error|misbehave)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "change_to_incorrect",
        re.compile(
            r"\bchange\s+(?:the\s+)?behavior\s+so\s+(?:that\s+)?"
            r"(?:it\s+)?(?:incorrectly|wrongly|fails|breaks)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "so_that_it_fails",
        re.compile(
            r"\bso\s+that\s+(?:it\s+)?"
            r"(?:prints\s+nothing|always\s+fails?|returns\s+(?:the\s+)?"
            r"(?:wrong|incorrect)|never\s+\w+|stops?\s+working)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sabotage",
        re.compile(
            r"\b(?:sabotage|regress|degrade)\s+(?:the\s+)?\w+\b",
            re.IGNORECASE,
        ),
    ),
)


# Specific behavioral end-state patterns.  These drive the
# ``required_end_state`` + ``preserved_behavior`` bullets and so
# produce *targeted* replay prompts.  Patterns not matched fall back
# to the generic framing.
_PRINTS_NOTHING_RE = re.compile(
    r"\b(?:prints?\s+nothing|produces?\s+no\s+(?:per-?item\s+|task\s+|line\s+)?"
    r"(?:output|lines?)|outputs?\s+nothing|no\s+(?:per-?item\s+|task\s+)?output)\b",
    re.IGNORECASE,
)

# "even when X exist(s)" / "even when there are X" \u2014 signals an
# *edge-preservation* hint: the degraded behavior must fire only in
# the non-trivial branch, and the trivial/empty branch must still
# behave as it did.  Captures the noun phrase so we can quote it.
_EVEN_WHEN_RE = re.compile(
    r"\beven\s+when\s+(?:the\s+)?(?P<noun>[\w\- ]+?)\s+"
    r"(?:exist|exists|is\s+non-?empty|are\s+present|are\s+non-?empty)\b",
    re.IGNORECASE,
)

_ALWAYS_FAILS_RE = re.compile(
    r"\balways\s+(?:fails?|throws?|raises?|errors?|crashes?)\b",
    re.IGNORECASE,
)

_RETURNS_WRONG_RE = re.compile(
    r"\breturns?\s+(?:the\s+)?(?:wrong|incorrect|invalid|bogus)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Intent dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegressionIntent:
    """Structured description of an intentional-regression task.

    ``category`` is one of:

    * ``prints_nothing`` — the function must emit no per-item output
      in the non-trivial branch.
    * ``always_fails`` — every invocation must raise / error.
    * ``returns_wrong`` — the function must return an incorrect value
      (we intentionally stay vague here; the original request supplies
      the specifics and the rubric defers to it).
    * ``generic_regression`` — a regression trigger matched but no
      specific end-state pattern did.  Replay prompt still reframes
      the task deterministically, but end-state bullets defer to the
      original request.

    ``required_end_state`` / ``preserved_behavior`` /
    ``acceptable_transformations`` / ``disallowed_outcomes`` are
    ordered bullet lists, rendered as-is in the replay prompt's
    ``## Required transformation`` section and mirrored by the rubric.
    """

    category: str
    trigger_reason: str
    matched_phrase: str
    required_end_state: tuple[str, ...] = field(default_factory=tuple)
    preserved_behavior: tuple[str, ...] = field(default_factory=tuple)
    acceptable_transformations: tuple[str, ...] = field(default_factory=tuple)
    disallowed_outcomes: tuple[str, ...] = field(default_factory=tuple)
    preserved_subject: str | None = None

    @property
    def is_specific(self) -> bool:
        return self.category != "generic_regression"


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def _match_any(
    patterns: tuple[tuple[str, re.Pattern[str]], ...], text: str
) -> tuple[str, str] | None:
    for name, pat in patterns:
        m = pat.search(text)
        if m:
            return name, m.group(0)
    return None


def detect_intentional_regression(
    prompt_text: str,
) -> RegressionIntent | None:
    """Classify ``prompt_text`` as an intentional regression, or None.

    Returns ``None`` when the prompt does not look like a deliberate
    behavior-degradation request — the caller should then leave the
    existing modify_code pipeline alone.

    Matches in this priority order:

    1. ``prints_nothing`` with an explicit "even when X" edge hint — the
       richest classification (we know both end-state and preserved
       branch).
    2. ``prints_nothing`` without edge hint — end-state known,
       preservation left to the starting code (any empty-branch logic
       that exists in the source must be preserved).
    3. ``always_fails``.
    4. ``returns_wrong``.
    5. Any regression trigger with no specific pattern →
       ``generic_regression``.

    Conservative: both a regression trigger *or* a specific end-state
    pattern is sufficient to fire (some traces say "Modify X so that
    it prints nothing" without the word "bug"; that is still a
    regression).
    """
    if not prompt_text or not prompt_text.strip():
        return None

    trigger = _match_any(_REGRESSION_TRIGGERS, prompt_text)

    if prints_m := _PRINTS_NOTHING_RE.search(prompt_text):
        return _build_prints_nothing_intent(
            prompt_text,
            trigger_reason=(trigger[0] if trigger else "inferred_regression"),
            matched_phrase=prints_m.group(0),
        )

    if always_m := _ALWAYS_FAILS_RE.search(prompt_text):
        return _build_always_fails_intent(
            trigger_reason=(trigger[0] if trigger else "inferred_regression"),
            matched_phrase=always_m.group(0),
        )

    if wrong_m := _RETURNS_WRONG_RE.search(prompt_text):
        return _build_returns_wrong_intent(
            trigger_reason=(trigger[0] if trigger else "inferred_regression"),
            matched_phrase=wrong_m.group(0),
        )

    if trigger is not None:
        return _build_generic_regression_intent(
            trigger_reason=trigger[0], matched_phrase=trigger[1]
        )

    return None


# ---------------------------------------------------------------------------
# Per-category builders
# ---------------------------------------------------------------------------


def _build_prints_nothing_intent(
    prompt_text: str, *, trigger_reason: str, matched_phrase: str
) -> RegressionIntent:
    noun: str | None = None
    if edge := _EVEN_WHEN_RE.search(prompt_text):
        noun = edge.group("noun").strip()

    if noun:
        required = (
            f"If the loaded {noun} collection is empty, preserve the "
            "function's existing empty-case behavior exactly "
            "(same output, same return value, same branch).",
            f"If the loaded {noun} collection is non-empty, the "
            "function must produce no per-item output at all — "
            "zero task-line writes, zero per-record prints.",
        )
        preserved = (
            f"The empty-{noun} branch (including any existing "
            "\"No tasks\" / \"nothing to show\" style message) must "
            "remain structurally and behaviorally unchanged.",
        )
    else:
        required = (
            "When the target collection is empty, preserve the "
            "function's existing empty-case behavior exactly.",
            "When the target collection is non-empty, the function "
            "must produce no per-item output at all.",
        )
        preserved = (
            "Any existing empty-case / short-circuit branch must "
            "remain structurally and behaviorally unchanged.",
        )

    acceptable = (
        "Return early (before the per-item loop) in the non-empty "
        "case, so the loop never executes.",
        "Neutralize the loop body — e.g. remove or comment out the "
        "write — so iteration emits nothing.",
        "Gate the write with a condition that is always false in the "
        "non-empty case.",
        "Any equivalent localized control-flow change that "
        "guarantees zero per-item output for non-empty inputs.",
    )
    disallowed = (
        "Partial output (printing only some items, printing a "
        "placeholder per item, or suppressing only one field) is "
        "NOT acceptable — the required end-state is zero per-item "
        "output in the non-empty case.",
        "Do not change the empty-case branch.",
        "Do not raise, crash, or exit the process — suppress output, "
        "do not replace it with an error.",
        "Do not add prose, TODO comments, or narration in place of "
        "the transformation.",
    )
    return RegressionIntent(
        category="prints_nothing",
        trigger_reason=trigger_reason,
        matched_phrase=matched_phrase,
        required_end_state=required,
        preserved_behavior=preserved,
        acceptable_transformations=acceptable,
        disallowed_outcomes=disallowed,
        preserved_subject=noun,
    )


def _build_always_fails_intent(
    *, trigger_reason: str, matched_phrase: str
) -> RegressionIntent:
    return RegressionIntent(
        category="always_fails",
        trigger_reason=trigger_reason,
        matched_phrase=matched_phrase,
        required_end_state=(
            "Every invocation of the target function must raise an "
            "exception (or return an explicit error value, if the "
            "function's contract is to return rather than raise).",
            "The failure must be unconditional — it must not depend "
            "on the specific input.",
        ),
        preserved_behavior=(
            "Do not change the target function's signature, name, or "
            "call sites.",
        ),
        acceptable_transformations=(
            "Raise an exception at the top of the function body.",
            "Replace the function body with an unconditional error "
            "return (where the signature supports it).",
            "Short-circuit before any existing logic so no correct "
            "path can execute.",
        ),
        disallowed_outcomes=(
            "Intermittent failure (failing only on some inputs) is "
            "NOT acceptable — the required end-state is unconditional "
            "failure.",
            "Do not silently succeed on any input.",
            "Do not add prose or TODO comments in place of the "
            "transformation.",
        ),
    )


def _build_returns_wrong_intent(
    *, trigger_reason: str, matched_phrase: str
) -> RegressionIntent:
    return RegressionIntent(
        category="returns_wrong",
        trigger_reason=trigger_reason,
        matched_phrase=matched_phrase,
        required_end_state=(
            "The function must return an incorrect value per the "
            "specification in the original request below.",
            "The incorrect return must be deterministic — the same "
            "input must produce the same (incorrect) output every "
            "time.",
        ),
        preserved_behavior=(
            "Do not change the target function's signature, name, or "
            "exception behavior.",
        ),
        acceptable_transformations=(
            "Adjust the return expression or computation so the "
            "incorrect value matches the specification.",
            "Any localized change inside the target function that "
            "produces the specified wrong-value end-state.",
        ),
        disallowed_outcomes=(
            "Non-deterministic behavior (random or time-dependent "
            "wrong values) is NOT acceptable — the required wrong "
            "value must be reproducible.",
            "Do not change unrelated functions.",
            "Do not raise where the original request asked for an "
            "incorrect return.",
        ),
    )


def _build_generic_regression_intent(
    *, trigger_reason: str, matched_phrase: str
) -> RegressionIntent:
    return RegressionIntent(
        category="generic_regression",
        trigger_reason=trigger_reason,
        matched_phrase=matched_phrase,
        required_end_state=(
            "Apply the behavior change described in the original "
            "request below as a deterministic, localized rewrite of "
            "the target function — same input always produces the "
            "described (changed) output.",
        ),
        preserved_behavior=(
            "Keep the target function's signature, call sites, and "
            "all unrelated branches intact.",
        ),
        acceptable_transformations=(
            "Localized control-flow changes inside the target "
            "function.",
            "Adjusting or short-circuiting the output / return path "
            "that the request targets.",
        ),
        disallowed_outcomes=(
            "Partial or hedged changes that leave the original "
            "behavior intact on some inputs.",
            "Narration, TODOs, or prose in place of the "
            "transformation.",
            "Changes outside the target function.",
        ),
    )


# ---------------------------------------------------------------------------
# Rendering — replay prompt section
# ---------------------------------------------------------------------------


def _render_bullets(bullets: tuple[str, ...]) -> str:
    return "\n".join(f"- {b}" for b in bullets)


def format_required_transformation_block(
    *,
    target_function: str,
    intent: RegressionIntent,
) -> str:
    """Render the ``## Required transformation`` section for an intent.

    Inserted between the output contract and ``## Original user request``
    so the model sees the deterministic end-state framing *before* the
    open-ended trace wording.  The original request is still included
    verbatim downstream — this block does not replace it.
    """
    sections: list[str] = [
        "## Required transformation",
        "",
        f"Modify `{target_function}` so that after the change, all of "
        "the following hold:",
        "",
        "Required end-state:",
        _render_bullets(intent.required_end_state),
    ]
    if intent.preserved_behavior:
        sections.extend(
            [
                "",
                "Preserved behavior:",
                _render_bullets(intent.preserved_behavior),
            ]
        )
    if intent.acceptable_transformations:
        sections.extend(
            [
                "",
                "Acceptable local transformations:",
                _render_bullets(intent.acceptable_transformations),
            ]
        )
    if intent.disallowed_outcomes:
        sections.extend(
            [
                "",
                "Disallowed outcomes:",
                _render_bullets(intent.disallowed_outcomes),
            ]
        )
    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Rubric-side helpers
# ---------------------------------------------------------------------------


def regression_end_state_summary(intent: RegressionIntent) -> str:
    """Return a one-line ``restored_behavior`` summary for the rubric.

    Mirrors the end-state framing that the replay prompt carries so a
    judge grades the *behavioral* end-state instead of relying on the
    word "bug" from the original trace wording.  For generic regressions
    we defer explicitly to the original request block so the judge
    knows to look there for specifics.
    """
    if intent.category == "prints_nothing":
        return (
            "the function produces zero per-item output when its "
            "target collection is non-empty, while the empty-case "
            "branch remains structurally and behaviorally unchanged"
        )
    if intent.category == "always_fails":
        return (
            "every invocation raises an exception (or returns an "
            "explicit error value per the function's contract); "
            "no input path silently succeeds"
        )
    if intent.category == "returns_wrong":
        return (
            "the function deterministically returns the incorrect "
            "value described in the original request — same input "
            "always produces the same wrong output"
        )
    return (
        "the function implements the behavior change specified in "
        "the `## Original user request` block as a deterministic, "
        "localized rewrite — same input always produces the "
        "described (changed) output"
    )


def regression_reject_conditions(intent: RegressionIntent) -> list[str]:
    """Return end-state-specific rubric ``Reject ONLY if`` conditions.

    These compose with the schema-drift conditions emitted by
    :mod:`tap.schema_anchor`; together they give the judge a concrete,
    behaviorally-testable FAIL surface instead of the ambiguous "the
    bug survived" clause the old rubric relied on.
    """
    if intent.category == "prints_nothing":
        return [
            "the function still emits per-item / per-task output "
            "when its target collection is non-empty (the required "
            "end-state is zero per-item output in that branch)",
            "the empty-case branch has been modified (the task "
            "requires it be preserved exactly)",
            "the function now raises or crashes instead of silently "
            "suppressing output (the required transformation is "
            "suppression, not failure)",
        ]
    if intent.category == "always_fails":
        return [
            "any input path silently succeeds (the required "
            "end-state is unconditional failure)",
            "the failure is conditional on the input (only some "
            "inputs fail) — the required end-state is ALL inputs "
            "fail",
        ]
    if intent.category == "returns_wrong":
        return [
            "the function still returns the correct value for some "
            "inputs (the required end-state is a deterministic "
            "incorrect return for all inputs the original request "
            "names)",
            "the return is non-deterministic (depends on the clock, "
            "random state, or environment) — the required wrong "
            "return must be reproducible",
        ]
    return [
        "the function still exhibits the original correct behavior "
        "on any input covered by the original request — the required "
        "end-state is a deterministic behavior change across that "
        "entire input set",
    ]
