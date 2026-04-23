"""Promptfoo YAML generation."""

from __future__ import annotations

import logging
import re
from typing import Any

import yaml

from tap.file_context import format_prompt_with_context
from tap.replay import (
    AGENTIC_PREFIX,
    ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT,
    ARTIFACT_CREATE_CODE,
    ARTIFACT_DIAGNOSE_ONLY,
    ARTIFACT_FIX_BUG,
    ARTIFACT_MODIFY_CODE,
    ARTIFACT_TO_OUTPUT_FORMAT,
    REPLAY_TARGET_TEXT_ONLY,
    REPLAY_TARGET_TOOL_AGENT,
    classify_replay_artifact,
    format_agentic_prompt,
    output_format_prohibitions,
)
from tap.rubric_builders import (
    OUTPUT_MODE_AUTO,
    OUTPUT_MODE_FUNCTION_ONLY,
    OUTPUT_MODE_UNIFIED_DIFF,
    build_fix_bug_rubric,
    build_modify_code_rubric,
    detect_primary_buggy_file,
    detect_target_function,
    resolve_output_mode,
)
from tap.target_selection import (
    REASON_CROSS_FILE_COMMAND_DISPATCH,
    TargetSelection,
    adapter_for_path,
    default_adapter,
    select_replay_target,
)
from tap.artifact_selection import (
    ArtifactSelection,
    select_replay_artifact,
)
from tap.rubric_refiner import (
    DEFAULT_REFINEMENT_MODEL,
    RubricCache,
    refine_rubric,
)

logger = logging.getLogger(__name__)

# Common English / boilerplate tokens to avoid as "identifier" anchors.
_COMMON_IDENTIFIER_SKIP: frozenset[str] = frozenset(
    {
        "that",
        "this",
        "these",
        "those",
        "with",
        "from",
        "have",
        "been",
        "were",
        "will",
        "would",
        "could",
        "should",
        "what",
        "when",
        "where",
        "which",
        "while",
        "your",
        "they",
        "them",
        "their",
        "there",
        "here",
        "then",
        "than",
        "into",
        "over",
        "also",
        "only",
        "just",
        "like",
        "some",
        "such",
        "very",
        "make",
        "does",
        "done",
        "each",
        "both",
        "many",
        "most",
        "other",
        "another",
        "between",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "under",
        "again",
        "once",
        "function",
        "return",
        "class",
        "import",
        "export",
        "public",
        "static",
        "final",
        "void",
        "true",
        "false",
        "null",
        "undefined",
        "string",
        "number",
        "object",
        "array",
        "const",
        "let",
        "var",
        "self",
        "python",
        "javascript",
        "typescript",
    }
)

_MAX_ASSERTIONS = 4
_MIN_IDENTIFIER_LEN = 4
_MAX_IDENTIFIER_ASSERTIONS = 3
_LENGTH_THRESHOLD_ORIGINAL = 500
_LENGTH_ASSERTION_MIN_OUTPUT = 200
_OPEN_ENDED_MIN_OUTPUT = 200
_DEFAULT_JUDGE_MODEL = "gpt-5.4"
_DEFAULT_JUDGE_API_KEY_ENV_VAR = "OPENAI_API_KEY"

SINGLE_SHOT_PREFIX = (
    "You must provide a complete, self-contained answer to the task below. "
    "Do not ask for clarification. Do not describe what you will do. "
    "Produce the final result directly.\n\n"
)

_SNAKE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_CAMEL = re.compile(r"\b[a-z][a-z0-9]*(?:[A-Z][a-zA-Z0-9]*)+\b")
_PASCAL = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][a-zA-Z0-9]*)+\b")


class _PromptfooDumper(yaml.SafeDumper):
    """YAML dumper that uses literal block style for multiline strings."""


def _represent_str_for_promptfoo(dumper: yaml.SafeDumper, data: str) -> Any:
    if "\n" in data:
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")
    return dumper.represent_scalar("tag:yaml.org,2002:str", data)


_PromptfooDumper.add_representer(str, _represent_str_for_promptfoo)


def _collect_identifiers(text: str, max_count: int) -> list[str]:
    """Return distinct identifier-like tokens in first-occurrence order (weak heuristic)."""
    spans: list[tuple[int, int, str]] = []
    for pat in (_SNAKE, _CAMEL, _PASCAL):
        for m in pat.finditer(text):
            spans.append((m.start(), m.end(), m.group(0)))
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))

    out: list[str] = []
    seen_lower: set[str] = set()
    last_end = -1
    for start, end, word in spans:
        if start < last_end:
            continue
        if len(word) < _MIN_IDENTIFIER_LEN:
            continue
        lw = word.lower()
        if lw in _COMMON_IDENTIFIER_SKIP:
            continue
        if lw in seen_lower:
            continue
        seen_lower.add(lw)
        out.append(word)
        last_end = end
        if len(out) >= max_count:
            break
    return out


def generate_assertions(response_text: str) -> list[dict[str, str]]:
    """Build weak promptfoo assertions from an original assistant response (heuristic)."""
    if not isinstance(response_text, str):
        return []
    text = response_text.strip()
    if not text:
        return []

    assertions: list[dict[str, str]] = []
    has_fence = "```" in text
    wants_length = len(text) > _LENGTH_THRESHOLD_ORIGINAL

    reserved = (1 if has_fence else 0) + (1 if wants_length else 0)
    id_slots = min(_MAX_IDENTIFIER_ASSERTIONS, max(0, _MAX_ASSERTIONS - reserved))
    identifiers = _collect_identifiers(text, id_slots)

    if has_fence:
        assertions.append({"type": "contains", "value": "```"})
    for ident in identifiers:
        assertions.append({"type": "contains", "value": ident})
    if wants_length:
        assertions.append(
            {
                "type": "javascript",
                "value": f"output.length > {_LENGTH_ASSERTION_MIN_OUTPUT}",
            }
        )

    return assertions[:_MAX_ASSERTIONS]


def parse_provider(
    value: str,
    *,
    ollama_base_url: str | None = None,
) -> dict[str, Any] | str:
    """Parse a generation provider spec into a promptfoo provider entry.

    Supported forms:
    - ``ollama:MODEL`` (preferred for local Ollama)
    - ``ollama:MODEL=BASE_URL`` (optional Ollama URL override)
    - ``openai:MODEL`` (OpenAI-hosted model)
    - ``openai:MODEL=BASE_URL`` (OpenAI-compatible endpoint)
    - ``NAME=BASE_URL`` (legacy OpenAI-compatible local endpoint)
    """
    raw = value.strip()
    if not raw:
        raise ValueError("Invalid provider: value is empty.")

    provider_type, sep, remainder = raw.partition(":")
    if sep and provider_type.strip().lower() in {"ollama", "openai"}:
        normalized_type = provider_type.strip().lower()
        model_part, has_inline_base_url, inline_base_url = remainder.partition("=")
        model = model_part.strip()
        if not model:
            raise ValueError(
                f"Invalid provider {value!r}: missing model after '{normalized_type}:'."
            )
        base_url = inline_base_url.strip() if has_inline_base_url else None
        if has_inline_base_url and not base_url:
            raise ValueError(
                f"Invalid provider {value!r}: base URL after '=' is empty."
            )
        if normalized_type == "ollama":
            return build_ollama_provider(
                model,
                base_url=base_url if has_inline_base_url else ollama_base_url,
            )
        provider: dict[str, Any] = {"id": f"openai:chat:{model}"}
        if has_inline_base_url:
            provider["config"] = {"baseURL": base_url}
        return provider

    # Backward-compatible legacy mode: NAME=BASE_URL
    if "=" not in raw:
        raise ValueError(
            f"Invalid provider {value!r}: expected one of "
            "'ollama:MODEL', 'openai:MODEL', or legacy 'NAME=BASE_URL'."
        )
    name, _, rest = raw.partition("=")
    name = name.strip()
    url = rest.strip()
    if not name:
        raise ValueError(
            f"Invalid provider {value!r}: provider name before '=' is empty."
        )
    if not url:
        raise ValueError(
            f"Invalid provider {value!r}: base URL after '=' is empty."
        )
    if not url.startswith(("http://", "https://")):
        hint = ""
        if url.lower() in {"ollama", "ollama:"}:
            hint = f" Did you mean 'ollama:{name}'?"
        raise ValueError(
            f"Invalid provider {value!r}: base URL {url!r} does not look like "
            f"an HTTP(S) URL.{hint} Use 'ollama:MODEL' for local Ollama or "
            f"'NAME=http://...' for OpenAI-compatible endpoints."
        )
    return {
        "id": f"openai:chat:{name}",
        "config": {
            "baseURL": url,
            "apiKey": "sk-local",
        },
    }


def build_ollama_provider(
    model: str,
    *,
    base_url: str | None = None,
) -> dict[str, Any] | str:
    """Build a promptfoo Ollama provider entry."""
    raw_model = model.strip()
    if not raw_model:
        raise ValueError("Invalid Ollama model: model name is empty.")
    provider_id = f"ollama:chat:{raw_model}"
    if base_url is None:
        return provider_id
    raw_base_url = base_url.strip()
    if not raw_base_url:
        raise ValueError("Invalid Ollama base URL: value is empty.")
    return {"id": provider_id, "config": {"apiBaseUrl": raw_base_url}}


def build_judge_provider(
    *,
    provider: str,
    model: str = _DEFAULT_JUDGE_MODEL,
    api_key_env_var: str = _DEFAULT_JUDGE_API_KEY_ENV_VAR,
) -> str:
    """Build a Promptfoo judge-provider string for llm-rubric assertions.

    Returns the documented grader-override shape — a plain provider id
    string such as ``openai:chat:gpt-5.4`` — **not** a nested provider
    object.  This is what the Promptfoo docs show for ``provider:`` on
    an llm-rubric assertion, and it is what lets Promptfoo resolve the
    API key from the user's environment at runtime without us baking a
    ``${OPENAI_API_KEY}`` placeholder into the exported YAML.

    ``api_key_env_var`` is retained for API compatibility — callers may
    still pass it so that downstream logs / CLI messages can echo
    "export $VAR before running promptfoo", but the value is never
    written into the generated YAML.
    """
    normalized = provider.strip().lower()
    if normalized != "openai":
        raise ValueError(
            f"Unsupported judge provider {provider!r}; currently only 'openai' is supported."
        )
    judge_model = model.strip()
    if not judge_model:
        raise ValueError("Invalid judge model: value is empty.")
    env_var = api_key_env_var.strip() if api_key_env_var else ""
    if api_key_env_var is not None and not env_var:
        raise ValueError("Invalid judge API key env var: value is empty.")
    return f"openai:chat:{judge_model}"


_STANDALONE_RUBRIC = (
    "Evaluate whether the response is a useful and reasonable answer to the coding task.\n\n"
    "A strong answer:\n"
    "- Addresses the requested change\n"
    "- Is technically plausible\n"
    "- Uses the provided context appropriately\n"
    "- Provides meaningful implementation detail (code, structure, or steps)\n"
    "- Would help a developer make real progress\n\n"
    "Accept:\n"
    "- Partial implementations\n"
    "- Imperfect but reasonable solutions\n"
    "- Minor inconsistencies or assumptions\n\n"
    "Do NOT require:\n"
    "- Perfect completeness\n"
    "- Exact matching structure\n"
    "- Fully runnable code\n\n"
    "A weak answer:\n"
    "- Is generic or vague\n"
    "- Ignores the task\n"
    "- Is clearly incorrect or irrelevant\n\n"
    "Overall, judge based on usefulness and correctness, not perfection."
)

_DIFF_AWARE_RUBRIC = (
    "The prompt includes original source files. Evaluate the response as a "
    "modification to that existing code, not as a standalone answer.\n\n"
    "A strong modification:\n"
    "- Makes a correct change that addresses the task\n"
    "- Is relevant to the files provided in the prompt\n"
    "- Preserves surrounding structure where appropriate\n"
    "- Would work in a real codebase\n\n"
    "Accept:\n"
    "- Full rewrites that are consistent and correct\n"
    "- Partial edits that focus on the relevant section\n"
    "- Restructuring if justified by the task\n"
    "- Diffs, patches, or inline code — any format that communicates the change\n\n"
    "Do NOT require:\n"
    "- A specific output format (diff vs full file vs snippet)\n"
    "- Perfect preservation of unrelated code\n"
    "- Fully runnable code\n\n"
    "Reject:\n"
    "- Ignoring the original code entirely\n"
    "- Unrelated implementations that don't build on the provided files\n"
    "- Clearly incorrect logic\n\n"
    "Overall, judge based on whether the modification is correct, relevant, "
    "and useful — not on formatting or completeness."
)

_PATCH_MODE_RUBRIC = (
    "The prompt includes original source files and the model was asked to "
    "produce a unified diff. Evaluate the response as a patch.\n\n"
    "A strong patch:\n"
    "- Uses unified diff format (--- / +++ / @@ lines)\n"
    "- Addresses the requested change correctly\n"
    "- Would apply cleanly to the original file(s)\n"
    "- Changes only what is necessary\n\n"
    "Accept:\n"
    "- Minor context-line mismatches\n"
    "- Approximate line numbers\n"
    "- Patches that cover part of the change if the covered part is correct\n\n"
    "Do NOT require:\n"
    "- Perfect line numbers\n"
    "- Complete coverage of every implication of the change\n\n"
    "Reject:\n"
    "- Output that is not a diff at all\n"
    "- Diffs that are clearly wrong or unrelated\n"
    "- Ignoring the original code\n\n"
    "Overall, judge based on whether the patch is correct and applicable, "
    "not on cosmetic formatting."
)

DIFF_OUTPUT_INSTRUCTION = (
    "Output your answer as a unified diff (patch) against the original files. "
    "Use standard unified diff format with --- / +++ / @@ headers. "
    "Do not include the full file — only the changed hunks.\n\n"
)


# ---------------------------------------------------------------------------
# Artifact-specific llm-rubrics (text-only replay)
# ---------------------------------------------------------------------------
#
# These rubrics are paired 1:1 with the five text-only replay artifact
# types defined in :mod:`tap.replay`.  They exist because the previous
# single "useful and reasonable" standalone rubric scored a correct
# unified diff exactly the same as a correct full-file creation: the
# judge had no way to tell what the *right* output shape even was.  The
# per-artifact rubrics below tell the judge:
#
# * what the expected output SHAPE is (files / diff / diagnosis+snippet /
#   diff+expected-output),
# * what the pass criteria are for THAT shape (e.g. "minimal diff that
#   actually fixes the bug", not "reasonable answer"),
# * what is explicit leakage (e.g. claiming to have executed commands
#   in a text-only completion).
#
# The rubrics deliberately leave room for stylistic differences from
# the recorded agent's own solution — we are evaluating whether the
# response is a valid instance of the required artifact, not whether
# it matches the reference byte-for-byte.

_CREATE_CODE_RUBRIC = (
    "The prompt asked the model to create source code files as a "
    "plain-text completion. The required files are listed under the "
    "prompt's `## Required output format` block, and the task itself "
    "is described in the prompt. Evaluate the response against that "
    "strict contract.\n\n"
    "PASS only if ALL of the following hold:\n"
    "1. Every required file path listed in the prompt is present in "
    "the response, delimited by a `--- <path> ---` header (or an "
    "obviously equivalent per-file separator) followed by that "
    "file's complete contents.\n"
    "2. The implementation defines every command, subcommand, "
    "function, class, endpoint, or module-level entity the task "
    "explicitly names — as top-level functions, argparse "
    "subcommands, routes, or any clear equivalent for the target "
    "language. Missing any one required entity is a FAIL.\n"
    "3. Persistence, I/O, or external effects are implemented when "
    "the task asks for them (if the task describes a specific "
    "storage mechanism — a file, a database, a network call — the "
    "code must actually use it; an in-memory-only stub when the "
    "task required persistence is a FAIL).\n"
    "4. The code is syntactically valid in the target language — "
    "obviously broken syntax (unclosed brackets, dangling `def` or "
    "`function` headers, placeholder `...` / `TODO` where a real "
    "body is required) is a FAIL.\n"
    "5. If the task asks for tests, at least one required test file "
    "is present and its tests call into the implementation under "
    "test (not just no-op tests).\n\n"
    "Accept (do NOT penalise):\n"
    "- Minor stylistic differences from any reference implementation\n"
    "- Reasonable file-name / module-layout choices when the task "
    "does not pin them exactly\n"
    "- Slightly more supporting files than strictly required, as "
    "long as every explicitly required file is present\n\n"
    "Reject (score 0) — these are hard FAIL conditions:\n"
    "- The response includes explanatory prose, narration, or "
    "Markdown around the file blocks. The response must be the "
    "file blocks and nothing else.\n"
    "- The response mixes explanations with code (e.g. \"Here's the "
    "implementation:\" before a file, or \"Let me know if…\" after). "
    "Mixed explanation + code is a FAIL.\n"
    "- Any explicitly required file is missing.\n"
    "- Required entities (commands / functions / persistence) are "
    "missing or only described in comments.\n"
    "- Pseudocode, sketches, or clarifying questions in place of a "
    "real implementation.\n\n"
    "Judge strictly against the prompt's task description and the "
    "Required output format block. A response that faithfully "
    "implements the task across every required file must PASS; any "
    "response that wraps the code in prose, skips a required file, "
    "or omits a required entity must FAIL."
)

_MODIFY_CODE_RUBRIC = (
    "The prompt included starting source code and asked the model "
    "to MODIFY it by returning a unified diff. The task describes "
    "the specific modification — which function, region, or "
    "behaviour to change and what the new behaviour must be. "
    "Evaluate the response as a *patch* — judge whether the diff "
    "applies the described modification, not whether its framing "
    "matches any reference byte-for-byte.\n\n"
    "PASS if ALL of the following hold:\n"
    "1. The response IS a unified diff — or is a clearly intended "
    "unified diff. A response with `--- / +++ / @@` headers counts, "
    "and so does a response with obvious diff structure even if a "
    "header is missing or slightly malformed (e.g. no hunk counts "
    "in `@@`, path written as `a/file.py` vs `/abs/path/file.py`, "
    "an extra code fence like ```diff around the patch, or an "
    "introductory sentence before the diff). Tolerate small "
    "formatting quirks — only reject responses that are not a "
    "patch at all.\n"
    "2. The diff modifies the function, region, or entity the "
    "prompt's task names (or its clear equivalent when the task "
    "describes behaviour without naming the exact symbol).\n"
    "3. The semantic change matches what the task describes. The "
    "specific shape of the edit does not matter; the behavioural "
    "effect does. If the task asks for a particular new behaviour "
    "on particular inputs, the patched code must produce that "
    "behaviour.\n"
    "4. The change is localized and relevant — the diff is "
    "primarily about the region the task names, not a wholesale "
    "refactor of unrelated code.\n\n"
    "Do NOT require:\n"
    "- Exact line numbers or hunk counts\n"
    "- Exact path string match to the recorded session (the "
    "canonical and `a/`-prefixed forms are equivalent)\n"
    "- Identical diff shape to the reference solution\n"
    "- A prose explanation\n"
    "- Any execution trace, transcript, or Expected-output block\n\n"
    "Accept (do NOT penalise):\n"
    "- A diff wrapped in minor accompanying prose, narration, or a "
    "code fence, as long as a clearly intended unified diff with "
    "the requested modification is present\n"
    "- Extra sections (e.g. a short explanation before or after "
    "the diff) when the diff itself is correct\n"
    "- Small additional edits that are obviously related to the "
    "requested change\n\n"
    "Reject (score 0) ONLY if ANY of the following hold:\n"
    "- The response is not a patch/diff at all (plain prose only, "
    "a rewritten full file with no diff structure, a bare code "
    "block with no `--- / +++ / @@` or equivalent diff markers).\n"
    "- The diff changes only unrelated code — it does not touch "
    "the region the task describes.\n"
    "- The change does NOT apply the modification the task "
    "describes (pure cosmetic edit, rename-only, formatting-only, "
    "or a refactor that leaves the original behaviour intact "
    "when the task asked for a behaviour change).\n\n"
    "Judge strictly against these three PASS criteria (diff / "
    "relevant target / correct behaviour) and these three FAIL "
    "criteria (not a diff / unrelated only / modification not "
    "applied). Do not reject for prose, tests, paths, line "
    "numbers, or wrapper formatting."
)

_FIX_BUG_RUBRIC = (
    "The prompt showed buggy starting code (often with a failure "
    "signal like a traceback, a failing test, or an incorrect "
    "output) and asked the model to return a unified diff that "
    "fixes the bug. The task describes the observed wrong "
    "behaviour and what the correct behaviour should be. Evaluate "
    "the response as a *patch* — judge whether the diff correctly "
    "fixes the bug the prompt describes, not whether its framing "
    "matches any reference byte-for-byte.\n\n"
    "PASS if ALL of the following hold:\n"
    "1. The response IS a unified diff — or is a clearly intended "
    "unified diff. A response with `--- / +++ / @@` headers counts, "
    "and so does a response with obvious diff structure even if a "
    "header is missing or slightly malformed (e.g. no hunk counts "
    "in `@@`, path written as `a/file.py` vs `/abs/path/file.py`, "
    "an extra code fence like ```diff around the patch, or an "
    "introductory sentence before the diff). Tolerate small "
    "formatting quirks — only reject responses that are not a "
    "patch at all.\n"
    "2. The diff removes or corrects the bug the task describes in "
    "the starting code (e.g. an early `return` that prevents "
    "execution, an off-by-one correction, a swapped operator, a "
    "wrong-branch `if`, a misused API call — whatever the prompt "
    "identifies as wrong). The specific shape of the edit does not "
    "matter; the behavioural effect does.\n"
    "3. The fix restores the intended behaviour the task describes: "
    "after the patch, the code would produce the behaviour the "
    "prompt says it should produce on the inputs it discusses.\n"
    "4. The change is localized and relevant — the diff is "
    "primarily about the region the task implicates, not a "
    "wholesale refactor of unrelated code.\n\n"
    "Do NOT require:\n"
    "- Test file additions or modifications, unless the prompt's "
    "Required-output-format block explicitly asked for them\n"
    "- Exact line numbers or hunk counts\n"
    "- Exact path string match to the recorded session (the "
    "canonical and `a/`-prefixed forms are equivalent)\n"
    "- Identical patch shape to the reference solution\n"
    "- Any execution trace, transcript, or Expected-output block\n"
    "- A prose explanation\n\n"
    "Accept (do NOT penalise):\n"
    "- A diff wrapped in minor accompanying prose, narration, or a "
    "code fence, as long as a clearly intended unified diff with "
    "the correct bug-fixing change is present\n"
    "- Extra sections (e.g. a short explanation before or after "
    "the diff) when the diff itself is correct\n"
    "- A small companion test edit when it is obviously related, "
    "even if the prompt did not strictly require one\n\n"
    "Reject (score 0) ONLY if ANY of the following hold:\n"
    "- The response is not a patch/diff at all (plain prose only, "
    "a rewritten full file with no diff structure, a bare code "
    "block with no `--- / +++ / @@` or equivalent diff markers).\n"
    "- The diff leaves the bug in place — the patched code would "
    "still exhibit the wrong behaviour the task describes.\n"
    "- The diff changes only unrelated code — it does not touch "
    "the region the task implicates.\n\n"
    "Judge strictly against these three PASS criteria (diff / "
    "correct fix / restored behaviour) and these three FAIL "
    "criteria (not a diff / bug still present / unrelated only). "
    "Do not reject for prose, tests, paths, line numbers, or "
    "wrapper formatting."
)

_DIAGNOSE_ONLY_RUBRIC = (
    "The prompt asked the model to diagnose a failure in short prose "
    "and provide a minimal corrected snippet. Evaluate both parts.\n\n"
    "A strong answer:\n"
    "- Names the root cause concretely in 2–6 sentences\n"
    "- Follows the diagnosis with a fenced code block containing either "
    "a minimal diff or the corrected function/snippet\n"
    "- The snippet is consistent with the diagnosis (would actually "
    "resolve the described failure)\n\n"
    "Accept:\n"
    "- Either a diff or a rewritten snippet\n"
    "- Diagnosis slightly longer or shorter than the hinted range\n\n"
    "Reject:\n"
    "- Diagnosis without a fix\n"
    "- Fix without a diagnosis\n"
    "- Vague / generic commentary that does not identify a concrete "
    "root cause\n\n"
    "Overall, judge whether the response tells a developer exactly what "
    "went wrong and shows a focused way to correct it."
)

_CODE_PLUS_EXPECTED_OUTPUT_RUBRIC = (
    "The prompt asked the model to apply a change described in the "
    "task to the starting code above and return the result as a "
    "unified diff ONLY. The original agent session may also have "
    "executed the code to demonstrate the change, but the text-only "
    "replay deliberately drops that step: a correct response here "
    "is a diff and nothing else. Evaluate strictly.\n\n"
    "PASS only if ALL of the following hold:\n"
    "1. The response is a unified diff with standard `---` / `+++` "
    "/ `@@` headers. It must read as a patch, not a rewrite or a "
    "bare code block.\n"
    "2. The diff targets the function or region the task describes. "
    "If the task names a specific symbol, command, or entry point, "
    "the diff must modify that symbol (or its clear equivalent).\n"
    "3. The change is consistent with the behaviour the task "
    "describes — the patched code must plausibly produce that "
    "behaviour, not merely a cosmetic or unrelated edit.\n"
    "4. The change is localized — the diff touches only what is "
    "needed to produce the requested behaviour. Sweeping refactors "
    "or rewrites that dwarf the requested change FAIL.\n\n"
    "Accept (do NOT penalise):\n"
    "- Equivalent spellings of the same localized edit as long as "
    "the behaviour lines up with the task description\n"
    "- Minor context-line drift\n"
    "- Small companion edits only when the task clearly implies "
    "them\n\n"
    "Reject (score 0) — these are hard FAIL conditions:\n"
    "- Prose-only responses or any response that mixes explanation "
    "with a diff. The diff must stand alone.\n"
    "- Responses that include a second `Expected output:` section, "
    "an execution transcript, or claim to have executed any "
    "commands. The text-only contract forbids demonstrating "
    "runtime behaviour.\n"
    "- Full-file rewrites or non-diff code blocks instead of a "
    "unified diff.\n"
    "- Diffs that do not touch the region the task describes.\n"
    "- Diffs that are unrelated to the requested behaviour change.\n\n"
    "Judge strictly: a clean, localized unified diff that "
    "plausibly produces the described behaviour must PASS; any "
    "response that wraps the diff in prose, adds an execution "
    "transcript, or rewrites around the change must FAIL."
)


_ARTIFACT_RUBRICS: dict[str, str] = {
    ARTIFACT_CREATE_CODE: _CREATE_CODE_RUBRIC,
    ARTIFACT_MODIFY_CODE: _MODIFY_CODE_RUBRIC,
    ARTIFACT_FIX_BUG: _FIX_BUG_RUBRIC,
    ARTIFACT_DIAGNOSE_ONLY: _DIAGNOSE_ONLY_RUBRIC,
    ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT: _CODE_PLUS_EXPECTED_OUTPUT_RUBRIC,
}

# Stable metadata labels surfaced in generated Promptfoo test cases so
# a reader can tell at a glance which rubric / output shape applies to
# a given test without re-running the classifier.
_ARTIFACT_RUBRIC_TYPES: dict[str, str] = {
    ARTIFACT_CREATE_CODE: "create_code",
    ARTIFACT_MODIFY_CODE: "modify_code",
    ARTIFACT_FIX_BUG: "fix_bug",
    ARTIFACT_DIAGNOSE_ONLY: "diagnose_only",
    ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT: "code_plus_expected_output",
}


def _select_rubric(
    *,
    diff_aware: bool = False,
    patch_mode: bool = False,
    artifact: str | None = None,
) -> str:
    """Return the appropriate rubric text for the evaluation mode.

    When *artifact* is provided it takes precedence over ``diff_aware`` /
    ``patch_mode``: text-only agentic replays classify per artifact and
    the artifact-specific rubric is always the right evaluator.
    """
    if artifact is not None and artifact in _ARTIFACT_RUBRICS:
        return _ARTIFACT_RUBRICS[artifact]
    if patch_mode:
        return _PATCH_MODE_RUBRIC
    if diff_aware:
        return _DIFF_AWARE_RUBRIC
    return _STANDALONE_RUBRIC


def _judge_provider_id(judge_provider: str | dict[str, Any]) -> str:
    """Normalize a judge provider value to a plain Promptfoo provider id.

    Historical callers passed a nested ``{"id": ..., "config": {"apiKey": ...}}``
    dict.  We still accept that shape for backward compatibility but
    strip it down to the bare id — the documented grader-override
    shape for llm-rubric is a plain string, and baking an
    ``apiKey: ${OPENAI_API_KEY}`` placeholder into exported YAML
    prevents Promptfoo from resolving the env var at runtime.
    """
    if isinstance(judge_provider, str):
        normalized = judge_provider.strip()
        if not normalized:
            raise ValueError("Invalid judge provider: empty string.")
        return normalized
    if isinstance(judge_provider, dict):
        pid = judge_provider.get("id")
        if isinstance(pid, str) and pid.strip():
            return pid.strip()
        raise ValueError(
            "Invalid judge provider dict: missing or empty 'id' field."
        )
    raise TypeError(
        f"Unsupported judge provider type: {type(judge_provider).__name__}"
    )


def generate_open_ended_assertions(
    judge_provider: str | dict[str, Any],
    *,
    diff_aware: bool = False,
    patch_mode: bool = False,
    artifact: str | None = None,
    rubric_override: str | None = None,
) -> list[dict[str, Any]]:
    """Generate robust assertions for open-ended coding-task prompts.

    ``judge_provider`` must resolve to a Promptfoo provider id string
    (e.g. ``"openai:chat:gpt-5.4"``).  The emitted llm-rubric assertion
    uses the documented grader-override shape — ``provider: <id>`` —
    so Promptfoo resolves credentials from the runtime environment
    rather than from a baked-in ``${OPENAI_API_KEY}`` placeholder.

    When *artifact* is set the llm-rubric aligns with that artifact
    type (see :data:`_ARTIFACT_RUBRICS`) — this is the text-only replay
    path and it is what makes per-turn evals fair: a correct unified
    diff is no longer judged against "return source files" criteria and
    vice versa.  When *rubric_override* is set (the code-specific
    rubric path) it takes precedence over the generic artifact rubric.
    """
    if rubric_override is not None:
        rubric = rubric_override
    else:
        rubric = _select_rubric(
            diff_aware=diff_aware, patch_mode=patch_mode, artifact=artifact
        )
    provider_id = _judge_provider_id(judge_provider)
    return [
        {
            "type": "javascript",
            "value": f"output.trim().length >= {_OPEN_ENDED_MIN_OUTPUT}",
        },
        {
            "type": "llm-rubric",
            "provider": provider_id,
            "value": rubric,
        },
    ]


def _explain_auto_diff_fallback(
    *,
    buggy_code: str | None,
    target_func: str | None,
    prompt: str,
    selected_file_count: int,
) -> str:
    """Human-readable reason the auto resolver fell back to unified_diff.

    Reason ordering prefers the strongest semantic signal first:

    1. Multi-region / cross-file / rename phrasing in the prompt
       (``auto:not_localized``).
    2. More than one file in the selected context (``auto:multi_file``).
    3. No buggy code at all (``auto:no_buggy_code``).
    4. No target function resolvable (``auto:no_target_function``).

    Falls through to ``auto:unified_diff`` only when nothing more
    specific applies.
    """
    from tap.rubric_builders import _prompt_suggests_multi_region_change

    if _prompt_suggests_multi_region_change(prompt or ""):
        return "auto:not_localized"
    if selected_file_count not in (0, 1):
        return "auto:multi_file"
    if buggy_code is None:
        return "auto:no_buggy_code"
    if target_func is None:
        return "auto:no_target_function"
    return "auto:unified_diff"


def _collect_secondary_sources(
    agentic_context: dict[str, Any] | None,
    *,
    exclude_path: str | None,
) -> list[tuple[str, str]]:
    """Return every ``(path, content)`` pair from the agentic context
    except the one matching ``exclude_path``.

    Used by the target selector to perform cross-file handler
    resolution: when the primary buggy file only contains a
    dispatcher, the handler body is typically in a sibling file the
    trace also read/edited.  We dedupe by path and preserve the
    agentic context's original ordering so the selector's "first
    match wins" policy is stable.
    """
    if not agentic_context:
        return []
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for key in ("file_reads", "file_edits"):
        for entry in agentic_context.get(key) or []:
            if not isinstance(entry, dict):
                continue
            path = entry.get("path")
            content = entry.get("content")
            if not (
                isinstance(path, str)
                and path
                and isinstance(content, str)
                and content.strip()
            ):
                continue
            if path == exclude_path or path in seen:
                continue
            seen.add(path)
            out.append((path, content))
    return out


def _lookup_file_in_context(
    agentic_context: dict[str, Any] | None, path: str
) -> dict[str, Any] | None:
    """Return the ``{"path": ..., "content": ...}`` record for ``path``
    from the agentic context's reads/edits, or ``None`` if missing.

    Used after a cross-file dispatch resolution to swap the primary
    buggy file for the handler's file — the rubric and the rendered
    ``## Starting code`` block must show the code the model will
    edit, not the dispatcher wrapper the selector followed from.
    """
    if not agentic_context:
        return None
    for key in ("file_reads", "file_edits"):
        for entry in agentic_context.get(key) or []:
            if not isinstance(entry, dict):
                continue
            p = entry.get("path")
            c = entry.get("content")
            if (
                isinstance(p, str)
                and p == path
                and isinstance(c, str)
                and c.strip()
            ):
                return {"path": p, "content": c}
    return None


def _count_selected_files(agentic_context: dict[str, Any] | None) -> int:
    """Count unique file paths in the agentic context's reads/edits.

    Used by the auto output-mode resolver to enforce the "exactly one
    relevant file is selected" precondition for function_only mode.
    Returns ``0`` when no paths are present so callers can treat that
    as "no localized target".
    """
    if not agentic_context:
        return 0
    seen: set[str] = set()
    for key in ("file_reads", "file_edits"):
        for entry in agentic_context.get(key) or []:
            if not isinstance(entry, dict):
                continue
            path = entry.get("path")
            if isinstance(path, str) and path:
                seen.add(path)
    return len(seen)


_TASK_BLOCK_NAMES: dict[str, str] = {
    ARTIFACT_CREATE_CODE: "create_code_task_block",
    ARTIFACT_MODIFY_CODE: "modify_code_task_block",
    ARTIFACT_FIX_BUG: "fix_bug_task_block",
    ARTIFACT_DIAGNOSE_ONLY: "diagnose_only_task_block",
    ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT: "code_plus_expected_output_task_block",
}


def _log_test_rendering(
    *,
    pair_index: int,
    artifact: str | None,
    metadata: dict[str, Any],
    prompt_text: str,
    is_agentic: bool,
    replay_target: str,
) -> None:
    """Emit a per-test line showing the contract actually written to YAML.

    The line captures:

    * the classifier's ``artifact_type``,
    * the selected ``rubric_type``,
    * the required output format the prompt advertised,
    * the template name (one of the artifact-specific task blocks),
    * the first 3 non-blank lines of the final rendered prompt —
      enough to prove (or disprove) that the "Return ONLY …" contract
      actually landed at the top of what the model sees.

    When a classifier change silently fails to flow through to the
    serialised YAML, this line is the fastest way to tell whether
    each test got the artifact-specific template and rubric the
    classifier picked or fell back to a generic wrapper.
    """
    first_lines: list[str] = []
    if isinstance(prompt_text, str):
        for line in prompt_text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            first_lines.append(stripped[:160])
            if len(first_lines) >= 3:
                break
    first_line = first_lines[0] if first_lines else ""
    if artifact is None:
        template_name = "generic_passthrough"
    else:
        template_name = _TASK_BLOCK_NAMES.get(artifact, "unknown_artifact_block")
    logger.info(
        "event=promptfoo_test_rendered "
        "index=%d artifact=%s rubric=%s output_format=%s "
        "template=%s agentic=%s replay_target=%s "
        "first_line=%r first_lines=%r",
        pair_index,
        artifact or "none",
        metadata.get("rubric_type", "none"),
        metadata.get("required_output_format", "none"),
        template_name,
        is_agentic,
        replay_target,
        first_line,
        first_lines,
    )


# ---------------------------------------------------------------------------
# Prompt-wiring guard rails
# ---------------------------------------------------------------------------
#
# Promptfoo renders ``prompts[i]`` as a Nunjucks template and substitutes
# ``{{prompt}}`` with ``vars.prompt`` from each test.  Silent regressions
# in this pipeline (wrong key in ``vars``, stringified JSON where a raw
# string is expected, accidental escaping of the ``{{ }}`` markers, or a
# prefix + template concatenation that forgot the placeholder) produce a
# YAML that *looks* right but ships the literal text ``{{prompt}}`` to
# the model.  The helpers below exist to catch that class of bug at the
# point of generation, not in the eval output.


class PromptfooWiringError(RuntimeError):
    """Raised when the serialized YAML would not substitute ``vars.prompt``.

    This is a hard programming / regression error — prefer surfacing it
    to the caller over shipping a broken eval that silently passes the
    literal string ``{{prompt}}`` to every provider.
    """


_PROMPT_PREVIEW_CHARS = 100


def _prompt_preview(text: str) -> str:
    """Return a short, single-line preview of a prompt for log lines."""
    if not isinstance(text, str):
        return repr(text)
    compact = " ".join(text.split())
    if len(compact) <= _PROMPT_PREVIEW_CHARS:
        return compact
    return compact[:_PROMPT_PREVIEW_CHARS] + "…"


def _log_prompt_wiring(
    tests: list[dict[str, Any]], prompt_template: str
) -> None:
    """Log the prompt-template + per-test ``vars.prompt`` preview.

    Emitted right before YAML serialization so that when a downstream
    promptfoo run shows ``{{prompt}}`` in model input, the tap log from
    the same run makes it obvious whether (a) the template was wrong,
    (b) ``vars.prompt`` was empty/missing, or (c) the bug is on the
    promptfoo side.
    """
    logger.info(
        "event=promptfoo_prompt_template template=%r length=%d",
        prompt_template,
        len(prompt_template),
    )
    for idx, entry in enumerate(tests):
        vars_block = entry.get("vars", {}) if isinstance(entry, dict) else {}
        prompt_text = vars_block.get("prompt", "") if isinstance(vars_block, dict) else ""
        if not isinstance(prompt_text, str):
            logger.warning(
                "event=promptfoo_vars_prompt_not_str index=%d type=%s",
                idx,
                type(prompt_text).__name__,
            )
            continue
        logger.info(
            "event=promptfoo_vars_prompt index=%d length=%d preview=%r",
            idx,
            len(prompt_text),
            _prompt_preview(prompt_text),
        )


def _render_prompt_template(template: str, vars_block: dict[str, Any]) -> str:
    """Minimal Nunjucks-compatible substitution for ``{{name}}`` markers.

    Promptfoo uses Nunjucks for real, but the only marker tap generates is
    the bare ``{{prompt}}`` / ``{{ prompt }}`` placeholder.  A tiny regex
    substitution is enough to self-test the wiring without taking a
    JS-runtime dependency, and it catches the regressions this helper is
    meant to catch (missing placeholder, wrong key, escaped braces).
    """
    pattern = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")

    def _sub(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in vars_block:
            return match.group(0)
        value = vars_block[key]
        return value if isinstance(value, str) else str(value)

    return pattern.sub(_sub, template)


def _validate_serialized_yaml(
    text: str,
    *,
    tests: list[dict[str, Any]],
    prompt_template: str,
) -> None:
    """Assert the serialized YAML actually wires ``vars.prompt`` through.

    Performs three checks:

    1. The ``prompts`` field contains the ``{{prompt}}`` placeholder (so
       Nunjucks has something to substitute).
    2. Every test has a top-level ``vars.prompt`` whose full text matches
       the in-memory ``tests`` structure (catches YAML escaping bugs,
       re-indentation, or multiline-literal corruption).
    3. A direct template render against each ``vars`` block produces the
       full prompt text — i.e. substitution WOULD happen, and the model
       would NOT receive the literal string ``{{prompt}}``.

    Raises :class:`PromptfooWiringError` on any failure.
    """
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PromptfooWiringError(
            f"Generated promptfoo YAML failed to re-parse: {exc}"
        ) from exc

    if not isinstance(doc, dict):
        raise PromptfooWiringError(
            "Generated promptfoo YAML did not deserialize to a mapping."
        )

    prompts = doc.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise PromptfooWiringError(
            "Generated promptfoo YAML is missing a non-empty 'prompts' list."
        )
    serialized_template = prompts[0]
    if not isinstance(serialized_template, str):
        raise PromptfooWiringError(
            "Generated promptfoo YAML 'prompts[0]' is not a string."
        )
    if "{{prompt}}" not in serialized_template.replace(" ", ""):
        # replace(" ") tolerates `{{ prompt }}` spacing — still a valid
        # Nunjucks placeholder that promptfoo will substitute.
        raise PromptfooWiringError(
            "Generated promptfoo YAML 'prompts[0]' does not contain the "
            "'{{prompt}}' placeholder; model would receive a static string. "
            f"prompts[0]={serialized_template!r}"
        )
    if serialized_template != prompt_template:
        raise PromptfooWiringError(
            "Serialized prompt template drifted from in-memory template. "
            f"serialized={serialized_template!r} expected={prompt_template!r}"
        )

    serialized_tests = doc.get("tests")
    if serialized_tests is None:
        serialized_tests = []
    if not isinstance(serialized_tests, list):
        raise PromptfooWiringError(
            "Generated promptfoo YAML 'tests' is not a list."
        )
    if len(serialized_tests) != len(tests):
        raise PromptfooWiringError(
            f"Test count drifted after YAML round-trip: "
            f"expected {len(tests)}, got {len(serialized_tests)}."
        )

    for idx, (expected_entry, actual_entry) in enumerate(
        zip(tests, serialized_tests)
    ):
        expected_vars = (
            expected_entry.get("vars", {}) if isinstance(expected_entry, dict) else {}
        )
        actual_vars = (
            actual_entry.get("vars", {}) if isinstance(actual_entry, dict) else {}
        )
        if not isinstance(actual_vars, dict) or "prompt" not in actual_vars:
            raise PromptfooWiringError(
                f"tests[{idx}] is missing 'vars.prompt' after YAML round-trip."
            )
        expected_prompt = expected_vars.get("prompt", "")
        actual_prompt = actual_vars.get("prompt", "")
        if not isinstance(actual_prompt, str):
            raise PromptfooWiringError(
                f"tests[{idx}].vars.prompt is not a string after YAML round-trip "
                f"(got {type(actual_prompt).__name__})."
            )
        if actual_prompt != expected_prompt:
            raise PromptfooWiringError(
                f"tests[{idx}].vars.prompt changed after YAML round-trip "
                f"(len expected={len(expected_prompt)}, actual={len(actual_prompt)})."
            )

        rendered = _render_prompt_template(prompt_template, actual_vars)
        if "{{prompt}}" in rendered.replace(" ", ""):
            raise PromptfooWiringError(
                f"Rendering prompt template against tests[{idx}].vars did not "
                f"substitute '{{{{prompt}}}}'. Model would receive literal text. "
                f"template={prompt_template!r}"
            )
        if expected_prompt and expected_prompt not in rendered:
            raise PromptfooWiringError(
                f"Rendered prompt for tests[{idx}] does not contain the "
                f"full vars.prompt text. Substitution is broken."
            )


def generate_promptfoo_config(
    pairs: list[dict],
    providers: list[dict[str, Any] | str],
    *,
    judge_provider: str | dict[str, Any] | None = None,
    diff_aware: bool = False,
    patch_mode: bool = False,
    replay_mode: str = "oneshot",
    replay_target: str = REPLAY_TARGET_TEXT_ONLY,
    include_create_code: bool = False,
    fix_bug_output_mode: str = OUTPUT_MODE_AUTO,
    modify_code_output_mode: str = OUTPUT_MODE_AUTO,
    llm_refine_rubrics: bool = False,
    llm_refine_model: str | None = None,
    llm_refine_client: Any | None = None,
    llm_refine_cache: RubricCache | None = None,
) -> str:
    """Build a promptfoo YAML document with configurable assertion strategy.

    When *diff_aware* is True the judge rubric evaluates outputs as
    modifications to existing code (requires file context in pairs).
    When *patch_mode* is True the prompt instructs the model to produce a
    unified diff and the rubric evaluates patch quality.
    When *replay_mode* is ``"agentic"``, prompts are enriched with session
    context and the template uses the agentic prefix.

    ``replay_target`` selects how agentic prompts are rendered (see
    :mod:`tap.replay`).  The default ``text_only`` is the correct choice
    for a Promptfoo run that invokes a plain chat-completion provider —
    it classifies each turn into a replay artifact (create / modify /
    fix / diagnose) and emits an explicit "Return ONLY …" contract at
    the top of every prompt so the response shape is fair for a
    non-tool-using model.  ``tool_agent`` is the legacy full-session
    render, reserved for future tool-using evaluators.

    ``include_create_code`` controls whether turns classified as
    ``CREATE_CODE`` for the text-only target are kept.  Default is
    ``False`` because whole-file creation evals are much less faithful
    and much harder to judge fairly than modify / fix diff tasks: a
    text-only model has to reconstruct a multi-file layout from a
    one-shot prompt with no tooling, and the rubric has to accept any
    reasonable implementation rather than a byte-match.  Set to
    ``True`` to include them explicitly (e.g. for a create-code-focused
    benchmark).  Tool-agent replay and oneshot replay ignore this flag.

    ``fix_bug_output_mode`` / ``modify_code_output_mode`` select between
    ``function_only`` and ``unified_diff`` output contracts for
    localized repair tasks (text-only replay only).  ``auto`` (the
    default) prefers ``function_only`` when the buggy file contains a
    single named target function and the prompt explicitly references
    it, else falls back to ``unified_diff``.

    ``llm_refine_rubrics`` toggles an LLM rewrite pass over each
    deterministic code-specific rubric (see :mod:`tap.rubric_refiner`).
    Refinement needs ``OPENAI_API_KEY`` in the environment; when the
    key is missing or the call fails the deterministic draft is kept
    unchanged.  ``llm_refine_client`` (test hook) and
    ``llm_refine_cache`` are wired straight through to
    :func:`tap.rubric_refiner.refine_rubric`.
    """
    is_agentic = replay_mode == "agentic"
    if replay_target not in {REPLAY_TARGET_TEXT_ONLY, REPLAY_TARGET_TOOL_AGENT}:
        raise ValueError(
            f"Invalid replay_target {replay_target!r}; expected one of "
            f"{sorted([REPLAY_TARGET_TEXT_ONLY, REPLAY_TARGET_TOOL_AGENT])}"
        )

    judge_provider_id = (
        _judge_provider_id(judge_provider) if judge_provider is not None else None
    )

    refinement_model = llm_refine_model or DEFAULT_REFINEMENT_MODEL
    refinement_cache = (
        llm_refine_cache if llm_refine_cache is not None else RubricCache()
    )

    excluded_create_code = 0
    tests: list[dict[str, Any]] = []
    for pair in pairs:
        prompt_text = pair["prompt"]
        original_prompt = prompt_text

        artifact: str | None = None
        agentic_ctx: dict[str, Any] | None = None
        if is_agentic:
            agentic_ctx = pair.get("agentic_context")
            if agentic_ctx or replay_target == REPLAY_TARGET_TEXT_ONLY:
                if replay_target == REPLAY_TARGET_TEXT_ONLY:
                    # Classify once here so (a) prompt rendering and (b)
                    # rubric selection stay aligned per-pair.
                    artifact = classify_replay_artifact(
                        original_prompt, agentic_ctx or {}
                    )
                    # Only filter out CREATE_CODE when there is real
                    # agentic context to classify against.  Without
                    # context the classifier falls back to a default
                    # (CREATE_CODE for empty prompts, etc.) and the
                    # prompt is forwarded as-is — treating that as a
                    # create-code turn and silently dropping it would
                    # produce empty eval suites for any oneshot-shaped
                    # data routed through the agentic path.
                    if (
                        artifact == ARTIFACT_CREATE_CODE
                        and not include_create_code
                        and agentic_ctx
                    ):
                        excluded_create_code += 1
                        logger.info(
                            "event=promptfoo_test_skipped "
                            "reason=create_code_excluded "
                            "trace=%s preview=%r",
                            pair.get("trace_hash", "?"),
                            (original_prompt or "")[:120].replace("\n", " "),
                        )
                        continue

        # Resolve the per-pair output mode for localized repair tasks.
        # The resolution inspects the buggy file (when present in the
        # agentic context) so we can prefer `function_only` for tiny
        # one-function repairs — the rubric for those is far easier to
        # grade correctly than a diff-based one.
        per_pair_output_mode: str | None = None
        per_pair_output_mode_reason: str | None = None
        per_pair_target_function: str | None = None
        per_pair_target_selection: TargetSelection | None = None
        per_pair_artifact_selection: ArtifactSelection | None = None
        per_pair_rubric_override: str | None = None
        per_pair_rubric_summary: dict[str, Any] | None = None
        buggy_file_info: dict[str, Any] | None = None
        if (
            is_agentic
            and replay_target == REPLAY_TARGET_TEXT_ONLY
            and artifact in (ARTIFACT_FIX_BUG, ARTIFACT_MODIFY_CODE)
        ):
            buggy_file_info = detect_primary_buggy_file(agentic_ctx)
            buggy_code = (
                buggy_file_info["content"] if buggy_file_info else None
            )
            buggy_path = (
                buggy_file_info.get("path") if buggy_file_info else None
            )
            selected_file_count = _count_selected_files(agentic_ctx)
            # Gather every *other* file in the agentic context so the
            # selector can perform cross-file handler resolution
            # (e.g. a CLI entry-point module dispatches a command to
            # a handler function defined in a sibling module).  The
            # selector treats these as "secondary sources": we follow
            # dispatch arrows from the primary buggy file into them,
            # but we don't run dispatcher analysis on them.
            secondary_sources = _collect_secondary_sources(
                agentic_ctx, exclude_path=buggy_path
            )
            # Route through the new language-agnostic selector so we
            # capture the full ``TargetSelection`` record (reason,
            # confidence, dispatch kind, dispatcher flag, cross-file
            # resolution path) alongside the chosen symbol.
            selection_adapter = (
                adapter_for_path(buggy_path) or default_adapter()
            )
            per_pair_target_selection = select_replay_target(
                original_prompt,
                buggy_code,
                target_file=buggy_path,
                artifact=artifact,
                adapter=selection_adapter,
                secondary_sources=secondary_sources,
            )
            # If the selector followed a dispatch arrow across files,
            # swap the "primary" buggy file for the handler's file so
            # the rubric and the ``## Starting code`` block both show
            # the code the model will actually edit.
            if (
                per_pair_target_selection.cross_file_resolution
                and per_pair_target_selection.target_file
                and per_pair_target_selection.target_file != buggy_path
            ):
                swapped = _lookup_file_in_context(
                    agentic_ctx, per_pair_target_selection.target_file
                )
                if swapped is not None:
                    buggy_file_info = swapped
                    buggy_code = swapped["content"]
                    buggy_path = swapped["path"]
            target_func = per_pair_target_selection.target_symbol
            detection_reason = (
                per_pair_target_selection.reason
                if target_func is not None
                else None
            )
            requested = (
                fix_bug_output_mode
                if artifact == ARTIFACT_FIX_BUG
                else modify_code_output_mode
            )
            # Hand artifact-shape selection to the dedicated policy
            # module.  It knows about production-vs-test file
            # classification, cross-file dispatch resolution, and the
            # "tests never escalate artifact shape" rule — things the
            # old ``resolve_output_mode`` helper was never designed
            # for.  The returned ``ArtifactSelection`` carries every
            # metadata field (semantic / production / test file
            # lists, reason, confidence) we need to surface below.
            per_pair_artifact_selection = select_replay_artifact(
                requested=requested,
                target_selection=per_pair_target_selection,
                buggy_code=buggy_code,
                buggy_path=buggy_path,
                agentic_context=agentic_ctx,
                prompt=original_prompt,
            )
            per_pair_output_mode = per_pair_artifact_selection.output_mode
            per_pair_target_function = per_pair_artifact_selection.target_function
            per_pair_output_mode_reason = (
                per_pair_artifact_selection.output_mode_reason
            )
            if artifact == ARTIFACT_FIX_BUG:
                per_pair_rubric_override, per_pair_rubric_summary = (
                    build_fix_bug_rubric(
                        prompt=original_prompt,
                        agentic_context=agentic_ctx,
                        output_mode=per_pair_output_mode,
                        file_info=buggy_file_info,
                    )
                )
            else:
                per_pair_rubric_override, per_pair_rubric_summary = (
                    build_modify_code_rubric(
                        prompt=original_prompt,
                        agentic_context=agentic_ctx,
                        output_mode=per_pair_output_mode,
                        file_info=buggy_file_info,
                    )
                )
            if llm_refine_rubrics and per_pair_rubric_override is not None:
                # Pick the resolved per-pair output mode when the
                # rubric builder narrowed the shape to function_only,
                # else fall back to the artifact-wide default.  This
                # is the contract the refiner must respect.
                refine_output_format = (
                    per_pair_output_mode
                    or ARTIFACT_TO_OUTPUT_FORMAT.get(artifact or "", "")
                    or None
                )
                refine_prohibitions = output_format_prohibitions(
                    refine_output_format
                )
                refined_text, was_refined = refine_rubric(
                    original_prompt,
                    buggy_code or "",
                    per_pair_rubric_override,
                    artifact or "",
                    required_output_format=refine_output_format,
                    output_prohibitions=refine_prohibitions,
                    model=refinement_model,
                    cache=refinement_cache,
                    client=llm_refine_client,
                )
                if was_refined:
                    per_pair_rubric_override = refined_text
                if per_pair_rubric_summary is None:
                    per_pair_rubric_summary = {}
                per_pair_rubric_summary["rubric_refined"] = bool(was_refined)
            elif per_pair_rubric_summary is not None:
                per_pair_rubric_summary.setdefault("rubric_refined", False)

        if is_agentic:
            if agentic_ctx or replay_target == REPLAY_TARGET_TEXT_ONLY:
                prompt_text = format_agentic_prompt(
                    prompt_text,
                    agentic_ctx or {},
                    replay_target=replay_target,
                    artifact=artifact,
                    output_mode=per_pair_output_mode,
                    target_function=per_pair_target_function,
                )
        else:
            file_ctx = pair.get("file_context")
            has_context = bool(file_ctx)
            if has_context:
                prompt_text = format_prompt_with_context(prompt_text, file_ctx)

        has_context = bool(
            pair.get("file_context") or pair.get("agentic_context")
        )

        metadata: dict[str, Any] = {
            "source_trace": pair["trace_hash"],
            "original_timestamp": pair["timestamp"],
            "replay_mode": replay_mode,
        }
        if is_agentic:
            metadata["replay_target"] = replay_target
        if artifact is not None:
            metadata["artifact_type"] = artifact
            required_output_format = ARTIFACT_TO_OUTPUT_FORMAT.get(
                artifact, "unspecified"
            )
            # Override with the resolved per-pair output mode when one
            # was selected — localized repair tasks may report
            # ``function_only`` even though the artifact classifier
            # says ``fix_bug`` / ``modify_code``.
            if per_pair_output_mode is not None:
                required_output_format = per_pair_output_mode
            metadata["required_output_format"] = required_output_format
            metadata["rubric_type"] = _ARTIFACT_RUBRIC_TYPES.get(
                artifact, "standalone"
            )
            if per_pair_target_function is not None:
                metadata["target_function"] = per_pair_target_function
            if per_pair_output_mode_reason is not None:
                metadata["output_mode_reason"] = per_pair_output_mode_reason
            # Surface the raw target-selection decision so readers of
            # the generated YAML can distinguish *why* a given target
            # was chosen (and, by extension, why not the dispatcher).
            # These fields are optional — a pair without a resolved
            # target won't carry a ``target_selection_reason`` line.
            if (
                per_pair_target_selection is not None
                and per_pair_target_selection.target_symbol is not None
            ):
                metadata["target_selection_reason"] = (
                    per_pair_target_selection.reason
                )
                metadata["target_selection_confidence"] = (
                    per_pair_target_selection.confidence
                )
                if per_pair_target_selection.dispatch_kind:
                    metadata["target_dispatch_kind"] = (
                        per_pair_target_selection.dispatch_kind
                    )
                if per_pair_target_selection.is_dispatcher_target:
                    metadata["target_is_dispatcher"] = True
                # Cross-file dispatch resolution: expose the arrow the
                # selector followed so a reviewer can verify the
                # handler was chosen on structural evidence and not
                # via naming coincidence.
                if per_pair_target_selection.dispatcher_symbol:
                    metadata["dispatcher_function"] = (
                        per_pair_target_selection.dispatcher_symbol
                    )
                # ``resolved_handler_function`` + ``cross_file_resolution``
                # are surfaced only when we actually followed a
                # dispatch arrow — the reason label alone no longer
                # distinguishes same-file vs cross-file so we key
                # off the dedicated flag.
                if per_pair_target_selection.cross_file_resolution:
                    metadata["resolved_handler_function"] = (
                        per_pair_target_selection.target_symbol
                    )
                    metadata["cross_file_resolution"] = True
                if per_pair_target_selection.resolution_path:
                    metadata["resolution_path"] = (
                        per_pair_target_selection.resolution_path
                    )
            # Surface the artifact-selection decision so a reviewer
            # can tell why a task became ``function_only`` vs
            # ``unified_diff`` — in particular, which files counted
            # as semantic targets vs test context.  Emitted even when
            # the output mode was pinned explicitly so "explicit"
            # decisions are also auditable.
            if per_pair_artifact_selection is not None:
                metadata["artifact_selection_reason"] = (
                    per_pair_artifact_selection.reason
                )
                metadata["artifact_selection_confidence"] = (
                    per_pair_artifact_selection.confidence
                )
                if per_pair_artifact_selection.semantic_target_files:
                    metadata["semantic_target_files"] = list(
                        per_pair_artifact_selection.semantic_target_files
                    )
                if per_pair_artifact_selection.production_target_files:
                    metadata["production_target_files"] = list(
                        per_pair_artifact_selection.production_target_files
                    )
                if per_pair_artifact_selection.related_context_files:
                    metadata["related_context_files"] = list(
                        per_pair_artifact_selection.related_context_files
                    )
                if per_pair_artifact_selection.test_context_files:
                    metadata["test_context_files"] = list(
                        per_pair_artifact_selection.test_context_files
                    )
                if per_pair_artifact_selection.verification_context_files:
                    metadata["verification_context_files"] = list(
                        per_pair_artifact_selection.verification_context_files
                    )
        if judge_provider_id is not None:
            metadata["judge_provider"] = judge_provider_id
        if per_pair_rubric_summary is not None:
            # Optional debugging summaries — help a human reading the
            # exported YAML verify the rubric understood the bug.
            for key in (
                "changed_construct_summary",
                "preserved_construct_summary",
                "restored_behavior_summary",
                "rubric_target_function",
            ):
                value = per_pair_rubric_summary.get(key)
                if isinstance(value, str) and value:
                    metadata[key] = value
            if "rubric_refined" in per_pair_rubric_summary:
                metadata["rubric_refined"] = bool(
                    per_pair_rubric_summary["rubric_refined"]
                )
            # modify_code schema anchoring: surface the observable
            # schema facts the rubric used so a human reading the
            # YAML can see which keys / loop shape the eval anchors
            # on (and debug cases where the extractor produced no
            # hints).
            for key in (
                "schema_anchor_has_hints",
                "schema_anchor_has_strong_schema",
                "schema_anchor_subscript_keys",
                "schema_anchor_loop_variable",
                "schema_anchor_iterable_variable",
                "schema_anchor_source_functions",
                "schema_fail_conditions",
                "regression_intent_detected",
                "regression_intent_category",
                "regression_intent_trigger_reason",
                "regression_intent_matched_phrase",
                "regression_intent_preserved_subject",
            ):
                if key in per_pair_rubric_summary:
                    metadata[key] = per_pair_rubric_summary[key]
        entry: dict[str, Any] = {
            "vars": {"prompt": prompt_text},
            "metadata": metadata,
        }
        raw_response = pair.get("response", "")
        if judge_provider is not None:
            if artifact is not None:
                asserts = generate_open_ended_assertions(
                    judge_provider,
                    artifact=artifact,
                    rubric_override=per_pair_rubric_override,
                )
            else:
                per_pair_diff_aware = diff_aware and has_context
                per_pair_patch = patch_mode and has_context
                asserts = generate_open_ended_assertions(
                    judge_provider,
                    diff_aware=per_pair_diff_aware,
                    patch_mode=per_pair_patch,
                )
        else:
            asserts = (
                generate_assertions(raw_response) if isinstance(raw_response, str) else []
            )
        if asserts:
            entry["assert"] = asserts
        tests.append(entry)

        _log_test_rendering(
            pair_index=len(tests) - 1,
            artifact=artifact,
            metadata=metadata,
            prompt_text=prompt_text,
            is_agentic=is_agentic,
            replay_target=replay_target,
        )

    # Top-level prompt template.
    #
    # For text-only agentic replay every per-test ``vars.prompt`` already
    # carries its own artifact-specific contract (``## Task`` +
    # ``## Required output format`` block assembled by
    # :func:`tap.replay.format_agentic_prompt`).  Wrapping those tests in
    # ``AGENTIC_PREFIX`` here produced a double-framed prompt whose first
    # seven lines were generic "continue the session" prose — the literal
    # header the caller complained about.  The strict per-artifact
    # contract is the ONLY framing we want the model to see, so we emit
    # a bare ``{{prompt}}`` passthrough for the text-only path.
    #
    # The legacy ``tool_agent`` target keeps ``AGENTIC_PREFIX`` because
    # its per-test prompts are NOT self-contained: they dump the raw
    # session (files / tool output / reasoning) and rely on the wrapper
    # to tell the model how to react.  ``oneshot`` keeps
    # ``SINGLE_SHOT_PREFIX`` for the same reason.
    if is_agentic:
        if replay_target == REPLAY_TARGET_TEXT_ONLY:
            prefix = ""
        else:
            prefix = AGENTIC_PREFIX
    else:
        prefix = SINGLE_SHOT_PREFIX
    if patch_mode:
        prefix += DIFF_OUTPUT_INSTRUCTION
    prompt_template = prefix + "{{prompt}}" if prefix else "{{prompt}}"

    _log_prompt_wiring(tests, prompt_template)

    doc: dict[str, Any] = {
        "description": "Morph trace evaluation",
        "providers": providers,
        "prompts": [prompt_template],
        "tests": tests,
    }

    text = yaml.dump(
        doc,
        Dumper=_PromptfooDumper,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
        width=4096,
    )

    _validate_serialized_yaml(text, tests=tests, prompt_template=prompt_template)
    if judge_provider is not None:
        header = (
            "# NOTE: Assertions use llm-rubric for open-ended coding prompts.\n"
            "# Judge provider credentials are read from environment variables only.\n"
        )
    else:
        header = (
            "# NOTE: Assertions are heuristic and derived from original responses.\n"
            "# They are intended to catch obvious failures, not enforce exact correctness.\n"
        )
    if is_agentic:
        if replay_target == REPLAY_TARGET_TEXT_ONLY:
            header += (
                "# Replay mode: agentic (text-only target).\n"
                "# Prompts are classified per artifact (create/modify/fix/\n"
                "# diagnose) and OPEN with a strict \"Return ONLY …\"\n"
                "# contract so a plain text completion can answer them\n"
                "# fairly — no tool execution required.\n"
            )
            if not include_create_code:
                header += (
                    "# CREATE_CODE turns are excluded from this eval; "
                    "pass --include-create-code to include them.\n"
                )
            if excluded_create_code:
                header += (
                    f"# Excluded {excluded_create_code} CREATE_CODE "
                    "turn(s) from this eval.\n"
                )
        else:
            header += (
                "# Replay mode: agentic (tool-agent target).\n"
                "# Prompts render the full OpenCode session context for a\n"
                "# tool-using evaluator.  NOT fair for a text-only model.\n"
            )
    return header + text.rstrip() + "\n"
