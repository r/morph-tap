"""LLM-based rubric refinement.

The deterministic rubric builders in :mod:`tap.rubric_builders` produce
reasonable drafts — VALID / INVALID breakdowns, PASS criteria, explicit
Reject ONLY conditions — but they are still templated prose built from
heuristics.  Empirically we have seen LLM-as-a-judge scoring jump from
"grades shape" to "grades semantics" only once the rubric names the
concrete construct that must change and the concrete behaviour that
must result.  The gap between a generic draft and a code-aware rubric
is what this module closes.

Flow
----

1. ``tap.rubric_builders`` builds a deterministic draft.
2. :func:`refine_rubric` asks an OpenAI model to rewrite the draft in
   the light of the actual task + code context.
3. The refined rubric replaces the draft in the exported YAML.

Refinement is best-effort: any error (missing API key, network hiccup,
rate limit, non-string response) falls back to the deterministic draft
so that a broken network does not break ``tap extract``.

Caching
-------

Refined rubrics are cached on disk keyed by a stable hash of the
``(prompt, code_context, draft_rubric, model)`` tuple.  The cache lives
under ``.morph/rubric_cache/`` when the workspace is a Morph repo,
falling back to ``~/.cache/tap/rubric_cache/`` otherwise.  This avoids
repeated LLM calls on `tap extract` reruns that produce the same
drafts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_REFINEMENT_MODEL = "gpt-5.4"
DEFAULT_OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
_OPENAI_CHAT_COMPLETIONS_URL = "https://api.openai.com/v1/chat/completions"
_REQUEST_TIMEOUT_SECS = 60.0
_CACHE_DIR_ENV = "TAP_RUBRIC_CACHE_DIR"

# Transient HTTP errors worth retrying before giving up.  The refiner is
# best-effort so we keep this small; callers always have the deterministic
# rubric as a fallback.
_RETRY_HTTP_STATUSES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_MAX_RETRIES = 2
_RETRY_BACKOFF_SECS = 1.0


_REFINE_SYSTEM_PROMPT = (
    "You are improving a grading rubric for a code task. "
    "Rewrite rubrics so an LLM-as-judge can distinguish valid "
    "from invalid constructs precisely. The refined rubric must "
    "be consistent with the task's required output format: do not "
    "require any evidence, artifact, or narration that cannot "
    "appear in the response the model is allowed to return. "
    "Return only the rubric text."
)


_OUTPUT_FORMAT_JUDGING_GUIDANCE: dict[str, str] = {
    "unified_diff": (
        "The required output is a unified diff — `---` / `+++` / `@@` "
        "headers plus the patch body. The judge can ONLY inspect the "
        "diff itself. Grade on properties visible in the diff:\n"
        "- diff-ness (headers + hunk structure are recognisable)\n"
        "- the diff targets the correct file / function / region\n"
        "- the requested semantic change is present in the patch\n"
        "- unrelated code outside the targeted region is not touched\n"
        "- locality and relevance of the edit\n"
        "Do NOT require CLI transcripts, expected-output blocks, "
        "prose explanations, root-cause write-ups, command demos, "
        "add/list evidence, or test-rerun confirmations. The prompt "
        "explicitly forbids those in the response; a rubric that "
        "demands them would force a contradiction with the output "
        "contract."
    ),
    "function_only": (
        "The required output is the complete corrected function source "
        "— no diff, no full file, no prose, no fences. Grade on "
        "properties visible in the returned function:\n"
        "- the response is a single function definition with the "
        "target name (or the clearly equivalent entry point)\n"
        "- the invalid construct has been removed or corrected\n"
        "- every construct listed as VALID in the starting code is "
        "preserved inside the returned function\n"
        "- the function restores the intended behavior\n"
        "Do NOT require unified-diff markers, full-file content, "
        "prose explanations, CLI transcripts, expected-output blocks, "
        "or test-rerun confirmations. The response must not contain "
        "any of those per the output contract."
    ),
    "source_files": (
        "The required output is one or more complete source files "
        "using the `--- <path> ---` file-block format. Grade on "
        "properties visible in those file blocks:\n"
        "- every required file path is present\n"
        "- each file's contents implement the requested behavior\n"
        "- no files outside the required list are emitted\n"
        "Do NOT require prose explanations, unified diffs, or CLI "
        "transcripts."
    ),
    "diagnosis_plus_snippet": (
        "The required output is a short diagnosis followed by a "
        "single fenced code block with the corrected snippet. Grade "
        "on properties visible in those two parts only. Do NOT "
        "require CLI transcripts, full-file dumps, or test-rerun "
        "confirmations."
    ),
}


def _format_prohibitions_block(prohibitions: tuple[str, ...] | list[str] | None) -> str:
    """Render an explicit "Do NOT require …" list for the refiner prompt."""
    if not prohibitions:
        return ""
    lines = "\n".join(f"- {p}" for p in prohibitions)
    return (
        "HARD RULE — the refined rubric MUST NOT require any of the "
        "following, because the prompt's output contract forbids the "
        "response from containing them:\n"
        f"{lines}\n\n"
    )


def _build_refinement_user_prompt(
    *,
    prompt: str,
    code_context: str,
    draft_rubric: str,
    artifact_type: str,
    required_output_format: str | None = None,
    output_prohibitions: tuple[str, ...] | list[str] | None = None,
) -> str:
    """Assemble the user-content prompt sent to the refinement model.

    The prompt is deliberately output-format-aware: it tells the
    refiner which response shape the model is allowed to return and
    enumerates the evidence the rubric must NOT require, so refined
    rubrics never demand prose / transcripts / test reruns when the
    output contract is, e.g., a unified diff.
    """
    code_block = code_context.strip() or "(no starting code was provided)"
    fmt_label = (required_output_format or "unspecified").strip()
    fmt_guidance = _OUTPUT_FORMAT_JUDGING_GUIDANCE.get(fmt_label, "")
    if fmt_guidance:
        fmt_section = (
            "REQUIRED OUTPUT FORMAT:\n"
            f"{fmt_label}\n\n"
            "OUTPUT-FORMAT JUDGING GUIDANCE:\n"
            f"{fmt_guidance}\n\n"
        )
    else:
        fmt_section = (
            "REQUIRED OUTPUT FORMAT:\n"
            f"{fmt_label}\n\n"
        )
    prohibitions_block = _format_prohibitions_block(output_prohibitions)

    return (
        "You are improving a grading rubric for a code task.\n\n"
        "TASK:\n"
        f"{prompt.strip()}\n\n"
        "CODE CONTEXT:\n"
        f"{code_block}\n\n"
        "DRAFT RUBRIC:\n"
        f"{draft_rubric.strip()}\n\n"
        "ARTIFACT TYPE:\n"
        f"{artifact_type.strip() or 'unspecified'}\n\n"
        f"{fmt_section}"
        f"{prohibitions_block}"
        "Rewrite the rubric to be:\n"
        "- more precise about what must change\n"
        "- more precise about what must remain unchanged\n"
        "- explicitly distinguish valid vs invalid constructs\n"
        "- clearly define PASS vs FAIL conditions\n"
        "- avoid vague language like \"fix the bug\"\n"
        "- focus on semantic correctness, not formatting\n"
        "- stay within what the required output format can carry; "
        "do not smuggle prose / transcript / rerun requirements "
        "back in through PASS criteria\n\n"
        "Return ONLY the improved rubric text.\n"
        "- do not add explanations\n"
        "- do not include markdown fences\n"
        "- produce final rubric only\n"
    )


def _rubric_cache_key(
    *,
    prompt: str,
    code_context: str,
    draft_rubric: str,
    artifact_type: str,
    model: str,
    required_output_format: str | None = None,
    output_prohibitions: tuple[str, ...] | list[str] | None = None,
) -> str:
    """Hash inputs that affect the refined rubric.

    ``required_output_format`` and ``output_prohibitions`` are part of
    the key because they change the refiner's user prompt — two draft
    rubrics that only differ by output contract must produce two
    distinct cache entries.
    """
    payload = json.dumps(
        {
            "prompt": prompt,
            "code_context": code_context,
            "draft_rubric": draft_rubric,
            "artifact_type": artifact_type,
            "model": model,
            "required_output_format": required_output_format or "",
            "output_prohibitions": list(output_prohibitions or ()),
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _default_cache_dir() -> Path:
    """Return the cache directory for refined rubrics.

    Order of preference:

    1. ``TAP_RUBRIC_CACHE_DIR`` env var (tests / advanced users).
    2. ``.morph/rubric_cache`` under the current workspace when that
       directory exists (keeps rubric caches alongside the rest of the
       Morph VCS metadata).
    3. ``~/.cache/tap/rubric_cache`` as a last-resort fallback.
    """
    override = os.environ.get(_CACHE_DIR_ENV)
    if override:
        return Path(override).expanduser()
    morph_dir = Path.cwd() / ".morph"
    if morph_dir.is_dir():
        return morph_dir / "rubric_cache"
    return Path.home() / ".cache" / "tap" / "rubric_cache"


class RubricCache:
    """Tiny on-disk cache for refined rubrics, keyed by content hash."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._dir = cache_dir or _default_cache_dir()

    @property
    def directory(self) -> Path:
        return self._dir

    def get(self, key: str) -> str | None:
        path = self._dir / f"{key}.txt"
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            logger.debug("event=rubric_cache_read_failed key=%s err=%s", key, exc)
            return None

    def put(self, key: str, value: str) -> None:
        # Atomic write: serialize to a temp file in the same directory, then
        # `os.replace` into place.  A crash mid-write leaves the old entry
        # (or no entry) intact rather than a truncated file that would be
        # returned as a valid refined rubric on the next run.
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            target = self._dir / f"{key}.txt"
            fd, tmp_path = tempfile.mkstemp(
                prefix=f"{key}.", suffix=".tmp", dir=str(self._dir)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(value)
                os.replace(tmp_path, target)
            except Exception:
                # Best-effort cleanup; don't mask the original error.
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
        except OSError as exc:
            logger.debug("event=rubric_cache_write_failed key=%s err=%s", key, exc)


def _call_openai_chat(
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
    """Send a minimal chat-completions request and return the reply text.

    Uses ``urllib`` so we do not take a runtime dependency on the
    ``openai`` Python client; the surface we need is one POST to
    ``/v1/chat/completions``.
    """
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        _OPENAI_CHAT_COMPLETIONS_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    attempt = 0
    last_exc: Exception | None = None
    while attempt <= _MAX_RETRIES:
        try:
            with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT_SECS) as resp:
                raw = resp.read()
            break
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in _RETRY_HTTP_STATUSES:
                raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
        attempt += 1
        if attempt > _MAX_RETRIES:
            assert last_exc is not None  # type narrowing for mypy
            raise last_exc
        time.sleep(_RETRY_BACKOFF_SECS * (2 ** (attempt - 1)))
    decoded = json.loads(raw.decode("utf-8"))
    choices = decoded.get("choices") or []
    if not choices:
        raise RuntimeError("OpenAI response had no choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("OpenAI response had empty content")
    return content.strip()


def _strip_markdown_fences(text: str) -> str:
    """Remove a leading/trailing ```...``` fence if the model added one."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) < 2:
        return stripped
    # Drop opening fence (may have a language tag).
    first = lines[0].strip()
    if not first.startswith("```"):
        return stripped
    body = lines[1:]
    if body and body[-1].strip().startswith("```"):
        body = body[:-1]
    return "\n".join(body).strip()


def refine_rubric(
    prompt: str,
    code_context: str,
    draft_rubric: str,
    artifact_type: str,
    *,
    required_output_format: str | None = None,
    output_prohibitions: tuple[str, ...] | list[str] | None = None,
    model: str = DEFAULT_REFINEMENT_MODEL,
    api_key_env_var: str = DEFAULT_OPENAI_API_KEY_ENV,
    cache: RubricCache | None = None,
    client: Any | None = None,
) -> tuple[str, bool]:
    """Refine ``draft_rubric`` using an LLM, with deterministic fallback.

    ``required_output_format`` and ``output_prohibitions`` make the
    refinement *output-contract-aware*: the refiner is told exactly
    which response shape the model is allowed to return and which
    kinds of evidence the rubric must therefore not require.  These
    are also mixed into the cache key so different contracts produce
    distinct cached refinements.

    ``client`` is an optional callable with signature
    ``client(*, api_key, model, system_prompt, user_prompt) -> str``
    used in tests to avoid real network calls.  When ``client`` is
    ``None`` the real OpenAI chat-completions endpoint is called.

    Returns ``(rubric_text, refined)``:

    * on success, ``(refined_text, True)``;
    * on any failure (missing key, network error, empty response),
      ``(draft_rubric, False)`` — the caller keeps the deterministic
      rubric so ``tap extract`` never fails because refinement
      hiccupped.
    """
    if not isinstance(draft_rubric, str) or not draft_rubric.strip():
        return draft_rubric, False

    prohibitions_tuple: tuple[str, ...] = tuple(output_prohibitions or ())

    cache_obj = cache if cache is not None else RubricCache()
    key = _rubric_cache_key(
        prompt=prompt or "",
        code_context=code_context or "",
        draft_rubric=draft_rubric,
        artifact_type=artifact_type or "",
        model=model,
        required_output_format=required_output_format,
        output_prohibitions=prohibitions_tuple,
    )
    cached = cache_obj.get(key)
    if cached is not None and cached.strip():
        logger.debug("event=rubric_refine_cache_hit key=%s", key)
        return cached, True

    api_key = os.environ.get(api_key_env_var, "").strip()
    if not api_key:
        logger.info(
            "event=rubric_refine_skipped reason=missing_api_key env_var=%s",
            api_key_env_var,
        )
        return draft_rubric, False

    user_prompt = _build_refinement_user_prompt(
        prompt=prompt or "",
        code_context=code_context or "",
        draft_rubric=draft_rubric,
        artifact_type=artifact_type or "",
        required_output_format=required_output_format,
        output_prohibitions=prohibitions_tuple,
    )
    call = client if client is not None else _call_openai_chat

    try:
        raw = call(
            api_key=api_key,
            model=model,
            system_prompt=_REFINE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
        logger.warning(
            "event=rubric_refine_failed model=%s err=%s", model, exc
        )
        return draft_rubric, False
    except Exception as exc:  # noqa: BLE001
        # Defensive: a refinement failure must never crash extract.
        logger.warning(
            "event=rubric_refine_unexpected_error model=%s err=%s", model, exc
        )
        return draft_rubric, False

    if not isinstance(raw, str) or not raw.strip():
        logger.warning("event=rubric_refine_empty_response model=%s", model)
        return draft_rubric, False

    refined = _strip_markdown_fences(raw)
    if not refined:
        return draft_rubric, False

    cache_obj.put(key, refined)
    logger.info(
        "event=rubric_refine_success model=%s artifact=%s draft_len=%d refined_len=%d",
        model,
        artifact_type or "none",
        len(draft_rubric),
        len(refined),
    )
    return refined, True
