"""Morph adapter: single integration point between tap and the Morph CLI.

This module owns ALL Morph CLI interaction and trace-format understanding.
The rest of tap works exclusively with normalized data structures produced here.

Architecture boundary:
    Morph owns: recording, storage, object retrieval, trace format
    This adapter owns: calling Morph, parsing trace JSON, grouping turns
    tap owns: filtering, dedup, sampling, promptfoo generation

When Morph exposes higher-level APIs (structured turn extraction, replay
export, session summaries), only this module needs to change.  All current
trace parsing is marked as FALLBACK/LEGACY and isolated behind the public
methods of MorphClient.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import click

from tap.utils import run_command, safe_json_loads

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Normalized data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Turn:
    """A single prompt/response turn extracted from a Morph trace."""

    prompt: str
    response: str
    timestamp: str
    trace_hash: str
    file_context: list[dict[str, str]] = field(default_factory=list)
    agentic_context: dict[str, Any] = field(default_factory=dict)

    def to_pair(self) -> dict[str, Any]:
        """Convert to the legacy pair dict used by downstream tap modules."""
        pair: dict[str, Any] = {
            "prompt": self.prompt,
            "response": self.response,
            "timestamp": self.timestamp,
            "trace_hash": self.trace_hash,
        }
        if self.file_context:
            pair["file_context"] = self.file_context
        if self.agentic_context:
            pair["agentic_context"] = self.agentic_context
        return pair


@dataclass(frozen=True)
class CollectResult:
    """Outcome of collecting runs/traces and extracting pairs."""

    run_hashes: list[str]
    runs_with_trace: int
    traces_loaded: int
    traces_after_date_filter: int
    skipped_runs: int
    skipped_traces: int
    trace_timestamps_utc: list[datetime]
    pairs: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Trace-parsing primitives (LEGACY FALLBACK)
#
# These implement local trace understanding.  When Morph adds a native
# turn-extraction or replay-export API, replace calls to these with the
# Morph-native equivalent.
# ---------------------------------------------------------------------------

_USER_KINDS = frozenset({"prompt", "user"})
_ASSISTANT_KINDS = frozenset({"response", "assistant"})
_FILE_READ_KINDS = frozenset({"file_read"})
_FILE_EDIT_KINDS = frozenset({"file_edit"})
_TOOL_CALL_KINDS = frozenset({"tool_call", "tool_result", "tool_output"})
_ERROR_KINDS = frozenset({"error", "diagnostic"})

# Matches short bare continuation phrases (exact) and longer agent-control
# workflow prompts that start with a continuation directive followed by an
# "or clarify" fallback.  The DOTALL flag lets .* span newlines so multi-line
# orchestration messages are also caught.
_CONTINUE_RE = re.compile(
    r"^(?:"
    r"(?:continue|go ahead|keep going|proceed)\.?"   # short exact phrases
    r"|continue if you have next steps.*"             # agent-control prefix + any suffix
    r")$",
    re.IGNORECASE | re.DOTALL,
)


def _event_sort_key(index: int, event: Any) -> tuple[float, int]:
    if not isinstance(event, dict):
        return (float("inf"), index)
    seq = event.get("seq")
    if type(seq) is bool:
        return (float(index), index)
    if isinstance(seq, (int, float)):
        return (float(seq), index)
    return (float(index), index)


def _extract_text(event: dict) -> str:
    payload = event.get("payload")
    if isinstance(payload, dict):
        raw = payload.get("text")
        if isinstance(raw, str):
            return raw.strip()
    return ""


def _text_from_event(event: dict) -> str:
    """Extract text content from an event's payload (multiple field names)."""
    payload = event.get("payload")
    if isinstance(payload, dict):
        for key in ("text", "content", "output", "message"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _tool_summary(event: dict) -> str | None:
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return None
    kind = event.get("kind", "")
    name = payload.get("name", payload.get("tool", ""))
    text = _text_from_event(event)
    if kind == "tool_call":
        args = payload.get("arguments", payload.get("args", ""))
        if isinstance(args, dict):
            import json
            args = json.dumps(args, ensure_ascii=False)[:200]
        elif isinstance(args, str):
            args = args[:200]
        else:
            args = ""
        label = f"Tool call: {name}" if name else "Tool call"
        return f"{label}({args})" if args else label
    if text:
        label = f"Tool output ({name})" if name else "Tool output"
        return f"{label}: {text}"
    return None


def _extract_file_from_event(event: dict) -> tuple[str, str] | None:
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return None
    path = payload.get("path")
    if not isinstance(path, str) or not path.strip():
        return None
    content = payload.get("content")
    if content is None:
        content = payload.get("text")
    if not isinstance(content, str):
        return None
    return path.strip(), content


def _parse_iso_to_utc(s: str) -> datetime | None:
    raw = s.strip()
    if not raw:
        return None
    try:
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _trace_first_event_ts(trace_json: dict) -> datetime | None:
    events = trace_json.get("events")
    if not isinstance(events, list) or not events:
        return None
    first = events[0]
    if not isinstance(first, dict):
        return None
    raw = first.get("ts")
    if not isinstance(raw, str):
        return None
    return _parse_iso_to_utc(raw)


def _sort_events(events: list) -> list[dict]:
    ordered = sorted(enumerate(events), key=lambda ie: _event_sort_key(ie[0], ie[1]))
    return [ev for _, ev in ordered]


def _extract_file_context_from_events(
    sorted_events: list[dict],
    turn_end: int,
    *,
    include_edits: bool = False,
    max_files: int = 5,
) -> list[dict]:
    """LEGACY FALLBACK: scan trace events for file_read/file_edit."""
    allowed = _FILE_READ_KINDS | _FILE_EDIT_KINDS if include_edits else _FILE_READ_KINDS
    by_path: dict[str, tuple[int, str, str]] = {}
    for i in range(min(turn_end, len(sorted_events))):
        ev = sorted_events[i]
        if not isinstance(ev, dict) or ev.get("kind") not in allowed:
            continue
        result = _extract_file_from_event(ev)
        if result is None:
            continue
        path, content = result
        by_path[path] = (i, path, content)
    entries = sorted(by_path.values(), key=lambda t: t[0], reverse=True)
    return [{"path": p, "content": c} for _, p, c in entries[:max_files]]


def _extract_agentic_context_from_events(
    sorted_events: list[dict],
    turn_start: int,
    prev_turn_start: int | None,
    *,
    max_prior_turns: int = 3,
    max_tool_outputs: int = 10,
) -> dict[str, Any]:
    """LEGACY FALLBACK: scan trace events for agentic context."""
    window_start = prev_turn_start if prev_turn_start is not None else 0
    file_reads: list[dict[str, str]] = []
    tool_outputs: list[str] = []
    prior_assistant: list[str] = []
    errors: list[str] = []
    seen_paths: set[str] = set()

    for i in range(min(turn_start, len(sorted_events))):
        ev = sorted_events[i]
        if not isinstance(ev, dict) or ev.get("kind") not in _FILE_READ_KINDS:
            continue
        payload = ev.get("payload")
        if not isinstance(payload, dict):
            continue
        path = payload.get("path")
        content = payload.get("content", payload.get("text", ""))
        if not isinstance(path, str) or not path.strip():
            continue
        if not isinstance(content, str):
            continue
        path = path.strip()
        if path in seen_paths:
            continue
        seen_paths.add(path)
        file_reads.append({"path": path, "content": content})

    for i in range(max(window_start, 0), min(turn_start, len(sorted_events))):
        ev = sorted_events[i]
        if not isinstance(ev, dict):
            continue
        kind = ev.get("kind", "")
        if kind in _TOOL_CALL_KINDS:
            summary = _tool_summary(ev)
            if summary and len(tool_outputs) < max_tool_outputs:
                tool_outputs.append(summary)
        elif kind in _ASSISTANT_KINDS:
            text = _text_from_event(ev)
            if text:
                prior_assistant.append(text)
        elif kind in _ERROR_KINDS:
            text = _text_from_event(ev)
            if text:
                errors.append(text)

    if max_prior_turns and len(prior_assistant) > max_prior_turns:
        prior_assistant = prior_assistant[-max_prior_turns:]

    ctx: dict[str, Any] = {}
    if file_reads:
        ctx["file_reads"] = file_reads
    if tool_outputs:
        ctx["tool_outputs"] = tool_outputs
    if prior_assistant:
        ctx["prior_assistant"] = prior_assistant
    if errors:
        ctx["errors"] = errors
    return ctx


def _extract_turns_from_trace(
    trace_json: dict,
    trace_hash: str,
    *,
    include_file_context: bool = False,
    include_edits: bool = False,
    max_context_files: int = 5,
    replay_mode: str = "oneshot",
) -> list[Turn]:
    """LEGACY FALLBACK: extract turns by parsing raw trace events.

    This is the core trace-understanding logic that should eventually be
    replaced by a Morph-native turn extraction API.
    """
    events = trace_json.get("events")
    if not isinstance(events, list):
        return []

    sorted_events = _sort_events(events)
    user_indices: list[int] = []
    for i, ev in enumerate(sorted_events):
        if isinstance(ev, dict) and ev.get("kind") in _USER_KINDS:
            user_indices.append(i)

    turns: list[Turn] = []
    for pos, ui in enumerate(user_indices):
        ev = sorted_events[ui]
        prompt_text = _extract_text(ev)
        if not prompt_text or _CONTINUE_RE.match(prompt_text.strip()):
            continue

        ts = ev.get("ts")
        ts_str = ts if isinstance(ts, str) else ""
        end = user_indices[pos + 1] if pos + 1 < len(user_indices) else len(sorted_events)

        response_parts: list[str] = []
        for j in range(ui + 1, end):
            nxt = sorted_events[j]
            if not isinstance(nxt, dict) or nxt.get("kind") not in _ASSISTANT_KINDS:
                continue
            part = _extract_text(nxt)
            if part:
                response_parts.append(part)

        if not response_parts:
            continue

        file_ctx: list[dict] = []
        if include_file_context:
            file_ctx = _extract_file_context_from_events(
                sorted_events, end,
                include_edits=include_edits, max_files=max_context_files,
            )

        agentic_ctx: dict = {}
        if replay_mode == "agentic":
            prev_ui = user_indices[pos - 1] if pos > 0 else None
            agentic_ctx = _extract_agentic_context_from_events(
                sorted_events, ui, prev_ui,
            )

        turns.append(Turn(
            prompt=prompt_text,
            response="\n\n".join(response_parts),
            timestamp=ts_str,
            trace_hash=trace_hash,
            file_context=file_ctx,
            agentic_context=agentic_ctx,
        ))

    return turns


# ---------------------------------------------------------------------------
# MorphClient
# ---------------------------------------------------------------------------


class MorphClient:
    """Adapter for all Morph CLI interaction.

    This is the single integration point between tap and Morph.
    All Morph-format-specific logic lives here or in the private
    fallback helpers above.

    Usage::

        client = MorphClient(workspace="/path/to/repo")
        result = client.collect_pairs(since_dt, until_dt, replay_mode="agentic")
        pairs = result.pairs  # ready for filter → dedupe → sample → promptfoo
    """

    def __init__(self, workspace: str | None = None):
        if workspace is not None:
            self._workspace: str | None = str(Path(workspace).expanduser().resolve())
        else:
            self._workspace = None
        logger.debug(
            "event=morph_client_init workspace=%s", self._workspace,
        )

    @property
    def workspace(self) -> str | None:
        return self._workspace

    # -- CLI helpers ----------------------------------------------------------

    @staticmethod
    def ensure_available() -> bool:
        """Check that the morph binary is on PATH."""
        if shutil.which("morph"):
            return True
        logger.warning("event=morph_unavailable reason=not_on_path")
        click.echo(
            "Error: `morph` is not installed or not on your PATH. "
            "Install the Morph CLI and ensure it is available in your shell.",
            err=True,
        )
        return False

    def _run(self, args: list[str]) -> str | None:
        cmd = ["morph", *args]
        env = None
        cwd = None
        if self._workspace:
            env = {"MORPH_WORKSPACE": self._workspace}
            cwd = self._workspace
        logger.debug(
            "event=morph_command cmd='%s' workspace=%s",
            " ".join(cmd), self._workspace,
        )
        result = run_command(cmd, env=env, cwd=cwd)
        if result is not None:
            logger.debug(
                "event=morph_command_ok cmd='%s' output_bytes=%d",
                " ".join(cmd), len(result),
            )
        return result

    # -- Run / trace access ---------------------------------------------------

    def list_runs(self) -> list[str] | None:
        """Return run hashes, or None on failure."""
        out = self._run(["run", "list"])
        if out is None:
            return None
        hashes = [line.strip() for line in out.splitlines() if line.strip()]
        logger.info("event=runs_listed count=%d source=morph_cli", len(hashes))
        return hashes

    def get_run_json(self, run_hash: str) -> dict | None:
        """Fetch run metadata as a dict."""
        out = self._run(["run", "show", run_hash, "--json"])
        if out is None:
            return None
        return safe_json_loads(out)

    def get_trace_json(self, trace_hash: str) -> dict | None:
        """Fetch raw trace JSON from Morph object store.

        Currently uses ``morph show <hash>`` which returns the full trace
        object.  This is LEGACY FALLBACK — when Morph provides a structured
        trace API, this method should prefer it.
        """
        out = self._run(["show", trace_hash])
        if out is None:
            return None
        return safe_json_loads(out)

    # -- Turn extraction (delegates to fallback) ------------------------------

    def extract_turns(
        self,
        trace_json: dict,
        trace_hash: str,
        **kwargs: Any,
    ) -> list[Turn]:
        """Extract turns from a trace.

        Currently uses local trace parsing (LEGACY FALLBACK).
        When Morph exposes a native turn-extraction or replay-export API,
        this method will delegate to it instead, and the fallback logic
        above can be removed.
        """
        logger.debug(
            "event=extract_turns trace=%s method=legacy_fallback",
            trace_hash[:8],
        )
        return _extract_turns_from_trace(trace_json, trace_hash, **kwargs)

    # -- High-level pipeline --------------------------------------------------

    def collect_pairs(
        self,
        since_dt: datetime | None = None,
        until_dt: datetime | None = None,
        *,
        include_file_context: bool = False,
        include_edits: bool = False,
        max_context_files: int = 5,
        replay_mode: str = "oneshot",
    ) -> CollectResult | None:
        """Full pipeline: list runs → fetch traces → date filter → extract pairs.

        This is the primary entry point for tap's eval generation pipeline.
        Returns None only if ``morph run list`` fails entirely.
        """
        from tap.time_window import is_within_range

        date_filter_active = since_dt is not None or until_dt is not None

        run_hashes = self.list_runs()
        if run_hashes is None:
            return None

        runs_with_trace = 0
        traces_loaded = 0
        traces_after_date_filter = 0
        skipped_runs = 0
        skipped_traces = 0
        trace_timestamps_utc: list[datetime] = []
        all_pairs: list[dict] = []

        for run_hash in run_hashes:
            short = run_hash[:8]
            logger.info("event=run_processing run=%s...", short)

            run_obj = self.get_run_json(run_hash)
            if run_obj is None:
                logger.warning("event=run_skipped run=%s... reason=fetch_failed", short)
                skipped_runs += 1
                continue

            trace_hash = run_obj.get("trace")
            if not trace_hash or not isinstance(trace_hash, str):
                click.echo(
                    f"Warning: run {short}... has no string `trace` field; skipping.",
                    err=True,
                )
                logger.warning("event=run_skipped run=%s... reason=no_trace_field", short)
                skipped_runs += 1
                continue

            runs_with_trace += 1

            trace_obj = self.get_trace_json(trace_hash)
            if trace_obj is None:
                logger.warning(
                    "event=trace_skipped trace=%s... reason=fetch_failed",
                    trace_hash[:8],
                )
                skipped_traces += 1
                continue

            traces_loaded += 1
            logger.info("event=trace_fetched trace=%s...", trace_hash[:8])

            first_ts = _trace_first_event_ts(trace_obj)
            if date_filter_active:
                if first_ts is None:
                    click.echo(
                        f"Warning: trace {trace_hash[:8]}... has no valid "
                        "first-event timestamp; skipping (date filter).",
                        err=True,
                    )
                    skipped_traces += 1
                    continue
                if not is_within_range(first_ts, since_dt, until_dt):
                    logger.debug(
                        "event=trace_skipped_date trace=%s... ts=%s",
                        trace_hash[:8], first_ts.isoformat(),
                    )
                    skipped_traces += 1
                    continue
                trace_timestamps_utc.append(first_ts)
            else:
                if first_ts is not None:
                    trace_timestamps_utc.append(first_ts)

            traces_after_date_filter += 1
            turns = self.extract_turns(
                trace_obj,
                trace_hash,
                include_file_context=include_file_context,
                include_edits=include_edits,
                max_context_files=max_context_files,
                replay_mode=replay_mode,
            )
            pairs = [t.to_pair() for t in turns]
            all_pairs.extend(pairs)
            logger.info(
                "event=pairs_extracted trace=%s... count=%d",
                trace_hash[:8], len(pairs),
            )

        logger.info("event=collection_complete traces=%d pairs=%d", traces_loaded, len(all_pairs))

        return CollectResult(
            run_hashes=run_hashes,
            runs_with_trace=runs_with_trace,
            traces_loaded=traces_loaded,
            traces_after_date_filter=traces_after_date_filter,
            skipped_runs=skipped_runs,
            skipped_traces=skipped_traces,
            trace_timestamps_utc=trace_timestamps_utc,
            pairs=all_pairs,
        )
