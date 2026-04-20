"""Shared helpers: subprocess, JSON parsing, file I/O."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from typing import Any

import click

logger = logging.getLogger(__name__)

# Default wall-clock timeout for external subprocesses (chiefly the `morph`
# CLI).  Real traces can be large, but five minutes is long enough for any
# realistic single-run fetch while still bounding pathological hangs.
DEFAULT_COMMAND_TIMEOUT_SECS = 300.0


def configure_tap_logging(*, debug: bool) -> None:
    """Attach a stderr handler to the ``tap`` logger (idempotent; updates level)."""
    level = logging.DEBUG if debug else logging.INFO
    tap_logger = logging.getLogger("tap")
    tap_logger.setLevel(level)
    if not tap_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(levelname)s [%(name)s] %(message)s")
        )
        tap_logger.addHandler(handler)
        tap_logger.propagate = False


def run_command(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    timeout: float | None = DEFAULT_COMMAND_TIMEOUT_SECS,
) -> str | None:
    """Run a command; return stdout on success, or None on failure (stderr printed)."""
    run_env = None
    if env is not None:
        run_env = os.environ.copy()
        run_env.update(env)

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=run_env,
            cwd=cwd,
            timeout=timeout,
        )
    except FileNotFoundError:
        logger.warning(
            "event=morph_command_failed reason=executable_not_found cmd=%s cwd=%s",
            " ".join(cmd),
            cwd,
        )
        click.echo(
            "Error: 'morph' executable not found. Is the Morph CLI installed and on your PATH?",
            err=True,
        )
        return None
    except subprocess.TimeoutExpired:
        logger.warning(
            "event=morph_command_failed reason=timeout timeout_secs=%s cmd=%s cwd=%s",
            timeout,
            " ".join(cmd),
            cwd,
        )
        click.echo(
            f"Warning: command timed out after {timeout:.0f}s: {' '.join(cmd)}",
            err=True,
        )
        return None

    if result.returncode != 0:
        logger.warning(
            "event=morph_command_failed exit_code=%d cmd=%s cwd=%s",
            result.returncode,
            " ".join(cmd),
            cwd,
        )
        click.echo(
            f"Warning: command failed (exit {result.returncode}): {' '.join(cmd)}",
            err=True,
        )
        if result.stderr and result.stderr.strip():
            click.echo(result.stderr, err=True, nl=False)
            if not result.stderr.endswith("\n"):
                click.echo(file=sys.stderr)
        return None

    return result.stdout


def safe_json_loads(text: str) -> dict[str, Any] | None:
    """Parse JSON into a dict; on failure print a warning and return None."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        logger.warning("event=json_invalid reason=decode_error detail=%s", e)
        click.echo(f"Warning: JSON parse failed: {e}", err=True)
        return None

    if not isinstance(obj, dict):
        logger.warning(
            "event=json_invalid reason=expected_object got_type=%s",
            type(obj).__name__,
        )
        click.echo(
            f"Warning: expected a JSON object, got {type(obj).__name__}; skipping.",
            err=True,
        )
        return None

    return obj


def write_output(path: str, content: str) -> None:
    """Write ``content`` to ``path`` (UTF-8)."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def short_hash(h: str, width: int = 8) -> str:
    if len(h) <= width:
        return h
    return f"{h[:width]}..."
