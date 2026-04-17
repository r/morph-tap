"""Morph CLI subprocess interaction."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import click

from tap.utils import run_command

logger = logging.getLogger(__name__)
_MORPH_WORKSPACE: str | None = None


def set_morph_workspace(workspace_path: str | None) -> None:
    """Set Morph workspace path used for subprocess calls."""
    global _MORPH_WORKSPACE
    if workspace_path is None:
        _MORPH_WORKSPACE = None
        logger.debug("event=morph_workspace_set workspace=None")
        return
    _MORPH_WORKSPACE = str(Path(workspace_path).expanduser().resolve())
    logger.debug("event=morph_workspace_set workspace=%s", _MORPH_WORKSPACE)


def get_morph_workspace() -> str | None:
    """Return the current Morph workspace path, or None."""
    return _MORPH_WORKSPACE


def _run_morph_command(args: list[str]) -> str | None:
    cmd = ["morph", *args]
    env = None
    cwd = None
    if _MORPH_WORKSPACE:
        env = {"MORPH_WORKSPACE": _MORPH_WORKSPACE}
        cwd = _MORPH_WORKSPACE
    logger.debug(
        "event=morph_command cmd=%s workspace=%s cwd=%s",
        " ".join(cmd),
        _MORPH_WORKSPACE,
        cwd,
    )
    return run_command(cmd, env=env, cwd=cwd)


def ensure_morph_on_path() -> bool:
    if shutil.which("morph"):
        return True
    logger.warning("event=morph_unavailable reason=not_on_path")
    click.echo(
        "Error: `morph` is not installed or not on your PATH. "
        "Install the Morph CLI and ensure it is available in your shell.",
        err=True,
    )
    return False


def morph_list_runs() -> str | None:
    return _run_morph_command(["run", "list"])


def morph_run_show_json(run_hash: str) -> str | None:
    return _run_morph_command(["run", "show", run_hash, "--json"])


def morph_show_trace(trace_hash: str) -> str | None:
    return _run_morph_command(["show", trace_hash])
