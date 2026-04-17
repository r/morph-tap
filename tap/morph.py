"""Morph CLI subprocess interaction — backward-compatibility shim.

All Morph interaction is now handled by :class:`~tap.morph_adapter.MorphClient`.
This module re-exports the legacy API for backward compatibility.
"""

from __future__ import annotations

import logging
from pathlib import Path

from tap.morph_adapter import MorphClient

logger = logging.getLogger(__name__)

_MORPH_WORKSPACE: str | None = None
_CLIENT: MorphClient | None = None


def _get_client() -> MorphClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = MorphClient(workspace=_MORPH_WORKSPACE)
    return _CLIENT


def set_morph_workspace(workspace_path: str | None) -> None:
    """Set Morph workspace path used for subprocess calls."""
    global _MORPH_WORKSPACE, _CLIENT
    if workspace_path is None:
        _MORPH_WORKSPACE = None
    else:
        _MORPH_WORKSPACE = str(Path(workspace_path).expanduser().resolve())
    _CLIENT = MorphClient(workspace=_MORPH_WORKSPACE)
    logger.debug("event=morph_workspace_set workspace=%s", _MORPH_WORKSPACE)


def get_morph_workspace() -> str | None:
    """Return the current Morph workspace path, or None."""
    return _MORPH_WORKSPACE


def ensure_morph_on_path() -> bool:
    return MorphClient.ensure_available()


def morph_list_runs() -> str | None:
    """Legacy: return raw output of ``morph run list``."""
    client = _get_client()
    hashes = client.list_runs()
    if hashes is None:
        return None
    return "\n".join(hashes)


def morph_run_show_json(run_hash: str) -> str | None:
    """Legacy: return raw JSON string from ``morph run show``."""
    return _get_client()._run(["run", "show", run_hash, "--json"])


def morph_show_trace(trace_hash: str) -> str | None:
    """Legacy: return raw JSON string from ``morph show``."""
    return _get_client()._run(["show", trace_hash])
