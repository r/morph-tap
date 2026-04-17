"""Tests for MorphClient and backward-compat morph module."""

from __future__ import annotations

from unittest.mock import patch

from tap.morph import morph_list_runs, set_morph_workspace
from tap.morph_adapter import MorphClient


def test_morph_client_sets_workspace_env_when_configured(tmp_path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    workspace_resolved = str(workspace.resolve())
    client = MorphClient(workspace=str(workspace))

    with patch("tap.morph_adapter.run_command", return_value="hash1\nhash2\n") as mock_run:
        hashes = client.list_runs()

    assert hashes == ["hash1", "hash2"]
    mock_run.assert_called_once()
    assert mock_run.call_args.args[0] == ["morph", "run", "list"]
    assert mock_run.call_args.kwargs["env"] == {
        "MORPH_WORKSPACE": workspace_resolved
    }
    assert mock_run.call_args.kwargs["cwd"] == workspace_resolved


def test_morph_client_does_not_set_workspace_env_by_default() -> None:
    client = MorphClient(workspace=None)

    with patch("tap.morph_adapter.run_command", return_value="hash1\n") as mock_run:
        hashes = client.list_runs()

    assert hashes == ["hash1"]
    mock_run.assert_called_once_with(["morph", "run", "list"], env=None, cwd=None)


def test_morph_client_relative_path_is_resolved(monkeypatch, tmp_path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(tmp_path)

    client = MorphClient(workspace="workspace")
    resolved = str(workspace.resolve())
    assert client.workspace == resolved

    with patch("tap.morph_adapter.run_command", return_value="h\n") as mock_run:
        client.list_runs()

    mock_run.assert_called_once_with(
        ["morph", "run", "list"],
        env={"MORPH_WORKSPACE": resolved},
        cwd=resolved,
    )


def test_legacy_morph_list_runs_delegates_to_client(tmp_path) -> None:
    """Backward-compat shim still works."""
    workspace = tmp_path / "repo"
    workspace.mkdir()

    with patch("tap.morph_adapter.run_command", return_value="a\nb\n"):
        set_morph_workspace(str(workspace))
        try:
            out = morph_list_runs()
        finally:
            set_morph_workspace(None)

    assert out == "a\nb"


def test_legacy_morph_list_runs_returns_none_on_failure() -> None:
    with patch("tap.morph_adapter.run_command", return_value=None):
        set_morph_workspace(None)
        assert morph_list_runs() is None
