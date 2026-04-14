"""Tests for Morph subprocess command wiring."""

from __future__ import annotations

from unittest.mock import patch

from tap.morph import morph_list_runs, set_morph_workspace


def test_morph_list_runs_sets_workspace_env_when_configured() -> None:
    with patch("tap.morph.run_command", return_value="ok") as mock_run:
        set_morph_workspace("/tmp/morph-ws")
        try:
            out = morph_list_runs()
        finally:
            set_morph_workspace(None)

    assert out == "ok"
    mock_run.assert_called_once()
    assert mock_run.call_args.args[0] == ["morph", "run", "list"]
    assert mock_run.call_args.kwargs["env"] == {"MORPH_WORKSPACE": "/tmp/morph-ws"}


def test_morph_list_runs_does_not_set_workspace_env_by_default() -> None:
    with patch("tap.morph.run_command", return_value="ok") as mock_run:
        set_morph_workspace(None)
        out = morph_list_runs()

    assert out == "ok"
    mock_run.assert_called_once_with(["morph", "run", "list"], env=None)
