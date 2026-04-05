"""Tests for deterministic pair sampling."""

from __future__ import annotations

from click.testing import CliRunner

from tap.cli import cli
from tap.sampling import SAMPLE_SEED, sample_pairs


def test_sample_pairs_no_max_returns_all_same_object() -> None:
    pairs = [{"prompt": "a"}, {"prompt": "b"}]
    out = sample_pairs(pairs, None)
    assert out is pairs
    assert len(out) == 2


def test_sample_pairs_max_ge_len_returns_all_same_object() -> None:
    pairs = [{"i": 0}, {"i": 1}, {"i": 2}]
    out = sample_pairs(pairs, 10)
    assert out is pairs
    out2 = sample_pairs(pairs, 3)
    assert out2 is pairs


def test_sample_pairs_max_lt_len_returns_subset() -> None:
    pairs = [{"i": i} for i in range(20)]
    out = sample_pairs(pairs, 5)
    assert len(out) == 5
    assert out is not pairs
    # sample uses elements from original list (same dict identities)
    assert all(p in pairs for p in out)


def test_sample_pairs_deterministic_same_input_same_output() -> None:
    pairs = [{"id": i, "prompt": f"p{i}"} for i in range(100)]
    a = sample_pairs(pairs, 12)
    b = sample_pairs(pairs, 12)
    assert a == b
    c = sample_pairs(list(pairs), 12)
    assert c == a


def test_sample_pairs_deterministic_explicit_expected_subset() -> None:
    """Lock subset to SAMPLE_SEED (42) so regressions are caught."""
    pairs = [{"i": i} for i in range(10)]
    out = sample_pairs(pairs, 3)
    assert [p["i"] for p in out] == [1, 0, 4]


def test_sample_pairs_empty_input() -> None:
    assert sample_pairs([], None) == []
    assert sample_pairs([], 5) == []


def test_sample_pairs_does_not_mutate_input_list() -> None:
    pairs = [{"k": i} for i in range(5)]
    before = list(pairs)
    _ = sample_pairs(pairs, 2)
    assert pairs == before


def test_sample_seed_constant() -> None:
    assert SAMPLE_SEED == 42


def test_extract_help_includes_max_prompts() -> None:
    result = CliRunner().invoke(cli, ["extract", "--help"])
    assert result.exit_code == 0
    assert "--max-prompts" in result.output


def test_extract_max_prompts_zero_rejected() -> None:
    result = CliRunner().invoke(
        cli,
        [
            "extract",
            "--provider",
            "x=http://127.0.0.1:1/v1",
            "--output",
            "/dev/null",
            "--max-prompts",
            "0",
        ],
    )
    assert result.exit_code != 0
