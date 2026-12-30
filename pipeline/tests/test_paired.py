import json

import pytest

from eval import paired


def _ep(seed, correct, n_tokens, terminated=True, stop_reason="env_done"):
    return {
        "index": seed,
        "seed": seed,
        "correct": correct,
        "reward": 1.0 if correct else 0.0,
        "n_tokens": n_tokens,
        "n_steps": 2,
        "terminated": terminated,
        "stop_reason": stop_reason,
        "tool_calls": ["click"],
    }


def _runs(episodes):
    return {e["seed"]: e for e in episodes}


# --- the two tests, computed by hand ---


def test_exact_binomial_p_matches_the_closed_form():
    # 0 of 14 discordant pairs in the arm's favour: 2 * 0.5**14.
    assert paired.exact_binomial_p(0, 14) == pytest.approx(2 * 0.5**14)
    assert paired.exact_binomial_p(7, 14) == pytest.approx(1.0)


def test_exact_binomial_p_no_discordant_pairs_is_not_evidence():
    assert paired.exact_binomial_p(0, 0) == 1.0


def test_sign_test_drops_ties():
    # Three negatives, one positive, two ties -> the ties carry no direction.
    assert paired.sign_test_p([-5, -5, -5, 3, 0, 0]) == pytest.approx(
        paired.exact_binomial_p(3, 4)
    )


def test_sign_test_all_ties_is_one():
    assert paired.sign_test_p([0, 0, 0]) == 1.0


def test_bootstrap_median_ci_brackets_the_median_and_is_deterministic():
    diffs = [-100, -90, -80, -70, -60, 10]
    med, lo, hi = paired.bootstrap_median_ci(diffs, n_bootstrap=2000)
    assert med == pytest.approx(-75.0)
    assert lo <= med <= hi
    assert paired.bootstrap_median_ci(diffs, n_bootstrap=2000) == (med, lo, hi)


def test_bootstrap_median_ci_empty_is_none():
    assert paired.bootstrap_median_ci([]) == (None, None, None)


# --- pairing ---


def test_compare_counts_flips_and_token_diffs_on_jointly_correct_only():
    base = _runs([_ep(1, True, 1000), _ep(2, True, 900), _ep(3, False, 4096)])
    arm = _runs([_ep(1, True, 400), _ep(2, False, 4096), _ep(3, True, 500)])
    c = paired.compare(base, arm)
    assert (c.wins, c.losses) == (1, 1)
    assert c.n_joint_correct == 1  # only seed 1 is correct in both
    assert c.median_token_diff == pytest.approx(-600.0)
    assert c.mcnemar_p == pytest.approx(1.0)  # 1 vs 1 discordant


def test_compare_ignores_seeds_only_one_arm_ran():
    # A seed the arm never evaluated must not count as a failure - that is how an
    # interrupted split turns into a fabricated regression.
    base = _runs([_ep(1, True, 100), _ep(2, True, 100)])
    arm = _runs([_ep(1, False, 100)])
    c = paired.compare(base, arm)
    assert c.n_paired == 1 and c.losses == 1


def test_compare_reads_non_termination_but_leaves_it_absent_when_unrecorded():
    base = _runs(
        [
            _ep(1, True, 100, terminated=False, stop_reason="max_turns"),
            _ep(2, True, 100),
        ]
    )
    arm = _runs([_ep(1, True, 100), _ep(2, True, 100)])
    c = paired.compare(base, arm)
    assert c.base_nonterm == pytest.approx(0.5) and c.arm_nonterm == pytest.approx(0.0)

    bare = {1: {"seed": 1, "correct": True, "n_tokens": 100}}
    assert paired.compare(bare, bare).base_nonterm is None


# --- disk boundary ---


def _write_run(tmp_path, name, split, episodes):
    d = tmp_path / name
    d.mkdir()
    (d / f"episodes_{split}.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in episodes)
    )
    return str(d)


def test_load_episodes_keys_by_seed_and_keeps_the_last_duplicate(tmp_path):
    d = _write_run(
        tmp_path,
        "e1-x",
        "held_out",
        [_ep(7, False, 10), _ep(8, True, 20), _ep(7, True, 30)],
    )
    eps = paired.load_episodes(d, "held_out")
    assert sorted(eps) == [7, 8] and eps[7]["n_tokens"] == 30


def test_load_episodes_missing_split_raises(tmp_path):
    d = _write_run(tmp_path, "e1-x", "held_out", [_ep(1, True, 10)])
    with pytest.raises(FileNotFoundError):
        paired.load_episodes(d, "other")


def test_cli_reports_a_row_per_arm(tmp_path, monkeypatch):
    base = _write_run(
        tmp_path, "e1", "held_out", [_ep(i, True, 1000) for i in range(4)]
    )
    arm = _write_run(
        tmp_path, "e2", "held_out", [_ep(i, i % 2 == 0, 400) for i in range(4)]
    )
    out = tmp_path / "report.md"
    monkeypatch.setattr(
        "sys.argv",
        ["paired", "--split", "held_out", "--base", base, arm, "-o", str(out)],
    )
    paired.main()
    text = out.read_text()
    assert "vs e1 [held_out]" in text
    assert "| e2 | 4 | 1.000 | 0.500 | 0 | 2 |" in text


def test_label_names_the_checkpoint_of_an_intermediate_evaluation():
    assert paired._label("runs/e1-x/") == "e1-x"
    assert (
        paired._label("runs/e1-x/checkpoint-evals/checkpoint-100")
        == "e1-x/checkpoint-100"
    )
