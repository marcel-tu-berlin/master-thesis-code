"""The third seed reuses the withdrawn round-2 configs of the 2026-10-25 replication.

Each round-2 config must be the round-1 recipe of its family and condition with
only the seed, the run ID, the description and the seed's own E0 reference
changed. A silent recipe drift here would make the third seed incomparable with
the first two, which is the whole point of running it.
"""

from pathlib import Path

import pytest
import yaml

from training.config_schema import SEED_BLOCK, resolve_max_turns

REPLICATION = Path(__file__).resolve().parents[1] / "configs" / "replication-20261025"
QUEUE = REPLICATION / "seed3-queue.txt"

# family -> (original seed, round-1 replication seed, third seed, id suffix)
FAMILIES = {
    "read-table-2": (4016, 4017, 4018, ""),
    "email-inbox-noscroll": (4021, 4240, 4241, "-c4096"),
    "click-checkboxes-soft": (4232, 4242, 4243, "-c4096"),
    "tic-tac-toe": (4230, 4244, 4245, "-c4096"),
    "click-tab-2": (4231, 4246, 4247, "-c4096"),
}
CONDITIONS = ["e0", "e1", "e2", "e2placebo-l010"]
CHANGED = {"seed", "experiment_id", "description"}


def _name(condition, family, seed, suffix):
    return f"{condition}-{family}-s{seed}{suffix}"


def _load(name):
    return yaml.safe_load((REPLICATION / f"{name}.yaml").read_text())


def _cells():
    for family, (_, second, third, suffix) in FAMILIES.items():
        for condition in CONDITIONS:
            yield family, condition, second, third, suffix


@pytest.mark.parametrize("family,condition,second,third,suffix", list(_cells()))
def test_third_seed_differs_from_second_only_in_seed_identity(
    family, condition, second, third, suffix
):
    old = _load(_name(condition, family, second, suffix))
    new = _load(_name(condition, family, third, suffix))
    assert new["seed"] == third
    assert new["experiment_id"] == _name(condition, family, third, suffix)
    if condition != "e0":
        e0 = _name("e0", family, third, suffix)
        assert new["eval"]["reference_report"] == f"runs/{e0}/eval_report.json"
        old["eval"].pop("reference_report")
        new["eval"].pop("reference_report")
    for key in CHANGED:
        old.pop(key)
        new.pop(key)
    assert new == old


@pytest.mark.parametrize("family,condition,second,third,suffix", list(_cells()))
def test_third_seed_keeps_decision_0025_budgets(
    family, condition, second, third, suffix
):
    config = _load(_name(condition, family, third, suffix))
    assert config["model"]["max_seq_length"] == 8192
    assert config["training"]["max_prompt_length"] == 4096
    assert config["eval"]["max_new_tokens"] == 4096
    assert resolve_max_turns(config["training"]["env_config"]) == 8
    assert config["model"]["slug"] == "qwen3-1.7b"
    if condition != "e0":
        training = config["training"]
        assert (
            training["max_steps"],
            training["batch_size"],
            training["n_rollouts"],
        ) == (
            300,
            4,
            8,
        )
        assert config["rewards"]["compose_method"] == "naive_sum"
        assert training["scale_rewards"] == "none"
        length = config["rewards"]["successful_length"]
        assert length["enabled"] is (condition != "e1")
        if length["enabled"]:
            assert length["weight"] == 0.1
            assert length["max_len"] == 4096
            assert length["placebo"] is (condition == "e2placebo-l010")


def test_third_seed_question_blocks_are_new():
    used = {s for first, second, _, _ in FAMILIES.values() for s in (first, second)}
    third = [t for _, _, t, _ in FAMILIES.values()]
    assert len(set(third)) == len(third)
    assert not used & set(third)
    # Each config seed owns its own block of SEED_BLOCK question seeds.
    assert SEED_BLOCK == 1_000_000


def test_queue_lists_every_third_seed_cell_once_with_e0_first():
    lines = [
        line.strip()
        for line in QUEUE.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    expected = [
        f"configs/replication-20261025/{_name(c, f, t, s)}.yaml"
        for f, (_, _, t, s) in FAMILIES.items()
        for c in CONDITIONS
    ]
    assert lines == expected
    for line in lines:
        assert (REPLICATION.parents[1] / line).is_file()
