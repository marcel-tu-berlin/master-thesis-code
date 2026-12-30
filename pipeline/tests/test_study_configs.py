"""The 60 run configurations: one recipe, and only the studied reward differs.

Per task family the first seed's configurations are `configs/<condition>*.yaml`,
the second and third seed's are in `configs/replication-20261025/`. A silent
recipe drift between them would make the seeds incomparable.
"""

import copy
from pathlib import Path

import pytest
import yaml

from eval.agentic_eval import _completion_budget
from training.config_schema import resolve_max_turns, validate_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# family -> (seeds of the three runs, id suffix of the replication configs)
FAMILIES = {
    "read-table-2": ((4016, 4017, 4018), ""),
    "email-inbox-noscroll": ((4021, 4240, 4241), "-c4096"),
    "click-checkboxes-soft": ((4232, 4242, 4243), "-c4096"),
    "tic-tac-toe": ((4230, 4244, 4245), "-c4096"),
    "click-tab-2": ((4231, 4246, 4247), "-c4096"),
}
CONDITIONS = ["e0", "e1", "e2", "e2placebo-l010"]
# Fields that name a run rather than configure it.
IDENTITY = ("seed", "experiment_id", "description")
ALL = {
    str(path.relative_to(CONFIGS)): yaml.safe_load(path.read_text())
    for path in sorted(CONFIGS.rglob("*.yaml"))
}


def _condition(config):
    length = config["rewards"]["successful_length"]
    if length["enabled"]:
        return "e2placebo-l010" if length["placebo"] else "e2"
    # E0 is the untrained base model, evaluated without a reference report.
    return "e1" if "reference_report" in config["eval"] else "e0"


def _cell(config):
    (family,) = config["training"]["env_config"]["tasks"]
    return family, _condition(config), config["seed"]


CELLS = {_cell(config): config for config in ALL.values()}


def test_every_cell_of_the_design_has_exactly_one_config():
    expected = {
        (family, condition, seed)
        for family, (seeds, _) in FAMILIES.items()
        for condition in CONDITIONS
        for seed in seeds
    }
    assert len(ALL) == len(CELLS) == 60
    assert set(CELLS) == expected
    assert len({config["experiment_id"] for config in ALL.values()}) == 60


@pytest.mark.parametrize("name", ALL)
def test_config_is_valid_and_keeps_the_study_limits(name):
    config = ALL[name]
    validate_config(config)
    # Explicit keys are required so the frozen copies record the limits.
    assert config["model"]["max_seq_length"] == 8192
    assert config["training"]["max_prompt_length"] == 4096
    assert config["eval"]["max_new_tokens"] == 4096
    assert _completion_budget(config, config["model"]["max_seq_length"]) == 4096
    assert resolve_max_turns(config["training"]["env_config"]) == 8
    (split,) = config["eval"]["agentic"]["splits"]
    assert (split["n_episodes"], split["seed_offset"]) == (200, 100_000)


@pytest.mark.parametrize("name", [n for n, c in ALL.items() if _condition(c) != "e0"])
def test_trained_arms_share_the_geometry(name):
    config = ALL[name]
    training, length = config["training"], config["rewards"]["successful_length"]
    assert (training["max_steps"], training["batch_size"], training["n_rollouts"]) == (
        300,
        4,
        8,
    )
    assert config["rewards"]["compose_method"] == "naive_sum"
    assert training["scale_rewards"] == "none"
    if length["enabled"]:
        assert (length["kind"], length["weight"]) == ("relative", 0.1)
    # The thresholds come from the base model of the same family and seed.
    family, _, seed = _cell(config)
    base = CELLS[family, "e0", seed]["experiment_id"]
    assert config["eval"]["reference_report"] == f"runs/{base}/eval_report.json"


def _comparable(config, *extra):
    config = copy.deepcopy(config)
    for key in IDENTITY:
        config.pop(key, None)
    config["eval"].pop("reference_report", None)
    # A server port and the GPU memory share are launch settings.
    config["training"].get("env_server", {}).pop("port", None)
    config["model"].pop("gpu_memory_utilization", None)
    for key in extra:
        config.pop(key)
    return config


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_seeds_of_a_cell_share_one_recipe(family, condition):
    first, *others = (CELLS[family, condition, s] for s in FAMILIES[family][0])
    for other in others:
        assert _comparable(other) == _comparable(first)


@pytest.mark.parametrize("family", FAMILIES)
def test_arms_of_a_seed_differ_only_in_the_length_reward(family):
    for seed in FAMILIES[family][0]:
        e1, e2, placebo = (CELLS[family, c, seed] for c in CONDITIONS[1:])
        for arm in (e2, placebo):
            assert _comparable(arm, "rewards") == _comparable(e1, "rewards")
            for key in set(e1["rewards"]) | set(arm["rewards"]):
                if key != "successful_length":
                    assert arm["rewards"][key] == e1["rewards"][key]
