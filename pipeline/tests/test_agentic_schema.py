import pytest

from training.config_schema import validate_config


def _agentic():
    return {
        "experiment_id": "x",
        "model": {"slug": "qwen3-1.7b"},
        "training": {"mode": "agentic", "env": "browsergym"},
        "rewards": {"env_reward": {"enabled": True, "weight": 1.0}},
    }


def test_agentic_minimal_config_is_valid():
    validate_config(_agentic())  # must not raise


def test_agentic_requires_env():
    cfg = _agentic()
    del cfg["training"]["env"]
    with pytest.raises(ValueError, match="env"):
        validate_config(cfg)


def test_env_reward_is_known_key():
    validate_config(_agentic())  # env_reward must not be rejected as an unknown key


def test_bad_mode_rejected():
    cfg = _agentic()
    cfg["training"]["mode"] = "bogus"
    with pytest.raises(ValueError, match="mode"):
        validate_config(cfg)


from domains import build_domain


def test_build_domain_dispatches_browsergym():
    from domains.browsergym import BrowserGymDomain

    d = build_domain({"training": {"env": "browsergym"}})
    assert isinstance(d, BrowserGymDomain)


def test_build_domain_rejects_unknown_env():
    with pytest.raises(NotImplementedError):
        build_domain({"training": {"env": "nope"}})


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("key", ["enable_fill", "enable_scroll"])
def test_tool_opt_in_is_an_explicit_boolean_in_training_and_splits(split, key):
    cfg = _agentic()
    env_cfg = {key: True}
    if split:
        cfg["eval"] = {
            "agentic": {
                "splits": [{"name": "typing", "n_episodes": 3, "env_config": env_cfg}]
            }
        }
    else:
        cfg["training"]["env_config"] = env_cfg
    validate_config(cfg)
    env_cfg[key] = "false"
    with pytest.raises(ValueError, match=rf"{key}.*bool"):
        validate_config(cfg)


@pytest.mark.parametrize("split", [False, True])
def test_interaction_tools_are_validated_in_training_and_splits(split):
    cfg = _agentic()
    env_cfg = {"interaction_tools": ["press", "select_options"]}
    if split:
        cfg["eval"] = {
            "agentic": {
                "splits": [{"name": "keys", "n_episodes": 3, "env_config": env_cfg}]
            }
        }
    else:
        cfg["training"]["env_config"] = env_cfg
    validate_config(cfg)
    env_cfg["interaction_tools"] = ["press", "press"]
    with pytest.raises(ValueError, match="interaction_tools"):
        validate_config(cfg)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("tasks", ["read-table-2", [], [None], [42], [""], [" "]])
def test_tasks_require_a_nonempty_list_of_family_names(split, tasks):
    cfg = _agentic()
    env_cfg = {"tasks": ["read-table-2"]}
    if split:
        cfg["eval"] = {
            "agentic": {
                "splits": [{"name": "table", "n_episodes": 3, "env_config": env_cfg}]
            }
        }
    else:
        cfg["training"]["env_config"] = env_cfg
    validate_config(cfg)
    env_cfg["tasks"] = None
    validate_config(cfg)
    del env_cfg["tasks"]
    validate_config(cfg)
    env_cfg["tasks"] = tasks
    with pytest.raises(ValueError, match=r"env_config.tasks.*nonempty list"):
        validate_config(cfg)
