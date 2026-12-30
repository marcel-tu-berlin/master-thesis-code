import pytest

from domains.browsergym import BrowserGymDomain
from domains.env_base import EnvDomain
from training.config_schema import validate_config


def test_base_defaults_to_an_empty_server_env():
    assert EnvDomain().server_env({"anything": 1}) == {}


# --- one turn cap across training and eval (max_turns) ---
# TRL treats an unset max_tool_calling_iterations as sys.maxsize, so a cap under
# any other key would leave the training tool loop unbounded. browsergym has no
# server-side cap, so the key is enforced client-side only (TRL's
# max_tool_calling_iterations and the eval turn loop, both via
# resolve_max_turns - covered in test_validate_config).


def test_browsergym_server_env_carries_no_turn_cap():
    # Asserting the absence on purpose: browsergym's server has no step cap, so
    # a var invented here would read as authoritative while capping nothing.
    env = BrowserGymDomain().server_env({"max_turns": 12})
    assert not [k for k in env if "TURN" in k or "STEP" in k or "ITERATION" in k]
    assert env["BROWSERGYM_BENCHMARK"] == "miniwob"


@pytest.mark.parametrize("alias", ["max_steps", "max_iterations"])
def test_schema_rejects_other_names_for_the_turn_cap(alias):
    with pytest.raises(ValueError, match="env_config"):
        validate_config(
            {
                "experiment_id": "x",
                "model": {"slug": "qwen3-1.7b"},
                "training": {
                    "mode": "agentic",
                    "env": "browsergym",
                    "env_config": {alias: 12},
                },
            }
        )
