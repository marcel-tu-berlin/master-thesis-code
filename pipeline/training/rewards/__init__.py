"""
Reward registry. Maps a config key (under `rewards:`) to a default weight and
a builder. `train.build_reward_components` iterates this registry instead of
hard-coding branches; a new signal only requires a builder + entry here plus the
matching key in `config_schema._KNOWN_REWARD_KEYS`.

Each builder has the signature:
    build(domain, runner, training_cfg, reward_cfg) -> Callable
where reward_cfg is the dict under `rewards.<key>` from the YAML.

`env_reward` is the task-success signal, `successful_length` the length cost of
E2 and of its placebo. Both default off and are enabled explicitly per config.
"""

from collections.abc import Callable

from training.rewards.env_reward import EnvReward
from training.rewards.successful_length import SuccessfulLengthPenalty


def _build_env_reward(domain, runner, training_cfg, cfg):
    # Task-success reward from the OpenEnv environment. TRL's environment_factory
    # path passes the live env instances as kwargs['environments']; EnvReward
    # reads env.reward off each.
    return EnvReward()


def _build_successful_length(domain, runner, training_cfg, cfg):
    return SuccessfulLengthPenalty(
        runner.tokenizer,
        num_generations=int(training_cfg.get("n_rollouts", 8)),
    )


# key -> (default_enabled, default_weight, builder)
REWARD_REGISTRY: dict[str, tuple[bool, float, Callable]] = {
    "env_reward": (False, 1.0, _build_env_reward),
    "successful_length": (False, 1.0, _build_successful_length),
}
