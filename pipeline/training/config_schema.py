# Shared batch-geometry defaults. grpo_runner (the trainer's geometry) and
# env_server (MAX_CONCURRENT_ENVS sizing) both resolve batch_size/n_rollouts;
# a default that lives in only one of them is how the server ended up capped
# at 8 sessions while the trainer opened 32 rollout envs against it.
DEFAULT_BATCH_SIZE = 4
DEFAULT_N_ROLLOUTS = 8

# Each config seed owns a disjoint block of the seed -> question mapping
# (question seed = config_seed * SEED_BLOCK + offset). Every eval split's
# seed_offset must stay below this or one seed's eval lands inside the next
# seed's training questions; _split_errors enforces it at validation.
SEED_BLOCK = 1_000_000
_UINT32_MAX = (1 << 32) - 1
_BROWSERGYM_MAX_CONFIG_SEED = (_UINT32_MAX - (SEED_BLOCK - 1)) // SEED_BLOCK


def resolve_checkpoint_steps(config: dict, *, smoke: bool = False) -> list[int]:
    """Return planned thirds, or [] for final-only evaluation; reject conflicts.

    Validate the requested geometry before applying the three-step smoke override.
    Does not mutate config or inspect checkpoint files.
    """
    evaluation = config.get("eval") or {}
    if "checkpoint_schedule" not in evaluation:
        return []
    if evaluation["checkpoint_schedule"] != "thirds":
        raise ValueError("eval.checkpoint_schedule must be 'thirds'")
    training = config.get("training") or {}
    steps = training.get("max_steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0 or steps % 3:
        raise ValueError(
            "checkpoint_schedule: thirds requires positive integer training.max_steps divisible by 3"
        )
    interval = steps // 3
    if "save_steps" in training and training["save_steps"] != interval:
        raise ValueError(
            f"training.save_steps conflicts with thirds: expected {interval}"
        )
    if smoke:
        return [1, 2, 3]
    return [interval, 2 * interval, steps]


def resolve_max_turns(env_config) -> int:
    """The tool-loop turn cap training and eval must agree on.

    training.env_config.max_turns is the single cap key. Training maps the
    resolved value to TRL's max_tool_calling_iterations and the eval loop runs
    the same number of turns; both call this resolver so an unset key means the
    same episode process on both sides (one tool-calling iteration) instead of
    a silent train/eval divergence.
    """
    max_turns = int((env_config or {}).get("max_turns", 0))
    return max_turns if max_turns > 0 else 1


_REQUIRED_KEYS = {
    "experiment_id": "experiment_id (str)",
    "model.slug": "model.slug (str) - must match a key in training/registry.py",
    # training.env (OpenEnv environment id) is required; see validate_config.
}

_KNOWN_TOP_LEVEL_KEYS = {
    "experiment_id",
    "description",
    "seed",
    "baseline_id",
    "model",
    "training",
    "rewards",
    "eval",
    # Internal: smoke override marker propagated from train.py to eval. Allowed
    # but stripped before the frozen config is written.
    "_smoke",
}

_KNOWN_REWARD_KEYS = {
    "successful_length",
    "compose_method",
    "token_length",
    "env_reward",
    "non_termination",
}

# Known keys under `training`. This was the last block with no whitelist, and it
# is the one where a typo is most expensive: every key below has a default in
# grpo_runner._grpo_config, so `max_prompt_lenght: 6144` validated fine, was
# ignored, and the run trained at max_seq//2 while its own frozen config claimed
# otherwise. The same silent fallback applied to n_rollouts (the GRPO group size,
# hence the advantage denominator), micro_batch_size, kl_beta and save_steps.
#
# Deliberately absent: `gradient_accumulation_steps` and `dataset_size_limit`.
# Both used to be range-checked here, and neither is read anywhere - grad accum
# is derived from batch_size / micro_batch_size, and the dataset size comes from
# env_config.size. Setting either now fails loudly instead of doing nothing.
_KNOWN_TRAINING_KEYS = {
    "mode",
    "env",
    "env_config",
    "env_server",
    "max_prompt_length",
    "max_steps",
    "save_steps",
    "n_rollouts",
    "batch_size",
    "micro_batch_size",
    "learning_rate",
    "kl_beta",
    "temperature",
    "weight_decay",
    "warmup_ratio",
    "vllm_importance_sampling_mode",
    # Optimizer and LR schedule, passed through to GRPOConfig, which rejects an
    # unknown name itself. Config keys rather than runner constants since the
    # 2026-08-24 recipe change (LAB_NOTES): the seed-42 browsergym campaign
    # trained under paged_adamw_8bit / cosine and its configs pin those so a
    # seed replication trains under the same recipe.
    "optim",
    "lr_scheduler_type",
    # Phase-2 A/B knobs (2026-08-24), all TRL GRPOConfig passthroughs at TRL's
    # own defaults when absent: num_iterations (mu, optimizer steps per
    # rollout batch; >1 is off-policy and engages the PPO clip) and
    # use_liger_kernel (fused linear GRPO loss, never materialises the
    # [T, vocab] logits - the 4096-token training ceiling, BACKLOG 1).
    "num_iterations",
    "use_liger_kernel",
    # Which std TRL divides advantages by (group | batch | none). `group` cancels
    # a shaping weight in constant-task-reward groups; a dose-valid lambda sweep
    # sets `none` or `batch`. See grpo_runner._grpo_config.
    "scale_rewards",
    # Explicitly pin the loss denominator. TRL 1.6 defaults to DAPO, but an
    # unstated default is not sufficient evidence for a scientific run.
    "loss_type",
}

# Known keys under `model`. The last block without a whitelist: `lora_rnk: 8`
# validated, the runner trained at the registry rank, and the frozen config
# recorded 8. Every key here is read by grpo_runner, train.py or agentic_eval.
_KNOWN_MODEL_KEYS = {
    "initial_adapter",
    "slug",
    "revision",
    "lora_r",
    "lora_alpha",
    "load_in_4bit",
    "max_seq_length",
    "use_vllm",
    "gpu_memory_utilization",
    # vLLM sleep mode: the colocated engine releases its weights and KV cache
    # (sleep level 2) during the policy update and reloads them before the
    # next generation, so gpu_memory_utilization can exceed what the backward
    # leaves free. Phase-2 A/B knob.
    "vllm_enable_sleep_mode",
    # Where the rollout engine runs. "colocate" (the default and every
    # campaign so far) shares the trainer's GPU. "server" talks to a separate
    # `trl vllm-serve` process on another GPU; added for the Qwen3-4B
    # feasibility study (docs/plans/qwen3-4b-feasibility.md), where two bf16
    # weight copies plus backward do not fit one L4.
    "vllm_mode",
    "vllm_server_port",
    "vllm_group_port",
    # Physical GPU of that server process. Recorded so the cost ledger counts
    # both allocated cards; the trainer never touches it directly.
    "vllm_server_gpu",
}

_KNOWN_VLLM_MODES = {"colocate", "server"}

# How TRL corrects for the vLLM-sampler-vs-trainer logprob mismatch. TRL 1.6
# defaults to sequence_mask, which zeroes the gradient of any episode whose
# summed per-token drift leaves [0, 3.0]; the sum grows with completion length,
# so long episodes lose their gradient preferentially (measured ISR mean 0.28
# on browsergym, 0.49 on poly - docs/plans/no-arm-beats-e0-audit.md). The four
# TRL modes pass through; "off" disables the correction. Absent key = TRL's
# default, so frozen pre-fix configs keep their recorded semantics.
_KNOWN_VLLM_IS_MODES = {
    "token_truncate",
    "token_mask",
    "sequence_truncate",
    "sequence_mask",
    "off",
}

_KNOWN_SCALE_REWARDS = {"group", "batch", "none"}

_KNOWN_LOSS_TYPES = {
    "grpo",
    "bnpo",
    "dr_grpo",
    "dapo",
    "cispo",
    "sapo",
    "luspo",
    "vespo",
}


def resolve_enable_fill(env_config) -> bool:
    """Read the explicit typing opt-in; reject strings rather than enabling them."""
    enabled = (env_config or {}).get("enable_fill", False)
    if not isinstance(enabled, bool):
        raise ValueError("env_config.enable_fill must be a bool")
    return enabled


def resolve_enable_scroll(env_config) -> bool:
    """Read the explicit scrolling opt-in without coercing config values."""
    enabled = (env_config or {}).get("enable_scroll", False)
    if not isinstance(enabled, bool):
        raise ValueError("env_config.enable_scroll must be a bool")
    return enabled


def resolve_observation_format(env_config) -> str:
    value = (env_config or {}).get("observation_format", "axtree")
    if value not in ("axtree", "visible_html"):
        raise ValueError("env_config.observation_format must be axtree or visible_html")
    return value


_INTERACTION_TOOLS = {
    "press",
    "select_options",
    "hover",
    "mouse_click",
    "mouse_move",
    "mouse_drag",
}


def resolve_interaction_tools(env_config) -> tuple[str, ...]:
    """Expose only the explicitly requested native interaction primitives."""
    value = (env_config or {}).get("interaction_tools", [])
    if (
        not isinstance(value, list)
        or any(
            not isinstance(name, str) or name not in _INTERACTION_TOOLS
            for name in value
        )
        or len(value) != len(set(value))
    ):
        raise ValueError(
            f"env_config.interaction_tools must be a unique list from {sorted(_INTERACTION_TOOLS)}"
        )
    return tuple(value)


_KNOWN_ENV_SERVER_KEYS = {"repo_path", "port"}

# Known sub-keys under training.env_config (union across env types - catches
# typos like `datsaet` that would otherwise pass through and use the default).
_KNOWN_ENV_CONFIG_KEYS = {
    # reasoning_gym
    "dataset",
    "dataset_name",
    "dataset_config",
    "size",
    # browsergym: `tasks` is the MiniWoB family list the seed cycles through
    # (`tasks[seed % len]`), so it also sets the training task mix. `miniwob_url`
    # points at the served miniwob-plusplus HTML, which browsergym-miniwob does
    # not ship - without it the env raises "core is not defined" at first reset.
    "tasks",
    "benchmark",
    "miniwob_url",
    "enable_fill",
    "enable_scroll",
    "observation_format",
    "interaction_tools",
    # Every multi-turn domain: the ONE turn cap. Read by training
    # (max_tool_calling_iterations) and by the eval loop, and mapped by
    # `server_env` to the server's own var for any env that has a server-side
    # cap (browsergym has none, so its cap is client-side only and the two
    # readers cannot disagree). The deleted repl and finqa domains each carried
    # a per-domain alias (`max_iterations`, `max_steps`); those aliases let the
    # caps drift apart, so the schema rejects them.
    "max_turns",
}

# Known eval keys. Closes the silent-passthrough gap that let a dead `ood_probes`
# block and a mistyped value slip through unnoticed.
# `reference_report` pins the over/under-thinking thresholds to another run's
# token distribution (normally the E0 base-model report). Without it each run
# uses its own P10/P75, which makes the rates invariant to a uniform change in
# length - so they cannot detect the compression E2 exists to produce, and two
# arms' rates are measured against two different yardsticks.
_KNOWN_EVAL_KEYS = {
    "checkpoint_schedule",
    "temperature",
    "do_sample",
    "max_new_tokens",
    "agentic",
    "reference_report",
}
_KNOWN_EVAL_AGENTIC_KEYS = {"n_episodes", "splits"}
# Per-split keys. `env_config` is merged over training.env_config, so a split
# overrides only what shifts; `seed_offset` moves the split to a disjoint region
# of the seed -> question mapping.
_KNOWN_EVAL_SPLIT_KEYS = {"name", "n_episodes", "env_config", "seed_offset"}

# Whitelist of allowed sub-keys per reward. Catches typos in YAML that would
# otherwise pass through silently and leave the reward on its default.
_COMMON_REWARD_SUBKEYS = {"enabled", "weight"}
# `placebo: true` uniformly shuffles an efficiency signal's values within each
# prompt-group (training.rewards.placebo.WithinGroupShuffle). It preserves the
# component values and gives zero expected centered contribution at each group
# position. It does not guarantee matched total-reward variance or gradient
# noise. Only shaped signals take it - shuffling task reward would be a bug.
_KNOWN_REWARD_SUBKEYS: dict[str, set[str]] = {
    "successful_length": _COMMON_REWARD_SUBKEYS | {"kind", "max_len", "placebo"},
    "token_length": _COMMON_REWARD_SUBKEYS
    | {
        "max_len",
        "r_correct_short",
        "r_correct_long",
        "r_wrong_short",
        "r_wrong_long",
        "placebo",
    },
    "env_reward": _COMMON_REWARD_SUBKEYS,
    # E3 has no knobs: lambda is `weight`, the signal is budget exhaustion
    # (turn cap or completion budget) without the env reporting done.
    "non_termination": _COMMON_REWARD_SUBKEYS | {"placebo"},
}

_NUMERIC_COERCIONS = {
    "model.lora_r": (1, 256),
    "model.max_seq_length": (64, 131072),
    "training.max_steps": (1, 100_000),
    "training.learning_rate": (1e-8, 1e-2),
    "training.kl_beta": (0.0, 1.0),
    "training.temperature": (0.0, 10.0),
    "training.weight_decay": (0.0, 1.0),
    "training.warmup_ratio": (0.0, 1.0),
    "training.batch_size": (1, 1024),
    "training.n_rollouts": (1, 256),
    "training.save_steps": (1, 100_000),
    "training.max_prompt_length": (1, 131072),
    "training.num_iterations": (1, 16),
}


def warn_inert_scalars(
    rewards_cfg: dict, compose_method: str, scale_rewards: str = "group"
) -> list[str]:
    """Return warnings for reward knobs that do nothing as configured.

    Under `advantage_weighted` every component is z-scored per prompt-group, so
    a component with no within-group variance contributes exactly 0 no matter
    what weight it carries. Under `naive_sum` with TRL's group std scaling the
    weight of a shaped term cancels in every group whose task reward is
    constant. Disabled rewards are skipped.
    """
    rc = rewards_cfg or {}
    warnings: list[str] = []

    shaped = [
        k
        for k in ("token_length", "non_termination", "successful_length")
        if (rc.get(k) or {}).get("enabled")
    ]
    if compose_method == "naive_sum" and scale_rewards == "group" and shaped:
        warnings.append(
            f"rewards {shaped} are summed into the task reward and TRL then divides "
            "each group's advantages by the group std (training.scale_rewards: group). "
            "In a group whose task reward is constant that std is weight * std(cost), "
            "so the weight cancels and the sweep measures presence, not dose (DIET, "
            "App. B). Set training.scale_rewards: none or batch for a dose-valid sweep."
        )

    # E3 is a binary flag, so it has zero within-group variance in any group
    # where every rollout terminates - and there it contributes exactly 0.
    # The penalty then goes silent precisely where behavior is already good,
    # which is not the shaped reward the expose specifies.
    if compose_method == "advantage_weighted" and (rc.get("non_termination") or {}).get(
        "enabled"
    ):
        warnings.append(
            "rewards.non_termination is binary, so advantage_weighted silences it in "
            "every prompt-group where all rollouts terminate (zero within-group "
            "variance contributes 0). Use compose_method: naive_sum for the lambda "
            "sweep, where weight is the penalty coefficient the expose defines."
        )

    return warnings


def _max_turns_error(env_cfg: dict, label: str):
    """Reject an explicit max_turns that resolve_max_turns would silently rewrite.

    resolve_max_turns coerces 0 and negatives to 1, so without this check a
    config stating max_turns: 0 trains and evals as a 1-turn episode while its
    frozen config records the 0 - the recorded cap and the executed cap disagree.
    """
    mt = env_cfg.get("max_turns")
    if mt is None:
        return None
    try:
        mt_i = int(mt)
    except (TypeError, ValueError):
        return f"{label}.max_turns={mt!r} is not an int"
    if mt_i < 1:
        return (
            f"{label}.max_turns={mt_i} must be >= 1: resolve_max_turns "
            f"would run 1 turn while the frozen config records {mt_i}"
        )
    return None


def _tasks_error(env_cfg: dict, label: str):
    """Reject malformed family lists before training or split overrides use them."""
    tasks = env_cfg.get("tasks")
    if tasks is not None and (
        not isinstance(tasks, list)
        or not tasks
        or any(not isinstance(task, str) or not task.strip() for task in tasks)
    ):
        return f"{label}.tasks must be a nonempty list of nonempty family names"
    return None


def _split_errors(
    splits, train_size: int = 500, default_n_episodes: int = 100
) -> list[str]:
    """Validate eval.agentic.splits.

    Split names key the report and the per-split episodes file, so a missing or
    duplicate name silently overwrites another split's results - checked here
    rather than discovered after a 2h eval.

    An explicit seed_offset is checked at both ends of its episode range
    [offset, offset + n_episodes): the low end against this seed's own training
    questions [0, train_size), the high end against SEED_BLOCK. Checking only
    the offset let a split near the block edge validate and still run its last
    episodes on the next seed's training questions.
    """
    if splits is None:
        return []
    if not isinstance(splits, list):
        return [f"eval.agentic.splits must be a list, got {type(splits).__name__}"]
    errors = []
    seen = set()
    for i, s in enumerate(splits):
        if not isinstance(s, dict):
            errors.append(f"eval.agentic.splits[{i}] must be a mapping, got {s!r}")
            continue
        unknown = set(s) - _KNOWN_EVAL_SPLIT_KEYS
        if unknown:
            errors.append(
                f"Unknown eval.agentic.splits[{i}] keys: {sorted(unknown)}. "
                f"Known: {sorted(_KNOWN_EVAL_SPLIT_KEYS)}"
            )
        name = s.get("name")
        if not name:
            errors.append(f"eval.agentic.splits[{i}] is missing `name`")
        elif name in seen:
            errors.append(f"Duplicate eval.agentic.splits name: {name!r}")
        else:
            seen.add(name)
        env_cfg = s.get("env_config")
        if isinstance(env_cfg, dict):
            try:
                resolve_enable_fill(env_cfg)
                resolve_enable_scroll(env_cfg)
                resolve_observation_format(env_cfg)
                resolve_interaction_tools(env_cfg)
            except ValueError as exc:
                errors.append(f"eval.agentic.splits[{i}]: {exc}")
            unknown_ec = set(env_cfg) - _KNOWN_ENV_CONFIG_KEYS
            if unknown_ec:
                errors.append(
                    f"Unknown eval.agentic.splits[{i}].env_config keys: "
                    f"{sorted(unknown_ec)}. Known: {sorted(_KNOWN_ENV_CONFIG_KEYS)}"
                )
            mt_err = _max_turns_error(env_cfg, f"eval.agentic.splits[{i}].env_config")
            if mt_err:
                errors.append(mt_err)
            tasks_err = _tasks_error(env_cfg, f"eval.agentic.splits[{i}].env_config")
            if tasks_err:
                errors.append(tasks_err)
        n_eps = s.get("n_episodes", default_n_episodes)
        try:
            n_eps = int(n_eps)
        except (TypeError, ValueError):
            errors.append(
                f"eval.agentic.splits[{i}].n_episodes={s.get('n_episodes')!r} is not an int"
            )
            n_eps = None
        offset = s.get("seed_offset")
        if offset is not None:
            try:
                off = int(offset)
            except (TypeError, ValueError):
                errors.append(
                    f"eval.agentic.splits[{i}].seed_offset={offset!r} is not an int"
                )
            else:
                if off < 0:
                    errors.append(
                        f"eval.agentic.splits[{i}].seed_offset={off} is negative"
                    )
                elif off < train_size:
                    errors.append(
                        f"eval.agentic.splits[{i}].seed_offset={off} lands inside "
                        f"this seed's training questions [0, {train_size}): a "
                        f"held-out split would replay trained questions"
                    )
                if n_eps is not None and off >= 0 and off + n_eps > SEED_BLOCK:
                    errors.append(
                        f"eval.agentic.splits[{i}].seed_offset={off} + "
                        f"n_episodes={n_eps} crosses SEED_BLOCK={SEED_BLOCK}: the "
                        f"last episodes would run on the next seed's training "
                        f"questions"
                    )
    return errors


def _get_nested(d: dict, key: str):
    parts = key.split(".")
    cur = d
    for p in parts:
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    return cur


def validate_config(config: dict) -> None:
    """Validate config in-place-free: never mutates the input dict.

    A previous version coerced int fields to floats via _set_nested, which
    leaked floats (e.g. max_steps: 500.0) into the frozen runs/<exp>/config.yaml.
    Range checks now operate on a local float copy only.
    """
    errors = []
    try:
        if resolve_checkpoint_steps(config) and not _get_nested(
            config, "eval.reference_report"
        ):
            errors.append("checkpoint_schedule: thirds requires eval.reference_report")
    except ValueError as exc:
        errors.append(str(exc))

    for key, label in _REQUIRED_KEYS.items():
        if _get_nested(config, key) is None:
            errors.append(f"Missing required field: {label}")

    # Agentic-only: every config runs against an OpenEnv environment.
    mode = (config.get("training") or {}).get("mode", "agentic")
    if mode != "agentic":
        errors.append(f"training.mode={mode!r}: only 'agentic' is supported")
    if _get_nested(config, "training.env") is None:
        errors.append(
            "Missing required field: training.env (str) - OpenEnv environment id"
        )

    seed = config.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        errors.append(f"seed={seed!r} is not an int")
    elif seed < 0:
        errors.append(f"seed={seed} must be non-negative")
    elif (
        _get_nested(config, "training.env") == "browsergym"
        and seed > _BROWSERGYM_MAX_CONFIG_SEED
    ):
        errors.append(
            f"seed={seed} makes its SEED_BLOCK exceed BrowserGym's uint32 limit; "
            f"maximum config seed is {_BROWSERGYM_MAX_CONFIG_SEED}"
        )

    for key, (lo, hi) in _NUMERIC_COERCIONS.items():
        val = _get_nested(config, key)
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            errors.append(f"Field {key}={val!r} is not numeric")
            continue
        if not (lo <= fval <= hi):
            errors.append(f"Field {key}={val} out of range [{lo}, {hi}]")

    revision = _get_nested(config, "model.revision")
    if revision is not None:
        valid_revision = isinstance(revision, str) and len(revision) == 40
        if valid_revision:
            try:
                int(revision, 16)
            except ValueError:
                valid_revision = False
        if not valid_revision:
            errors.append(
                f"model.revision={revision!r} must be a 40-character hexadecimal commit SHA"
            )

    slug = _get_nested(config, "model.slug")
    if slug is not None:
        from training.registry import MODEL_REGISTRY

        if slug not in MODEL_REGISTRY:
            errors.append(
                f"model.slug={slug!r} not in registry. Available: {list(MODEL_REGISTRY)}"
            )
        else:
            # Cross-check lora_r against the registry's max for this model;
            # _NUMERIC_COERCIONS upper bound (256) is permissive across all models.
            lora_r = _get_nested(config, "model.lora_r")
            max_rank = MODEL_REGISTRY[slug].get("max_lora_rank")
            if lora_r is not None and max_rank is not None:
                try:
                    if int(lora_r) > int(max_rank):
                        errors.append(
                            f"model.lora_r={lora_r} exceeds registry max_lora_rank={max_rank} for slug={slug!r}"
                        )
                except (TypeError, ValueError):
                    pass

    compose = _get_nested(config, "rewards.compose_method")
    if compose is not None and compose not in ("advantage_weighted", "naive_sum"):
        errors.append(
            f"rewards.compose_method={compose!r} must be 'advantage_weighted' or 'naive_sum'"
        )

    rewards = config.get("rewards") or {}
    unknown_rewards = set(rewards.keys()) - _KNOWN_REWARD_KEYS
    if unknown_rewards:
        errors.append(
            f"Unknown rewards keys: {sorted(unknown_rewards)}. Known: {sorted(_KNOWN_REWARD_KEYS)}"
        )

    for reward_name in _KNOWN_REWARD_SUBKEYS:  # excludes compose_method (a string)
        val = rewards.get(reward_name)
        if val is not None and not isinstance(val, dict):
            errors.append(
                f"rewards.{reward_name} must be a mapping (e.g. {{enabled: false}}), "
                f"got {type(val).__name__}: {val!r}"
            )

    for reward_name, allowed in _KNOWN_REWARD_SUBKEYS.items():
        sub = rewards.get(reward_name)
        if not isinstance(sub, dict):
            continue
        unknown_sub = set(sub.keys()) - allowed
        if unknown_sub:
            errors.append(
                f"Unknown sub-keys under rewards.{reward_name}: {sorted(unknown_sub)}. "
                f"Allowed: {sorted(allowed)}"
            )

    model = config.get("model")
    if isinstance(model, dict):
        if "initial_adapter" in model and (
            not isinstance(model["initial_adapter"], str)
            or not model["initial_adapter"].strip()
        ):
            errors.append("model.initial_adapter must be a nonempty local path")
        unknown_model = set(model) - _KNOWN_MODEL_KEYS
        if unknown_model:
            errors.append(
                f"Unknown model keys: {sorted(unknown_model)}. "
                f"Known: {sorted(_KNOWN_MODEL_KEYS)}"
            )
        vllm_mode = model.get("vllm_mode", "colocate")
        if vllm_mode not in _KNOWN_VLLM_MODES:
            errors.append(
                f"Unknown model.vllm_mode: {vllm_mode!r}. "
                f"Known: {sorted(_KNOWN_VLLM_MODES)}"
            )
        elif vllm_mode == "server":
            if model.get("use_vllm") is not True:
                errors.append("model.vllm_mode: server requires use_vllm: true")
            if model.get("vllm_enable_sleep_mode"):
                errors.append(
                    "model.vllm_mode: server cannot use vllm_enable_sleep_mode"
                )
            for key in ("vllm_server_port", "vllm_group_port"):
                if type(model.get(key)) is not int:
                    errors.append(f"model.vllm_mode: server requires int model.{key}")
            if type(model.get("vllm_server_gpu")) is not int:
                errors.append(
                    "model.vllm_mode: server requires int model.vllm_server_gpu"
                )
        else:
            server_only = {
                "vllm_server_port",
                "vllm_group_port",
                "vllm_server_gpu",
            } & set(model)
            if server_only:
                errors.append(
                    f"model keys {sorted(server_only)} only apply to vllm_mode: server"
                )

    training = config.get("training")
    successful = rewards.get("successful_length") or {}
    if successful:
        if successful.get("kind") not in {"linear", "relative"}:
            errors.append("rewards.successful_length.kind must be linear or relative")
        cap = successful.get("max_len")
        if type(cap) is not int or cap <= 0:
            errors.append("rewards.successful_length.max_len must be a positive int")
        weight = successful.get("weight")
        if not isinstance(weight, (int, float)) or not 0 <= weight < 1:
            errors.append("rewards.successful_length.weight must be in [0, 1)")
        if successful.get("enabled"):
            if rewards.get("compose_method") != "naive_sum" or (
                (training or {}).get("scale_rewards") != "none"
            ):
                errors.append(
                    "successful_length requires naive_sum and scale_rewards: none"
                )
            if (rewards.get("token_length") or {}).get("enabled"):
                errors.append(
                    "successful_length cannot be combined with the old cosine"
                )
    if isinstance(training, dict):
        unknown_tr = set(training) - _KNOWN_TRAINING_KEYS
        if unknown_tr:
            errors.append(
                f"Unknown training keys: {sorted(unknown_tr)}. "
                f"Known: {sorted(_KNOWN_TRAINING_KEYS)}"
            )
        env_server = training.get("env_server")
        if isinstance(env_server, dict):
            unknown_es = set(env_server) - _KNOWN_ENV_SERVER_KEYS
            if unknown_es:
                errors.append(
                    f"Unknown training.env_server keys: {sorted(unknown_es)}. "
                    f"Known: {sorted(_KNOWN_ENV_SERVER_KEYS)}"
                )
        scale = training.get("scale_rewards")
        if scale is not None and scale not in _KNOWN_SCALE_REWARDS:
            errors.append(
                f"Unknown training.scale_rewards: {scale!r}. "
                f"Known: {sorted(_KNOWN_SCALE_REWARDS)}"
            )
        loss_type = training.get("loss_type")
        if loss_type is not None and loss_type not in _KNOWN_LOSS_TYPES:
            errors.append(
                f"Unknown training.loss_type: {loss_type!r}. "
                f"Known: {sorted(_KNOWN_LOSS_TYPES)}"
            )
        is_mode = training.get("vllm_importance_sampling_mode")
        if is_mode is not None and is_mode not in _KNOWN_VLLM_IS_MODES:
            errors.append(
                f"Unknown training.vllm_importance_sampling_mode: {is_mode!r}. "
                f"Known: {sorted(_KNOWN_VLLM_IS_MODES)}"
            )

    env_config = (config.get("training") or {}).get("env_config")
    if isinstance(env_config, dict):
        try:
            resolve_enable_fill(env_config)
            resolve_enable_scroll(env_config)
            resolve_observation_format(env_config)
            resolve_interaction_tools(env_config)
        except ValueError as exc:
            errors.append(f"training: {exc}")
        unknown_ec = set(env_config) - _KNOWN_ENV_CONFIG_KEYS
        if unknown_ec:
            errors.append(
                f"Unknown training.env_config keys: {sorted(unknown_ec)}. "
                f"Known: {sorted(_KNOWN_ENV_CONFIG_KEYS)}"
            )
        mt_err = _max_turns_error(env_config, "training.env_config")
        if mt_err:
            errors.append(mt_err)
        tasks_err = _tasks_error(env_config, "training.env_config")
        if tasks_err:
            errors.append(tasks_err)

    eval_cfg = config.get("eval")
    if isinstance(eval_cfg, dict):
        unknown_eval = set(eval_cfg) - _KNOWN_EVAL_KEYS
        if unknown_eval:
            errors.append(
                f"Unknown eval keys: {sorted(unknown_eval)}. Known: {sorted(_KNOWN_EVAL_KEYS)}"
            )
        agentic = eval_cfg.get("agentic")
        if isinstance(agentic, dict):
            unknown_ag = set(agentic) - _KNOWN_EVAL_AGENTIC_KEYS
            if unknown_ag:
                errors.append(
                    f"Unknown eval.agentic keys: {sorted(unknown_ag)}. "
                    f"Known: {sorted(_KNOWN_EVAL_AGENTIC_KEYS)}"
                )
            # Mirror the resolutions the pipeline itself applies: training
            # questions occupy [0, env_config.size) with train.py's default of
            # 500, and a split without n_episodes falls back to
            # eval.agentic.n_episodes (agentic_eval defaults it to 100).
            size_val = (
                env_config.get("size", 500) if isinstance(env_config, dict) else 500
            )
            try:
                train_size = int(size_val)
            except (TypeError, ValueError):
                train_size = 500
            try:
                default_n = int(agentic.get("n_episodes", 100))
            except (TypeError, ValueError):
                default_n = 100
            errors.extend(
                _split_errors(
                    agentic.get("splits"),
                    train_size=train_size,
                    default_n_episodes=default_n,
                )
            )

    unknown_top = set(config.keys()) - _KNOWN_TOP_LEVEL_KEYS
    if unknown_top:
        errors.append(
            f"Unknown top-level keys: {sorted(unknown_top)}. Known: {sorted(_KNOWN_TOP_LEVEL_KEYS)}"
        )

    if errors:
        msg = "Config validation failed:\n" + "\n".join(f" - {e}" for e in errors)
        raise ValueError(msg)
