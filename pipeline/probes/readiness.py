"""Evidence capture of the base-model screening (`training.train --readiness-capture`).

The screening gave every candidate family one rollout batch of the untrained
model and one optimizer update at learning rate 0. This recorder stores that
batch in `runs/<experiment_id>/readiness/`: prompts, completions, rewards, token
masks, advantages, loss inputs and gradients. It never changes any of them.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from training.config_schema import DEFAULT_BATCH_SIZE, DEFAULT_N_ROLLOUTS
from training.env_stamp import collect_env_stamp

ROOT = Path(__file__).resolve().parents[2]
CAPTURE_DIR = "readiness"
CAPTURE_SCHEMA = 1


def _canonical_hash(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(root: Path = ROOT) -> dict[str, str]:
    """Hash every source file that can change training or evaluation semantics."""
    paths: list[Path] = []
    for directory in (
        root / "pipeline/training",
        root / "pipeline/domains",
        root / "pipeline/eval",
    ):
        paths.extend(directory.rglob("*.py"))
    paths.extend(
        root / name
        for name in ("requirements.lock.txt", "setup.sh", "pipeline/OPENENV_COMMIT")
    )
    paths.append(root / "pipeline/probes/readiness.py")
    return {
        str(path.relative_to(root)): _file_hash(path)
        for path in sorted(set(paths))
        if path.is_file() and "__pycache__" not in path.parts
    }


def _get(config: dict, dotted: str):
    value = config
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _jsonable(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        tensor = value.detach().cpu()
        return tensor.item() if getattr(tensor, "ndim", 1) == 0 else tensor.tolist()
    return str(value)


def _atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _revision_from_snapshot_path(path: str | None) -> str | None:
    if not path:
        return None
    parts = Path(path).parts
    try:
        revision = parts[parts.index("snapshots") + 1]
    except (IndexError, ValueError):
        return None
    if len(revision) != 40:
        return None
    try:
        int(revision, 16)
    except ValueError:
        return None
    return revision


def _resolved_tokenizer_revision(
    tokenizer, requested_revision: str | None
) -> str | None:
    observed = getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
    if observed:
        return str(observed)
    name = getattr(tokenizer, "name_or_path", None)
    if not name or not requested_revision:
        return None
    try:
        from transformers.utils.hub import cached_file

        path = cached_file(
            name,
            "tokenizer_config.json",
            revision=requested_revision,
            local_files_only=True,
        )
    except (ImportError, OSError):
        return None
    return _revision_from_snapshot_path(path)


class ReadinessRecorder:
    """Capture one rollout batch and its first optimizer update without mutation."""

    def __init__(
        self,
        run_dir: str | Path,
        config: dict,
        *,
        started_monotonic: float | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / CAPTURE_DIR
        self.path.mkdir(parents=True, exist_ok=True)
        self.config = copy.deepcopy(config)
        training = config.get("training") or {}
        batch_size = int(training.get("batch_size", DEFAULT_BATCH_SIZE))
        n_rollouts = int(training.get("n_rollouts", DEFAULT_N_ROLLOUTS))
        micro = int(training.get("micro_batch_size", 1))
        self.max_loss_shards = batch_size * n_rollouts // micro
        self._loss_shards = 0
        self._reward_recorded = False
        self._batch_recorded = False
        self._started = (
            started_monotonic if started_monotonic is not None else time.perf_counter()
        )
        elapsed = time.perf_counter() - self._started

        hashes = source_hashes()
        repo_path = _get(config, "training.env_server.repo_path")
        stack = collect_env_stamp(repo_path)
        self._trl_version = (stack.get("packages") or {}).get("trl")
        self.metadata = {
            "schema_version": CAPTURE_SCHEMA,
            "status": "running",
            "started_at": (datetime.now(UTC) - timedelta(seconds=elapsed)).isoformat(),
            "config_sha256": _canonical_hash(config),
            "source_hashes": hashes,
            "source_sha256": _canonical_hash(hashes),
            "stack": stack,
            "stack_sha256": _canonical_hash(stack),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        _atomic_json(self.path / "metadata.json", self.metadata)

    def snapshot(self, value):
        return _jsonable(value)

    def wrap_reward(self, reward_fn, diagnostic_components: dict):
        def captured_reward(prompts, completions, **kwargs):
            total = reward_fn(prompts, completions, **kwargs)
            if not self._reward_recorded:
                raw = {
                    name: list(component(prompts, completions, **kwargs))
                    for name, component in diagnostic_components.items()
                }
                environments = kwargs.get("environments") or []
                columns = {
                    key: value
                    for key, value in kwargs.items()
                    if key
                    not in {
                        "environments",
                        "trainer_state",
                        "log_extra",
                        "log_metric",
                    }
                }
                records = []
                n_rollouts = int(
                    (self.config.get("training") or {}).get(
                        "n_rollouts", DEFAULT_N_ROLLOUTS
                    )
                )
                completion_ids = kwargs.get("completion_ids") or [[] for _ in total]
                seeds = columns.get("seed") or [None for _ in total]
                for index in range(len(total)):
                    env = environments[index] if index < len(environments) else None
                    records.append(
                        {
                            "index": index,
                            "group_index": index // n_rollouts,
                            "slot_index": index % n_rollouts,
                            "seed": seeds[index] if index < len(seeds) else None,
                            "prompt": _jsonable(prompts[index]),
                            "completion": _jsonable(completions[index]),
                            "completion_ids": _jsonable(completion_ids[index]),
                            "environment": {
                                "reward": _jsonable(getattr(env, "reward", None)),
                                "done": _jsonable(getattr(env, "done", None)),
                            },
                            "raw_rewards": {
                                name: _jsonable(values[index])
                                for name, values in raw.items()
                            },
                            "composed_reward": _jsonable(total[index]),
                        }
                    )
                _atomic_json(
                    self.path / "reward_batch.json",
                    {"columns": _jsonable(columns), "records": records},
                )
                self._reward_recorded = True
            return total

        captured_reward.__name__ = getattr(reward_fn, "__name__", "readiness_reward")
        return captured_reward

    def record_rollout_batch(self, inputs, prepared) -> None:
        if self._batch_recorded:
            return
        selected = {
            key: value
            for key, value in prepared.items()
            if key
            in {
                "prompt_ids",
                "prompt_mask",
                "completion_ids",
                "completion_mask",
                "tool_mask",
                "advantages",
                "num_items_in_batch",
                "old_per_token_logps",
                "sampling_per_token_logps",
                "importance_sampling_ratio",
                "ref_per_token_logps",
            }
        }
        _atomic_json(
            self.path / "rollout_batch.json",
            {"source_inputs": _jsonable(inputs), "prepared": _jsonable(selected)},
        )
        self._batch_recorded = True

    def record_loss(self, inputs, loss, per_token_logps, settings: dict) -> None:
        if self._loss_shards >= self.max_loss_shards:
            return
        selected = {
            key: value
            for key, value in inputs.items()
            if key
            in {
                "completion_ids",
                "completion_mask",
                "tool_mask",
                "advantages",
                "num_items_in_batch",
                "old_per_token_logps",
                "importance_sampling_ratio",
            }
        }
        record = {
            "shard": self._loss_shards,
            "inputs": _jsonable(selected),
            "per_token_logps": _jsonable(per_token_logps),
            "loss": _jsonable(loss),
            "settings": _jsonable(settings),
        }
        with (self.path / "loss_shards.jsonl").open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
        self._loss_shards += 1

    def record_log(self, logs: dict) -> None:
        with (self.path / "step_log.jsonl").open("a") as handle:
            handle.write(json.dumps(_jsonable(logs), sort_keys=True) + "\n")
            handle.flush()

    def record_gradients(self, model, accumulation_step: int) -> None:
        finite = True
        squared_norm = 0.0
        tensors = 0
        for parameter in model.parameters():
            if not parameter.requires_grad or parameter.grad is None:
                continue
            grad = parameter.grad.detach().float()
            finite = finite and bool(grad.isfinite().all().item())
            squared_norm += float((grad * grad).sum().item())
            tensors += 1
        record = {
            "accumulation_step": accumulation_step,
            "finite": finite,
            "l2_norm": math.sqrt(squared_norm),
            "tensors": tensors,
        }
        with (self.path / "gradients.jsonl").open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()

    def record_parameters(self, label: str, model) -> None:
        digest = hashlib.sha256()
        finite = True
        tensors = 0
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            value = parameter.detach().float().cpu().contiguous()
            finite = finite and bool(value.isfinite().all().item())
            digest.update(name.encode())
            digest.update(value.numpy().tobytes())
            tensors += 1
        path = self.path / "parameters.json"
        records = json.loads(path.read_text()) if path.exists() else {}
        records[label] = {
            "sha256": digest.hexdigest(),
            "finite": finite,
            "tensors": tensors,
        }
        _atomic_json(path, records)

    def record_trainer_settings(self, trainer) -> None:
        args = trainer.args
        model_config = getattr(getattr(trainer, "model", None), "config", None)
        tokenizer = getattr(trainer, "processing_class", None)
        settings = {
            "trl_version": self._trl_version,
            "bf16": bool(args.bf16),
            "fp16": bool(args.fp16),
            "loss_type": trainer.loss_type,
            "scale_rewards": trainer.scale_rewards,
            "epsilon_low": trainer.epsilon_low,
            "epsilon_high": trainer.epsilon_high,
            "importance_sampling_level": trainer.importance_sampling_level,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "num_generations": trainer.num_generations,
            "max_completion_length": trainer.max_completion_length,
            "episode_boundary": getattr(trainer, "episode_boundary", None),
            "model_revision": getattr(model_config, "_commit_hash", None),
            "tokenizer_revision": _resolved_tokenizer_revision(
                tokenizer, _get(self.config, "model.revision")
            ),
        }
        try:
            import torch

            settings["cuda_device"] = torch.cuda.get_device_name(0)
        except (AssertionError, ImportError, RuntimeError):
            settings["cuda_device"] = None
        _atomic_json(self.path / "trainer_settings.json", settings)

    def finish(self, status: str, error: str | None = None) -> None:
        self.metadata["status"] = status
        self.metadata["finished_at"] = datetime.now(UTC).isoformat()
        self.metadata["duration_seconds"] = round(
            time.perf_counter() - self._started, 3
        )
        if error is not None:
            self.metadata["error"] = error
        _atomic_json(self.path / "metadata.json", self.metadata)
