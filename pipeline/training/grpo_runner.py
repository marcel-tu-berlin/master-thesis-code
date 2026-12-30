import json
import os
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer
from trl.chat_template_utils import parse_response

from training.config_schema import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_N_ROLLOUTS,
    resolve_checkpoint_steps,
    resolve_max_turns,
)
from training.env_termination import (
    EPISODE_BOUNDARY,
    environment_tool_call_loop,
    verify_native_tool_loop,
)
from training.registry import LORA_TARGET_MODULES, get_model_config


class _EnvironmentGRPOTrainer(GRPOTrainer):
    """Pinned native GRPO with environment completion as the episode boundary."""

    episode_boundary = EPISODE_BOUNDARY

    def _tool_call_loop(self, *args, **kwargs):
        if self.environments is None:
            return super()._tool_call_loop(*args, **kwargs)
        verify_native_tool_loop(GRPOTrainer._tool_call_loop)
        return environment_tool_call_loop(
            self, *args, **kwargs, parse_response=parse_response
        )


class _ReadinessGRPOTrainer(_EnvironmentGRPOTrainer):
    """TRL trainer with opt-in, read-only capture at its native boundaries."""

    def __init__(self, *args, readiness_recorder, **kwargs) -> None:
        self._readiness_recorder = readiness_recorder
        self._capture_loss_logps = False
        self._current_loss_logps = None
        super().__init__(*args, **kwargs)

    def _generate_and_score_completions(self, inputs):
        source_inputs = self._readiness_recorder.snapshot(inputs)
        prepared = super()._generate_and_score_completions(inputs)
        self._readiness_recorder.record_rollout_batch(source_inputs, prepared)
        return prepared

    def _get_per_token_logps_and_entropies(self, *args, **kwargs):
        result = super()._get_per_token_logps_and_entropies(*args, **kwargs)
        if self._capture_loss_logps:
            self._current_loss_logps = result[0]
        return result

    def _compute_loss(self, model, inputs):
        self._capture_loss_logps = True
        self._current_loss_logps = None
        try:
            loss = super()._compute_loss(model, inputs)
        finally:
            self._capture_loss_logps = False
        self._readiness_recorder.record_loss(
            inputs,
            loss,
            self._current_loss_logps,
            {
                "loss_type": self.loss_type,
                "importance_sampling_level": self.importance_sampling_level,
                "epsilon_low": self.epsilon_low,
                "epsilon_high": self.epsilon_high,
            },
        )
        return loss

    def training_step(self, model, inputs, num_items_in_batch):
        result = super().training_step(model, inputs, num_items_in_batch)
        if self._step % self.current_gradient_accumulation_steps == 0:
            self._readiness_recorder.record_gradients(model, self._step)
        return result

    def log(self, logs, start_time=None) -> None:
        super().log(logs, start_time)
        self._readiness_recorder.record_log(logs)


class GRPORunner:
    """TRL + PEFT GRPO: loads the model, applies LoRA, and runs GRPOTrainer
    against a live environment server."""

    def __init__(self, config: dict) -> None:
        self.config = config
        model_cfg = get_model_config(config["model"]["slug"])
        revision = config["model"].get("revision")

        lora_rank = int(config["model"].get("lora_r", model_cfg["max_lora_rank"]))
        lora_alpha = int(config["model"].get("lora_alpha", lora_rank * 2))
        max_seq = int(
            config["model"].get("max_seq_length", model_cfg["max_seq_length"])
        )
        # vLLM colocate is the default generation backend for training. It is
        # required for the agentic rollout path and is the only tractable option
        # for GRPO on a single GPU. Set model.use_vllm: false to fall back to HF.
        use_vllm = config["model"].get("use_vllm", True)

        # Expandable segments reduce allocator fragmentation so vLLM colocate
        # and training coexist on 24 GB. torch parses the setting at the first
        # CUDA allocation (the from_pretrained below), so it is set here rather
        # than at import.
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_cfg["model_name"], revision=revision
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_cfg["model_name"],
            revision=revision,
            torch_dtype=dtype,
            device_map="auto",
        )
        self.model.config.use_cache = False

        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=LORA_TARGET_MODULES,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.model, lora_config)
        self.model.enable_input_require_grads()

        self._lora_rank = lora_rank
        self._max_seq = max_seq
        self._use_vllm = use_vllm

    def completion_budget(self) -> int:
        """Tokens one trajectory may generate, tool results included: the
        trainer's max_completion_length."""
        t = self.config["training"]
        max_prompt_len = int(t.get("max_prompt_length", self._max_seq // 2))
        return self._max_seq - max_prompt_len

    def _grpo_config(self, output_dir: str) -> GRPOConfig:
        t = self.config["training"]
        checkpoint_steps = resolve_checkpoint_steps(self.config)
        max_completion_len = self.completion_budget()

        # Bound activation memory: forward/backward completions in small
        # micro-batches and accumulate gradients over `batch_size` whole
        # prompt-groups per optimizer step.
        #
        # `batch_size` defaults to 4, not 1, and the difference is not a
        # performance knob. TRL centres advantages on the per-group mean
        # (grpo_trainer.py:2177, scale_rewards="group"), so a group whose
        # rollouts all score alike yields exactly zero advantage. A binary
        # env_reward saturates that way often, so with one group per step many
        # optimizer steps would apply a zero update. A length cost varies within
        # the group and does not saturate, so the task-only arm would lose more
        # steps than the arms it is compared with. With four groups a step is
        # dead only when every group in it saturates.
        #
        # `training.scale_rewards` picks the std those advantages are divided by
        # (TRL: group | batch | none). Under `group`, a shaped reward's weight
        # cancels in every group whose task reward is constant - the std of
        # R_task - lambda*C is lambda*std(C) there, so the advantage is the same
        # at every lambda. The study runs under `none`, which keeps the weight a
        # dose; `group` is TRL's own default.
        n_rollouts = int(t.get("n_rollouts", DEFAULT_N_ROLLOUTS))
        batch_size = int(t.get("batch_size", DEFAULT_BATCH_SIZE))
        total_completions = batch_size * n_rollouts
        micro = int(t.get("micro_batch_size", 2))
        if micro < 1 or total_completions % micro != 0:
            micro = 1
        grad_accum = total_completions // micro
        max_steps = int(t.get("max_steps", 500))
        # Print the resolved geometry: cross-arm comparisons are only valid
        # between runs that agree on it, and the log is where that is checked.
        print(
            f"Batch geometry: batch_size={batch_size}  n_rollouts={n_rollouts}  "
            f"micro_batch_size={micro}  grad_accum={grad_accum}  max_steps={max_steps}"
        )

        kwargs = dict(
            temperature=float(t.get("temperature", 1.0)),
            learning_rate=float(t.get("learning_rate", 5e-6)),
            adam_beta1=0.9,
            adam_beta2=0.99,
            weight_decay=float(t.get("weight_decay", 0.1)),
            warmup_ratio=float(t.get("warmup_ratio", 0.1)),
            lr_scheduler_type=str(t.get("lr_scheduler_type", "constant_with_warmup")),
            optim=str(t.get("optim", "adamw_torch_fused")),
            logging_steps=1,
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            gradient_checkpointing=True,
            # TRL 1.6 counts per_device_train_batch_size in completions, and a
            # full prompt-group is num_generations completions. Micro-batch the
            # forward pass and accumulate, so one optimizer step still consumes
            # whole groups and max_steps counts steps of `batch_size` prompts.
            per_device_train_batch_size=micro,
            gradient_accumulation_steps=grad_accum,
            num_generations=n_rollouts,
            max_completion_length=max_completion_len,
            max_steps=max_steps,
            save_steps=(
                checkpoint_steps[0]
                if checkpoint_steps
                else int(t.get("save_steps", 100))
            ),
            output_dir=output_dir,
            report_to="none",
            beta=float(t.get("kl_beta", 0.0)),
            seed=int(self.config.get("seed", 42)),
            num_iterations=int(t.get("num_iterations", 1)),
            scale_rewards=str(t.get("scale_rewards", "group")),
            loss_type=str(t.get("loss_type", "dapo")),
        )
        if checkpoint_steps:
            kwargs["save_total_limit"] = None
        print(
            f"Recipe: optim={kwargs['optim']}  lr_scheduler_type={kwargs['lr_scheduler_type']}  "
            f"kl_beta={kwargs['beta']}  learning_rate={kwargs['learning_rate']}  "
            f"num_iterations={kwargs['num_iterations']}  "
            f"scale_rewards={kwargs['scale_rewards']}  loss_type={kwargs['loss_type']}"
        )
        # Cap the tool-calling loop. TRL treats an unset
        # max_tool_calling_iterations as sys.maxsize, which would leave the loop
        # unbounded. resolve_max_turns is shared with the eval loop, so an unset
        # env_config.max_turns means the same episode process (one iteration) on
        # both sides.
        kwargs["max_tool_calling_iterations"] = resolve_max_turns(t.get("env_config"))
        if self._use_vllm:
            kwargs["use_vllm"] = True
            kwargs["vllm_mode"] = "colocate"
            kwargs["vllm_gpu_memory_utilization"] = float(
                self.config["model"].get("gpu_memory_utilization", 0.3)
            )
            # Cap vLLM's context to the training seq length. Qwen3's native 40k
            # context would demand a ~4 GiB KV cache and OOM the colocated engine.
            kwargs["vllm_max_model_length"] = self._max_seq
            # TRL 1.6's default correction for the vLLM-vs-trainer logprob
            # mismatch is sequence_mask: the per-EPISODE weight exp(sum of
            # per-token drift) multiplies the loss, and a weight outside
            # [0, 3.0] is zeroed. The summed drift grows with completion
            # length, so long episodes lose their gradient preferentially. The
            # study configs therefore name token_truncate. "off" disables the
            # correction, the four TRL mode names pass through, absent keeps
            # TRL's default.
            is_mode = t.get("vllm_importance_sampling_mode")
            if is_mode == "off":
                kwargs["vllm_importance_sampling_correction"] = False
            elif is_mode is not None:
                kwargs["vllm_importance_sampling_mode"] = str(is_mode)
            print(
                f"vLLM importance sampling mode: "
                f"{is_mode if is_mode is not None else 'sequence_mask (TRL default)'}"
            )
        return GRPOConfig(**kwargs)

    def train(
        self,
        dataset,
        reward_fn,
        output_dir: str,
        callbacks=None,
        *,
        server=None,
        make_factory=None,
        readiness_recorder=None,
        resume_from_checkpoint=None,
    ) -> None:
        # Agentic path: the runner owns the env-server subprocess lifecycle.
        # `server` is an unstarted EnvServerProcess; once it is up, build the
        # TRL environment_factory against its base_url. Dataset path: both stay
        # None and the trainer runs without environments.
        environment_factory = None
        try:
            if server is not None:
                if make_factory is None:
                    raise ValueError(
                        "train(server=...) requires make_factory(base_url)"
                    )
                # environment_factory is an experimental TRL feature; silence its warn.
                os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
                server.start()
                server.wait_until_ready()
                # The env client (adapter._connect) imports `browsergym_env` from
                # the OpenEnv repo's envs/ dir, which is not on PyPI - put it on the
                # training process's path (the server subprocess got it via PYTHONPATH).
                if server.repo_envs_path not in sys.path:
                    sys.path.insert(0, server.repo_envs_path)
                environment_factory = make_factory(server.base_url)
            kwargs = dict(
                model=self.model,
                processing_class=self.tokenizer,
                reward_funcs=[reward_fn],
                args=self._grpo_config(output_dir),
                train_dataset=dataset,
                callbacks=callbacks or [],
            )
            if environment_factory is not None:
                kwargs["environment_factory"] = environment_factory
            trainer_class = (
                _ReadinessGRPOTrainer
                if readiness_recorder is not None
                else _EnvironmentGRPOTrainer
            )
            if readiness_recorder is not None:
                kwargs["readiness_recorder"] = readiness_recorder
            trainer = trainer_class(**kwargs)
            if readiness_recorder is not None:
                readiness_recorder.record_trainer_settings(trainer)
                readiness_recorder.record_parameters("before", self.model)
            # resume_from_checkpoint (training.pause): the Trainer restores
            # adapter, optimizer, scheduler, RNG and trainer state, and TRL
            # regenerates the rollout buffer for the first resumed step.
            trainer.train(
                resume_from_checkpoint=(
                    str(resume_from_checkpoint) if resume_from_checkpoint else None
                )
            )
            if readiness_recorder is not None:
                readiness_recorder.record_parameters("after", self.model)
            self._save_train_log(trainer, output_dir)
        finally:
            if server is not None:
                server.stop()

    def save_lora(self, path: str) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"LoRA saved to {path}")

    @staticmethod
    def _save_train_log(trainer, output_dir: str) -> None:
        """Persist TRL's in-memory log_history to train_log.json.

        TRL writes a checkpoint every `save_steps` (100 by default, since
        GRPOConfig's save_strategy is STEPS), but those carry only what the
        trainer needs to resume. The per-step curves - reward/kl/loss/completion
        length plus the per-component reward metrics the callback merged in -
        live in `state.log_history` and would vanish on exit. Dump them so
        training curves can be drawn from them.

        This runs after `trainer.train()` returns, so a killed run loses the
        file; its curves survive only as text in the console log.
        """
        log = getattr(getattr(trainer, "state", None), "log_history", None)
        if not log:
            return
        path = os.path.join(output_dir, "train_log.json")
        with open(path, "w") as f:
            json.dump(log, f, indent=2)
        print(f"Training log saved to {path}")
