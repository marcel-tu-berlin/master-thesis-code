"""Server-mode vLLM must not change what colocate mode generates or truncates.

TRL 1.6.0 server mode samples `prompts[::num_generations]` with n=num_generations
on every call, including post-tool turns whose slots carry different histories.
These tests fail without training/vllm_server_mode.py wired into the loop.
"""

import json
from types import SimpleNamespace

import pytest

from training import cost
from training.config_schema import validate_config
from training.env_termination import environment_tool_call_loop
from training.vllm_server_mode import (
    check_grouped_prompts,
    context_ceiling,
    generate_post_tool_turn,
)


def _call(*names):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": n, "arguments": {}}}
            for n in names
        ],
    }


class _Env:
    def __init__(self, finish_after):
        self.finish_after = finish_after
        self.done = False
        self.reward = 0.0
        self.calls = 0

    def act(self):
        self.calls += 1
        self.done = self.calls >= self.finish_after
        self.reward = 1.0 if self.done else 0.0
        return "finished" if self.done else "continue"


def _trainer(envs, *, mode, n=8, cap=None, max_pos=100, budget=32):
    seen = []

    def generate(prompts, images, fields):
        seen.append((trainer.num_generations, [list(p) for p in prompts]))
        return [[21, 22, 2] for _ in prompts], [[-0.25] * 3 for _ in prompts]

    trainer = SimpleNamespace(
        environments=envs,
        _sync_tool_dicts=[{"act": e.act} for e in envs],
        _async_tool_dicts=[{} for _ in envs],
        _get_tool_suffix_ids=lambda messages: [90, 91],
        _generate_single_turn=generate,
        max_tool_calling_iterations=8,
        max_completion_length=budget,
        use_vllm=mode is not None,
        vllm_mode=mode,
        num_generations=n,
        num_generations_eval=n,
        args=SimpleNamespace(vllm_max_model_length=cap),
        _is_vlm=False,
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=max_pos)),
        _tokenizer=None,
    )
    return trainer, seen


def _loop(trainer, envs, prompt_len=1):
    return environment_tool_call_loop(
        trainer,
        [[{"role": "user", "content": "task"}] for _ in envs],
        [[100 + i] * prompt_len for i in range(len(envs))],
        [[11, 12, 2] for _ in envs],
        [[_call("act")] for _ in envs],
        [[-0.5] * 3 for _ in envs],
        None,
        {},
        parse_response=lambda tokenizer, ids: _call("act"),
    )


def test_post_tool_turn_generates_one_continuation_per_slot_in_server_mode():
    envs = [_Env(3) for _ in range(8)]
    trainer, seen = _trainer(envs, mode="server", cap=1000)
    _loop(trainer, envs)
    assert seen, "the loop must generate post-tool turns"
    # Every post-tool call sees group size 1 and all eight distinct histories.
    assert all(n == 1 for n, _ in seen)
    assert len({tuple(p) for p in seen[0][1]}) == 8
    assert trainer.num_generations == 8 and trainer.num_generations_eval == 8


def test_colocate_mode_calls_the_native_generation_unchanged():
    envs = [_Env(2) for _ in range(2)]
    trainer, seen = _trainer(envs, mode=None)
    _loop(trainer, envs)
    assert [n for n, _ in seen] == [8]


def test_group_size_is_restored_when_generation_fails():
    trainer = SimpleNamespace(use_vllm=True, vllm_mode="server")
    trainer.num_generations = trainer.num_generations_eval = 8

    def boom(*args):
        raise RuntimeError("server down")

    trainer._generate_single_turn = boom
    with pytest.raises(RuntimeError, match="server down"):
        generate_post_tool_turn(trainer, [[1]], None, {})
    assert (trainer.num_generations, trainer.num_generations_eval) == (8, 8)


def test_server_mode_drops_feedback_at_the_configured_context_not_max_position():
    # prompt 20 + completion 3 + suffix 2 = 25 tokens: under the model's 100
    # positions, at the configured 25-token context. Colocate drops it there.
    envs = [_Env(100)]
    trainer, seen = _trainer(envs, mode="server", cap=25)
    output = _loop(trainer, envs, prompt_len=20)
    assert seen == []
    assert output[1][0][-1]["role"] == "assistant"
    trainer, seen = _trainer(envs, mode="server", cap=26)
    _loop(trainer, [_Env(100)], prompt_len=20)
    assert seen


def test_server_mode_without_a_context_cap_refuses():
    trainer, _ = _trainer([], mode="server", cap=None)
    with pytest.raises(RuntimeError, match="vllm_max_model_length"):
        context_ceiling(trainer)


def test_grouped_prompt_check():
    check_grouped_prompts([[1, 2]] * 8 + [[3]] * 8, 8)
    check_grouped_prompts([[1], [2]], 1)
    with pytest.raises(RuntimeError, match="differ"):
        check_grouped_prompts([[1, 2]] * 7 + [[1, 3]], 8)
    with pytest.raises(RuntimeError, match="multiple"):
        check_grouped_prompts([[1]] * 5, 8)


def _server_config(**model):
    return {
        "experiment_id": "t",
        "model": {
            "slug": "qwen3-4b",
            "use_vllm": True,
            "vllm_mode": "server",
            "vllm_server_port": 8100,
            "vllm_group_port": 51216,
            "vllm_server_gpu": 0,
            **model,
        },
        "training": {
            "mode": "agentic",
            "env": "reasoning_gym",
            "env_config": {"dataset": "chain_sum", "size": 8},
        },
        "rewards": {"env_reward": {"enabled": True}},
    }


def test_server_config_validates():
    validate_config(_server_config())


@pytest.mark.parametrize(
    "change, message",
    [
        ({"vllm_mode": "remote"}, "Unknown model.vllm_mode"),
        ({"use_vllm": False}, "requires use_vllm"),
        ({"vllm_enable_sleep_mode": True}, "sleep_mode"),
        ({"vllm_server_port": "8100"}, "vllm_server_port"),
        ({"vllm_server_gpu": None}, "vllm_server_gpu"),
        ({"vllm_mode": "colocate"}, "only apply to vllm_mode: server"),
    ],
)
def test_server_config_rejects(change, message):
    with pytest.raises(ValueError, match=message):
        validate_config(_server_config(**change))


def test_external_server_gpu_counts_as_allocated(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    clock = iter([0.0, 3600.0])
    monkeypatch.setattr(cost.time, "perf_counter", lambda: next(clock))
    with cost.measure_phase(tmp_path, "train", external_gpus=[0]):
        pass
    start, end = [
        json.loads(line) for line in (tmp_path / "costs.jsonl").read_text().splitlines()
    ]
    assert start["allocated_gpu_count"] == 2
    assert start["external_gpus"] == ["0"]
    assert end["allocated_gpu_hours"] == 2


def test_single_gpu_ledger_records_no_external_field(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with cost.measure_phase(tmp_path, "train"):
        pass
    start = json.loads((tmp_path / "costs.jsonl").read_text().splitlines()[0])
    assert "external_gpus" not in start
    assert start["allocated_gpu_count"] == 1
