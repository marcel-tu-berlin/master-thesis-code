from types import SimpleNamespace

import pytest

from eval.agentic_eval import (
    _completion_budget,
    _generate_with_context_limit,
    _metrics_to_dict,
)
from eval.metrics import SampleResult, compute_metrics

# --- _completion_budget: eval must match the training generation budget ---


def test_completion_budget_defaults_to_training_budget():
    # max_seq 2048, default max_prompt = 1024 -> completion budget 1024 (NOT 512).
    cfg = {"model": {"max_seq_length": 2048}, "training": {}}
    assert _completion_budget(cfg, 2048) == 1024


def test_completion_budget_respects_explicit_override():
    cfg = {"model": {"max_seq_length": 2048}, "eval": {"max_new_tokens": 700}}
    assert _completion_budget(cfg, 2048) == 700


def test_completion_budget_honors_max_prompt_length():
    cfg = {"model": {"max_seq_length": 2048}, "training": {"max_prompt_length": 256}}
    assert _completion_budget(cfg, 2048) == 1792


def test_full_page_must_fit_with_completion_budget_before_generation():
    calls = []
    model = SimpleNamespace(generate=lambda **kwargs: calls.append(kwargs))
    enc = {"input_ids": SimpleNamespace(shape=(1, 4097))}
    with pytest.raises(ValueError, match=r"4097.*4096.*8192-token context"):
        _generate_with_context_limit(model, enc, 4096, 8192)
    assert calls == []

    _generate_with_context_limit(model, enc, 4096, 16384, do_sample=False)
    assert calls == [{**enc, "max_new_tokens": 4096, "do_sample": False}]


# --- _metrics_to_dict: serialize EvalMetrics for the report ---


def test_metrics_to_dict_shape():
    m = compute_metrics(
        [
            SampleResult(True, 10, n_steps=1, reward=1.0),
            SampleResult(False, 20, n_steps=1, reward=0.05),
        ]
    )
    d = _metrics_to_dict(m)
    assert d["accuracy"] == 0.5 and d["n_samples"] == 2 and d["n_correct"] == 1
    assert d["samples"][0] == {
        "correct": True,
        "n_tokens": 10,
        "n_steps": 1,
        "reward": 1.0,
        "terminated": None,
        "stop_reason": None,
        "tool_calls": None,
        "n_actions": None,
        "n_invalid_actions": None,
        "n_repeated_actions": None,
        "episode_wall_seconds": None,
        "inference_wall_seconds": None,
    }
    assert "mean_token_count" in d and "mean_steps" in d
