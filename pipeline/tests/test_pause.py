"""Pause and continue (training.pause): boundaries, resume points, eval prefix."""

import json
from types import SimpleNamespace

import pytest
import yaml

from eval.agentic_eval import (
    _episode_line,
    _load_finished_episodes,
    _run_multiturn_episodes,
)
from eval.metrics import SampleResult
from training import batch
from training.pause import (
    PAUSE_EXIT_CODE,
    Paused,
    checkpoint_global_step,
    latest_checkpoint,
    pause_file,
    refuse_if_paused,
    resume_point,
)


def _checkpoint(run_dir, step, state=True):
    path = run_dir / f"checkpoint-{step}"
    path.mkdir(parents=True)
    if state:
        (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    return path


def test_latest_checkpoint_is_newest_with_trainer_state(tmp_path):
    assert latest_checkpoint(tmp_path) is None
    _checkpoint(tmp_path, 100)
    newest = _checkpoint(tmp_path, 240)
    _checkpoint(tmp_path, 300, state=False)  # torn save: not resumable
    (tmp_path / "checkpoint-final").mkdir()
    (tmp_path / "checkpoint-evals").mkdir()
    assert latest_checkpoint(tmp_path) == newest
    assert checkpoint_global_step(newest) == 240
    assert checkpoint_global_step(None) == 0


def test_resume_requires_the_frozen_config(tmp_path):
    frozen = {"experiment_id": "x", "training": {"max_steps": 300}}
    (tmp_path / "config.yaml").write_text(yaml.dump(frozen))
    _checkpoint(tmp_path, 200)
    assert resume_point(tmp_path, frozen).name == "checkpoint-200"
    with pytest.raises(ValueError, match="differs"):
        resume_point(tmp_path, {**frozen, "training": {"max_steps": 600}})
    (tmp_path / "checkpoint-final").mkdir()
    with pytest.raises(FileExistsError):
        resume_point(tmp_path, frozen)


def test_pause_file_refuses_a_phase_before_it_starts(tmp_path):
    refuse_if_paused(tmp_path, "train")
    pause_file(tmp_path).write_text("")
    with pytest.raises(Paused):
        refuse_if_paused(tmp_path, "train")


def test_group_observation_keeps_records_through_the_checkpoint(tmp_path):
    from pathlib import Path

    from training.group_observation import GroupObservation

    def config():
        readiness = "configs/archive/development-2026-09-24/readiness/g4-e1.yaml"
        return yaml.safe_load(Path(readiness).read_text())

    path = tmp_path / "group_observations.jsonl"
    lines = [json.dumps({"optimizer_step": s, "records": []}) for s in (1, 100, 290)]
    path.write_text("\n".join(lines) + '\n{"torn')
    runner = SimpleNamespace(tokenizer=None, completion_budget=lambda: 4096)
    observer = GroupObservation(tmp_path, config(), None, runner, resume_step=200)
    assert observer.recorded == {1, 100}
    assert path.read_text().splitlines() == lines[:2]


class _Env:
    def __init__(self):
        self.reward = 0.0
        self.done = False

    def reset(self, seed=None, **_):
        self.seed = seed
        self.reward = 0.0
        self.done = False
        return f"task {seed}"

    def click(self, x):
        self.done = True
        self.reward = 1.0 if self.seed % 2 else 0.0
        return "ok"


def _turn(messages, budget):
    msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": "click", "arguments": {"x": 1}}}
        ],
    }
    return msg, [("click", {"x": 1})], 7


def _episodes(env, path, n, seed_base, start=0, stop_after=None):
    with open(path, "a") as f:

        def on_result(i, r):
            f.write(_episode_line(i, seed_base + i, r))
            f.flush()
            if stop_after is not None and i + 1 == stop_after:
                raise Paused("pause")

        return _run_multiturn_episodes(
            env,
            n,
            seed_base,
            _turn,
            max_turns=2,
            make_messages=lambda o: [{"role": "user", "content": o}],
            tool_names={"click"},
            on_result=on_result,
            start=start,
        )


def _comparable(r: SampleResult) -> dict:
    d = dict(r.__dict__)
    d.pop("episode_wall_seconds")
    d.pop("inference_wall_seconds")
    return d


def test_paused_eval_continues_to_the_same_results(tmp_path):
    full = _episodes(_Env(), tmp_path / "full.jsonl", 5, 1000)

    path = tmp_path / "episodes_agentic.jsonl"
    with pytest.raises(Paused):
        _episodes(_Env(), path, 5, 1000, stop_after=2)
    with open(path, "a") as f:
        f.write('{"index": 2, "torn')  # killed mid-write
    prior = _load_finished_episodes(str(path), 5, 1000)
    assert len(prior) == 2
    rest = _episodes(_Env(), path, 5, 1000, start=len(prior))
    resumed = prior + rest

    assert [_comparable(r) for r in resumed] == [_comparable(r) for r in full]
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["index"] for line in lines] == [0, 1, 2, 3, 4]


def test_foreign_episode_file_is_refused(tmp_path):
    path = tmp_path / "episodes_agentic.jsonl"
    _episodes(_Env(), path, 2, 1000)
    with pytest.raises(ValueError, match="does not continue"):
        _load_finished_episodes(str(path), 2, 5000)


def test_batch_stops_on_pause_without_retry(tmp_path, monkeypatch):
    calls = []

    def run(cmd, log_path):
        calls.append(cmd)
        return PAUSE_EXIT_CODE

    monkeypatch.setattr(batch, "_tee_subprocess", run)
    status, attempts, _ = batch._run_phase(["x"], str(tmp_path / "log"), retries=3)
    assert (status, attempts) == (batch.STATUS_PAUSED, 1)


def test_batch_train_resumes_an_existing_run(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(batch, "_runs_root", lambda: str(tmp_path))
    monkeypatch.setattr(
        batch, "_run_phase", lambda cmd, log, r: (commands.append(cmd), ("ok", 1, 0))[1]
    )
    batch._run_train_phase("c.yaml", "exp", smoke=False, force=False, retries=0)
    (tmp_path / "exp").mkdir(exist_ok=True)
    (tmp_path / "exp" / "config.yaml").write_text("{}")
    batch._run_train_phase("c.yaml", "exp", smoke=False, force=False, retries=0)
    assert "--resume" not in commands[0]
    assert "--resume" in commands[1]


def test_rolling_checkpoints_keep_only_the_newest_and_the_planned(tmp_path):
    pytest.importorskip("transformers")
    from training.pause import make_pause_callback

    callback = make_pause_callback(tmp_path, save_every=5)
    args = SimpleNamespace(save_steps=100)
    control = SimpleNamespace(should_save=False, should_training_stop=False)
    state = SimpleNamespace(global_step=105, max_steps=300)
    callback.on_step_end(args, state, control)
    assert control.should_save and not control.should_training_stop
    for step in (95, 100, 105):
        _checkpoint(tmp_path, step)
    callback.on_save(args, state, control)
    assert sorted(p.name for p in tmp_path.glob("checkpoint-*")) == [
        "checkpoint-100",
        "checkpoint-105",
    ]
