import json
from pathlib import Path
from types import SimpleNamespace

import yaml
from probes import readiness

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "e1.yaml"


def test_revision_from_snapshot_path_requires_observed_commit():
    revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    assert (
        readiness._revision_from_snapshot_path(
            f"/cache/models--Qwen--Qwen3-1.7B/snapshots/{revision}/tokenizer_config.json"
        )
        == revision
    )
    assert (
        readiness._revision_from_snapshot_path("/cache/tokenizer_config.json") is None
    )


def test_trainer_settings_record_pinned_tokenizer_revision(monkeypatch, tmp_path):
    config = yaml.safe_load(CONFIG.read_text())
    revision = config["model"]["revision"]
    recorder = readiness.ReadinessRecorder(tmp_path, config)
    args = SimpleNamespace(
        bf16=True,
        fp16=False,
        gradient_accumulation_steps=32,
        per_device_train_batch_size=1,
    )
    trainer = SimpleNamespace(
        args=args,
        model=SimpleNamespace(config=SimpleNamespace(_commit_hash=revision)),
        processing_class=SimpleNamespace(init_kwargs={}),
        loss_type="dapo",
        scale_rewards="none",
        epsilon_low=0.2,
        epsilon_high=0.2,
        importance_sampling_level="token",
        num_generations=8,
        max_completion_length=4096,
    )
    monkeypatch.setattr(
        readiness, "_resolved_tokenizer_revision", lambda *_args: revision
    )

    recorder.record_trainer_settings(trainer)

    settings = json.loads((tmp_path / "readiness/trainer_settings.json").read_text())
    assert settings["model_revision"] == revision
    assert settings["tokenizer_revision"] == revision
