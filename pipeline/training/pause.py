"""Pause a run so its GPU is free, and let the same run continue later.

A run is paused by creating `runs/<experiment_id>/PAUSE` (any content).

- Training notices the file after the optimizer step that is running, saves a
  full checkpoint (adapter, optimizer, scheduler, RNG, trainer state) and exits.
- Evaluation notices it between two episodes and exits. Every finished episode
  is already on disk, so at most the running episode is repeated.
- A phase that starts while the file exists exits at once without touching the
  GPU, so a pause also holds a queue that is between two phases.

Training also keeps a rolling safety checkpoint every DEFAULT_SAVE_EVERY steps,
so an unannounced kill or reboot is continued the same way with `--resume`.

Every paused process exits with PAUSE_EXIT_CODE. Continuing is: delete the
file, then run the same command again (`training.train --resume`, or the
unchanged eval command; `training.batch` adds `--resume` by itself). Any free
GPU works, chosen as usual with CUDA_VISIBLE_DEVICES, OPENENV_SERVER_PORT and
MASTER_PORT.

The file only stops a run at a clean boundary. Nothing it does changes the
reward, the advantage, the data, the budgets or any measurement. A continued
run is not bit-identical to an uninterrupted one (vLLM sampling starts from
fresh random state), which runs never were anyway. The placebo shuffle does
continue its exact stream (training/rewards/placebo.py).
"""

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

# EX_TEMPFAIL: "try again later". Distinct from crashes (1) and argparse (2).
PAUSE_EXIT_CODE = 75
PAUSE_FILE_NAME = "PAUSE"


class Paused(Exception):
    """Raised when a run stopped at a clean boundary because of the pause file."""


def pause_file(run_dir) -> Path:
    return Path(run_dir) / PAUSE_FILE_NAME


def pause_requested(run_dir) -> bool:
    return pause_file(run_dir).exists()


def record_pause(run_dir, phase: str, **details) -> None:
    """Append one line per pause to runs/<exp>/pauses.jsonl (the run's record)."""
    path = Path(run_dir) / "pauses.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {
        "recorded_at": datetime.now(UTC).isoformat(),
        "phase": phase,
        "pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        **details,
    }
    with path.open("a") as stream:
        stream.write(json.dumps(line) + "\n")


def refuse_if_paused(run_dir, phase: str) -> None:
    """Exit-before-start guard used at the top of every phase."""
    if pause_requested(run_dir):
        raise Paused(
            f"{pause_file(run_dir)} exists: {phase} not started. "
            "Delete the file to continue the run."
        )


def latest_checkpoint(run_dir) -> Path | None:
    """Newest numbered Trainer checkpoint with a trainer state, or None."""
    best = None
    for path in Path(run_dir).glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if not suffix.isdecimal() or not (path / "trainer_state.json").is_file():
            continue
        if best is None or int(suffix) > best[0]:
            best = (int(suffix), path)
    return None if best is None else best[1]


def checkpoint_global_step(checkpoint) -> int:
    """Optimizer steps already taken at a checkpoint; 0 when starting fresh."""
    if checkpoint is None:
        return 0
    state = json.loads((Path(checkpoint) / "trainer_state.json").read_text())
    return int(state["global_step"])


def resume_point(run_dir, frozen: dict) -> Path | None:
    """Check that --resume continues the same experiment; return its checkpoint.

    The config must equal the frozen one, so a resume can never change a knob.
    A run that saved no checkpoint yet starts at step 0 in the same directory.
    """
    import yaml

    run_dir = Path(run_dir)
    if (run_dir / "checkpoint-final").is_dir():
        raise FileExistsError(f"{run_dir} already finished training (checkpoint-final)")
    frozen_path = run_dir / "config.yaml"
    if frozen_path.exists():
        saved = yaml.safe_load(frozen_path.read_text())
        if saved != yaml.safe_load(yaml.dump(frozen)):
            raise ValueError(
                f"--resume config differs from {frozen_path}; resume with that file"
            )
    return latest_checkpoint(run_dir)


# Rolling safety checkpoint every this many optimizer steps, so an unannounced
# kill or reboot loses at most this many steps (about 40 min on seed 3). One
# LoRA checkpoint with optimizer state is a few hundred MB and seconds to write
# against minutes per step, so it is saved synchronously. Override with
# PIPELINE_SAVE_EVERY (0 disables).
DEFAULT_SAVE_EVERY = 5


def save_every_from_env() -> int:
    return int(os.environ.get("PIPELINE_SAVE_EVERY", DEFAULT_SAVE_EVERY))


def make_pause_callback(run_dir, save_every: int | None = None):
    """A TrainerCallback for PAUSE and rolling safety checkpoints.

    PAUSE ends training with a checkpoint after the running step. Every
    `save_every` steps a checkpoint is saved too, and the previous rolling one
    is deleted. The planned checkpoints (multiples of save_steps, and the last
    step) are never deleted, so checkpoint evaluations are unchanged.
    """
    from transformers import TrainerCallback

    every = save_every_from_env() if save_every is None else int(save_every)

    class PauseCallback(TrainerCallback):
        def __init__(self) -> None:
            self.paused_at: int | None = None

        def on_step_end(self, args, state, control, **kwargs):
            if pause_requested(run_dir) and state.global_step < state.max_steps:
                # The Trainer saves right after on_step_end when should_save is
                # set, then leaves the loop on should_training_stop.
                control.should_save = True
                control.should_training_stop = True
                self.paused_at = int(state.global_step)
            elif every > 0 and state.global_step % every == 0:
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            planned = int(args.save_steps or 0)
            for path in Path(run_dir).glob("checkpoint-*"):
                suffix = path.name.removeprefix("checkpoint-")
                if not suffix.isdecimal():
                    continue
                step = int(suffix)
                is_planned = step == state.max_steps or (
                    planned > 0 and step % planned == 0
                )
                if step < state.global_step and not is_planned:
                    shutil.rmtree(path, ignore_errors=True)
            return control

    return PauseCallback()
