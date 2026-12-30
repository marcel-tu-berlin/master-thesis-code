# Probes

- `env_check.py` starts the BrowserGym environment server and resets it once. Run
  it after the setup, with the MiniWoB++ pages served:
  `python -m probes.env_check` from `pipeline/`.
- `readiness.py` records one complete rollout batch of a training run
  (`training.train --readiness-capture`). The base-model screening of the task
  families used it: with `max_steps: 1` and the learning-rate warm-up, the batch
  is sampled from the unchanged base model.
