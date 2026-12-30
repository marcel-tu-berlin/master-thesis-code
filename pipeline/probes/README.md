# Probes

Diagnostics outside `training/` and `eval/`.

## `env_check.py` - environment verification

Starts each integrated environment on its own port and does a real `reset` over
HTTP. Run it after changing the OpenEnv clone: a version skew between core and
environment imports cleanly and fails only at the first `reset`.

```bash
.venv/bin/python pipeline/probes/env_check.py
```

## `readiness.py`, `readiness_replay.py` - bounded evidence capture

`training.train --readiness-capture` uses the recorder in `readiness.py` to store
a bounded sample of rollouts, rewards and token masks during training, and
`readiness_replay.py` recomputes reward dispatch, centering and loss from it. The command-line gate in
`readiness.py` checked the diagnostic runs before the study; its configs
survive as test fixtures in `pipeline/tests/fixtures/`. No study run needs it.
