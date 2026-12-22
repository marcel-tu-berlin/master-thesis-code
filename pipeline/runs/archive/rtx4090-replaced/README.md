# RTX 4090 runs replaced by L4 runs

These three first-seed runs ran on an RTX 4090 and were replaced by L4
reruns, which are the study runs (folders with the suffix `-l4`). They
are not part of the study, and their results and GPU hours are used
nowhere.

| Archived run | Replaced by |
|---|---|
| `e2-click-checkboxes-soft-s4232-c4096-home` | `e2-click-checkboxes-soft-s4232-c4096-l4` |
| `e2placebo-l010-click-checkboxes-soft-s4232-c4096-home` | `e2placebo-l010-click-checkboxes-soft-s4232-c4096-l4` |
| `e2placebo-l010-tic-tac-toe-s4230-c4096` | `e2placebo-l010-tic-tac-toe-s4230-c4096-l4` |

The operation records under `pipeline/runs/*-ops/` still name the old
paths. They are historical and were not rewritten.
