# Running

ALERT: 2026-12-14 08:59 UTC gpu-l4 unreachable from the Mac monitor since 3 hourly checks (VPN/SSH?). Runs below are from the last successful check.

ALERT: 2026-12-14 15:02 UTC RUNNING.md commit/push failed (commit -q): 

What is executing on gpu-l4.

Updated: gpu-l4: 2026-12-14T04:18:27+00:00 (box time)

Seed 3 (decision 0030), two workers in `/workspace/master-thesis-seed3-20261208/`:
GPU 1 `launch.py` on the frozen snapshots in `/workspace/master-thesis-seeds-20261025/`,
GPU 0 `launch_gpu0.py` on the copies in `gpu0/` (ports 8100/29502). Families are claimed in `claims/`.
System NVIDIA driver (580.196.07 since 2026-12-10, not pinned). Updated hourly by the
`local.seed3-monitor` launchd job; alerts in `pipeline/runs/seed3-20261208-ops/ALERTS.md`.
Pause a cell with `touch <pipeline>/runs/<run>/PAUSE`; continue by removing it and restarting
the launcher (LAB_NOTES, "Seed 3 with pause and continue").

Workers: GPU 1: running. GPU 0: running.

| Run | Phase | PID | GPU | Rough duration |
|---|---|---|---|---|
| e1-email-inbox-noscroll-s4241-c4096 | train | 1847416 | 1 | about 1-3 days with evaluations |
| e2-email-inbox-noscroll-s4241-c4096 | queued | - | 1 | about 1-3 days with evaluations |
| e2placebo-l010-email-inbox-noscroll-s4241-c4096 | queued | - | 1 | about 1-3 days with evaluations |
| e0-click-checkboxes-soft-s4243-c4096 | queued, family not yet claimed | - | 0 or 1 | about 3-6 h |
| e1-click-checkboxes-soft-s4243-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e2-click-checkboxes-soft-s4243-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e2placebo-l010-click-checkboxes-soft-s4243-c4096 | queued, family not yet claimed | - | 0 or 1 | about 1-3 days with evaluations |
| e1-tic-tac-toe-s4245-c4096 | train | 1724767 | 0 | about 1-3 days with evaluations |
| e2-tic-tac-toe-s4245-c4096 | queued | - | 0 | about 1-3 days with evaluations |
| e2placebo-l010-tic-tac-toe-s4245-c4096 | queued | - | 0 | about 1-3 days with evaluations |
