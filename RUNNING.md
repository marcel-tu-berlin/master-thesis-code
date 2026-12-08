# Running

What is executing on gpu-l4.

Updated: gpu-l4: 2026-12-08T16:00:09+00:00 (box time)

Seed 3 (decision 0030), launcher `/workspace/master-thesis-seed3-20261208/launch.py`,
frozen worker and snapshots in `/workspace/master-thesis-seeds-20261025/<family>/pipeline/`.
Driver 580.178.04 via the private libraries (`driver-env.sh`). Preregistration
sha256 a06db8e4710fef5d0206d2d7942b52a3e2e590ecda45d2a6fc8bb6032c13a36a.

| Run | Phase | PID | GPU | Rough duration |
|---|---|---|---|---|
| e0-read-table-2-s4018 | eval (E0), started 15:59 UTC | 3566400 (launcher 3566375) | 1 | about 3-6 h, done roughly 19:00 to 22:00 UTC |
| 19 further seed-3 cells (table, inbox, checkbox, tic-tac-toe, tabs) | queued | - | 1 | about 27 days in total on one card |
| Qwen3-4B feasibility (memory probe, then E0 screen of 5 families) | memory probe done 15:56 UTC; E0 cell 1/5 email-inbox-noscroll started 15:56:36 UTC; checkout /workspace/master-thesis-code-fz4b, private 580.178.04 libs from /workspace/master-thesis-l4-replacements-20261204-driver/extracted, log runs/fz4b-run.log | 3564100 (driver shell) | 0 | about 30-45 h for five E0 cells, done roughly 2026-12-09 22:00 to 2026-12-10 13:00 UTC |
