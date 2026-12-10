# Decision records

One file per standing decision, numbered in the order the decisions were made.
Each record states what was decided, when, and why, and is never edited to say
something different later - a reversal gets its own record that supersedes the
old one. Minor notes and traps stay in `LAB_NOTES.md`; only decisions broad
enough to shape the pipeline or the thesis land here.

Historical run paths in these records now resolve under
`pipeline/runs/archive/development-2026-09-24/`. Original records keep their text;
the [archive map](../../pipeline/runs/archive/development-2026-09-24/README.md)
explains the move. Decisions 0021/0022/0023 govern the retained first E0-E2 campaign.
Decision 0024 records family qualification and approval of the seed-4021 inbox trio.
Decision 0025 restores the original budgets and authorizes its complete restart.

| # | Decision | Date |
|---|---|---|
| [0001](0001-batch-size-4-everywhere.md) | batch_size 4 everywhere | 2026-08-06 |
| [0002](0002-environment-selection.md) | Environment selection: finqa, repl, textarena removed | 2026-08-07 |
| [0003](0003-truncation-is-a-reported-outcome.md) | Truncation is a reported outcome, not a confound to remove | 2026-08-07 |
| [0004](0004-train-click-menu-2-only.md) | The campaign trains click-menu-2 only | 2026-08-13 |
| [0005](0005-reasoning-gym-is-calibration-only.md) | No poly re-runs; reasoning_gym is calibration only | 2026-08-17 |
| [0006](0006-pinned-dependency-stack.md) | The dependency stack is pinned | 2026-08-22 |
| [0007](0007-recipe-defaults-2026-08-24.md) | Recipe defaults since 2026-08-24 | 2026-08-24 |
| [0008](0008-no-unsloth.md) | No unsloth; training stays on plain TRL | 2026-09-04 |
| [0009](0009-planned-checkpoint-thirds.md) | Planned checkpoint observations at training thirds | 2026-09-10 |
| [0010](0010-final-training-recipe.md) | Final training recipe for new experiments | 2026-09-11 |
| [0011](0011-keep-liger-disabled.md) | Keep Liger disabled | 2026-09-11 |
| [0012](0012-one-update-per-rollout-batch.md) | Use one optimizer update per rollout batch | 2026-09-11 |
| [0013](0013-keep-vllm-sleep-disabled.md) | Keep vLLM sleep mode disabled | 2026-09-11 |
| [0014](0014-stop-at-environment-completion.md) | Stop training and evaluation at environment completion | 2026-09-16 |
| [0015](0015-surface-native-action-errors.md) | Surface native action errors through domain adapters | 2026-09-17 |
| [0016](0016-development-screen-success-floor.md) | Lower the development-screen success floor to 30% | 2026-09-17 |
| [0017](0017-budget-exhaustion-is-secondary.md) | Budget exhaustion warns; learning and compression govern admission | 2026-09-18 |
| [0018](0018-read-table-first-contrast.md) | Keep read-table-2 for the first E1/E2 contrast; success saturation is allowed | 2026-09-21 |
| [0019](0019-successful-response-compression.md) | Compare successful-response costs, then compress the competent E1 policy | 2026-09-23 |
| [0020](0020-relative-length-main-candidate.md) | Continue with relative successful-response length cost as the main candidate | 2026-09-24 |
| [0021](0021-final-e0-e2-from-base.md) | Separate the final E0-E2 from-base comparison from competent-policy continuation | 2026-09-24 |
| [0022](0022-e2-dose-grid-and-analysis-followups.md) | Restore the E2 dose grid and defer interpretation checks | 2026-09-24 |
| [0023](0023-review-one-seed-before-expansion.md) | Run E0/E1/E2 at weight 0.1 and seed 4016, then stop for review before expansion | 2026-09-24 |
| [0024](0024-qualify-stateful-families-before-expansion.md) | Qualify stateful families and prepare the next batch, then wait for approval | 2026-09-29 |
| [0025](0025-preserve-agent-budgets-across-families.md) | Preserve agent budgets across families and restart the inbox trio | 2026-09-29 |
| [0026](0026-qualify-flight-before-fallback-or-hardware-request.md) | Qualify flight booking and justify resources before any user-approved fallback | 2026-10-06 |
| [0027](0027-bounded-flight-budget-diagnostic.md) | Authorize the bounded flight budget diagnostic on GPU 1 | 2026-10-06 |
| [0028](0028-matched-placebos-across-completed-families.md) | Run five dose-matched placebos on L4 and home with bounded automatic advancement | 2026-10-18 |
| [0029](0029-five-family-seed-replication.md) | Replicate five families on L4 GPU 1; amended to one additional seed per family | 2026-10-25, amended 2026-11-18 |
| [0030](0030-seed3-reopens-round-2.md) | Reopen round 2 of the replication as seed 3 on L4 GPU 1 | 2026-12-08 |
| [0031](0031-pause-and-continue-runs.md) | Runs may be paused and continued to free a GPU; a continued cell counts as run as specified | 2026-12-10 |
