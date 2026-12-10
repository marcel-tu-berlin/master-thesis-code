# Backlog

Open code/research work only. RUNNING.md tracks live GPU phases. Thesis writing
and submission tasks are tracked in the thesis vault's BACKLOG.md. Finished work
and rejected alternatives belong in the decision records or history, not here.

## Seed 3 (decision 0030)

- Seed-3 monitoring runs hourly as the launchd job `local.seed3-monitor`
  (`pipeline/runs/seed3-20261208-ops/monitor.py`): blind technical status,
  harvest of reviewed cells without checkpoints, RUNNING.md commit and push.
  Problems and milestones go to `ALERTS.md` there and a macOS notification;
  act on each alert. Unload the job (`launchctl bootout
  gui/$(id -u)/local.seed3-monitor`) once all 20 cells are harvested.
- After all 20 cells: per-seed analysis under the preregistration, then the
  thesis updates listed in the plan.
- Pause and continue (decision 0031): run one real pause and resume on the box
  (vLLM colocate, BrowserGym, a few steps on a throwaway experiment ID) once a
  card is free, at the latest after the two seed-3 E2 runs. Then bring the mode
  into the seed-3 snapshots as a worker variant at the next launcher restart
  (`pause.py`, `train.py`, `batch.py`, `grpo_runner.py`, `group_observation.py`,
  `eval/runner.py`, `eval/agentic_eval.py`, updated expected hashes).

## Subsequent studies

- Deferred: revisit `social-media-all` qualification after choosing a revised
  observation interface or base model. Keep the existing budgets unless a change
  is explicitly approved. Evidence: `pipeline/runs/social_s4024_qualification_findings.md`.
- Deferred: revisit `social-media-some` qualification under the same constraints.
  Evidence: `pipeline/runs/social_s4024_qualification_findings.md`.

- Further doses remain deferred.

- Optional larger-model and alternate-lineage work remains deferred. Open
  constraints are in [IMPROVEMENTS.md](IMPROVEMENTS.md). Competent-policy
  continuation remains a separate design option in LAB_NOTES.md.

- Qwen3-4B (deferred, after seed 3): optional 4B training needs both L4s;
  prepared configs, probe and server-mode patch exist
  (`docs/plans/qwen3-4b-feasibility.md`,
  `pipeline/runs/qwen3_4b_feasibility_findings.md`). Not authorized.

## Qualitative LLM trace review (decided 2026-12-07)

Files: `pipeline/runs/llm-review-20261207/` (rubric, findings, sample labels,
scripts). Descriptive only, changes no chapter-5 verdict.

- Human check: label the 50 blinded traces in
  `runs/llm-review-20261207/human-check/` with
  `python -m trajectory_review.human_check_ui --dir runs/llm-review-20261207/human-check`
  (run from `pipeline/`), then press "Abgleich mit LLM" for the comparison with
  the Fable and Opus labels. The set already uses the L4 traces.
- Fable 5.2 full census of the remaining 6,400 traces: the trace set is final
  for the existing cells (L4 replacements reviewed 2026-12-08), but wait for the
  decision on a third seed. Run once, in daily blocks of about 80 packages, each
  block only after the author's go (usage limit).
