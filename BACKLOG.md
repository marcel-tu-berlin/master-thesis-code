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

Files: `pipeline/runs/llm-review-20261207/` (rubric, scripts). Descriptive
only, changes no chapter-5 verdict. Final labels: Fable 5.2 census at effort
medium over all 8,000 seed-1/2 traces (done 2026-12-10, pack seed 20261210),
`census_labels_fable_medium.json`. Earlier sample and pilot labels are a test
run only and are not used.

- Human check: label the 50 blinded traces in
  `runs/llm-review-20261207/human-check/` with
  `python -m trajectory_review.human_check_ui --dir runs/llm-review-20261207/human-check`
  (run from `pipeline/`), then press "Abgleich mit LLM" for the comparison with
  the census labels.
- Seed-3 traces: review after seed 3 with identical settings (Fable 5.2, medium,
  same rubric and prompt).
