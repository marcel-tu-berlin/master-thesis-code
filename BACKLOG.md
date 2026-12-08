# Backlog

Open code/research work only. RUNNING.md tracks live GPU phases. Thesis writing
and submission tasks are tracked in the thesis vault's BACKLOG.md. Finished work
and rejected alternatives belong in the decision records or history, not here.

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
