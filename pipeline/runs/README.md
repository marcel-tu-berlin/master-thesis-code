# Run evidence

Training and evaluation write one folder per run here, named after the config's
`experiment_id`. The folders are not in git; a fresh clone contains only the
write-ups below.

| Folders | Content |
|---|---|
| `e0-*`, `e1-*`, `e2-*`, `e2placebo-l010-*` | the 60 study runs; the seeds are listed in the [root README](../../README.md) |
| `catalog-*`, `family-*`, `flight-*`, `*-native-check-*` | base-model screening and qualification of candidate families |
| `llm-review-20261207/` | labels of the trace review and the blinded human check |
| `cross-family-one-seed-20261122-ops/` | cross-family transfer evaluation |
| other `*-ops/` | launch records, source hashes and analyses of the campaigns |

Folders of stopped or superseded attempts stay because their `costs.jsonl` counts
towards the total GPU hours.

Write-ups in git:

- [catalog_s4026_qualification_findings.md](catalog_s4026_qualification_findings.md): screening of the task catalog
- [family_extension_s4019_findings.md](family_extension_s4019_findings.md): qualification of the email inbox family
- [feedback_requalification_findings.md](feedback_requalification_findings.md): qualification of read-table-2
- [cross_family_transfer_one_seed_findings.md](cross_family_transfer_one_seed_findings.md) and
  [cross_family_transfer_one_seed_paired_findings.md](cross_family_transfer_one_seed_paired_findings.md): cross-family transfer
