# Run outputs

Training and evaluation write one folder per run here, named after the config's
`experiment_id`:

| File | Content |
|---|---|
| `config.yaml` | the configuration the run used |
| `env_stamp.json` | OpenEnv commit and package versions, per phase |
| `train_log.json` | training log, including the mean and spread of each reward component |
| `group_observations.jsonl` | complete rollout groups at updates 1, 100, 200 and 291 to 300 |
| `checkpoint-100/`, `checkpoint-200/`, `checkpoint-final/` | LoRA adapters |
| `eval_report.json`, `eval_report.md` | metrics of the final evaluation |
| `episodes_<split>.jsonl` | one record per held-out episode, with every turn |
| `checkpoint-evals/` | the same evaluation at updates 100 and 200 |
| `costs.jsonl` | start and end of every phase, with GPU hours |

The outputs of the study are not included because of their size.
