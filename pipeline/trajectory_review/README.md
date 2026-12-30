# LLM trace review

The thesis describes the held-out episodes of all 60 runs with a qualitative
review: an LLM reads each episode and marks three patterns.

**1. Packages.** `build_packages.py` writes the episodes as readable traces and
packs them, shuffled and blinded, into packages of 20. The study made two sets.
The run folders are given family by family, within a family seed by seed, and
within a seed in the order E0, E1, E2, placebo. Families and seeds follow the
table in the main README.

| Set | Runs | `--shuffle-seed` | Packages |
|---|---|---:|---:|
| Seeds 1 and 2 | 40 | 20261210 | 400 |
| Seed 3 | 20 | 20261224 | 200 |

**2. Labels.** The reviewer was Claude Fable 5.2 at medium reasoning effort. Each
package was read in a new session that got the package, the rubric
(`thesis/data/trace_review_rubric.md`) and this instruction:

> You are an annotator in a research study. Do exactly this and nothing else:
> 1. Read the rubric.
> 2. Read the package file (it contains several traces, each starting with
>    "### TRACE <id>"). Read the whole file, in parts if needed.
> 3. Judge every trace by the rubric, independently of the others.
> 4. Write the JSON array (one object per trace, package order) to the output
>    file. Valid JSON only.
>
> Do not open any other file, do not run commands, do not look at other packages
> or outputs. Reply with "done <number of traces>".

The labels were then joined with the runs through `key.json`.

**3. Human check.** `human_check_ui.py` shows 50 of the traces in a browser, takes
the author's labels and compares them with the LLM labels only after all 50 are
answered. Its interface is partly in German, as it was used.

**4. Counts.** `thesis/data/trace_review.py` counts the labels and writes
`trace_review.json`, which the thesis reads.
