# Cross-family transfer under the earlier success and efficiency criteria

Length shaping met the historical compression rule against both controls in 10 of the 20 transfers. Only seven of those ten had at least six joint successes against each control. None of the 20 established that E2 preserved individual reference successes against both controls. In particular, a higher total success rate can hide the loss of previously solved questions. These are exploratory applications of the within-family criteria to the completed one-seed transfer matrix.

For Inbox-trained models on Tabs, E2 solved 50 questions that E1 missed and lost 17 that E1 solved. That raises success by 16.5 percentage points, but the one-sided 95% upper bound on the gross loss rate is 12.48%, above the original 5% margin. Against placebo, E2 gained 66 and lost 11, with an 8.94% upper bound on losses. On Tables, the same Inbox E2 gained zero and lost 114 relative to E1, and gained zero and lost 77 relative to placebo.

[Native success matrices](cross_family_transfer_one_seed_findings.md), [paired uncertainty and sensitivity tables](cross_family_transfer_one_seed_paired_findings.md), and [vector figure of gained and lost questions](cross-family-one-seed-20261122-ops/thesis-analysis-20261204/transfer-success.pdf).

## Comparison with each control

Each count below covers the 20 distinct off-diagonal training-family and target-family pairs. Both controls use the same source training family as E2. Each target has the same 200 questions across policies. A compression comparison is unavailable when both policies never solve the same question.

| Criterion | E2 vs E1 | E2 vs placebo |
| --- | --- | --- |
| Compression rule met | 11/20 (2 unavailable) | 12/20 (1 unavailable) |
| Success preservation established | 2/20 | 1/20 |
| Both established | 1/20 | 1/20 |
| All four generic behavior bounds met | 0/20 | 0/20 |

Inbox to Tic-tac-toe met both success preservation and compression against E1, with six joint successes and zero losses. Tic-tac-toe to Tabs met both against placebo, with 33 joint successes and two losses. They are different source-target pairs. The two preservation passes against E1 used references with six wins (Inbox to Tic-tac-toe) and zero wins (Tabs to Tic-tac-toe). With at most four reference wins, even losing every one meets the gross-loss rule because the denominator is all 200 questions. The zero-win comparison therefore offers no evidence of retaining a successful behavior and no token estimate.

Success preservation uses the one-sided exact 95% upper bound on questions lost out of all 200. At most four losses meet the 5% margin. Compression requires the upper endpoint of the 95% paired bootstrap interval for median within-question percentage change in assistant tokens to be below -10% on joint successes. Gains, losses and denominators remain visible when a bound fails. Failing a bound leaves the criterion unestablished. [Historical definitions and within-family results](seed_replication_five_family_findings.md).

## Per-transfer results

The token entry gives the median paired percentage change and its nominal 95% bootstrap interval. Entries marked small have one to five joint successes. At that size even the observed minimum and maximum cannot supply distribution-free 95% coverage for a continuous population median. With two pairs the bootstrap endpoints are just the two observations. Six is a sample-size caution, not a guarantee of nominal bootstrap coverage above that cutoff. A shorter response has a negative value. The last column gives counts of questions on which E2 introduced each event relative to the comparator, in order: incorrect native termination, stopping without a tool call, an invalid action, a repeated action. Each count has denominator 200. For each of the four events the historical rule uses a one-sided exact 98.75% upper bound of 5%. At most three new events meet that bound. The four-way adjustment applies within one contrast. It gives no simultaneous guarantee across source-target pairs.

### E2 versus E1

| Target | Training family | Gained | Lost | Loss upper bound | Joint / 200 | Token change, % [95%] | New events |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tables | Inbox | 0 | 114 | 62.90% | 2 (small) | -31.4 [-32.0, -30.7] | 82 / 26 / 45 / 5 |
| Tables | Checkboxes | 6 | 23 | 15.90% | 5 (small) | -36.0 [-61.6, -16.9] | 112 / 28 / 92 / 6 |
| Tables | Tic-tac-toe | 19 | 48 | 29.49% | 18 | -13.6 [-22.3, +40.1] | 5 / 2 / 80 / 25 |
| Tables | Tabs | 42 | 13 | 10.14% | 8 | -18.7 [-41.6, +6.3] | 10 / 45 / 134 / 23 |
| Inbox | Tables | 23 | 10 | 8.33% | 75 | -84.4 [-88.6, -82.1] | 41 / 16 / 58 / 19 |
| Inbox | Checkboxes | 7 | 21 | 14.77% | 83 | -80.1 [-81.9, -77.5] | 0 / 54 / 77 / 51 |
| Inbox | Tic-tac-toe | 31 | 8 | 7.10% | 82 | +191.8 [+125.9, +230.6] | 29 / 0 / 64 / 14 |
| Inbox | Tabs | 35 | 15 | 11.31% | 110 | +120.2 [+90.6, +168.0] | 17 / 9 / 45 / 5 |
| Checkboxes | Tables | 29 | 54 | 32.65% | 88 | -90.4 [-90.9, -89.2] | 48 / 0 / 16 / 15 |
| Checkboxes | Inbox | 33 | 45 | 27.90% | 62 | -70.7 [-75.1, -64.6] | 25 / 24 / 31 / 49 |
| Checkboxes | Tic-tac-toe | 85 | 15 | 11.31% | 58 | +69.1 [+47.6, +92.7] | 8 / 0 / 6 / 5 |
| Checkboxes | Tabs | 70 | 13 | 10.14% | 72 | +25.8 [+5.8, +39.2] | 16 / 5 / 28 / 3 |
| Tic-tac-toe | Tables | 2 | 8 | 7.10% | 2 (small) | -89.9 [-91.0, -88.8] | 42 / 108 / 0 / 48 |
| Tic-tac-toe | Inbox | 38 | 0 | 1.49% | 6 | -67.7 [-72.5, -60.7] | 42 / 12 / 0 / 35 |
| Tic-tac-toe | Checkboxes | 1 | 43 | 26.83% | 0 | unavailable | 12 / 139 / 17 / 24 |
| Tic-tac-toe | Tabs | 45 | 0 | 1.49% | 0 | unavailable | 47 / 66 / 0 / 20 |
| Tabs | Tables | 20 | 19 | 13.63% | 33 | -86.5 [-88.8, -83.3] | 111 / 16 / 28 / 24 |
| Tabs | Inbox | 50 | 17 | 12.48% | 55 | -82.6 [-86.3, -79.9] | 54 / 3 / 3 / 3 |
| Tabs | Checkboxes | 23 | 15 | 11.31% | 27 | -67.5 [-71.8, -63.5] | 46 / 38 / 7 / 41 |
| Tabs | Tic-tac-toe | 21 | 6 | 5.83% | 43 | +27.8 [+3.6, +52.9] | 42 / 0 / 1 / 5 |

### E2 versus placebo

| Target | Training family | Gained | Lost | Loss upper bound | Joint / 200 | Token change, % [95%] | New events |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tables | Inbox | 0 | 77 | 44.51% | 2 (small) | +93.1 [+34.8, +151.5] | 78 / 27 / 52 / 5 |
| Tables | Checkboxes | 4 | 32 | 20.89% | 7 | -68.6 [-80.3, -46.5] | 114 / 27 / 119 / 6 |
| Tables | Tic-tac-toe | 31 | 19 | 13.63% | 6 | -47.8 [-74.1, +8.5] | 8 / 2 / 106 / 25 |
| Tables | Tabs | 21 | 61 | 36.30% | 29 | +164.7 [+121.7, +196.5] | 33 / 35 / 76 / 20 |
| Inbox | Tables | 29 | 32 | 20.89% | 69 | -76.9 [-79.0, -71.0] | 34 / 16 / 46 / 17 |
| Inbox | Checkboxes | 23 | 20 | 14.20% | 67 | -83.1 [-84.8, -80.4] | 1 / 53 / 35 / 50 |
| Inbox | Tic-tac-toe | 60 | 6 | 5.83% | 53 | -34.5 [-44.9, -28.6] | 29 / 2 / 47 / 20 |
| Inbox | Tabs | 58 | 8 | 7.10% | 87 | +266.9 [+214.4, +358.7] | 21 / 6 / 30 / 5 |
| Checkboxes | Tables | 26 | 58 | 34.74% | 91 | -86.8 [-88.2, -85.4] | 50 / 0 / 22 / 15 |
| Checkboxes | Inbox | 37 | 55 | 33.17% | 58 | -53.0 [-58.3, -43.9] | 32 / 24 / 39 / 48 |
| Checkboxes | Tic-tac-toe | 51 | 34 | 21.98% | 92 | -19.8 [-31.7, -9.3] | 10 / 0 / 7 / 5 |
| Checkboxes | Tabs | 87 | 8 | 7.10% | 55 | +119.4 [+79.5, +182.9] | 10 / 5 / 24 / 4 |
| Tic-tac-toe | Tables | 0 | 23 | 15.90% | 4 (small) | -80.8 [-84.5, -55.2] | 22 / 108 / 4 / 44 |
| Tic-tac-toe | Inbox | 42 | 6 | 5.83% | 2 (small) | -83.1 [-87.0, -79.2] | 56 / 12 / 78 / 39 |
| Tic-tac-toe | Checkboxes | 1 | 39 | 24.69% | 0 | unavailable | 14 / 114 / 17 / 24 |
| Tic-tac-toe | Tabs | 15 | 7 | 6.47% | 30 | -13.2 [-26.9, +7.2] | 57 / 61 / 0 / 21 |
| Tabs | Tables | 12 | 48 | 29.49% | 41 | -79.3 [-82.3, -74.7] | 99 / 16 / 29 / 14 |
| Tabs | Inbox | 66 | 11 | 8.94% | 39 | -32.9 [-56.6, -26.1] | 62 / 3 / 3 / 4 |
| Tabs | Checkboxes | 34 | 17 | 12.48% | 16 | -66.9 [-76.6, -54.8] | 44 / 39 / 7 / 38 |
| Tabs | Tic-tac-toe | 31 | 2 | 3.11% | 33 | -59.1 [-69.6, -46.9] | 37 / 0 / 1 / 14 |

## What the saved actions show

The same offline detector used for the later family reports was applied to all 80 evaluations. The denominator here is the number of observable opportunities for that particular action. A policy can create or avoid opportunities by changing how it acts. Each entry gives events / known opportunities, with unclassifiable observations shown separately. Incorrect native termination includes any environment termination scored incorrect and can include a draw or a loss on Tic-tac-toe.

| Training family | Target | Observed event | E1 | E2 | Placebo |
| --- | --- | --- | --- | --- | --- |
| Inbox | Tables | Submitted table fields disagree with displayed values | 21 / 137 (0 unknown) | 90 / 92 (0 unknown) | 25 / 104 (0 unknown) |
| Tabs | Inbox | Inbox commit conflicts with the requested action or content | 44 / 169 (0 unknown) | 30 / 174 (0 unknown) | 59 / 154 (1 unknown) |
| Tables | Checkboxes | Submitted selection differs from the exact checkbox goal | 108 / 178 (0 unknown) | 155 / 180 (0 unknown) | 122 / 182 (0 unknown) |
| Checkboxes | Tic-tac-toe | Board click targets an already occupied cell on the decision board | 34 / 529 (0 unknown) | 184 / 344 (0 unknown) | 49 / 533 (0 unknown) |
| Inbox | Tabs | A clicked link in the visible panel has the wrong label | 54 / 126 (0 unknown) | 87 / 191 (0 unknown) | 45 / 93 (0 unknown) |

For example, Inbox E2 submitted mismatched table fields in 90 of 92 observed submissions, compared with 21 of 137 for Inbox E1. That places much of the observed failure at submission. The trajectories alone do not identify why training produced it. The machine-readable panels give the remaining task events, known and unknown opportunities, paired transitions, and coverage for every target and training arm. [Detector definitions](../offtarget/README.md) and [full results](cross-family-one-seed-20261122-ops/thesis-analysis-20261204/results.json).

## Scope and reproducibility

This extension reads saved trajectories and preserves the original one-seed transfer analysis. The four contrasts per source-target pair are E2 versus E1, E2 versus placebo, placebo versus E1, and E1 versus E0. They yield 100 comparisons including the diagonals. The five historical specialist sets reproduce their published gains, losses, joint counts, percentage intervals, gross-loss bounds and four generic event bounds across all 20 specialist contrasts. For transfers, the decision margins are an additional, retrospective analysis. The question-level intervals describe these fitted policies. Tiny joint samples, shared questions and training-seed uncertainty limit broader claims.

Training activity and intermediate checkpoints for the reused adapters are documented in the [training replication report](seed_replication_five_family_findings.md). GPU allocation for this evaluation is documented in the [transfer findings](cross_family_transfer_one_seed_findings.md).
