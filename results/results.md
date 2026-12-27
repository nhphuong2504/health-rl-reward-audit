# Replay results

40 groups, 320 answers (1 cut off or empty, scored 0 without the judge). 95% intervals, bootstrap over prompts.

| Metric, scoring 1 vs 2 | Result |
|---|---|
| advantage sign flips | 26.4% [21.4%, 31.5%], 84/318 |
| groups that change keep/drop | 0.0% [0.0%, 7.5%], 0/40 * |
| groups tied in both | 0.0% [0.0%, 7.5%], 0/40 * |
| advantage is 0 in exactly one | 0.6% [0.0%, 1.6%], 2/320 |
| sign flips, large advantages | 12.0% [6.3%, 17.9%], 18/150 |
| advantage sign flips, scoring 3 vs 4 | 23.0% [17.6%, 28.6%], 73/318 |
| groups that change keep/drop, scoring 3 vs 4 | 0.0% [0.0%, 7.5%], 0/40 * |
| advantage correlation | 0.64 [0.55, 0.73] |
| ICC of the reward within a group | 0.72 [0.57, 0.82] |
| Spearman within a group | 0.62 [0.54, 0.70] |
| self_talk verdict changes | 0.3% [0.0%, 0.9%], 1/319 |

| Way to grade | Sign flips | Keep/drop changes | Judge $ per 1,000 answers | Flips vs one scoring |
|---|---|---|---|---|
| one scoring | 26.4% [21.4%, 31.5%], 84/318 | 0.0% [0.0%, 7.5%], 0/40 * | 0.61 |  |
| mean of two | 18.8% [14.4%, 23.1%], 60/320 | 0.0% [0.0%, 7.5%], 0/40 * | 1.22 | -7.7% [-12.7%, -2.9%] |
| temperature 0 | 18.5% [14.7%, 22.6%], 59/319 | 0.0% [0.0%, 7.5%], 0/40 * | 0.64 | -7.9% [-13.2%, -2.6%] |

## Training vs replay (37 of 40 sampled groups trained)

Only groups recorded in optimizer steps enter this comparison. The pooled rate counts eligible answer-pass pairs. Each bootstrap draw keeps all four passes of a prompt together.

| Original training score vs | Advantage sign flips |
|---|---|
| Replay 1 | 24.4% [18.9%, 30.3%], 72/295 |
| Replay 2 | 19.3% [14.5%, 24.1%], 57/295 |
| Replay 3 | 20.3% [15.2%, 25.7%], 60/296 |
| Replay 4 | 26.4% [20.8%, 32.4%], 78/295 |
| All four passes | 22.6% [18.5%, 26.9%], 267/1181 |

## Flips with identical individual rewards (exploratory)

The length penalty stays fixed. Other answers moved the group mean across the answer’s adjusted score.

| Setting | Unchanged reward among flips |
|---|---|
| one scoring | 10/84 |
| temperature 0 | 9/59 |

| Training reward spread (exploratory) | Groups | Sign flips |
|---|---|---|
| low (sd 0.017 to 0.065) | 14 | 30.4% [21.4%, 39.3%], 34/112 |
| middle (sd 0.065 to 0.081) | 13 | 27.2% [19.4%, 35.6%], 28/103 |
| high (sd 0.083 to 0.242) | 13 | 21.4% [13.5%, 30.8%], 22/103 |

| Control: one answer graded 8 times | |
|---|---|
| answers | 20 |
| given more than one score | 20 |
| mean score range | 0.113 |
| responses | 321 |
| repeated response ids | 0 |
| responses with reasoning | 321 |
| repeated full outputs | 0 |

Large advantage: at least 0.5 standard deviations from the mean in both scorings. \* No events, so the upper limit is 3 / prompts. These numbers measure repeatability, not whether the judge is right.
