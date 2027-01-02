# Auditing verifier stability in Goaly’s Health RL recipe

Phuong Nguyen · December 2026

This repository documents the training run and verifier audit. For a reusable analysis of how other answers in a group affect each training signal, see the [offline replay example in RewardScope](https://github.com/nhphuong2504/rewardscope/tree/main/examples/health).

I trained Qwen3.5-9B on Looper for 20 steps. I wanted to know how often the same judge would reverse the preference between an answer and its group average if it graded the same text again.

**The reconstructed advantage changed sign in 22.6% of comparisons with the original training scores** (95% interval 18.5–26.9%). That’s 267 flips across 1,181 answer–replay pairs from 37 prompts used in optimizer steps. Each answer had four replays. The count measures changes in reconstructed advantage, not changes in the full gradient.

**A second finding surprised me.** Between two fresh regrades, 10 of 84 flips happened with exactly the same reward for the answer itself. The other answers moved the group mean across its score. That’s why I’d check the verifier on whole groups before committing to a long run.

[Reproduce offline](#reproduce-offline) · [Full results](results/results.md) · [Proposed SDK patch and benchmark](contributions/judge-concurrency/README.md) · [Run notes](friction_log.md)

![Two independent regrades of the same answers and the cost of three grading methods](results/figure.png)

## What I got

The run took 25 minutes, with eight prompts per step and eight answers per prompt. Reward ranged from 0.47 to 0.62. Twenty steps are too few to tell whether the model improved.

I saved all 167 completed groups. The trainer used 160. I sampled 40 distinct prompts at random without using their scores. Three sampled groups finished sampling but never trained. I kept all 40 for the original repeatability experiment and used only the 37 trained groups for the follow-up above.

The recipe’s gpt-oss-120b judge grades each answer against a rubric and checks for self-talk. For each group I added the saved length penalties, subtracted the group mean and divided by the sample standard deviation. A flip requires opposite, nonzero advantages. The intervals resample whole prompts 10,000 times.

| Grading method | Flips between fresh regrades | Judge cost per 1,000 judged answers |
|---|---:|---:|
| One scoring, temperature 1 | 84/318 · 26.4% [21.4, 31.5] | $0.61 |
| Average of two scores per side | 60/320 · 18.8% [14.4, 23.1] | $1.22 |
| Temperature 0 | 59/319 · 18.5% [14.7, 22.6] | $0.64 |

- **Replication.** Passes 3 and 4 gave 23.0% flips. Averaging compares passes 1–2 against 3–4.
- **Large changes.** Among answers at least half a standard deviation from the mean in both baseline passes, 18/150 flipped. One answer went from −1.44 to +1.55 as the judge changed six of 30 verdicts.
- **Keep or drop.** No group changed status (0/40, approximate upper limit 7.5%). No group in the run had eight equal rewards, so this sample tells us little about that filter.
- **Control.** All 20 answers graded eight times received multiple scores. I found no repeated response IDs or identical full outputs in the control.

I’d evaluate temperature 0 against a held-out accuracy benchmark next. It reduced flips by 7.9 percentage points at nearly the same price. This is one short run with one provider. A judge can consistently make the same mistake. Neither alternative was used to retrain the model.

## What broke

1. **Too many open files.** At a 256-file limit, the unmodified recipe failed on my Mac. The [proposed patch](contributions/judge-concurrency/README.md) limits judge requests across the run and reuses connections. The patched four-step local reproducer finished. In a separate 320-request burst, a cap of 128 completed every request versus 250 for the original client. With ample file descriptors the original client finished faster.
2. **Project selection.** The PyPI recipe in 0.1.0b2 ignored `LOOPER_PROJECT` and used `dev` without `--project`. The wrapper honors the environment variable. I found a fix on main under the same version number.
3. **Custom rubrics.** [This example](repro/criteria_met.py) raises `criteria_met` from 0.5 to 1.0 while reward falls from 1.0 to 0.2. Report penalized violations separately. None of the 28,527 default prompts I checked had negative criteria.

## What I’d change in Looper

- **Offer a verifier preflight.** The offline prototype uses two saved passes and flags groups where estimated judge noise reaches the spread of the two-pass mean scores. It flagged six groups at temperature 1 and one at zero. Treat these as prompts to inspect, not a pass/fail threshold.
- **Expose retries and cost.** DeepInfra returned 248 HTTP 429s in 2,903 training requests. The SDK retried silently. Report request counts, retries, token usage and estimated spend separately from Looper credit. The four-step trial used $1.21 of Looper credit.
- **Explain waiting.** Show queue and sampler startup progress. Split the 603 seconds of combined waiting into time blocked on sampling and judging, accounting for overlap. Retain IDs of dropped groups for diagnosis.

## Reproduce offline

```bash
./setup.sh && source .venv/bin/activate
python reproduce.py --preflight
python reproduce.py
python repro/criteria_met.py
```

The [numeric sample](results/numeric/README.md) contains scores and penalties for 320 answers. Costs and duplicate-control summaries come from aggregates. Raw text stays local. For a pilot with your own data, see the [CLI guide](RUNBOOK.md).
