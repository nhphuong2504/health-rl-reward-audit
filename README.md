# How Stable Is the RL Training Signal?

A verifier replay experiment on Goaly Looper. Phuong Nguyen, December 2026.

**Question.** Looper's Health RL recipe has a judge model (gpt-oss-120B, temperature 1.0) score every answer. If the same judge scores the same answers again, how often does the training signal change direction?

**Answer.** I trained for 20 steps, then regraded 320 of that run's own answers.

- **26.4% of advantages changed sign** (95% interval 21.4% to 31.5%). An answer the model was pushed toward would have been one it was pushed away from.
- **No group changed between kept and dropped** (0 of 40, upper limit 7.5%). No group in the run had eight equal rewards, so this run says little about that filter.

![Left: advantages from two scorings of the same answers. Right: flip rate and judge cost for three ways of grading.](results/figure.png)

## What I got

**The run.** Qwen3.5-9B, 20 steps, 8 prompts per step, 8 answers per prompt, 25 minutes. Reward moved between 0.47 and 0.62 with no clear trend. Twenty steps are too few to say whether the model improved.

**The replay.** I picked 40 groups at random and scored each answer four more times with the recipe's own verifier.

| Way to grade | Advantages that change sign | Judge cost per 1,000 answers |
|---|---|---|
| One scoring (the recipe) | 26.4% [21.4, 31.5] | $0.61 |
| Mean of two scorings | 18.8% [14.4, 23.1] | $1.22 |
| Temperature 0 | 18.5% [14.7, 22.6] | $0.64 |

- **Large advantages flip too.** Among answers at least half a standard deviation from the mean in both scorings, 12.0% changed sign.
- **One example.** An answer about a week of cough and chest tightness scored 0.40, then 0.62. The judge changed its mind on 6 of 30 criteria, and the advantage went from -1.44 to +1.55.
- **Control.** I had 20 answers graded 8 times each. All 20 got more than one score, and no response was a stored copy.
- **Close groups looked noisier,** as I expected: 30.4% flips where training rewards were closest together, 21.4% where they were furthest apart. The intervals overlap, so this is only a lead.

Why it matters: the trainer divides each group's advantages by the group's standard deviation. When eight answers score almost the same, small judge noise is scaled up to look like a real preference.

## What broke

1. **The recipe runs out of open files on a Mac.** The judge client opens a new HTTP client for every request. Under macOS's default limit of 256, the unmodified recipe stops with `OSError: [Errno 24] Too many open files`. Reproduce it without keys: `python repro/open_files.py 256`. I found this with a fake Looper and judge, and raised the limit before my real run, which had up to 287 judge requests open at once.
2. **The PyPI recipe ignores `LOOPER_PROJECT`.** The quickstart says to export it, but `0.1.0b2` saves to `dev` unless you pass `--project`. GitHub's main branch has the fix under the same version number.
3. **`criteria_met` can rise when an answer gets worse.** It counts penalized criteria as met. In `python repro/criteria_met.py`, reward falls from 1.0 to 0.2 while `criteria_met` rises from 0.5 to 1.0. None of the 28,527 default prompts has a penalized criterion, so this only affects people who bring their own rubrics.

## Product feedback

- **Show what start-up is doing.** Both runs printed "each can take minutes" and then nothing for 3 to 5 minutes. I could not tell a queue from a hang.
- **Split `time/wait_s`.** It adds sampling and judging together. My run spent 603 seconds waiting and 700 training, and the log could not tell me which side to speed up.
- **Cap judge requests, and count retries.** DeepInfra refused 248 of 2,903 requests (8.5%) with HTTP 429 during training. The recipe retried them without a word. In the replay, at 32 requests at a time, there were none.
- **Report cost in the SDK.** I had to read my credit in the portal before and after. The 4-step trial cost $1.21.
- **Keep dropped groups.** The loop reports how many tied groups it dropped, but not which prompts or answers.

## What I would ship

A **verifier check before long runs**: grade a small sample twice, report the flip rate, and mark groups whose reward spread is no larger than the judge's own noise. The replay here, 40 groups graded four times, cost $0.78. I would also try temperature 0 first, since it cut flips by about 8 points at almost the same price.

## Limits

- One short run, one judge, one provider, 40 prompts.
- This measures whether the judge repeats itself, not whether it is right. Temperature 0 could repeat the same mistake.
- I did not retrain with either alternative, so I can't say they give a better model.
- A flipped advantage does not mean the whole gradient flips. That also depends on clipping, answer length and token probabilities.
- I used Claude Code to write and run the scripts, check the failures above and draft this page.

## Run it

```bash
./setup.sh && source .venv/bin/activate   # installs, then runs the offline tests
```

`reward_audit.py` has four commands: `train`, `score`, `report` and `status`. It wraps the recipe without editing it. Full tables are in [results/results.md](results/results.md), and my notes from the runs are in [friction_log.md](friction_log.md). Raw answers are not published. The judge cost $2.28 in total.
