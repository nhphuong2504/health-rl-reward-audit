# Reproducing the numbers

Run `python reproduce.py` from the repository root after setup. The output goes to `results_reproduced/`. Run `python reproduce.py --preflight` to inspect only the first two passes. Both commands work without credentials.

Each CSV row describes one answer. Group and answer numbers reflect sample order, starting at 1. The IDs from the working logs, prompts, rubrics, model text and judge replies are omitted.

- `trained` records membership in a completed optimizer step. `original` is the original verifier score, including scores for completed groups that never trained.
- `penalty` is the signed length adjustment, applied after checking for equal raw rewards.
- `t1_1` through `t1_4` and `t0_1` through `t0_2` are raw scores in pass order. One answer bypassed the judge and received zero in every pass.
- `self_talk_1` and `self_talk_2` are T1 verdicts. Values are 0 for pass, 1 for fail and −1 for unjudged.
- `aggregates.json` supplies average cost per judged answer at T1 and T0, in that order, and duplicate-control statistics. The numeric fixture cannot independently verify billing, control outputs, group sampling or training membership.

With the original private run, `python reproduce.py --export-from data/main` refreshes the numeric inputs and writes a new report. Review locally before sharing. This export expects the full paired T1 and T0 design.
