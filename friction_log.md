# Friction log

One row per moment something was unclear, slow or broken. Write it when it happens.

| When | Doing | What happened (command, message) | Minutes lost | What would have helped |
|---|---|---|---|---|
| 2026-12-25 21:10 | 4-step trial, start-up | Log stopped at `starting the run and its sampler; each can take minutes`. About 4.7 min passed before step 1's timers began, with no progress shown | ~5 (waiting) | A status line: queued, GPU starting, sampler loading |
| 2026-12-25 21:15 | 4-step trial, step 1 | `time/wait_s 143.656` covers answers and judge together, so the recipe's log can't say which was slow | 0 | Separate sampling and judge wait times |
| 2026-12-25 | 4-step trial, judge (DeepInfra) | 5 of 509 requests got HTTP 429 and 5 were cancelled; the run still finished | 0 | Retry counts in the step metrics |
| 2026-12-25 22:03 | 20-step main run, judge (DeepInfra) | 248 of 2,903 requests (8.5%) got HTTP 429, against 5 of 509 in the trial; retries covered them and the run finished in 25.1 min | 0 | Retry counts in the step metrics; a note on the judge rate limit to expect |

## To answer while running

- Sign-up to first training step took:
- Was the cost known before starting? Credit before / after the 4-step trial: $50.00 / $48.79, so $1.21 (read by hand in the portal; the SDK does not report it)
- Could I see whether the system was waiting on GPUs, sampling or the judge? No. Start-up printed one line and then nothing for 3 to 5 minutes, and `time/wait_s` adds sampling and judge together (main run: 603 s waiting, 700 s training).
- Could I find one specific answer, and why its group was dropped? Not from the recipe, which keeps only counts; `reward_audit.py` saved the answers. No group was dropped in either run.
- After a lost connection, could I tell what had been saved? Not tested: neither run lost its connection.

## Found by reading the code, checked on 2026-12-26

1. **The PyPI recipe ignores `LOOPER_PROJECT`. Confirmed.** The quickstart says to export it. In
   `goaly-looper-cookbook==0.1.0b2` from PyPI, `health_rl.train --project` defaults to `dev`.
   GitHub's main branch reads the variable, but its version is also `0.1.0b2`, so the version
   number can't tell the two apart.
   Check: `LOOPER_PROJECT=x python -c "from looper_cookbook.recipes.health_rl.train import parse; print(parse(['--training-judge-url', 'https://x']).project)"`
   prints `dev`. (`reward_audit.py` passes the variable on.)
2. **`criteria_met` rises when an answer meets a penalized criterion. Confirmed, but not in the
   default data.** `python repro/criteria_met.py`: reward falls from 1.0 to 0.2 while
   `criteria_met` rises from 0.5 to 1.0. None of the 28,527 default medical prompts has a
   criterion with negative points, so this only matters with `--data`. Still in GitHub's main.
3. **Dropped groups leave only a count. Confirmed in the code, not seen in a run.**
   `RolloutQueue.take` in `train_rl_async.py` skips a tied group and adds one to `tied_dropped`.
   Neither run had a tied group.
4. **The recipe crashes under macOS's default limit of 256 open files. Confirmed with fakes.**
   The judge client opens a new HTTP client per request. `python repro/open_files.py 256` ends in
   `OSError: [Errno 24] Too many open files`; with 4096 it finishes. The first test of this ran the
   fake judge in the recipe's own process, which counted its sockets too; this one keeps them apart.
   In the real main run, up to 287 judge requests were open at once, so 256 would not have been
   enough there either. `reward_audit.py` raises the limit itself, so the real runs did not crash.
   Still in GitHub's main. Fix: share one HTTP client and cap its connections.
