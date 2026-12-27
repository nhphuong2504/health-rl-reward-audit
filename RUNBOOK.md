# Running a verifier pilot

After `./setup.sh`, activate the environment with `source .venv/bin/activate`. Python 3.12 on macOS was used for the recorded run. Local integration tests use loopback sockets. The reproduction commands in the README need no credentials.

## Existing run, offline

```bash
python reward_audit.py --data data/main status
python reward_audit.py --data data/main preflight
python reward_audit.py --data data/main report --out results_reproduced
```

The private run directory is excluded from Git. Use `python reproduce.py --preflight` for the public sample. The local report also writes a raw example inside the private run folder. Keep it out of submissions.

## New run, paid

The commands below consume Looper credit and judge tokens. Configure Looper credentials, `LOOPER_PROJECT` and `TRAINING_JUDGE_API_KEY` in your environment. The URL must point to your trusted provider. Keep keys out of the URL and command line. This example uses the provider and model from the recorded run.

```bash
run=data/new-pilot
judge=https://api.deepinfra.com/v1/openai
python reward_audit.py --data "$run" train --training-judge-url "$judge" \
  --steps 20 --batch-size 8 --group-size 8 --prompts 400 --eval-conversations 0
python reward_audit.py --data "$run" score --url "$judge" --label t1 --reps 2
python reward_audit.py --data "$run" preflight
python reward_audit.py --data "$run" score --url "$judge" --label t0 --temperature 0 --reps 2
python reward_audit.py --data "$run" preflight
```

To try a shorter pilot, reduce the training steps and use the same smaller `--groups` value for both replay labels. The default sample is 40 distinct prompts. Preflight only reads saved scores. Its noise estimate assumes independent, similarly distributed errors on the two passes. The display compares the root mean squared difference divided by √2 against the sample standard deviation of the per-answer mean rewards, before length penalties.

## Full audit

Continue the same T1 sample to four passes and collect the optional eight-pass control on 20 individual answers.

```bash
python reward_audit.py --data "$run" score --url "$judge" --label t1 --reps 4
python reward_audit.py --data "$run" score --url "$judge" --label t1 --only duplicate
python reward_audit.py --data "$run" report --out results_reproduced
```

A repeated score command skips saved cells. Keep the same seed, sample size and label settings. The replay budget `--max-cost` defaults to $5 across labels and excludes training. In-flight requests are reserved at an estimated average, so actual charges may exceed it. Check provider pricing and set `--price-in` and `--price-out` per million tokens where needed. Run each command in its own process. The SDK patch is a separate experiment and is not required here.
