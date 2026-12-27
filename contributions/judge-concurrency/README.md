# Limit judge requests across a Health RL run

The released `goaly-looper-cookbook==0.1.0b2` creates a client per HTTP attempt. Its existing semaphore is local to a verifier call. Simultaneous episodes and the two parallel Health checks can collectively exceed the process file limit.

[Proposed patch](proposed.patch) adds `--judge-concurrency` independently of sampler concurrency. The recipe creates a pool for the lifetime of a run. Child tasks inherit a shared semaphore and HTTP client through a context variable. Each HTTP attempt takes a slot and releases it before any retry backoff. Injected transports keep their original client lifecycle under the same limit. The CLI defaults to 32 in this prototype. Measure against provider limits before picking a production default.

## Reproduce locally

From the audit repository root, activate the environment created by `./setup.sh`. These checks need local sockets and the Unix `patch` command. The scripts apply the diff in a temporary copy of the installed package and leave the environment alone.

```bash
python repro/open_files.py 256
python contributions/judge-concurrency/recipe_check.py
python -m pytest -q contributions/judge-concurrency/test_patch.py
python contributions/judge-concurrency/benchmark.py
```

The four-step check runs the recipe with a fake Looper and a loopback judge that waits two seconds per request. The patched run finished at 256 with all four optimizer steps. The mock transport test exercises cancellation, HTTP 429 retry, concurrency across clients and cleanup. The original reproducer prints its outcome, so check the last line even when it exits successfully.

## What the cap costs

A separate [burst benchmark](benchmark_results.json) sends 320 requests concurrently to an HTTP/1.1 echo server in another process. Each request waits 1.5 seconds. Each SDK client gets one attempt. Every successful reply must echo its request index. Times are wall seconds in one local macOS run with Python 3.12.

| File limit | Client | Completed | Peak sends | Elapsed | P95 from launch |
|---:|---|---:|---:|---:|---:|
| 256 | Original | 250/320 | 320 | 5.23 | — |
| 256 | Shared, 32 | 320/320 | 32 | 15.24 | 15.21 |
| 256 | Shared, 128 | 320/320 | 128 | 8.65 | 8.61 |
| 4096 | Original | 320/320 | 320 | 5.39 | 5.38 |
| 4096 | Shared, 32 | 320/320 | 32 | 15.17 | 15.14 |
| 4096 | Shared, 128 | 320/320 | 128 | 8.51 | 8.48 |

Peak sends counts concurrent HTTPX send calls. Actual open sockets can differ. P95 includes queue time and is omitted for incomplete runs. At 256 the baseline reported connection failures. At 4096 the baseline completed fastest. The cap trades burst speed for bounded concurrency. This test combines pooling and concurrency limits, so it cannot separate their effects or predict production throughput or rate limits.

For an upstream review, compare against the current source tree first. The diff targets the installed package layout, with paths relative to the directory containing `looper_cookbook/`. No changes have been submitted upstream.
