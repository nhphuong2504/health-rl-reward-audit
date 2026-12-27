"""How stable is the RL training signal? A verifier replay audit of Looper's Health RL recipe.

    train    runs the recipe unchanged and saves every group that finishes, dropped ones too
    preflight  checks two saved pilot scorings without provider calls
    status   what a run cost and where its time went
    score    grades the same saved answers again, with the recipe's own verifier
    report   turns the replays into tables and one figure

The recipe's loop is not edited. ``train`` wraps three functions it calls: ``rollout`` (to
save finished groups), ``train_step`` (to note which groups trained) and ``show`` (to save
each step's metrics). Judge requests are metered at the HTTP transport.

Keys are read from the environment and never written to disk.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import hashlib
import json
import math
import os
import random
import resource
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from looper_cookbook import train_rl, train_rl_async
from looper_cookbook.algorithms.length_penalty import LengthPenalty, longest_turn
from looper_cookbook.recipes.health_rl import train as health_train
from looper_cookbook.verifiers.base import last_reply
from looper_cookbook.verifiers.llm_judge.base import JudgeClient, JudgeError
from looper_cookbook.verifiers.llm_judge.health_train import health_train_reward
from looper_cookbook.verifiers.llm_judge.rubrics import rubric

KEY_ENV = "TRAINING_JUDGE_API_KEY"
JUDGE_MODEL = "openai/gpt-oss-120b"
BIG = 0.5  # "large" advantage: at least this many standard deviations from the mean
EPS = 1e-9


# ---------------------------------------------------------------- files


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every whole line. A last line cut off by a crash is skipped."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"warning: skipped a broken line in {path}", file=sys.stderr)
    return rows


def append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A crash can leave a line with no newline: start on a fresh one.
    torn = False
    if path.exists() and path.stat().st_size:
        with path.open("rb") as f:
            f.seek(-1, os.SEEK_END)
            torn = f.read(1) != b"\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(("\n" if torn else "") + json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def allow_open_files(wanted: int = 8192) -> None:
    """Each judge request holds a connection, and a step opens hundreds at once. A macOS
    terminal allows 256 open files, which ends a run with "Too many open files"."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY:
        wanted = min(wanted, hard)
    if soft != resource.RLIM_INFINITY and soft < wanted:
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))


# ---------------------------------------------------------------- metering the judge

TAG: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar("tag")


class BudgetReached(Exception):
    """The replay's own spending limit. Not a JudgeError, so nothing retries it."""


class Meter:
    """Logs every judge request and adds up what it cost."""

    def __init__(self, path: Path, price_in: float, price_out: float, cap: float | None = None):
        self.path, self.price_in, self.price_out, self.cap = path, price_in, price_out, cap
        self.spent = sum(r.get("cost") or 0.0 for r in read_jsonl(path))
        self.finished = 0
        self.open = 0
        self._sum = 0.0

    def reserve(self) -> None:
        """Counts requests in flight at the mean cost so far, so a wide run can't jump the cap."""
        mean = self._sum / self.finished if self.finished else 0.0003
        if self.cap is not None and self.spent + (self.open + 1) * mean > self.cap:
            raise BudgetReached(f"${self.spent:.2f} spent of the ${self.cap:.2f} replay limit")
        self.open += 1

    def close(self, row: dict[str, Any]) -> None:
        self.open -= 1
        if row.get("cost"):
            self.finished += 1
            self._sum += row["cost"]
            self.spent += row["cost"]
        append(self.path, row)


class MeteredTransport(httpx.AsyncBaseTransport):
    def __init__(self, meter: Meter):
        self.meter = meter

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.meter.reserve()
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        row: dict[str, Any] = {
            **TAG.get({}),
            "kind": "self_talk" if system.startswith("You are grading a model") else "rubric",
            "at": time.time(),
            "status": None,
        }
        began = time.monotonic()
        try:
            async with httpx.AsyncHTTPTransport() as inner:
                response = await inner.handle_async_request(request)
                content = await response.aread()
            row["status"] = response.status_code
            if response.status_code == 200:
                row.update(self._usage(content))
            elif response.status_code == 429:
                row["retry_after"] = response.headers.get("retry-after")
            else:
                row["error"] = content[:300].decode("utf-8", "replace")
            # The body is decoded already, so the headers that describe its encoding go.
            headers = [
                (k, v)
                for k, v in response.headers.items()
                if k not in ("content-encoding", "content-length", "transfer-encoding")
            ]
            return httpx.Response(
                response.status_code, headers=headers, content=content, request=request
            )
        except asyncio.CancelledError:
            # The recipe cancels the rubric call when the self-talk check fails first.
            row["status"] = "cancelled"
            raise
        except httpx.HTTPError as error:
            row["status"] = type(error).__name__
            raise
        finally:
            row["seconds"] = round(time.monotonic() - began, 3)
            self.meter.close(row)

    def _usage(self, content: bytes) -> dict[str, Any]:
        try:
            data = json.loads(content)
            message = data["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError):
            return {"unreadable": True}
        usage = data.get("usage") or {}
        tokens_in = usage.get("prompt_tokens") or 0
        tokens_out = usage.get("completion_tokens") or 0
        billed = usage.get("estimated_cost")
        thought = message.get("reasoning_content") or message.get("reasoning") or ""
        text = message.get("content") or ""
        return {
            "id": data.get("id"),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cached_in": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "cost": billed
            if isinstance(billed, (int, float))
            else (tokens_in * self.meter.price_in + tokens_out * self.meter.price_out) / 1e6,
            "reply": text,
            # The whole output. Two equal ones at temperature 1.0 suggest a stored response;
            # only outputs with reasoning are long enough for that to mean anything.
            "output_hash": hashlib.sha256(f"{thought}\0{text}".encode()).hexdigest()[:16],
            "has_reasoning": bool(thought),
        }


def install_meter(meter: Meter) -> None:
    """Every judge client made from here on sends through the meter."""
    original = getattr(JudgeClient, "_audit_original", JudgeClient.__init__)
    JudgeClient._audit_original = original  # type: ignore[attr-defined]

    def init(self: JudgeClient, config: JudgeClient.Config, *, transport: Any = None) -> None:
        original(self, config, transport=transport or MeteredTransport(meter))

    JudgeClient.__init__ = init  # type: ignore[method-assign]


# ---------------------------------------------------------------- train


def group_row(gid: str, task: Any, episodes: list[Any], penalty: LengthPenalty | None) -> dict:
    items = task.verifier.then.rubric
    asked = [dict(m) for m in task.messages]
    return {
        "gid": gid,
        "at": time.time(),
        "prompt_id": hashlib.sha256(json.dumps(asked, sort_keys=True).encode()).hexdigest()[:12],
        "prompt": asked,
        "rubric": [{"criterion": i.criterion, "points": i.points} for i in items],
        "version": train_rl.oldest(episodes).step,
        "episodes": [
            {
                "reply": last_reply(e.messages),
                "reward": e.reward,
                "penalty": penalty(e) if penalty else 0.0,
                "tokens": longest_turn(e),
                "stop": e.stop_reason.value,
                # The recipe scores a cut-off or empty answer 0 without asking the judge.
                "judged": not (e.metrics.get("truncated") or e.metrics.get("no_answer")),
                "metrics": dict(e.metrics),
            }
            for e in episodes
        ],
    }


def train(data: Path, recipe_args: list[str], price_in: float, price_out: float) -> None:
    args = health_train.parse(recipe_args)
    if (data / "groups.jsonl").exists() and not args.resume_from:
        raise SystemExit(f"{data} already holds a run: pass another --data, or --resume-from")
    if os.environ.get("LOOPER_PROJECT") and not any(
        a == "--project" or a.startswith("--project=") for a in recipe_args
    ):
        # The released recipe (0.1.0b2) ignores LOOPER_PROJECT and saves into "dev".
        args.project = os.environ["LOOPER_PROJECT"]
    run = uuid.uuid4().hex[:6]
    print(f"audit: project {args.project!r}, saving to {data}")
    began = time.time()
    append(data / "runs.jsonl", {"run": run, "at": began, "args": vars(args)})
    install_meter(Meter(data / "judge_train.jsonl", price_in, price_out))

    penalty = None
    if args.penalty_factor > 0:
        penalty = LengthPenalty(
            max_tokens=args.max_turn_tokens,
            buffer_tokens=args.penalty_buffer,
            factor=args.penalty_factor,
        )
    rollout, train_step, show = train_rl_async.rollout, train_rl.train_step, health_train.show
    started = 0

    class CapturedGroup(list):
        """Carry the id with the batch so discarded groups can be freed."""
        gid: str

    async def saving_rollout(configs: Any, runtime: Any, client: Any) -> list[Any]:
        nonlocal started
        gid = f"{run}-{started:04d}"
        started += 1
        TAG.set({"gid": gid})
        episodes = await rollout(configs, runtime, client)
        append(data / "groups.jsonl", group_row(gid, configs[0], episodes, penalty))
        group = CapturedGroup(episodes)
        group.gid = gid
        return group

    async def noting_train_step(client: Any, groups: Any, config: Any, *, step: int) -> Any:
        result = await train_step(client, groups, config, step=step)
        gids = [g.gid for g in groups]
        append(data / "trained.jsonl", {"run": run, "step": step + 1, "gids": gids})
        return result

    def saving_show(report: Any) -> None:
        row = {"run": run, "at": time.time(), "step": report.step, "metrics": dict(report.metrics)}
        append(data / "steps.jsonl", row)
        show(report)

    train_rl_async.rollout = saving_rollout  # type: ignore[assignment]
    train_rl.train_step = noting_train_step  # type: ignore[assignment]
    health_train.show = saving_show
    outcome = "finished"
    try:
        asyncio.run(health_train.main(args))
    except BaseException as error:
        outcome = f"{type(error).__name__}: {error}"[:500]
        raise
    finally:
        train_rl_async.rollout, train_rl.train_step = rollout, train_step
        health_train.show = show
        ended = {"run": run, "seconds": round(time.time() - began, 1), "outcome": outcome}
        append(data / "ended.jsonl", ended)
        status(data)


# ---------------------------------------------------------------- status


def tied(rewards: Any) -> bool:
    return len({round(float(r), 12) for r in rewards}) == 1


def status(data: Path) -> None:
    groups, steps = read_jsonl(data / "groups.jsonl"), read_jsonl(data / "steps.jsonl")
    trained = {g for r in read_jsonl(data / "trained.jsonl") for g in r["gids"]}
    print(f"\n== {data} ==")
    for row in read_jsonl(data / "ended.jsonl"):
        print(f"run {row['run']}: {row['outcome']} after {row['seconds'] / 60:.1f} min")
    ties = sum(tied([e["reward"] for e in g["episodes"]]) for g in groups)
    print(f"groups saved: {len(groups)}, of them {len(trained)} trained, {ties} with all rewards equal")
    if groups:
        answers = [e for g in groups for e in g["episodes"]]
        cut = sum(not e["judged"] for e in answers)
        talk = sum(e["metrics"].get("self_talk", 0) for e in answers)
        print(f"answers: {len(answers)}, {cut} cut off or empty (scored 0), {talk:.0f} self-talk")
    for s in steps:
        m = s["metrics"]
        if "time/wait_s" in m:
            print(
                f"  step {s['step']}: waited {m['time/wait_s']:.0f}s for answers and judge, "
                f"trained {m['time/train_s']:.0f}s, reward {m['reward']:.3f}, "
                f"tied dropped {m.get('groups_dropped_tied', 0):.0f}"
            )
    for path in sorted(data.glob("judge_*.jsonl")):
        rows = read_jsonl(path)
        if not rows:
            continue
        seen = Counter(str(r["status"]) for r in rows)
        good = [r["seconds"] for r in rows if r["status"] == 200]
        cost = sum(r.get("cost") or 0 for r in rows)
        line = f"{path.stem}: {len(rows)} requests, ${cost:.3f}, statuses {dict(seen)}"
        if good:
            line += f", median {np.median(good):.1f}s, p95 {np.percentile(good, 95):.1f}s"
        print(line)
        if seen["cancelled"]:
            print("  cancelled requests may still be billed: check the provider's dashboard")
    print("Looper credit is not in the SDK: read it in the portal before and after a run.\n")


# ---------------------------------------------------------------- score


def choose(data: Path, kind: str, count: int, seed: int) -> list[tuple[str, int | None]]:
    """The groups (or, for the control, single answers) to replay. Drawn once with a fixed
    seed, without looking at rewards, then kept, so every label grades the same answers."""
    path = data / f"selection_{kind}.json"
    if path.exists():
        kept = json.loads(path.read_text())
        if (kept["count"], kept["seed"]) != (count, seed):
            raise SystemExit(
                f"{path} was drawn with --groups {kept['count']} --seed {kept['seed']}: "
                "use those, or delete it to draw again"
            )
        return [(g, e) for g, e in kept["chosen"]]
    groups = sorted(read_jsonl(data / "groups.jsonl"), key=lambda g: g["gid"])
    if not groups:
        raise SystemExit(f"{data} holds no groups: run train first")
    draw = random.Random(f"{kind}-{seed}")
    draw.shuffle(groups)
    chosen: list[tuple[str, int | None]] = []
    prompts: set[str] = set()
    for g in groups:
        if len(chosen) == count:
            break
        if g["prompt_id"] in prompts:
            continue
        if kind == "replay":
            chosen.append((g["gid"], None))
        else:
            judged = [i for i, e in enumerate(g["episodes"]) if e["judged"]]
            if not judged:
                continue
            chosen.append((g["gid"], draw.choice(judged)))
        prompts.add(g["prompt_id"])
    if len(chosen) < count:
        print(f"only {len(chosen)} of {count} available: report this as a pilot")
    write_json(path, {"kind": kind, "count": count, "seed": seed, "chosen": chosen})
    return chosen


async def score(args: argparse.Namespace) -> int:
    data: Path = args.data
    kind = args.only
    count = args.groups or (40 if kind == "replay" else 20)
    reps = args.reps or (4 if kind == "replay" else 8)
    if min(count, reps, args.concurrency) < 1 or args.groups == 0 or args.reps == 0:
        raise SystemExit("groups, reps and concurrency must be positive")
    if not os.environ.get(KEY_ENV):
        raise SystemExit(f"set {KEY_ENV} first")
    settings = {"model": args.model, "url": args.url, "temperature": args.temperature}
    label = data / f"label_{args.label}.json"
    if label.exists() and json.loads(label.read_text()) != settings:
        raise SystemExit(f"label {args.label!r} was scored with {label.read_text()}: use another")
    chosen = choose(data, kind, count, args.seed)
    write_json(label, settings)

    groups = {g["gid"]: g for g in read_jsonl(data / "groups.jsonl")}
    out = data / f"scores_{args.label}.jsonl"
    done = {(r["kind"], r["gid"], r["ep"], r["rep"]) for r in read_jsonl(out)}
    # A group's scorings go together, so a run cut short still leaves whole groups, and the
    # groups come in random order, so those are still a random sample.
    todo = [
        (gid, ep, rep)
        for gid, only in chosen
        for rep in range(1, reps + 1)
        for ep in (range(len(groups[gid]["episodes"])) if only is None else [only])
        if (kind, gid, ep, rep) not in done
    ][: args.limit]
    print(f"{kind}: {len(chosen)} groups x {reps} scorings, {len(todo)} left to do")

    # One limit over every label: all replay logs count toward it.
    meter = Meter(data / f"judge_{args.label}.jsonl", args.price_in, args.price_out)
    others = [p for p in data.glob("judge_*.jsonl") if p.name != "judge_train.jsonl"]
    meter.spent = sum(r.get("cost") or 0 for p in others for r in read_jsonl(p))
    meter.cap = args.max_cost
    install_meter(meter)
    judge = JudgeClient.Config(  # the recipe's settings, but for the temperature
        model=args.model,
        base_url=args.url,
        api_key_env=KEY_ENV,
        temperature=args.temperature,
        max_tokens=8192,
        timeout_s=600.0,
        max_attempts=12,
    )
    queue = iter(todo)
    stop: list[str] = []
    failed: list[str] = []
    finished = 0

    async def one(gid: str, ep: int, rep: int) -> None:
        nonlocal finished
        group, answer = groups[gid], groups[gid]["episodes"][ep]
        row = {"kind": kind, "gid": gid, "ep": ep, "rep": rep}
        if answer["judged"]:
            TAG.set({"use": kind, "gid": gid, "ep": ep, "rep": rep})
            verifier = await health_train_reward(rubric(group["rubric"]), judge=judge).build()
            messages = [*group["prompt"], {"role": "assistant", "content": answer["reply"]}]
            result = await verifier.verify(messages, None)
            row |= {"reward": result.reward, "metrics": dict(result.metrics)}
        else:
            row |= {"reward": 0.0, "metrics": {}}
        append(out, row)
        finished += 1
        if finished % 50 == 0 or finished == len(todo):
            print(f"  {finished}/{len(todo)}, ${meter.spent:.3f} on replays so far")

    async def worker() -> None:
        while not stop and (item := next(queue, None)) is not None:
            try:
                # A task of its own, so its log tag stays its own.
                await asyncio.create_task(one(*item))
            except BudgetReached as error:
                stop.append(str(error))
            except JudgeError as error:
                if not error.retryable:
                    stop.append(str(error))
                else:
                    failed.append(f"{item}: {error}")

    await asyncio.gather(*(worker() for _ in range(args.concurrency)))
    for line in failed:
        print(f"not scored: {line}")
    if stop:
        print(f"stopped: {stop[0]}")
    if stop or failed:
        print("run the same command again to fill in what is missing")
        return 1
    print(f"done, ${meter.spent:.3f} on replays so far")
    return 0


# ---------------------------------------------------------------- statistics


def advantages(rewards: np.ndarray, penalties: np.ndarray) -> np.ndarray:
    """What the trainer forms from one group: the reward plus the length penalty, less the
    group's mean, over its sample standard deviation. All zeros for a tied group."""
    if tied(rewards):
        return np.zeros(len(rewards))
    x = rewards + penalties
    sd = x.std(ddof=1)
    if sd < EPS:
        return np.zeros(len(rewards))
    a = (x - x.mean()) / sd
    a[np.abs(a) < EPS] = 0.0
    return a


def ranks(x: np.ndarray) -> np.ndarray:
    return np.array([(x < v).sum() + ((x == v).sum() - 1) / 2 for v in x], dtype=float)


def compare(first: np.ndarray, second: np.ndarray, penalties: np.ndarray) -> dict[str, np.ndarray]:
    """Two scorings of the same groups, each (groups, answers). Per-group counts, so that any
    set of groups adds up to its own rates."""
    n: dict[str, list[float]] = defaultdict(list)
    for r1, r2, p in zip(first, second, penalties, strict=True):
        a, b = advantages(r1, p), advantages(r2, p)
        both = (a != 0) & (b != 0)
        flip = both & (np.sign(a) != np.sign(b))
        # Large in both scorings: neither one is favored.
        big = (np.abs(a) >= BIG) & (np.abs(b) >= BIG)
        t1, t2 = tied(r1), tied(r2)
        n["both"].append(both.sum())
        n["flip"].append(flip.sum())
        n["unchanged_flip"].append((flip & (r1 == r2)).sum())
        n["big"].append(big.sum())
        n["big_flip"].append((flip & big).sum())
        n["answers"].append(len(a))
        n["one_zero"].append(((a != 0) != (b != 0)).sum())
        n["group"].append(1)
        n["fate"].append(t1 != t2)
        n["tied_both"].append(t1 and t2)
        n["xy"].append((a * b).sum())
        n["xx"].append((a * a).sum() if not (t1 or t2) else 0)
        n["yy"].append((b * b).sum() if not (t1 or t2) else 0)
        usable = not (t1 or t2)
        n["rho"].append(np.corrcoef(ranks(r1), ranks(r2))[0, 1] if usable else 0)
        n["rho_n"].append(usable)
    return {k: np.array(v, dtype=float) for k, v in n.items()}


RATES = {
    "advantage sign flips": ("flip", "both"),
    "groups that change keep/drop": ("fate", "group"),
    "groups tied in both": ("tied_both", "group"),
    "advantage is 0 in exactly one": ("one_zero", "answers"),
    "sign flips, large advantages": ("big_flip", "big"),
}


def ratio(top: Any, bottom: Any) -> Any:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(top, float) / np.asarray(bottom, float)


class Bootstrap:
    """Resamples whole prompts: a group's eight answers share a mean, so they are not
    independent. Each replayed group has its own prompt, so a group is a prompt."""

    def __init__(self, count: int, draws: int = 10_000, seed: int = 0):
        self.picks = np.random.default_rng(seed).integers(0, count, (draws, count))

    def ratio(self, top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
        return ratio(top[self.picks].sum(1), bottom[self.picks].sum(1))

    @staticmethod
    def interval(values: np.ndarray) -> list[float | None]:
        values = values[np.isfinite(values)]
        if not len(values):
            return [None, None]
        return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def rate(boot: Bootstrap, top: np.ndarray, bottom: np.ndarray) -> dict[str, Any]:
    n = float(bottom.sum())
    got: dict[str, Any] = {
        "value": float(top.sum() / n) if n else None,
        "count": float(top.sum()),
        "of": n,
        "ci": boot.interval(boot.ratio(top, bottom)),
    }
    if n and top.sum() == 0:
        # The bootstrap of no events is [0, 0]. The rule of three over prompts is honest.
        got["ci"] = [0.0, min(1.0, 3 / max(1, int((bottom > 0).sum())))]
        got["note"] = "no events: upper limit is 3 / prompts"
    return got


def icc_parts(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per group, the squares between its answers and within one answer's scorings."""
    k = x.shape[2]
    answer = x.mean(2)
    between = k * ((answer - answer.mean(1, keepdims=True)) ** 2).sum(1)
    within = ((x - answer[:, :, None]) ** 2).sum((1, 2))
    return between, within


def icc(between: Any, within: Any, groups: int, n: int, k: int) -> Any:
    msb = np.asarray(between) / (groups * (n - 1))
    msw = np.asarray(within) / (groups * n * (k - 1))
    return ratio(msb - msw, msb + (k - 1) * msw)


def table(data: Path, label: str, kind: str, reps: int) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The groups scored in full: ids, rewards (groups, answers, scorings) and the same shape
    of self-talk verdicts, NaN where the judge was never asked."""
    found: dict[str, dict[tuple[int, int], dict]] = defaultdict(dict)
    for r in read_jsonl(data / f"scores_{label}.jsonl"):
        if r["kind"] == kind and r["rep"] <= reps:
            found[r["gid"]][r["ep"], r["rep"]] = r
    path = data / f"selection_{kind}.json"
    order = [g for g, _ in json.loads(path.read_text())["chosen"]] if path.exists() else []
    sizes = {g["gid"]: len(g["episodes"]) for g in read_jsonl(data / "groups.jsonl")}
    ids, rewards, talk = [], [], []
    for gid in order:
        eps = range(sizes[gid]) if kind == "replay" else sorted({e for e, _ in found[gid]})
        cells = [[found[gid].get((e, k)) for k in range(1, reps + 1)] for e in eps]
        if not cells or any(c is None for row in cells for c in row):
            continue
        ids.append(gid)
        rewards.append([[c["reward"] for c in row] for row in cells])
        talk.append([[c["metrics"].get("self_talk", math.nan) for c in row] for row in cells])
    return ids, np.array(rewards, float), np.array(talk, float)


def cost_per_scoring(data: Path, label: str) -> float | None:
    """Dollars to score one judged answer once, failed requests included."""
    spent = sum(
        r.get("cost") or 0
        for r in read_jsonl(data / f"judge_{label}.jsonl")
        if r.get("use") == "replay"
    )
    judged = sum(
        1
        for r in read_jsonl(data / f"scores_{label}.jsonl")
        if r["kind"] == "replay" and r["metrics"]
    )
    return spent / judged if judged else None


def validate_labels(data: Path, label: str, zero_label: str) -> dict:
    if label == zero_label:
        raise SystemExit("baseline and temperature 0 must have distinct labels")

    def settings(name):
        path = data / f"label_{name}.json"
        if not path.is_file():
            raise SystemExit(f"missing judge metadata for {name}")
        config = json.loads(path.read_text())
        temp = config.get("temperature")
        if (not config.get("model") or not config.get("url")
                or type(temp) not in (int, float) or not math.isfinite(temp)):
            raise SystemExit(f"invalid judge metadata for {name}")
        return config

    base = settings(label)
    if base["temperature"] <= 0:
        raise SystemExit("baseline temperature must be positive")
    if (data / f"scores_{zero_label}.jsonl").exists():
        other = settings(zero_label)
        if other["temperature"] != 0:
            raise SystemExit(f"{zero_label} must have temperature 0")
        if (base["model"], base["url"].rstrip("/")) != (other["model"], other["url"].rstrip("/")):
            raise SystemExit("judge model or provider differs across labels")
    return base


def pilot(data: Path, label: str, zero_label: str) -> str:
    """Two passes suffice for an offline stability check on a pilot batch."""
    config = validate_labels(data, label, zero_label)
    ids, x, _ = table(data, label, "replay", 2)
    if len(ids) < 2:
        raise SystemExit("preflight needs at least two groups with two complete scorings")
    selected = len(json.loads((data / "selection_replay.json").read_text())["chosen"])
    groups = {g["gid"]: g["episodes"] for g in read_jsonl(data / "groups.jsonl")}
    pen = np.array([[e["penalty"] for e in groups[g]] for g in ids])
    keys, z, _ = table(data, zero_label, "replay", 2)
    return pilot_summary(config, ids, selected, x, pen, keys, z,
                         cost_per_scoring(data, label), cost_per_scoring(data, zero_label))


def pilot_summary(config, ids, selected, x, pen, keys, z, cost, zero_cost):
    boot = Bootstrap(len(ids))
    rows = [f"Verifier preflight | {config['model']} | {len(ids)}/{selected} complete groups",
            "First two saved passes per setting. No API calls."]
    settings = [(config["temperature"], x, cost)]
    paired = len(set(ids) & set(keys))
    if paired == len(ids):
        settings.append((0, z[[keys.index(g) for g in ids]], zero_cost))
    for temp, scores, cost in settings:
        a, b = scores[..., 0], scores[..., 1]
        counts = compare(a, b, pen)
        price = f"${cost * 1000:.2f} per 1,000 judged answers" if cost else "cost unavailable"
        rows.append(f"Temperature {temp:g} | {price}")
        for metric in ("advantage sign flips", "sign flips, large advantages", "groups that change keep/drop"):
            top, bottom = RATES[metric]
            rows.append(f"  {metric}  {pct(rate(boot, counts[top], counts[bottom]))}")
        noise = np.sqrt(np.mean((a-b)**2, axis=1)/2)
        spread = ((a+b)/2).std(axis=1, ddof=1)
        flags = [g for g, n, sd in zip(ids, noise, spread) if n >= sd and n > 0]
        rows.append(f"  Estimated noise ≥ spread of mean scores ({len(flags)})  " + ", ".join(map(str, flags)))
    if paired < len(ids):
        rows.append(f"Temperature 0 omitted ({paired}/{len(ids)} paired groups).")
    rows += ["Noise is RMS paired reward difference divided by √2. Flags are exploratory.",
             "95% prompt bootstrap intervals. * Zero events use 3 / eligible prompts.",
             "Review flagged groups and check accuracy separately before changing the judge."]
    return "\n".join(rows)


def analyse(data: Path, label: str, zero_label: str) -> tuple[dict[str, Any], dict[str, Any]]:
    validate_labels(data, label, zero_label)
    groups = {g["gid"]: g for g in read_jsonl(data / "groups.jsonl")}
    ids, x, talk = table(data, label, "replay", 4)
    if len(ids) < 2:
        raise SystemExit("fewer than two groups have all 4 scorings: finish score first")
    pen = np.array([[e["penalty"] for e in groups[g]["episodes"]] for g in ids])
    original = np.array([[e["reward"] for e in groups[g]["episodes"]] for g in ids])
    used = {g for r in read_jsonl(data / "trained.jsonl") for g in r["gids"]}
    trained = np.array([g in used for g in ids])
    ids0, x0, _ = table(data, zero_label, "replay", 2)
    m, drawn = replay_metrics(ids, x, talk, pen, original, trained, ids0, x0,
                              cost_per_scoring(data, label), cost_per_scoring(data, zero_label))
    add_control(m, data, label)
    return m, drawn


def replay_metrics(ids, x, talk, pen, original, trained, ids0, x0, unit, zero_cost):
    """Pure computation shared by private logs and the numeric reproduction fixture."""
    boot = Bootstrap(len(ids))
    one = compare(x[..., 0], x[..., 1], pen)
    m: dict[str, Any] = {
        "groups": len(ids),
        "answers": int(x.shape[0] * x.shape[1]),
        "answers never judged": int(np.isnan(talk[..., 0]).sum()),
        "scoring 1 vs 2": {
            name: rate(boot, one[top], one[bottom]) for name, (top, bottom) in RATES.items()
        },
    }
    again = compare(x[..., 2], x[..., 3], pen)
    m["check: scoring 3 vs 4"] = {
        name: rate(boot, again[RATES[name][0]], again[RATES[name][1]])
        for name in list(RATES)[:2]
    }

    corr = boot.picks
    pearson = ratio(one["xy"].sum(), math.sqrt(one["xx"].sum() * one["yy"].sum()))
    drawn = ratio(
        one["xy"][corr].sum(1), np.sqrt(one["xx"][corr].sum(1) * one["yy"][corr].sum(1))
    )
    between, within = icc_parts(x)
    shape = (len(ids), x.shape[1], 4)
    asked = ~np.isnan(talk[..., 0]) & ~np.isnan(talk[..., 1])
    changed = (asked & (talk[..., 0] != talk[..., 1])).sum(1).astype(float)
    m["secondary"] = {
        "advantage correlation": {"value": float(pearson), "ci": boot.interval(drawn)},
        "ICC of the reward within a group": {
            "value": float(icc(between.sum(), within.sum(), *shape)),
            "ci": boot.interval(icc(between[corr].sum(1), within[corr].sum(1), *shape)),
        },
        "Spearman within a group": rate(boot, one["rho"], one["rho_n"]),
        "self_talk verdict changes": rate(boot, changed, asked.sum(1).astype(float)),
    }

    # Three ways to grade. Every comparison is between scorings that share no judge call.
    ways = {"one scoring": one}
    ways["mean of two"] = compare(x[..., :2].mean(2), x[..., 2:].mean(2), pen)
    costs = {"one scoring": unit, "mean of two": 2 * unit if unit else None}
    if ids0:
        # Paired: only the groups that both temperatures scored in full.
        common = [g for g in ids if g in ids0]
        if common == ids:
            at = [ids0.index(g) for g in ids]
            ways["temperature 0"] = compare(x0[at][..., 0], x0[at][..., 1], pen)
            costs["temperature 0"] = zero_cost
        else:
            m["note"] = f"temperature 0 left out: it covers {len(common)} of {len(ids)} groups"
    base = boot.ratio(one["flip"], one["both"])
    m["ways to grade"] = {}
    for name, c in ways.items():
        row = {
            "sign flips": rate(boot, c["flip"], c["both"]),
            "keep/drop changes": rate(boot, c["fate"], c["group"]),
            "judge $ per answer": costs[name],
        }
        if name != "one scoring" and c["both"].sum() and one["both"].sum():
            row["flips, difference from one scoring"] = {
                "value": float(
                    ratio(c["flip"].sum(), c["both"].sum())
                    - ratio(one["flip"].sum(), one["both"].sum())
                ),
                "ci": boot.interval(boot.ratio(c["flip"], c["both"]) - base),
            }
        m["ways to grade"][name] = row

    # Groups by the reward spread seen in training; the flips come from the replays alone.
    m["flips with unchanged reward"] = {
        name: {"count": int(c["unchanged_flip"].sum()), "flips": int(c["flip"].sum())}
        for name, c in ways.items() if name != "mean of two"
    }
    if trained.any():
        paired = Bootstrap(int(trained.sum()))
        passes = [compare(original[trained], x[trained, :, j], pen[trained]) for j in range(4)]
        # One row per prompt, keeping all four replays together in each draw.
        top = sum(c["flip"] for c in passes)
        bottom = sum(c["both"] for c in passes)
        m["training vs replay"] = {
            "groups": int(trained.sum()),
            "passes": [rate(paired, c["flip"], c["both"]) for c in passes],
            "pooled": rate(paired, top, bottom),
        }
    spread = original.std(axis=1, ddof=1)
    m["flips by training spread"] = {}
    if len(ids) >= 6:
        for name, part in zip(
            ("low", "middle", "high"), np.array_split(np.argsort(spread, kind="stable"), 3)
        ):
            m["flips by training spread"][name] = {
                "groups": len(part),
                "spread": [float(spread[part].min()), float(spread[part].max())],
                **rate(Bootstrap(len(part)), one["flip"][part], one["both"][part]),
            }

    pairs = []
    for i, gid in enumerate(ids):
        a, b = advantages(x[i, :, 0], pen[i]), advantages(x[i, :, 1], pen[i])
        pairs += [(gid, e, float(a[e]), float(b[e])) for e in range(len(a))]
    for metric in (m["secondary"]["advantage correlation"], m["secondary"]["ICC of the reward within a group"],
                   m["secondary"]["Spearman within a group"]):
        if metric["value"] is not None and not math.isfinite(metric["value"]):
            metric["value"] = None
    return m, {"pairs": pairs, "rewards": {g: x[i].tolist() for i, g in enumerate(ids)}}


def add_control(m, data, label):
    _, copies, _ = table(data, label, "duplicate", 8)
    if len(copies):
        differ = sum(not tied(c[0]) for c in copies)
        rows = [
            r
            for r in read_jsonl(data / f"judge_{label}.jsonl")
            if r.get("use") == "duplicate" and r["status"] == 200 and not r.get("unreadable")
        ]
        ids_seen = [r["id"] for r in rows if r.get("id")]
        thought = [r for r in rows if r["has_reasoning"]]
        outputs = {(r["gid"], r["kind"], r["output_hash"]) for r in thought}
        m["control: 8 copies of one answer"] = {
            "answers": len(copies),
            "given more than one score": differ,
            "mean score range": float(np.mean([np.ptp(c[0]) for c in copies])),
            "responses": len(rows),
            "repeated response ids": len(ids_seen) - len(set(ids_seen)),
            "responses with reasoning": len(thought),
            "repeated full outputs": len(thought) - len(outputs),
        }


# ---------------------------------------------------------------- report


def pct(r: dict[str, Any]) -> str:
    if r["value"] is None:
        return "n/a (0 cases)"
    low, high = r["ci"]
    span = f" [{low:.1%}, {high:.1%}]" if low is not None else ""
    count = f", {r['count']:.0f}/{r['of']:.0f}" if "of" in r else ""
    return f"{r['value']:.1%}{span}{count}" + (" *" if r.get("note") else "")


def number(r: dict[str, Any]) -> str:
    if r["value"] is None:
        return "n/a"
    low, high = r["ci"]
    return f"{r['value']:.2f}" + (f" [{low:.2f}, {high:.2f}]" if low is not None else "")


def markdown(m: dict[str, Any]) -> str:
    out = [
        "# Replay results",
        "",
        (f"{m['groups']} groups, {m['answers']} answers "
        f"({m['answers never judged']} cut off or empty, scored 0 without the judge). "
        "95% intervals, bootstrap over prompts."),
        "",
        "| Metric, scoring 1 vs 2 | Result |",
        "|---|---|",
        *(f"| {k} | {pct(v)} |" for k, v in m["scoring 1 vs 2"].items()),
        *(f"| {k}, scoring 3 vs 4 | {pct(v)} |" for k, v in m["check: scoring 3 vs 4"].items()),
    ]
    s = m["secondary"]
    out += [
        *(
            f"| {k} | {number(s[k])} |"
            for k in (
                "advantage correlation",
                "ICC of the reward within a group",
                "Spearman within a group",
            )
        ),
        f"| self_talk verdict changes | {pct(s['self_talk verdict changes'])} |",
        "",
        ("| Way to grade | Sign flips | Keep/drop changes | Judge $ per 1,000 answers | "
        "Flips vs one scoring |"),
        "|---|---|---|---|---|",
    ]
    for name, w in m["ways to grade"].items():
        diff = w.get("flips, difference from one scoring")
        cost = w["judge $ per answer"]
        out.append(
            f"| {name} | {pct(w['sign flips'])} | {pct(w['keep/drop changes'])} | "
            f"{f'{1000 * cost:.2f}' if cost else 'n/a'} | {pct(diff) if diff else ''} |"
        )
    if t := m.get("training vs replay"):
        out += ["", f"## Training vs replay ({t['groups']} of {m['groups']} sampled groups trained)",
                "", "Only groups recorded in optimizer steps enter this comparison. "
                "The pooled rate counts eligible answer-pass pairs. Each bootstrap draw "
                "keeps all four passes of a prompt together.", "",
                "| Original training score vs | Advantage sign flips |", "|---|---|"]
        for i, entry in enumerate(t["passes"], 1):
            out.append(f"| Replay {i} | {pct(entry)} |")
        out.append(f"| All four passes | {pct(t['pooled'])} |")
    out += ["", "## Flips with identical individual rewards (exploratory)", "",
            "The length penalty stays fixed. Other answers moved the group mean across "
            "the answer’s adjusted score.", "",
            "| Setting | Unchanged reward among flips |", "|---|---|"]
    for key, entry in m["flips with unchanged reward"].items():
        out.append(f"| {key} | {entry['count']}/{entry['flips']} |")
    if m.get("note"):
        out += ["", m["note"]]
    if m["flips by training spread"]:
        out += ["", "| Training reward spread (exploratory) | Groups | Sign flips |", "|---|---|---|"]
        for name, t in m["flips by training spread"].items():
            low, high = t["spread"]
            out.append(f"| {name} (sd {low:.3f} to {high:.3f}) | {t['groups']} | {pct(t)} |")
    if c := m.get("control: 8 copies of one answer"):
        out += ["", "| Control: one answer graded 8 times | |", "|---|---|"]
        out += [f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |" for k, v in c.items()]
    out += [
        "",
        ("Large advantage: at least 0.5 standard deviations from the mean in both scorings. "
        "\\* No events, so the upper limit is 3 / prompts. "
        "These numbers measure repeatability, not whether the judge is right."),
        "",
    ]
    return "\n".join(out)


def figure(m: dict[str, Any], drawn: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, line, blue, orange = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": ink})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), dpi=200, layout="constrained")
    a = np.array([[p[2], p[3]] for p in drawn["pairs"]])
    flip = a[:, 0] * a[:, 1] < 0
    left.axhline(0, color="#c2c2c2", lw=1, zorder=1)
    left.axvline(0, color="#c2c2c2", lw=1, zorder=1)
    for mask, color, mark, name in (
        (~flip, blue, "o", "same sign, or 0"),
        (flip, orange, "D", "sign flipped"),
    ):
        left.scatter(
            *a[mask].T, s=34, c=color, marker=mark, edgecolors="white", linewidths=0.8,
            label=f"{name} ({mask.sum()})", zorder=3,
        )  # fmt: skip
    reach = max(2.6, float(np.abs(a).max()) + 0.2)
    left.set(xlim=(-reach, reach), ylim=(-reach, reach), aspect="equal")
    left.set_xlabel("Advantage, scoring 1", color=soft)
    left.set_ylabel("Advantage, scoring 2", color=soft)
    left.set_title("The same answers, graded twice", loc="left", fontweight="bold")
    left.legend(loc="upper left", frameon=False, labelcolor=soft)

    # One row each: two ways can cost the same, so cost is a label and not an axis.
    shown = [(k, w) for k, w in m["ways to grade"].items() if w["sign flips"]["value"] is not None]
    top, names = 0.05, []
    for y, (name, w) in enumerate(shown):
        cost, r = w["judge $ per answer"], w["sign flips"]
        low, high = r["ci"]
        top = max(top, high)
        right.plot([low, high], [y, y], color=blue, lw=2, zorder=2)
        right.scatter([r["value"]], [y], s=70, c=blue, edgecolors="white", zorder=3, clip_on=False)
        right.annotate(
            f"{r['value']:.1%}", (r["value"], y), xytext=(0, 9), textcoords="offset points",
            ha="left" if r["value"] < 0.02 else "center",
        )  # fmt: skip
        names.append(name + (f"\n${1000 * cost:.2f} per 1,000 answers" if cost else ""))
    right.set_yticks(range(len(shown)), names)
    right.set_ylim(len(shown) - 0.4, -0.6)
    right.set_xlim(0, top * 1.08)
    right.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    right.grid(axis="x", color=line, lw=0.8)
    right.set_xlabel("Advantages that flip sign on a regrade, 95% interval", color=soft)
    right.set_title("Flip rate and judge cost, by way of grading", loc="left", fontweight="bold")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#c2c2c2")
        ax.tick_params(colors=soft, length=0)
        ax.set_axisbelow(True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def example(data: Path, label: str, drawn: dict[str, Any]) -> Path | None:
    """The answer whose advantage flipped hardest, with both verdicts, to read by hand."""
    flips = [p for p in drawn["pairs"] if p[2] * p[3] < 0]
    if not flips:
        return None
    gid, ep, a, b = max(flips, key=lambda p: min(abs(p[2]), abs(p[3])))
    group = next(g for g in read_jsonl(data / "groups.jsonl") if g["gid"] == gid)
    logs = [
        r
        for r in read_jsonl(data / f"judge_{label}.jsonl")
        if (r.get("use"), r.get("gid"), r.get("ep")) == ("replay", gid, ep) and "reply" in r
    ]
    out = [f"# Group {gid}, answer {ep}", "", f"Advantage {a:+.2f}, then {b:+.2f}", ""]
    for rep in (1, 2):
        out += [f"## Scoring {rep}: reward {drawn['rewards'][gid][ep][rep - 1]:.3f}", ""]
        out += [f"{r['kind']}:\n\n{r['reply']}\n" for r in logs if r["rep"] == rep]
    out += ["## Rubric", ""]
    out += [f"{i}. ({r['points']:g}) {r['criterion']}" for i, r in enumerate(group["rubric"], 1)]
    out += ["", "## Prompt", "", group["prompt"][-1]["content"], "", "## Answer", ""]
    out += [group["episodes"][ep]["reply"], ""]
    path = data / "example.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def report(data: Path, label: str, zero_label: str, out: Path) -> dict[str, Any]:
    m, drawn = analyse(data, label, zero_label)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "metrics.json", m)
    text = markdown(m)
    (out / "results.md").write_text(text, encoding="utf-8")
    figure(m, drawn, out / "figure.png")
    print(text)
    print(f"wrote results.md, metrics.json and figure.png to {out}")
    if path := example(data, label, drawn):
        print(f"a flipped answer to read by hand: {path} (raw text, not for publishing as is)")
    return m


# ---------------------------------------------------------------- command line


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    root.add_argument("--data", type=Path, required=True, help="the run's folder")
    commands = root.add_subparsers(dest="command", required=True)
    t = commands.add_parser(
        "train", allow_abbrev=False, help="run the recipe; other flags go to it unchanged"
    )
    s = commands.add_parser("score", allow_abbrev=False, help="grade saved answers again")
    for each in (t, s):
        each.add_argument("--price-in", type=float, default=0.037, help="judge $ per 1M tokens in")
        each.add_argument("--price-out", type=float, default=0.17, help="judge $ per 1M tokens out")
    s.add_argument("--label", required=True, help="names one judge setting, such as t1")
    s.add_argument("--url", required=True)
    s.add_argument("--model", default=JUDGE_MODEL)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--only", choices=("replay", "duplicate"), default="replay")
    s.add_argument("--groups", type=int, help="40, or 20 for duplicate")
    s.add_argument("--reps", type=int, help="4, or 8 for duplicate")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--limit", type=int, help="score at most this many answers now")
    s.add_argument("--concurrency", type=int, default=32)
    s.add_argument("--max-cost", type=float, default=5.0, help="$ over all replays")
    commands.add_parser("status", help="cost, timing and groups of a run")
    pre = commands.add_parser("preflight", help="check two saved pilot scorings offline")
    pre.add_argument("--label", default="t1")
    pre.add_argument("--zero-label", default="t0")
    r = commands.add_parser("report", help="tables and figure")
    r.add_argument("--label", default="t1")
    r.add_argument("--zero-label", default="t0")
    r.add_argument("--out", type=Path, default=Path("results"))
    return root


def main(argv: list[str] | None = None) -> int:
    allow_open_files()
    args, rest = parser().parse_known_args(argv)
    if rest and args.command != "train":
        parser().error(f"unrecognized arguments: {' '.join(rest)}")
    if args.command == "train":
        train(args.data, rest, args.price_in, args.price_out)
    elif args.command == "status":
        status(args.data)
    elif args.command == "preflight":
        print(pilot(args.data, args.label, args.zero_label))
    elif args.command == "score":
        return asyncio.run(score(args))
    else:
        report(args.data, args.label, args.zero_label, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
