"""The real recipe, loop, verifier and scoring, against a fake Looper and a local fake judge.

Nothing here reaches the network, and none of its numbers are results.
"""

from __future__ import annotations

import json
import random
import re
import resource
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest
from looper_cookbook.verifiers.llm_judge.base import JudgeClient
from looper_sdk import FinishReason, SampleSequence, Version
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

import reward_audit as ra


def tokenizer():
    """A byte-level tokenizer with Qwen's framing tokens, so nothing is downloaded."""
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["ĊĊ"] = len(vocab)
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[("Ċ", "Ċ")]))
    raw.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"\n+"), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    raw.decoder = decoders.ByteLevel()
    raw.add_special_tokens(
        [AddedToken(t, special=True) for t in ("<|endoftext|>", "<|im_start|>", "<|im_end|>")]
    )
    raw.add_tokens(
        [
            AddedToken(t, special=False, normalized=False)
            for t in ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                      "<think>", "</think>")
        ]
    )  # fmt: skip
    return PreTrainedTokenizerFast(
        tokenizer_object=raw, eos_token="<|im_end|>", pad_token="<|endoftext|>"
    )


class Judge(ThreadingHTTPServer):
    """Marks criterion i PRESENT with a chance set by the answer's own number."""

    daemon_threads = True
    request_queue_size = 256

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.noise, self.fail_429, self.refuse, self.replay = 0.15, 0, False, None
        self.requests, self.lock, self.random = 0, threading.Lock(), random.Random(1)
        threading.Thread(target=self.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server_port}/v1"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        judge = self.server
        with judge.lock:
            judge.requests += 1
            number = judge.requests
            limited = judge.fail_429 > 0
            judge.fail_429 -= limited
            roll = [judge.random.random() for _ in range(20)]
        if judge.refuse:
            return self.answer(401, {"error": "bad key"})
        if limited:
            return self.answer(429, {"error": "slow down"}, {"retry-after": "0"})
        user = body["messages"][1]["content"]
        if "<Rubrics>" in user:
            quality = int(re.search(r"QUALITY (\d+)", user).group(1))
            count = len(re.findall(r"^\d+\. \(points", user, re.MULTILINE))
            # An answer of quality 5 is graded without noise, so the EASY prompts always tie.
            noise = judge.noise if body["temperature"] and quality < 5 else 0.0
            marks = {
                str(i + 1): "PRESENT" if (quality > i) != (roll[i] < noise) else "NOT_PRESENT"
                for i in range(count)
            }
            text = f"```json\n{json.dumps(marks)}\n```"
        else:
            text = "Verdict: FAIL" if "SELFTALK" in user else "Verdict: PASS"
        self.answer(
            200,
            {
                "id": judge.replay or f"r{number}",
                "choices": [
                    {"message": {"content": text, "reasoning_content": judge.replay or f"t{number}"}}
                ],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            },
        )

    def answer(self, status, value, headers=()):
        raw = json.dumps(value).encode()
        self.send_response(status)
        for k, v in dict(headers).items():
            self.send_header(k, v)
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class Done:
    def __init__(self, value=None):
        self.value = value

    async def result(self, **_):
        return self.value


class Looper:
    """The service, its run and its sampler, as the recipe calls them."""

    def __init__(self, tok, die_at=None):
        self.tok, self.steps, self.sent, self.random, self.die_at = tok, 0, [], random.Random(0), die_at
        self.run_id = "run-1"

    def __call__(self, **kw):
        self.project = kw["project"]
        return self

    async def build(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def create_training_client(self, *_, **__):
        return self

    async def create_sampling_client(self, **_):
        return self

    async def status(self):
        return SimpleNamespace(step=self.steps)

    async def publish_weights(self):
        return Done()

    async def forward_backward(self, data, loss):
        if self.die_at == self.steps:
            raise RuntimeError("connection lost")
        self.sent.append(data)
        return Done()

    async def optim_step(self):
        self.steps += 1
        return Done(SimpleNamespace(step=self.steps))

    async def save_state(self, name):
        return Done(SimpleNamespace(id="c", name=name))

    async def wait_checkpoint(self, *_, **__):
        return SimpleNamespace(state=SimpleNamespace(value="ready"), size_bytes=1)

    async def sample(self, prompt, params):
        asked = self.tok.decode(prompt)
        # Prompts named EASY tie, one in 12 answers is cut off, and one in 12 talks to itself.
        quality = 5 if "EASY" in asked else self.random.randrange(0, 6)
        roll = 1.0 if "EASY" in asked else self.random.random()
        note = " SELFTALK" if roll < 1 / 12 else ""
        text = f"ok</think>\n\nQUALITY {quality}{note} " + "x" * self.random.randrange(200)
        ids = [*self.tok(text)["input_ids"], self.tok.convert_tokens_to_ids("<|im_end|>")]
        cut = 1 / 12 <= roll < 2 / 12
        return Done(
            SimpleNamespace(
                sequences=(
                    SampleSequence(
                        token_ids=tuple(ids),
                        logprobs=(-0.5,) * len(ids),
                        finish_reason=FinishReason.LENGTH if cut else FinishReason.STOP,
                        version=Version(run_id="run-1", epoch=0, step=self.steps),
                    ),
                )
            )
        )


@pytest.fixture
def world(tmp_path, monkeypatch):
    judge, tok = Judge(), tokenizer()
    looper = Looper(tok)
    monkeypatch.setenv("TRAINING_JUDGE_API_KEY", "secret-judge-key")
    monkeypatch.setenv("LOOPER_PROJECT", "from-env")
    original = JudgeClient.__init__
    monkeypatch.setattr(ra.health_train, "AutoTokenizer",
                        SimpleNamespace(from_pretrained=lambda _: tok))  # fmt: skip
    monkeypatch.setattr(ra.health_train, "ServiceClient", SimpleNamespace(Config=looper))
    prompts = tmp_path / "prompts.jsonl"
    rows = [
        {
            "prompt": f"{'EASY ' if i % 6 == 0 else ''}question {i}",
            "rubric": [{"criterion": f"c{j}", "points": 3 + j} for j in range(5)]
            + [{"criterion": "bad", "points": -4}],
        }
        for i in range(60)
    ]
    prompts.write_text("\n".join(map(json.dumps, rows)))
    data = tmp_path / "data"

    def train(*extra):
        return ra.main(
            ["--data", str(data), "train", "--training-judge-url", judge.url,
             "--eval-conversations", "0", "--prompts", "60", "--steps", "4", "--batch-size", "8",
             "--max-turn-tokens", "400", "--max-episode-tokens", "1000", "--penalty-buffer", "250",
             "--data", str(prompts), *extra]
        )  # fmt: skip

    def score(label, *extra):
        return ra.main(["--data", str(data), "score", "--label", label, "--url", judge.url, *extra])

    yield SimpleNamespace(judge=judge, looper=looper, data=data, train=train, score=score,
                          tmp=tmp_path)  # fmt: skip
    JudgeClient.__init__ = original
    if hasattr(JudgeClient, "_audit_original"):
        del JudgeClient._audit_original
    judge.shutdown()


def test_the_whole_path(world, capsys):
    world.judge.fail_429 = 3
    loop = ra.train_rl_async.rollout
    assert world.train() == 0
    assert ra.train_rl_async.rollout is loop
    assert world.looper.project == "from-env"

    groups = {g["gid"]: g for g in ra.read_jsonl(world.data / "groups.jsonl")}
    trained = ra.read_jsonl(world.data / "trained.jsonl")
    assert [len(r["gids"]) for r in trained] == [8] * 4
    assert len(groups) > 32, "groups that never trained are saved too"
    ties = {k for k, g in groups.items() if ra.tied([e["reward"] for e in g["episodes"]])}
    assert ties - {k for r in trained for k in r["gids"]}, "dropped tied groups are among them"
    # What was saved is what the trainer was sent: reward plus penalty, unless the group tied.
    for row, call in zip(trained, world.looper.sent, strict=True):
        saved = []
        for gid in row["gids"]:
            eps = groups[gid]["episodes"]
            flat = ra.tied([e["reward"] for e in eps])
            saved += [e["reward"] + (0 if flat else e["penalty"]) for e in eps]
        assert saved == pytest.approx([d.reward for d in call])
    assert any(e["penalty"] < 0 for g in groups.values() for e in g["episodes"])
    assert any(not e["judged"] for g in groups.values() for e in g["episodes"])
    log = ra.read_jsonl(world.data / "judge_train.jsonl")
    assert sum(r["status"] == 429 for r in log) == 3
    assert {r["kind"] for r in log} == {"self_talk", "rubric"}
    assert next(r["cost"] for r in log if r.get("cost")) == pytest.approx(0.000122)

    # A second run must not mix into the first.
    with pytest.raises(SystemExit, match="already holds a run"):
        world.train()

    # A run cut short, then the same command again, scores each answer once.
    assert world.score("t1", "--groups", "20", "--limit", "7") == 0
    assert world.score("t1", "--groups", "20") == 0
    rows = ra.read_jsonl(world.data / "scores_t1.jsonl")
    assert len(rows) == len({(r["gid"], r["ep"], r["rep"]) for r in rows}) == 20 * 8 * 4
    before = world.judge.requests
    assert world.score("t1", "--groups", "20") == 0
    assert world.judge.requests == before
    # Cut-off answers cost nothing and score 0.
    for r in rows:
        if not groups[r["gid"]]["episodes"][r["ep"]]["judged"]:
            assert r["reward"] == 0 and r["metrics"] == {}
    assert world.score("t1", "--only", "duplicate", "--groups", "10", "--reps", "8") == 0
    assert world.score("t0", "--temperature", "0", "--reps", "2", "--groups", "20") == 0
    with pytest.raises(SystemExit, match="was scored with"):
        world.score("t1", "--temperature", "0", "--groups", "20")

    m = ra.report(world.data, "t1", "t0", world.tmp / "results")
    assert m["groups"] == 20
    assert m["scoring 1 vs 2"]["advantage sign flips"]["value"] > 0
    # The fake judge is exact at temperature 0.
    zero = m["ways to grade"]["temperature 0"]
    assert zero["sign flips"]["value"] == 0 and zero["sign flips"]["ci"][1] > 0
    assert m["ways to grade"]["mean of two"]["judge $ per answer"] == pytest.approx(
        2 * m["ways to grade"]["one scoring"]["judge $ per answer"]
    )
    control = m["control: 8 copies of one answer"]
    assert control["given more than one score"] > 0
    assert control["repeated response ids"] == control["repeated full outputs"] == 0
    assert (world.tmp / "results" / "figure.png").stat().st_size > 10_000
    assert (world.data / "example.md").exists()
    # No key reaches the disk.
    for path in world.tmp.rglob("*"):
        if path.is_file():
            assert b"secret-judge-key" not in path.read_bytes()


def test_a_run_that_dies_keeps_its_groups(world):
    world.looper.die_at = 2
    with pytest.raises(RuntimeError, match="connection lost"):
        world.train()
    assert len(ra.read_jsonl(world.data / "groups.jsonl")) >= 16
    assert len(ra.read_jsonl(world.data / "trained.jsonl")) == 2
    (ended,) = ra.read_jsonl(world.data / "ended.jsonl")
    assert "connection lost" in ended["outcome"]


def test_the_budget_stops_the_replay_and_a_bad_key_stops_it_at_once(world):
    world.train()
    assert world.score("t1", "--groups", "20", "--max-cost", "0.02") == 1
    spent = sum(r.get("cost") or 0 for r in ra.read_jsonl(world.data / "judge_t1.jsonl"))
    assert 0.01 < spent <= 0.021
    # The limit is over all labels, so a new one starts with nothing left.
    before = world.judge.requests
    assert world.score("t0", "--temperature", "0", "--groups", "20", "--max-cost", "0.02") == 1
    assert world.judge.requests - before <= 2
    world.judge.refuse = True
    before = world.judge.requests
    assert world.score("t1", "--groups", "20", "--concurrency", "4") == 1
    assert world.judge.requests - before <= 8


def test_a_stored_response_is_noticed(world):
    world.train()
    world.score("t1", "--groups", "4")
    world.judge.replay = "same"
    world.score("t1", "--only", "duplicate", "--groups", "3")
    m, _ = ra.analyse(world.data, "t1", "t0")
    control = m["control: 8 copies of one answer"]
    assert control["repeated response ids"] == control["responses"] - 1
    assert control["repeated full outputs"] > 0


def test_advantages_follow_the_trainers_formula():
    none = np.zeros(4)
    a = ra.advantages(np.array([1.0, 0, 0, 0]), none)
    assert a == pytest.approx([1.5, -0.5, -0.5, -0.5])
    # A tied group gets no length penalty, so it stays at zero.
    assert not ra.advantages(np.full(4, 0.5), np.array([0, 0, 0, -0.5])).any()
    # An answer exactly at the mean has no sign to flip.
    assert ra.advantages(np.array([0.1, 0.2, 0.3]), np.zeros(3))[1] == 0


def test_a_comparison_counts_what_the_plan_defines():
    first = np.array([[1.0, 0, 0, 0], [0.5] * 4, [0.5] * 4])
    second = np.array([[0.0, 1, 0, 0], [0.5] * 4, [1.0, 0, 0, 0]])
    n = ra.compare(first, second, np.zeros((3, 4)))
    assert n["flip"].tolist() == [2, 0, 0]
    assert n["both"].tolist() == [4, 0, 0]
    assert n["fate"].tolist() == [0, 0, 1]
    assert n["tied_both"].tolist() == [0, 1, 0]
    assert n["one_zero"].tolist() == [0, 0, 4]
    assert (n["big"].tolist(), n["big_flip"].tolist()) == ([4, 0, 0], [2, 0, 0])


def test_icc_recovers_a_known_value():
    rng = np.random.default_rng(0)
    truth = rng.normal(0, 1, (2000, 8, 1)) + rng.normal(0, 5, (2000, 1, 1))
    x = truth + rng.normal(0, 1, (2000, 8, 4))
    between, within = ra.icc_parts(x)
    assert ra.icc(between.sum(), within.sum(), 2000, 8, 4) == pytest.approx(0.5, abs=0.02)


def test_no_events_do_not_get_a_zero_width_interval():
    r = ra.rate(ra.Bootstrap(30), np.zeros(30), np.full(30, 8.0))
    assert r["ci"] == [0.0, pytest.approx(0.1)]


def test_a_torn_last_line_does_not_spoil_the_next(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n{"a": 2')
    ra.append(path, {"a": 3})
    assert ra.read_jsonl(path) == [{"a": 1}, {"a": 3}]


def test_the_open_file_limit_is_raised():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))
        ra.allow_open_files(1024)
        assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] == 1024
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
