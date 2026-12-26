"""Runs the unmodified Health RL recipe under a limit on open files.

    python repro/open_files.py 256     OSError: [Errno 24] Too many open files
    python repro/open_files.py 4096    finishes

No keys and no network: Looper is faked, and so is the judge, which runs in a process of its
own so that its sockets don't count against the recipe's limit.
"""

import asyncio
import json
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import test_reward_audit as fakes  # noqa: E402


def limit(files: int) -> None:
    resource.setrlimit(resource.RLIMIT_NOFILE, (files, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))


def judge(delay: float = 2.0) -> None:
    limit(8192)
    answer = fakes.Handler.do_POST

    def slow(self) -> None:
        time.sleep(delay)
        answer(self)

    fakes.Handler.do_POST = slow
    print(fakes.Judge().url, flush=True)
    threading.Event().wait()


def recipe(files: int, url: str) -> str:
    from looper_cookbook.recipes.health_rl import train

    limit(files)
    os.environ["TRAINING_JUDGE_API_KEY"] = "fake"
    tok = fakes.tokenizer()
    train.AutoTokenizer = SimpleNamespace(from_pretrained=lambda _: tok)
    train.ServiceClient = SimpleNamespace(Config=fakes.Looper(tok))
    rubric = [{"criterion": f"c{j}", "points": 3 + j} for j in range(5)]
    with tempfile.TemporaryDirectory() as folder:
        prompts = Path(folder) / "prompts.jsonl"
        prompts.write_text(
            "\n".join(json.dumps({"prompt": f"question {i}", "rubric": rubric}) for i in range(60))
        )
        flags = (
            f"--training-judge-url {url} --eval-conversations 0 --prompts 60 --steps 4 "
            "--batch-size 8 --max-turn-tokens 400 --max-episode-tokens 1000 --penalty-buffer 250"
        )
        try:
            asyncio.run(train.main(train.parse([*flags.split(), "--data", str(prompts)])))
        except OSError as error:
            return f"{type(error).__name__}: {error}"
    return "finished"


if __name__ == "__main__":
    if sys.argv[1] == "judge":
        judge()
    server = subprocess.Popen([sys.executable, __file__, "judge"], stdout=subprocess.PIPE, text=True)
    try:
        outcome = recipe(int(sys.argv[1]), server.stdout.readline().strip())
    finally:
        server.kill()
    print(f"\nlimit {sys.argv[1]}: {outcome}")
