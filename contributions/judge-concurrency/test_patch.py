"""Exercise a patched SDK in a fresh interpreter with a mock HTTP transport."""
import asyncio
import subprocess
import sys
from pathlib import Path

from benchmark import patched


def test_pool(tmp_path):
    subprocess.run([sys.executable, str(Path(__file__).resolve())], env=patched(tmp_path),
                   check=True, timeout=60)


async def exercise():
    import httpx
    from looper_cookbook.verifiers.llm_judge import base

    cfg = base.JudgeClient.Config(model="mock", api_key_env=None, max_attempts=2)
    active = peak = attempts = 0
    entered = asyncio.Event()

    async def handle(request):
        nonlocal active, peak, attempts
        attempts += 1
        active += 1
        peak = max(active, peak)
        try:
            if attempts == 1:
                entered.set()
                await asyncio.Event().wait()
            if attempts == 2:
                return httpx.Response(429, headers={"retry-after": "0"})
            await asyncio.sleep(.01)
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
        finally:
            active -= 1

    async def ask():
        client = base.JudgeClient(cfg, transport=httpx.MockTransport(handle))
        return await client.ask([{"role": "user", "content": "test"}], str)

    async with base.judge_pool(2):
        shared = base._pool.get()[1]
        first = asyncio.create_task(ask())
        await entered.wait()
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        assert first.cancelled()
        assert await asyncio.gather(*(ask() for _ in range(8))) == ["ok"] * 8
    assert active == 0 and peak == 2 and attempts == 10
    assert shared.is_closed and base._pool.get() is None


if __name__ == "__main__":
    asyncio.run(exercise())
