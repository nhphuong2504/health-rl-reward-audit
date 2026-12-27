"""Compare two SDK copies against the same loopback judge. No provider calls."""
import asyncio
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
N = 320
DELAY = 1.5


def patched(folder):
    sdk = Path(importlib.util.find_spec("looper_cookbook").origin).parent
    shutil.copytree(sdk, Path(folder) / sdk.name, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run(["patch", "-s", "-p1", "-i", str(HERE / "proposed.patch")],
                   cwd=folder, check=True)
    return dict(os.environ, PYTHONPATH=str(folder))


async def serve():
    async def handle(reader, writer):
        try:
            while True:
                headers = await reader.readuntil(b"\r\n\r\n")
                length = next(line.split(b":")[1] for line in headers.lower().splitlines()
                              if line.startswith(b"content-length:"))
                payload = json.loads(await reader.readexactly(int(length)))
                await asyncio.sleep(DELAY)
                body = json.dumps({"choices": [{"message": payload["messages"][0]}]}).encode()
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                             + str(len(body)).encode() + b"\r\n\r\n" + body)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0, backlog=512)
    print(server.sockets[0].getsockname()[1], flush=True)
    await server.serve_forever()


async def burst(port, cap, files):
    import httpx
    from looper_cookbook.verifiers.llm_judge import base

    resource.setrlimit(resource.RLIMIT_NOFILE, (files, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
    config = base.JudgeClient.Config(model="fake", api_key_env=None, max_attempts=1,
                                     base_url=f"http://127.0.0.1:{port}/v1")
    active = peak = 0
    send = httpx.AsyncClient.send

    async def measured(*args, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        try:
            return await send(*args, **kwargs)
        finally:
            active -= 1

    httpx.AsyncClient.send = measured
    start = time.monotonic()

    async def one(i):
        value = await base.JudgeClient(config).ask(
            [{"role": "user", "content": str(i)}], str)
        assert value == str(i)
        return time.monotonic() - start

    async with base.judge_pool(cap) if cap else contextlib.nullcontext():
        results = await asyncio.gather(*(one(i) for i in range(N)), return_exceptions=True)
    elapsed = time.monotonic() - start
    errors = [v for v in results if isinstance(v, BaseException)]
    times = [v for v in results if isinstance(v, float)]
    print(json.dumps(dict(limit=files, cap=cap, completed=len(times), peak_sends=peak,
                          seconds=round(elapsed, 2), successes_per_s=round(len(times)/elapsed, 2),
                          p95_s=round(statistics.quantiles(times, n=100)[94], 2) if not errors else None,
                          errors=len(errors), first_error=str(errors[0]) if errors else None)))


def run():
    with tempfile.TemporaryDirectory() as folder:
        env = patched(folder)
        server = subprocess.Popen([sys.executable, __file__, "server"], stdout=subprocess.PIPE, text=True)
        try:
            port = server.stdout.readline().strip()
            rows = []
            for files in (256, 4096):
                for cap in (0, 32, 128):
                    raw = subprocess.check_output(
                        [sys.executable, __file__, port, str(cap), str(files)],
                        env=env if cap else None, timeout=120, text=True)
                    rows.append(json.loads(raw))
            print(json.dumps(dict(requests=N, delay_s=DELAY, runs=rows), indent=2))
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    elif sys.argv[1] == "server":
        asyncio.run(serve())
    else:
        asyncio.run(burst(*map(int, sys.argv[1:])))
