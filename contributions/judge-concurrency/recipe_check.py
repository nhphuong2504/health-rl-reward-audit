"""Run the original four-step Mac reproducer against a temporary patched SDK."""
from benchmark import HERE, patched
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as folder:
    output = subprocess.check_output(
        [sys.executable, str(HERE.parents[1] / "repro/open_files.py"), "256"],
        env=patched(folder), text=True, timeout=300)
    print(output)
    if "limit 256: finished" not in output:
        raise SystemExit("patched recipe failed")
