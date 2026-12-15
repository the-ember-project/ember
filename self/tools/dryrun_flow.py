"""Dry-run a GPU job's orchestrator on CPU with subprocess.Popen mocked.

Catches orchestration bugs (bad arg lists, shadowed names, wrong arm lists) that unit tests of
individual phases miss — bbh-woltransfer run 1 died this way after the in-job smoke (#80).

Usage: python self/tools/dryrun_flow.py experiments/X/run.py [extra args...]
Default extra args: --backend hf --work /tmp/dry --out /tmp/dry_out  (hf skips the vLLM probe)
Every phase "succeeds" instantly (rc 0); prints each subprocess call. subprocess.run is also mocked.
Exit code 0 = flow completed; any traceback = orchestrator bug.
NGPU=2 env var mocks torch.cuda.device_count() (tests the 2-GPU Kaggle branch).
"""
import os, runpy, subprocess, sys

script = sys.argv[1]
extra = sys.argv[2:] or ["--backend", "hf", "--work", "/tmp/dry", "--out", "/tmp/dry_out"]
calls = []

class FakeP:
    def __init__(self, args, *a, **k):
        env = k.get("env") or {}
        calls.append(args)
        print("POPEN", " ".join(str(x) for x in args[2:])[:240], "| GPU", env.get("CUDA_VISIBLE_DEVICES"))
        self.returncode = 0
    def wait(self, timeout=None): return 0
    def poll(self): return 0
    def kill(self): pass
    def communicate(self, *a, **k): return ("", "")

class FakeR:
    returncode = 0; stdout = ""; stderr = ""

subprocess.Popen = FakeP
if os.environ.get("NGPU"):
    try:
        import torch; torch.cuda.device_count = lambda: int(os.environ["NGPU"])
    except ImportError:
        import types; t = types.ModuleType("torch"); t.cuda = types.SimpleNamespace(device_count=lambda: int(os.environ["NGPU"])); sys.modules["torch"] = t
subprocess.run = lambda *a, **k: (print("RUN", str(a[0])[:160]), FakeR())[1]
def _exit(rc): raise SystemExit(rc)
os._exit = _exit
sys.argv = [script] + extra
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
try:
    runpy.run_path(script, run_name="__main__")
    code = 0
except SystemExit as e:
    code = e.code or 0
print(f"DRYRUN exit={code} subprocess_calls={len(calls)}")
sys.exit(code)
