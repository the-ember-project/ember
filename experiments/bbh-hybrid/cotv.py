"""bbh-hybrid run 2 (#82): regenerate only BASE CoT maj@10 (run 1's eval_COTV.jsonl was ~7 MB and not returned).
Same design, seed and prompts as run 1's cot phase; G1/G2/BASE PAL and COTG from run 1 are kept in run1-output/."""
import os, sys, runpy
os.environ["COTV_ONLY"] = "1"; os.environ.setdefault("JOB_MIN", "65")
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.py"); sys.argv = [p]
runpy.run_path(p, run_name="__main__")
