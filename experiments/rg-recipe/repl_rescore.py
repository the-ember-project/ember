"""Exploratory (#103, after seeing results): REPL-style fallback for PAL arms. For items whose program printed nothing parseable,
re-run ALL code blocks joined; if still no stdout, print the value of the last expression statement (notebook style).
Applied identically to every PAL arm. Usage: PYTHONHASHSEED=0 python repl_rescore.py /tmp/m"""
import ast, gzip, json, os, re, subprocess, sys, tempfile
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as R
from concurrent.futures import ThreadPoolExecutor

def repl_code(text):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = "\n".join(m) if m else text
    try:
        tree = ast.parse(code)
        if tree.body and isinstance(tree.body[-1], ast.Expr) and not (isinstance(tree.body[-1].value, ast.Call)
                and getattr(tree.body[-1].value.func, "id", "") == "print"):
            tree.body[-1] = ast.Expr(ast.Call(ast.Name("print", ast.Load()), [tree.body[-1].value], []))
            code = ast.unparse(ast.fix_missing_locations(tree))
    except Exception:
        pass
    return code

def run(code, timeout=10):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code); p = f.name
    try: out = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception: out = ""
    os.unlink(p); return out[-2000:]

d = sys.argv[1]
for arm in ["sPg", "LF1", "LF2", "VER", "bPg"]:
    rows = [json.loads(l) for l in gzip.open(f"{d}/eval_{arm}.jsonl.gz")]
    rows = [r for r in rows if r["split"] == "eval"]
    todo = [r for r in rows if r["ans"][0] is None]
    with ThreadPoolExecutor(4) as ex: outs = list(ex.map(lambda r: run(repl_code(r["text"])), todo))
    for r, o in zip(todo, outs):
        a = R.parse_pal(o.splitlines()[-1] if o else "") if o else None
        it = dict(task=r["task"], i=int(r["uid"].split("/")[-1]))
        r["ok2"] = R.score("eval", 50, it, a); r["ans2"] = a
    pt = defaultdict(list)
    for r in rows: pt[r["task"]].append(r.get("ok2", r["ok"][0]) or r["ok"][0])
    mac = 100 * sum(sum(v) / len(v) for v in pt.values()) / len(pt)
    orig = defaultdict(list)
    for r in rows: orig[r["task"]].append(r["ok"][0])
    mo = 100 * sum(sum(v) / len(v) for v in orig.values()) / len(orig)
    still = sum(1 for r in todo if r["ans2"] is None)
    print(f"{arm}: macro {mo:.1f} -> {mac:.1f} (rescued {sum(1 for r in todo if r['ok2'])}/{len(todo)} unparsed; still unparsed {100*still/len(rows):.1f}%)")
    print("   per-task after:", {t: round(100 * sum(v) / len(v)) for t, v in pt.items() if sum(v) != sum(orig[t])})
