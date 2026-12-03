"""Single-pass 'intended answer' extractor (L2), designed from BASE errors on m3-dual test (#59, exploratory):
'####' > last \\boxed{} > the value after the last '=' if it also appears in the final line >
first $-number in the final line > last number in the final line."""
import re, json, sys
from rescore import gold, f, NUM
from union import sign_p
def l2(t):
    m = re.findall(r"####\s*\$?(" + NUM + ")", t)
    if m: return f(m[-1])
    b = re.findall(r"\\boxed\{\s*\\?\$?(" + NUM + ")", t)
    if b: return f(b[-1])
    lines = [l for l in t.strip().split("\n") if re.search(r"\d", l)]
    if not lines: return None
    last = lines[-1]
    lastnums = [f(x) for x in re.findall(NUM, re.sub(r"[\\$]", " ", last))]
    eq = re.findall(r"=\s*\\?\$?\s*(" + NUM + ")", t)
    if eq:
        v = f(eq[-1])
        if v is not None and v in lastnums: return v
    d = re.findall(r"\$\s*(" + NUM + ")", last)
    if d: return f(d[0])
    return lastnums[-1] if lastnums else None
def ok(v, g):
    try: return v is not None and abs(v - g) < 1e-6
    except Exception: return False
def score(path):
    return {r["idx"]: (r["correct"], ok(l2(r["tail"]), gold[r["idx"]])) for r in map(json.loads, open(path))}
if __name__ == "__main__":
    base = score(sys.argv[1])
    for p in sys.argv[1:]:
        a = score(p); n = len(a)
        s = 100*sum(v[0] for v in a.values())/n; l = 100*sum(v[1] for v in a.values())/n
        fx = sum(a[i][1] and not base[i][1] for i in a); br = sum(base[i][1] and not a[i][1] for i in a)
        print(f"  {p.split('/')[-3]+'/'+p.split('/')[-1]:45s} strict {s:6.2f} L2 {l:6.2f}  L2-only {sum(v[1] and not v[0] for v in a.values()):3d} S-only {sum(v[0] and not v[1] for v in a.values()):3d}"
              + ("" if p == sys.argv[1] else f" | dL2 {100*(fx-br)/n:+.2f} ({fx}/{br}, p={sign_p(fx,br):.2g})"))
