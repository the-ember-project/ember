import json, sys
from math import comb
from rescore import run
def sign_p(a, b):
    n = a + b; k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
def acc(path):
    rows, out = run(path)
    return {o[0]: (o[1], o[1] or o[2]) for o in out}
if __name__ == "__main__":
    base = acc(sys.argv[1]); print("BASE", sys.argv[1])
    for p in sys.argv[1:]:
        a = acc(p); n = len(a)
        s = 100 * sum(v[0] for v in a.values()) / n; u = 100 * sum(v[1] for v in a.values()) / n
        line = f"  {p.split('/')[-3]+'/'+p.split('/')[-1]:45s} strict {s:6.2f} union {u:6.2f}"
        if p != sys.argv[1]:
            ds = s - 100 * sum(v[0] for v in base.values()) / n
            fx = sum(a[i][1] and not base[i][1] for i in a); br = sum(base[i][1] and not a[i][1] for i in a)
            line += f" | dStrict {ds:+.2f}  dUnion {100*(fx-br)/n:+.2f} ({fx}/{br}, p={sign_p(fx,br):.2g})"
        print(line)
