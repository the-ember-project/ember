# Exploratory: tracking BASE/trained greedy programs split by strategy: DELEGATE (any tuple swap `A, B = B, A`, incl. subscripts
# or a swap helper) vs MANUAL (model writes the post-swap values itself). Accuracy per class, per split.
import json, re
SW = re.compile(r"^\s*(.+?)\s*,\s*(.+?)\s*=\s*\2\s*,\s*\1\s*(#.*)?$", re.M)
def deleg(t): return bool(SW.search(t))
for arm in ["BASE", "S1", "S2"]:
    R = [json.loads(l) for l in open(f"../bbh-paltrain/gpu-output/eval_{arm}.jsonl")]
    for s in ["train", "held"]:
        X = [r for r in R if r["split"] == s]
        f = lambda Z: (len(Z), round(100 * sum(r["pal"] == r["gold"] for r in Z) / max(1, len(Z)), 1))
        print(arm, s, "DELEGATE (n, acc)", f([r for r in X if deleg(r["text"])]), "MANUAL", f([r for r in X if not deleg(r["text"])]))
