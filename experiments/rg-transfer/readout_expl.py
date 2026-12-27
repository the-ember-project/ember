"""Exploratory (#106, after T1-T3): share of tracking 5/7 programs whose final print uses an indirect readout
(next(...), .index(...), list(d.keys/values())[...]) and accuracy split by it; BBH macro without tracking 5/7."""
import gzip, json, re, os
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu-output/out")
def last_print(t):
    ps = [l for l in t.split("\n") if "print(" in l]; return ps[-1] if ps else ""
IND = re.compile(r"next\(|\.index\(|list\(\w+\.(keys|values)\(\)\)\[")
for arm in ["BASE", "VERA", "VERB", "LFA", "LFB"]:
    r = [json.loads(l) for l in gzip.open(f"{O}/evalx_{arm}.jsonl.gz")]
    t = [x for x in r if x["task"] in ("tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_seven_objects")]
    ind = [x for x in t if IND.search(last_print(x["text"]))]; oth = [x for x in t if not IND.search(last_print(x["text"]))]
    bb = [x for x in r if x["bench"] == "bbh" and x not in t]; tasks = sorted({x["task"] for x in bb})
    mac = 100 * sum(sum(x["ok"] for x in bb if x["task"] == k) / sum(x["task"] == k for x in bb) for k in tasks) / len(tasks)
    print(f"{arm}: tracking5/7 indirect-readout share {len(ind)/len(t):.2f} acc {sum(x['ok'] for x in ind)/max(1,len(ind)):.2f}"
          f" | direct acc {sum(x['ok'] for x in oth)/max(1,len(oth)):.2f} | BBH macro w/o tracking5/7 ({len(tasks)} tasks) {mac:.1f}")
