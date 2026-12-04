"""Gate checks used by scripts/run_all.sh (pure Python, runs on the host).
  gates.py expert FILE            every (task, N) cell >= 0.95            -> exit 0 / 1
  gates.py data DIR MIN           successful episodes in DIR >= MIN       -> exit 0 / 1
  gates.py offline FILE           C1 >= 20 % on events (1 s and 2 s) and C2 AUROC >= 0.80, ECE <= 0.05 -> prints pass/fail
  gates.py success FILE           prints the success rate of an evaluation jsonl
  gates.py tau DIR                prints the tau whose val_sel_model_<tau>.jsonl has the highest success
  gates.py slots FILE             formation and gather success both > 0 on a val jsonl  -> exit 0 / 1
"""
import glob
import json
import sys
from collections import defaultdict


def rows(f):
    return [json.loads(l) for l in open(f) if l.strip()]


def main():
    cmd = sys.argv[1]
    if cmd == "expert":
        agg = defaultdict(list)
        for r in json.load(open(sys.argv[2])):
            agg[(r["task"], r["n"])].append(r["success"])
        bad = {k: sum(v) / len(v) for k, v in agg.items() if sum(v) / len(v) < 0.95}
        print("expert gate:", "PASS" if not bad else f"FAIL {bad}")
        sys.exit(1 if bad else 0)
    if cmd == "data":
        ok = sum(r["success"] for f in glob.glob(f"{sys.argv[2]}/episodes_*.jsonl") for r in rows(f))
        print(f"data gate: {ok} successful episodes (need {sys.argv[3]})")
        sys.exit(0 if ok >= int(sys.argv[3]) else 1)
    if cmd == "offline":
        r = json.load(open(sys.argv[2]))
        c1 = r["C1_gain_event_1s"] >= 0.2 and r["C1_gain_event_2s"] >= 0.2
        c2 = r["C2_auroc_all"] >= 0.8 and r["C2_ece_all"] <= 0.05
        print("pass" if c1 else "fail", f"C1 1s {r['C1_gain_event_1s']:.3f} 2s {r['C1_gain_event_2s']:.3f} "
              f"C2 auroc {r['C2_auroc_all']:.3f} ece {r['C2_ece_all']:.3f} ({'pass' if c2 else 'fail'})")
        return
    if cmd == "success":
        rs = rows(sys.argv[2])
        print(f"{sum(r['success'] for r in rs) / max(len(rs), 1):.4f}")
        return
    if cmd == "tau":
        best = max(glob.glob(f"{sys.argv[2]}/val_sel_model_*.jsonl"),
                   key=lambda f: sum(r["success"] for r in rows(f)) / max(len(rows(f)), 1))
        print(best.rsplit("_", 1)[1].replace(".jsonl", ""))
        return
    if cmd == "slots":
        rs = rows(sys.argv[2])
        sr = {t: sum(r["success"] for r in rs if r["task"] == t) / max(sum(r["task"] == t for r in rs), 1)
              for t in ("formation", "gather")}
        print("slots gate:", "PASS" if min(sr.values()) > 0 else "FAIL", {k: round(v, 3) for k, v in sr.items()})
        sys.exit(0 if min(sr.values()) > 0 else 1)
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
