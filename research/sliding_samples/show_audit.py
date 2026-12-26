"""Summary of results/audit.json. Run from this folder after run.py audit."""
import json, itertools, numpy as np
rows = json.load(open("results/audit.json"))["rows"]
print(len(rows), "frames x methods")
def med(v): v=[x for x in v if x is not None]; return float(np.median(v)) if v else float("nan")
for m in dict.fromkeys(r["method"] for r in rows):
    for label, keep in (("all", lambda r: True), ("hard", lambda r: not r["soft"]), ("soft", lambda r: r["soft"]), ("frame 12", lambda r: r["frame"]==12), ("frame 29", lambda r: r["frame"]==29)):
        q=[r for r in rows if r["method"]==m and keep(r)]
        s=" ".join(f"{k} {med([r[k+'_rank'] for r in q]):+.2f}" for k in ("energy","energy_now","force","left"))
        reg=[r["regret"] for r in q]
        neg=np.mean([r["energy_rank"]<0 for r in q if r["energy_rank"] is not None])
        print(f"{m:17s} {label:9s} n={len(q)} {s} | energy rank<0 {neg:.0%} | best step {med([r['best_step'] for r in q])} | regret median {med(reg):.1%} mean {np.mean(reg):.1%} >=10%: {np.mean(np.array(reg)>=.1):.0%}")
    steps=[s["step"] for s in rows[[r["method"] for r in rows].index(m)]["steps"]]
    q=[r for r in rows if r["method"]==m]
    for key in ("rel_l1","energy","energy_now","force","left"):
        a=np.array([[s[key] for s in r["steps"]] for r in q])
        print("   ", key, {k: round(float(v), 4) for k,v in zip(steps, a.mean(0)*(100 if key=="rel_l1" else 1))})
