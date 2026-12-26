"""Print the equal-error table of results/solve.json."""
import json
from pathlib import Path

d = json.loads((Path(__file__).parent/"results"/"solve.json").read_text())
print(d["settings"])
for r in d["references"]:
    print({k: v for k, v in r.items() if k != "steps"})
print("invalid rows:", [(r["scene"], r["method"], r["start"], r["steps"]) for r in d["rows"] if r["invalid"]])
for metric in ("worst_field", "worst_scattered"):
    print(f"\n{metric}: ms (steps) at 5% | 1%, or the best error reached")
    for scene in dict.fromkeys(e["scene"] for e in d["equal_error"]):
        for start in dict.fromkeys(e["start"] for e in d["equal_error"]):
            cells = []
            for m in dict.fromkeys(e["method"] for e in d["equal_error"]):
                pair = [e for e in d["equal_error"]
                        if (e["metric"], e["scene"], e["method"], e["start"]) == (metric, scene, m, start)]
                cells.append(m+" "+" | ".join(f"{e['ms']:.2f} ({e['steps']})" if e["ms"] else f"FAIL {e['best']}"
                                              for e in pair))
            print(f"{scene:11}{start:8}", " ; ".join(f"{c:36}" for c in cells))
