"""Print the dev tuning results of the chosen settings. Reads saved files only."""
import json
import numpy as np
from adaptive import TUNED

data, chosen = json.loads(TUNED.read_text(encoding="utf-8")), {}
print("| Method | All | Hard, moving | Penumbra | Near edge | Swept | Flicker | Method ms | Query calls |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for mode, entry in data["methods"].items():
    rows = json.loads((TUNED.parent/f"results/tune-{mode}.json").read_text(encoding="utf-8"))["rows"]
    mine = chosen[mode] = [r for r in rows if r["setting"] == int(np.argmin(entry["dev_all"]))]

    def mean(key, keep=lambda r: True):
        return np.mean([r[key] for r in mine if r[key] is not None and keep(r)])

    print(f"| {mode} | {100*mean('rel_l1'):.3f} | {100*mean('rel_l1', lambda r: not r['soft'] and r['motion'] != 'still'):.3f}"
          f" | {100*mean('rel_l1', lambda r: r['soft']):.3f} | {100*mean('edge_l1'):.3f} | {100*mean('swept_l1'):.3f}"
          f" | {100*mean('flicker'):.3f} | {mean('method_ms'):.0f} | {mean('query_calls'):.1f} |")
    print("   all 12:", " ".join(f"{100*e:.3f}" for e in entry["dev_all"]),
          "; most queries", max(r["max_queries"] for r in rows), "; most vertices", max(r["vertices"] for r in rows))
print("\n| Scene | Edge |", " | ".join(chosen), "|")
for group in zip(*chosen.values()):
    r = group[0]
    print(f"| {r['motion']} | {'soft' if r['soft'] else 'hard'} |", " | ".join(f"{100*q['rel_l1']:.3f}" for q in group), "|")
