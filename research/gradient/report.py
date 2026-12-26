"""Combines exact step counts with measured per-step cost into one table."""
import json

from pathlib import Path

R = Path(__file__).resolve().parent/"results"
ORDER = "jacobi_pcg mgpcg_v01 mgpcg_v02 mgpcg_v11 mgpcg_v22 const_local const_v1 net_local net_v1 net_v1_dist".split()


def main():
    cost = json.loads((R/"gpu_cost_512x512.json").read_text())[0]
    lines = []
    for f in ("quality_512", "quality_512_16spp"):
        rows = json.loads((R/f"{f}.json").read_text())
        lines += [f"\n**{rows[0]['spp']} samples per pixel**: steps, then solve time in ms\n",
                  "| Method | Step cost | "+" | ".join(r["scene"] for r in rows)+" |", "|---|---:|"+"---:|"*len(rows)]
        for m in ORDER:
            c, cells = cost["cost"][m], []
            for r in rows:
                n = r["methods"][m]["steps_to_image"]["0.1"]
                cells.append("miss" if n is None else
                             f"{n}, {(c['setup_ratio']+n*c['step_ratio'])*cost['base_ms']:.1f}")
            lines.append(f"| {m} | {16*c['step_ratio']:.2f} | "+" | ".join(cells)+" |")
        lines.append("")
        for r in rows:
            e = r["error_pct"]
            best = min((v["best_error_pct"], m, v["best_image_step"]) for m, v in r["methods"].items())
            lines.append(f"{r['scene']}: "+", ".join(f"{k} {v:.2f}" for k, v in e.items())
                         + f", reference noise {r['reference_noise_pct']:.2f}, best early stop {best}")
    lines.append(f"\nbase {cost['base_ms']:.2f} ms, range {cost['base_range']}")
    for k, v in cost["cost"].items():
        lines.append(f"{k}: "+", ".join(f"n={n} {t['ms']:.2f} ms quartiles {t['quartiles'][0]:.2f}-{t['quartiles'][1]:.2f}"
                                         for n, t in v.items() if isinstance(t, dict)))
    text = "\n".join(lines)
    (R/"summary.txt").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
