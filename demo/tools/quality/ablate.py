"""Compare four filtering networks with fixed rules on identical sparse paths."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
base = root / ".research/range-quality"
paths = ("walk", "near", "rack", "slider")
modes = ("fixed", "learned", "light", "room", "shadow", "resolve", "analytic")
renderer = "src/range/renderer.js"


def run(*args, **extra):
    subprocess.run(args, cwd=root, env={**os.environ, **extra}, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--visits", type=int, default=192)
    args = parser.parse_args()
    if not args.tag.replace("-", "").isalnum() or args.width % 64 or args.width < 64 or args.visits < 32:
        parser.error("Expected a fresh tag, width divisible by 64 and at least 32 visits")
    tag = args.tag
    folder = base / tag
    folder.mkdir(parents=True, exist_ok=False)
    os.environ.update(NEPT_CONTROL="learned", FIELD_PREFIX=tag, TRANSPORT_STRIDE="4",
                      TRANSPORT_REPEATS=str(args.visits), RANGE_CLOTH="0")
    for key in ("STATIC_CLIPS", "LEGACY_REFLECTIONS", "DISABLE_RESOLVE", "RESOLVE_NET", "REFLECTION_NET"):
        os.environ.pop(key, None)
    for path in paths:
        run("node", "tools/quality/transport-probe.mjs", f"{tag}-{path}-truth",
            renderer, "dense-motion", "96", path, "89371")
    os.environ["TRANSPORT_CLIPS"] = "1"

    def capture(label, factor, rays, control):
        run("node", "tools/quality/capture.mjs", tag+"-"+label, ",".join(paths),
            str(args.width), "25", str(factor), str(rays), renderer, NEPT_CONTROL="fixed" if control=="analytic" else control,
            DISABLE_RESOLVE="1" if control=="analytic" else "0")

    capture("reference", 2, 4, "learned")
    report = dict(width=args.width, height=args.width*9//16, visits=args.visits,
                  samples=[min(i, 96) for i in range(1, 98, 4)], paths=paths,
                  reference=dict(scale=2, grid=4, salt=89371), controls={})
    for mode in modes:
        capture(mode, 1, 0, mode)
        run(sys.executable, "tools/quality/score.py", tag+"-"+mode, tag+"-reference")
        report["controls"][mode] = json.loads((base / (tag+"-"+mode) / "metrics.json").read_text())
        (folder / "quality.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
