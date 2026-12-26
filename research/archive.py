"""Freeze a named run and its sources before reusing the working results folder."""
import argparse
import csv
import hashlib
import json
import platform
import shutil
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy
import PIL
import torch


def summarize(path):
    groups = defaultdict(list)
    with (path/"metrics.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            key = (row["rays"], row["method"], row["step"])
            groups[key].append((float(row["relative_error"]), float(row["relative_residual"])))
    with (path/"summary.csv").open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["rays", "method", "step", "n", "mean_error", "median_error",
                    "max_error", "mean_residual"])
        for key, values in groups.items():
            e, r = zip(*values)
            w.writerow([*key, len(e), statistics.mean(e), statistics.median(e),
                        max(e), statistics.mean(r)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("folders", nargs="+", type=Path)
    args = p.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        p.error("Use a single directory name")
    for f in args.folders:
        if not (f/"metrics.csv").is_file() or not (f/"run.json").is_file():
            p.error(f"{f} lacks metrics.csv or run.json")
    dest = Path("runs")/args.name
    dest.mkdir(parents=True, exist_ok=False)
    for script in Path(".").glob("*.py"):
        shutil.copy2(script, dest/script.name)
    for f in args.folders:
        target = dest/f.name
        target.mkdir()
        for file in f.iterdir():
            if file.is_file() and file.suffix in {".pt", ".csv", ".json", ".png"}:
                shutil.copy2(file, target/file.name)
        summarize(target)
    hashes = {f.relative_to(dest).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in sorted(dest.rglob("*")) if f.is_file()}
    manifest = dict(archived=datetime.now().astimezone().isoformat(), os=platform.platform(),
                    python=platform.python_version(), torch=torch.__version__,
                    numpy=numpy.__version__, pillow=PIL.__version__, sha256=hashes)
    (dest/"manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Archived {len(hashes)} files in {dest}")


if __name__ == "__main__":
    main()
