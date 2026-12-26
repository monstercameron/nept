"""Check the archived run manifests against the files kept in this repository."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = {".py", ".cu", ".cmd"}
SKIP = {".venv", "__pycache__"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omitted", action="store_true", help="list files that are not included")
    args = parser.parse_args()
    # An archived file may live in its run folder, or once at the project root
    # when later experiments left it unchanged. Match on content.
    known = {digest(p) for p in ROOT.rglob("*")
             if p.is_file() and not SKIP.intersection(p.relative_to(ROOT).parts)}
    failed = False
    for run in sorted((ROOT/"runs").iterdir()):
        if not run.is_dir():
            continue
        file = next(run/n for n in ("manifest.json", "hashes.json") if (run/n).is_file())
        data = json.loads(file.read_text(encoding="utf-8"))
        hashes = data.get("sha256", data)
        changed = [k for k, v in hashes.items() if (run/k).is_file() and digest(run/k) != v]
        omitted = [k for k, v in hashes.items() if v not in known]
        lost = [k for k in omitted if Path(k).suffix in SOURCES]
        failed |= bool(changed or lost)
        print(f"{run.name}  {len(hashes)-len(omitted)}/{len(hashes)} files present, "
              f"{len(lost)} sources missing, {len(changed)} changed")
        for name in changed:
            print("  changed", name)
        for name in omitted if args.omitted else lost:
            print("  omitted", name)
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
