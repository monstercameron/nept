"""Read-only use of the sibling patch-solver study. Nothing is copied or written there."""
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SIBLING = Path(os.environ.get("NEPT_PATCH_SOLVER",
                              HERE.parents[2]/"NePT-PatchSolver/research/patch_solver")).resolve()
if not (SIBLING/"runtime.py").exists():
    raise RuntimeError(f"Set NEPT_PATCH_SOLVER to research/patch_solver of the patch-solver branch, not {SIBLING}")
sys.path.insert(0, str(SIBLING))
# Optional per-room error of the controls study, branch commit 6309fb5.
CONTROLS = Path(os.environ.get("NEPT_CONTROLS", HERE.parents[2]/"NePT-Controls/research/transport_controls")).resolve()
if (CONTROLS/"doorway.py").exists():
    sys.path.append(str(CONTROLS))
RESULTS = HERE/"results"
PINNED = "62ccf2a816d1322449889dd2e2ea9bc95bfc51c2"        # research/opus-patch-solver


def commit():
    """The patch-solver commit in use, stored with every result."""
    return subprocess.run(["git", "-C", str(SIBLING), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
