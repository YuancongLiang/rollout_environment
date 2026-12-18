import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VERIFIER = Path(os.getenv("RLVR_VERIFIER_ROOT", ROOT.parent / "rlvr_verifier"))
SLIME = Path(os.getenv("SLIME_ROOT", ROOT.parent / "slime-0.4.0"))
sys.path[:0] = [str(SLIME), str(VERIFIER), str(VERIFIER / "tests")]
