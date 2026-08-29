from __future__ import annotations
import argparse, importlib.util, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
EXACT = HERE / "exact_source" / "serms_official_trainer_v1.py"

p = argparse.ArgumentParser(add_help=False)
p.add_argument("--project_root", default=str(HERE))
known, rest = p.parse_known_args()
root = Path(known.project_root).resolve()
sys.path.insert(0, str(root))

spec = importlib.util.spec_from_file_location("serms_official_trainer_v1", EXACT)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)
mod.ROOT = root
sys.argv = [str(EXACT)] + rest
mod.main()
