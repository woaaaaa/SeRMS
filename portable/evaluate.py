from __future__ import annotations
import argparse, importlib.util, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
TRAINER = HERE / "exact_source" / "serms_official_trainer_v1.py"
EVALUATOR = HERE / "exact_source" / "evaluate_serms_four_module_checkpoint_v1.py"

p = argparse.ArgumentParser(add_help=False)
p.add_argument("--project_root", default=str(HERE))
known, rest = p.parse_known_args()
root = Path(known.project_root).resolve()
sys.path.insert(0, str(root))
sys.path.insert(0, str(TRAINER.parent))

# Import exact trainer under the name expected by the exact evaluator and patch
# only its filesystem root. Model/protocol/loss code remains byte-identical.
ts = importlib.util.spec_from_file_location("serms_official_trainer_v1", TRAINER)
tm = importlib.util.module_from_spec(ts)
assert ts.loader is not None
ts.loader.exec_module(tm)
tm.ROOT = root
sys.modules["serms_official_trainer_v1"] = tm

es = importlib.util.spec_from_file_location("serms_exact_evaluator", EVALUATOR)
ev = importlib.util.module_from_spec(es)
assert es.loader is not None
es.loader.exec_module(ev)
ev.ROOT = root
sys.argv = [str(EVALUATOR)] + rest
ev.main()
