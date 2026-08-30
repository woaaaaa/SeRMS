"""Launcher for the strict LSTM/DeepMove training pipeline.

The implementation lives in ``strict_baseline_runtime_v2.py`` so the public
training entry point and the receipt-producing runtime share one code path.
"""
from __future__ import annotations

import runpy
from pathlib import Path


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().with_name("strict_baseline_runtime_v2.py")),
        run_name="__main__",
    )
