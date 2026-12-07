#!/usr/bin/env python
"""Reduced development experiment (A0 / A0r / A1 + A_time control) and the guarded final evaluation.

    python run_experiments.py extract-dev --wesad D:\\WESAD --exp v4        # 12 development participants only
    python run_experiments.py compare     --exp v4                          # nested LOSO, per-participant report
    python run_experiments.py freeze      --exp v4 [--arm auto|A0|A1]       # records the choice and hashes
    python run_experiments.py final       --exp v4 --wesad D:\\WESAD         # first and only read of S9/S14/S16

Results go to experiments/<exp>/ and models/real/wrist__<arm>_final; existing pilot artifacts are never overwritten.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config
from src.data.wesad_loader import WesadDataError
from src.experiments import runner
from src.experiments.protocol import FreezeError
from src.utils.logging_utils import get_logger, setup_logging

log = get_logger("run_experiments")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["extract-dev", "compare", "freeze", "final"])
    ap.add_argument("--exp", default="v4", help="experiment name (folder experiments/<exp>)")
    ap.add_argument("--wesad", help="folder with the WESAD participant folders (extract-dev, final)")
    ap.add_argument("--subjects", nargs="+", help="debug: restrict extract-dev to these DEVELOPMENT participants")
    ap.add_argument("--arm", default="auto", choices=["auto", "A0", "A1"])
    ap.add_argument("--fast", action="store_true", help="small grids / few trees (smoke tests only)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--root", default=str(config.ROOT), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    setup_logging(log_file="experiments.log")
    root = Path(a.root)
    try:
        if a.command == "extract-dev":
            if not a.wesad:
                raise SystemExit("--wesad is required")
            print("Wrote", runner.extract_dev(root, a.exp, a.wesad, a.subjects))
        elif a.command == "compare":
            res = runner.compare(root, a.exp, fast=a.fast, bootstrap=a.bootstrap)
            print("Recommended candidate for freeze:", res["recommended_candidate_for_freeze"], "| report:", root / "experiments" / a.exp / "comparison_report.md")
        elif a.command == "freeze":
            print("Wrote", runner.freeze(root, a.exp, a.arm))
        else:
            if not a.wesad:
                raise SystemExit("--wesad is required")
            res = runner.final(root, a.exp, a.wesad, fast=a.fast)
            print("Final evaluation done. Artifacts:", res["artifacts"])
    except (FreezeError, WesadDataError, FileExistsError, FileNotFoundError, ValueError, RuntimeError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
