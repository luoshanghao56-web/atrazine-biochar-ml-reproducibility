#!/usr/bin/env python3
"""Single entry point for the archived benchmark and source validation.

The publication run uses ``--n-iter 100``: 20 initial random evaluations and
80 Bayesian-guided evaluations for every model/search.  Existing CSV outputs
act as checkpoints; use a fresh repository copy for an entirely clean run.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def execute(script: str, *arguments: str) -> None:
    path = SRC / script
    print(f"\n=== Running {script} ===", flush=True)
    subprocess.run([sys.executable, str(path), *arguments], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--n-iter", type=int, default=100,
        help="Bayesian configurations per search; use 100 for manuscript results",
    )
    args = parser.parse_args()
    if args.n_iter < 1:
        raise ValueError("--n-iter must be positive")

    execute("prepare_dataset.py")
    execute("model_validation.py", "--stage", "all", "--n-iter", str(args.n_iter))
    execute("record_level_analysis.py", "--n-iter", str(args.n_iter))
    # The complete 100-configuration publication run must reproduce the
    # prespecified training-only selection of XGBoost.  A lower-budget run is
    # an execution smoke test only, so it keeps the publication XGBoost branch
    # but reports a warning if the abbreviated search ranks another model first.
    if args.n_iter == 100:
        execute("final_xai_conformal.py", "--strict-selection")
    else:
        print(
            "\nWARNING: --n-iter below 100 is a pipeline smoke test and must "
            "not be reported as a reproduction of manuscript results.",
            flush=True,
        )
        execute("final_xai_conformal.py")
    execute("grouped_conformal_sensitivity.py", "--n-iter", str(args.n_iter))
    execute("shap_stability.py")
    execute("source_grouped_validation.py")
    execute("aggregation_sensitivity.py")
    execute("supplementary_figures.py")
    execute("export_tables.py")
    execute("create_release_manifest.py")

    print("\nComplete analysis finished.", flush=True)
    print(f"Data: {ROOT / 'data' / 'Table_S1.csv'}", flush=True)
    print(f"Outputs: {ROOT / 'outputs'}", flush=True)


if __name__ == "__main__":
    main()

