#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python run_full_analysis.py --n-iter 100
