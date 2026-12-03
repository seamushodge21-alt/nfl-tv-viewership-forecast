#!/usr/bin/env bash
# Rebuild the dataset, run the walk-forward backtest, then the ad-allocation study.
set -euo pipefail
cd "$(dirname "$0")"
python src/build_dataset.py
python src/forecast.py
python src/ad_allocation.py
