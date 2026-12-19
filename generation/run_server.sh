#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
phase="${1:-evaluation}"
run_name="${2:-middle_alpha15}"
if [[ $# -ge 1 ]]; then shift; fi
if [[ $# -ge 1 ]]; then shift; fi
python -u run_experiments.py --phase "$phase" --run "$run_name" "$@"

