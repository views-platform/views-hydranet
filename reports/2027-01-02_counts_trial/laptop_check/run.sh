#!/usr/bin/env bash
# Run one script of the laptop check on four CPU cores. LAPTOP_CHECK_OUT: a folder outside the repository.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; cd "$here/../../.."
export PYTHONPATH=. OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
: "${LAPTOP_CHECK_OUT:?set it to a folder outside the repository}"
script="$1"; shift
exec taskset -c 0-3 conda run --no-capture-output -n views-hydranet-env python "$here/$script" "$@"
