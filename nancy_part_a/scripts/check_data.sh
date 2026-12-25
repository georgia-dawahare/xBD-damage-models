#!/bin/bash
# Synthetic checks need only requirements-data.txt; loader checks need PyTorch.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-synthetic}" in
  synthetic) python -m data.tests.check_pipeline ;;
  loader) python -m data.smoke --root "${2:?Pass the prepared data folder}" ;;
  *) echo 'Use synthetic, or loader DATA_FOLDER.' >&2; exit 2 ;;
esac
