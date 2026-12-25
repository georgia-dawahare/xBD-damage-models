#!/bin/bash
# Run once in an NYU CPU allocation, using Python 3.10 or 3.11.
set -euo pipefail
cd "$(dirname "$0")/.."
data_env=${XBD_DATA_ENV:-/scratch/$USER/venvs/xbd-data}
python_bin=${XBD_PYTHON:-python3}
# The pinned packages (numpy 1.26.4) need Python 3.10 to 3.12; the README asks for 3.10 or 3.11.
if ! "$python_bin" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)'; then
  echo "Found $("$python_bin" --version 2>&1) at $(command -v "$python_bin"). Need Python 3.10-3.12." >&2
  echo "Load a newer Python (e.g. a module or conda) and rerun, or set XBD_PYTHON=/path/to/python3.11." >&2
  exit 1
fi
"$python_bin" -m venv "$data_env"
source "$data_env/bin/activate"
python -m pip install -r requirements-data.txt
python -c "import pandas, pyarrow, PIL, shapely; print('DATA_ENV_OK')"
