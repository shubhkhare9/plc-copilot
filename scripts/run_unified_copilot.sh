#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
if [ -x .venv/bin/python ]; then
  exec .venv/bin/python app/plc_unified_app.py
fi
exec python3 app/plc_unified_app.py
