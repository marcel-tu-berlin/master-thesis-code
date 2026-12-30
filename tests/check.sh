#!/bin/sh
# All checks as one command: format, lint, types, the pipeline's logic tests and
# the setup.sh harness. CPU-only and a few seconds; training and evaluation need
# a GPU and are not part of it.
set -eu
cd "$(dirname "$0")/.."

VENV=.venv-test/bin
if [ ! -x "$VENV/python" ]; then
  echo "check: $VENV/python is missing. Create it with:" >&2
  echo "  uv venv .venv-test --python 3.12.6" >&2
  echo "  uv pip install --python .venv-test/bin/python -r requirements-test.lock.txt" >&2
  exit 1
fi

"$VENV/ruff" format --check pipeline
"$VENV/ruff" check pipeline
"$VENV/mypy" pipeline
( cd pipeline && ../"$VENV/python" -m pytest tests/ -q )
bash tests/test_setup.sh
