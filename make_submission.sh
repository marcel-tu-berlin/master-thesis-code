#!/usr/bin/env bash
# Build the submission ZIP from the committed state and check the unpacked copy.
# Usage: ./make_submission.sh [output folder]   (default ../Submission)
set -euo pipefail
cd "$(dirname "$0")"

if [ -n "$(git status --porcelain)" ]; then
  echo "Commit or remove local changes first; the ZIP holds the committed state." >&2
  exit 1
fi

name=master-thesis-code
out="${1:-../Submission}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
zip="$out/$name.zip"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

git archive --format=zip --prefix="$name/" -o "$work/$name.zip" HEAD
unzip -q "$work/$name.zip" -d "$work/unpacked"

# The unpacked copy must pass its own checks.
ln -s "$PWD/.venv-test" "$work/unpacked/$name/.venv-test"
"$work/unpacked/$name/tests/check.sh"

mv "$work/$name.zip" "$zip"
echo "$zip"
shasum -a 256 "$zip"
