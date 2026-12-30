#!/usr/bin/env bash
# Build the submission ZIP and check an unpacked copy of it. The code comes from
# the committed state of this repository, the scripts behind the numbers of the
# thesis (thesis/data) from the committed master of the thesis repository.
# Usage: ./make_submission.sh [output folder]   (default ../Submission)
#   THESIS_REPO=<folder> names another clone of the thesis repository.
set -euo pipefail
cd "$(dirname "$0")"

thesis="${THESIS_REPO:-$HOME/Library/Mobile Documents/iCloud~md~obsidian/Documents/master-thesis}"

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

git archive --prefix="$name/" HEAD | tar -x -C "$work"
git -C "$thesis" archive --prefix="$name/" master thesis/data | tar -x -C "$work"
# Zip before the checks, which leave caches behind.
( cd "$work" && find "$name" -type f | LC_ALL=C sort | zip -q -X -@ "$name.zip" )

mkdir "$work/unpacked"
unzip -q "$work/$name.zip" -d "$work/unpacked"
copy="$work/unpacked/$name"
ln -s "$PWD/.venv-test" "$copy/.venv-test"
"$copy/tests/check.sh"
# The two analysis scripts that need no run data must reproduce their output.
data=thesis/data
"$copy/.venv-test/bin/python" "$copy/$data/seed3_predictions.py" \
  | cmp - "$work/$name/$data/seed3_predictions.json"
"$copy/.venv-test/bin/python" "$copy/$data/seed3_outcome.py" > /dev/null
cmp "$copy/$data/seed3_outcome.json" "$work/$name/$data/seed3_outcome.json"

mv "$work/$name.zip" "$zip"
echo "code   $(git rev-parse --short HEAD)"
echo "thesis $(git -C "$thesis" rev-parse --short master)"
shasum -a 256 "$zip"
