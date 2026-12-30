#! /usr/bin/env bash

set -e

# Everything below is relative to this folder, whatever the caller's cwd was. A
# cwd-relative `rm -rf .venv` could delete another project's venv.
cd "$(dirname "$0")"

# `deactivate` is a function of the *parent* shell and does not exist in this
# one. Dropping VIRTUAL_ENV is all the activate below needs.
unset VIRTUAL_ENV

if [ -d .venv ]; then
    rm -rf .venv
fi

# Pin the interpreter, not just the series: the lock was frozen against 3.12.3
# and `--python 3.12` floats to whatever 3.12.x the machine offers.
uv venv .venv --python 3.12.3
source .venv/bin/activate
# Every version comes from the lockfile, the environment of the study runs. A
# library change (trl's importance-sampling default, transformers' tool-call
# rendering) would be a silent change to what a run measures.
# --torch-backend=cu130 matches the +cu130 wheels the lock pins; `auto` picks a
# variant per machine and can disagree with them.
uv pip install -r requirements.lock.txt --torch-backend=cu130

# Move a pinned clone onto its commit, refusing anything that would lose work.
# Untracked files are left alone. Modified tracked files stop the script, because a
# checkout would silently revert them.
pin_clone() {
  local dir="$1" url="$2" commit="$3" before after
  if [ ! -d "$dir" ]; then
    git clone "$url" "$dir"
  fi
  # Only fetch when the pin is not already in the clone: an unconditional fetch
  # makes a re-run on an offline machine die here, after .venv has been deleted.
  git -C "$dir" cat-file -e "${commit}^{commit}" 2>/dev/null || \
    git -C "$dir" fetch --quiet origin
  if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]; then
    echo "$dir has uncommitted changes; commit or stash them before setup moves it to $commit" >&2
    exit 1
  fi
  before="$(git -C "$dir" rev-parse HEAD)"
  git -C "$dir" checkout --quiet "$commit"
  after="$(git -C "$dir" rev-parse HEAD)"
  if [ "$after" != "$commit" ]; then
    echo "$dir is at $after, not the pin $commit" >&2
    exit 1
  fi
  [ "$before" = "$after" ] || echo "$dir moved $before -> $after"
}

# The OpenEnv env servers are not on PyPI - they live in the OpenEnv repo and run
# as local HTTP servers. Training launches one as a subprocess, so clone the repo.
# Its path is read from training.env_server.repo_path in the config (default
# /workspace/OpenEnv/envs). The clone carries the env servers and their wire
# contract, so its commit is pinned like a wheel, and a launch checks it.
OPENENV_DIR="${OPENENV_DIR:-/workspace/OpenEnv}"
OPENENV_COMMIT="$(cat pipeline/OPENENV_COMMIT)"
# meta-pytorch/OpenEnv is a redirect to this repo; use the target directly, so a
# recreated meta-pytorch/OpenEnv could not quietly become the source.
pin_clone "$OPENENV_DIR" https://github.com/huggingface/OpenEnv "$OPENENV_COMMIT"

# Install the core from the same clone that provides the env servers, NOT the
# PyPI `openenv-core`. The two ship the same `openenv` import name, and a version
# skew between them fails at RUNTIME, not import time: the repo's env clients pass
# `metadata=` to `StepResult`, which older cores reject with a TypeError on the
# first reset. Installing both means whichever shadows the other decides the
# version, so `openenv-core` must be absent.
uv pip uninstall openenv-core 2>/dev/null || true
# --no-deps: the lock is the whole dependency set, and it already carries
# openenv's. Resolving them here instead would upgrade packages the lock just
# pinned - OpenEnv declares them as floating `>=` bounds.
uv pip install --no-deps -e "$OPENENV_DIR"

# browsergym needs two things pip does not install: playwright's browser binary
# (matched to the pinned playwright), and MiniWoB's HTML, which browsergym-miniwob
# does not ship. The env raises "core is not defined" at the first reset without
# the latter. Serving it is a launch step, not a setup one - see README.md.
playwright install chromium
pin_clone "${MINIWOB_DIR:-/workspace/miniwob-plusplus}" \
  https://github.com/Farama-Foundation/miniwob-plusplus \
  eb59fed60fabe8951350275ba8650633b740013b
