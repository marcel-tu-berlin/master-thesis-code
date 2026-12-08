#!/usr/bin/env bash
# Qwen3-4B feasibility study driver. Plan: docs/plans/qwen3-4b-feasibility.md.
#
# Run on the GPU box from /workspace/master-thesis-code/pipeline, one stage at a
# time, only after the stage's GPU is free and RUNNING.md has a row for it.
# Every stage refuses to start on a GPU that has a compute process on it, so
# it cannot land on top of a running campaign by accident.
#
#   probes/fz4b.sh preflight                 # read-only checks, no GPU use
#   probes/fz4b.sh revision                  # resolve + download the pinned Qwen3-4B
#   probes/fz4b.sh memory <gpu>              # stage 1: trainer-only memory probe
#   probes/fz4b.sh e0 <gpu> <family>         # stage 3: one 200-question E0 screen
#   probes/fz4b.sh e0-all <gpu>              # stage 3: all five, in order, resumable
#   probes/fz4b.sh serve <gpu>               # stage 2a: vLLM server for the probe
#   probes/fz4b.sh probe-train <gpu>         # stage 2b: 10-update training probe
#   probes/fz4b.sh watch <file>              # sample both cards every 5 s (stage 2)
#
# Families: read-table-2 email-inbox-noscroll click-checkboxes-soft tic-tac-toe
# click-tab-2.
set -euo pipefail

cd "$(dirname "$0")/.."
PY=${PY:-../.venv/bin/python}
CFG=configs/feasibility-qwen3-4b
MODEL=Qwen/Qwen3-4B
PLACEHOLDER=REPLACE_WITH_QWEN3_4B_COMMIT_SHA
SERVE_PORT=8410
MASTER_PORT_PROBE=29610
OUT=runs/fz4b-memory

die() { printf 'fz4b: %b\n' "$*" >&2; exit 1; }

gpu_free() {
  local gpu=$1 uuid apps
  [[ $gpu == 0 || $gpu == 1 ]] || die "gpu must be 0 or 1, got '$gpu'"
  uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$gpu")
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader \
    | grep -F "$uuid" || true)
  [[ -z $apps ]] || die "GPU $gpu is busy:\n$apps"
}

port_free() {
  ! ss -ltn "( sport = :$1 )" | grep -q ":$1" || die "port $1 is already listening"
}

revision() {
  local rev
  rev=$(grep -h "revision:" "$CFG"/*.yaml | sort -u | awk '{print $2}')
  [[ $(wc -l <<<"$rev") == 1 ]] || die "configs disagree on model.revision:\n$rev"
  [[ $rev != "$PLACEHOLDER" ]] || die "model.revision is still a placeholder; run: $0 revision"
  echo "$rev"
}

case ${1:-} in
preflight)
  echo "== git"; git -C .. log -1 --format='%h %s'; git -C .. status --short | head
  echo "== GPUs"; nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader || true
  echo "== MiniWoB"; curl -s -o /dev/null -w "%{http_code}\n" \
    http://localhost:8080/miniwob/click-option.html || true
  echo "== ports"; for p in 8401 8402 8403 8404 8405 8406 $SERVE_PORT; do
    ss -ltn "( sport = :$p )" | grep -q ":$p" && echo "$p busy" || echo "$p free"; done
  echo "== revision"; revision || true
  echo "== stack"; "$PY" -c "import trl, vllm, torch, transformers; print(trl.__version__, vllm.__version__, torch.__version__, transformers.__version__)"
  ;;
revision)
  # Network + disk only. Prints the commit to pin; edit the six configs with it
  # in the repository (not on the box) and sync, so the pin is in git.
  "$PY" - <<EOF
from huggingface_hub import HfApi, snapshot_download
sha = HfApi().model_info("$MODEL").sha
snapshot_download("$MODEL", revision=sha)
print("pin:", sha)
print("sed -i 's/$PLACEHOLDER/' + sha + '/' $CFG/*.yaml")
EOF
  ;;
memory)
  gpu=${2:?gpu}; gpu_free "$gpu"; rev=$(revision); mkdir -p "$OUT"
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  # Server layout: the trainer card holds only the policy and its update.
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -m probes.scale_memory_probe --revision "$rev" \
    --out "$OUT/trainer-gpu$gpu-$stamp.json"
  # Colocate layout on one card: hold what vLLM would (bf16 weights 7.5 GiB,
  # one 8,192-token KV cache 1.1 GiB, engine overhead ~1.4 GiB).
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -m probes.scale_memory_probe --revision "$rev" \
    --hold-gib 10 --out "$OUT/colocate-sim-gpu$gpu-$stamp.json"
  ;;
e0)
  gpu=${2:?gpu}; fam=${3:?family}; gpu_free "$gpu"; revision >/dev/null
  cfg=$CFG/fz4b-e0-$fam.yaml; [[ -f $cfg ]] || die "no config $cfg"
  port_free "$(grep -A2 'env_server:' "$cfg" | awk '/port:/{print $2}')"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -m eval.runner --config "$cfg" --base-model
  ;;
e0-all)
  gpu=${2:?gpu}
  for fam in email-inbox-noscroll read-table-2 click-checkboxes-soft tic-tac-toe click-tab-2; do
    id=$(awk '/^experiment_id:/{print $2}' "$CFG/fz4b-e0-$fam.yaml")
    if [[ -f runs/$id/eval_report.json ]]; then echo "skip $id (report exists)"; continue; fi
    echo "== $(date -u +%FT%TZ) start $id on GPU $gpu"
    "$0" e0 "$gpu" "$fam"
    echo "== $(date -u +%FT%TZ) done $id"
  done
  ;;
serve)
  gpu=${2:?gpu}; gpu_free "$gpu"; rev=$(revision); port_free "$SERVE_PORT"
  # max_model_len must equal model.max_seq_length (8192): the trainer drops
  # feedback at that ceiling, exactly as the colocated engine does.
  CUDA_VISIBLE_DEVICES=$gpu exec "$PY" -m trl.scripts.vllm_serve \
    --model "$MODEL" --revision "$rev" --dtype bfloat16 \
    --max_model_len 8192 --gpu_memory_utilization 0.85 \
    --host 127.0.0.1 --port "$SERVE_PORT"
  ;;
probe-train)
  gpu=${2:?gpu}; gpu_free "$gpu"; revision >/dev/null
  cfg=$CFG/fz4b-probe-e1-inbox.yaml
  server_gpu=$(awk '/vllm_server_gpu:/{print $2}' "$cfg")
  [[ $server_gpu != "$gpu" ]] || die "trainer and vLLM server cannot share GPU $gpu"
  curl -sf "http://127.0.0.1:$SERVE_PORT/health/" >/dev/null \
    || die "no vLLM server on :$SERVE_PORT; start: $0 serve $server_gpu"
  port_free 8406
  MASTER_PORT=$MASTER_PORT_PROBE CUDA_VISIBLE_DEVICES=$gpu "$PY" -m training.train \
    --config "$cfg" --observe-groups
  ;;
watch)
  out=${2:?output csv}; [[ ! -e $out ]] || die "$out exists"
  exec nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu \
    --format=csv -l 5 -f "$out"
  ;;
*)
  sed -n '2,19p' "$0"; exit 2 ;;
esac
