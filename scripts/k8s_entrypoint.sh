#!/usr/bin/env bash
# Map a Kubernetes indexed Job onto torchrun's rank arguments.
#
# Chapter 22 (Infrastructure, Cost, and Failure Handling).
#
# An indexed Job gives each pod JOB_COMPLETION_INDEX; torchrun wants
# --node-rank and a rendezvous endpoint. This script is the adapter, and it is
# a separate file rather than a long `command:` in the manifest because the
# manifest is where people stop reading.
#
#   command: ["/workspace/scripts/k8s_entrypoint.sh"]
#   args: ["--config", "configs/train/cloud.yaml"]

set -euo pipefail

cd "${LLMBOOK_ROOT:-/workspace}"

NODE_RANK="${JOB_COMPLETION_INDEX:-0}"
NNODES="${NNODES:-1}"
NPROC="${NPROC_PER_NODE:-$(python -c 'import torch; print(torch.cuda.device_count() or 1)')}"

# The headless Service gives pod 0 a stable DNS name. Using it rather than an
# IP is what lets a rescheduled pod 0 keep the same rendezvous address.
MASTER_ADDR="${MASTER_ADDR:-${JOB_NAME:-llmbook-train}-0.${SERVICE_NAME:-llmbook}}"
MASTER_PORT="${MASTER_PORT:-29500}"

export PYTHONUNBUFFERED=1
export NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

echo "pod        rank $NODE_RANK of $NNODES, $NPROC processes"
echo "rendezvous $MASTER_ADDR:$MASTER_PORT"

# A pod restart is normal, so resume is the default rather than a flag someone
# has to remember. The PVC holding out/ is what makes this work; without a
# shared volume every restart starts from scratch.
OUT_DIR="${OUT_DIR:-out/cloud}"
RESUME_ARG=()
if [[ -f "$OUT_DIR/checkpoints/latest.pt" ]]; then
  RESUME_ARG=(--resume "$OUT_DIR/checkpoints/latest.pt")
  echo "resuming   $OUT_DIR/checkpoints/latest.pt"
fi

exec torchrun \
  --nnodes "$NNODES" \
  --nproc-per-node "$NPROC" \
  --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" \
  --master-port "$MASTER_PORT" \
  scripts/train_fsdp.py \
    --out-dir "$OUT_DIR" \
    "${RESUME_ARG[@]}" \
    "$@"
