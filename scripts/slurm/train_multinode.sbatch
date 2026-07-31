#!/bin/bash
#SBATCH --job-name=llmbook-train
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1          # one task per node; torchrun forks the ranks
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0                      # all of it; the loader mmaps shards
#SBATCH --time=24:00:00
#SBATCH --exclusive
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Chapter 22 (Infrastructure, Cost, and Failure Handling).
#
#   sbatch scripts/slurm/train_multinode.sbatch configs/train/research.yaml
#
# One task per node, not one per GPU. torchrun owns the per-GPU processes, and
# letting Slurm start them too produces two competing rank assignments and a
# job that hangs in the first collective with no error message.

set -euo pipefail

CONFIG="${1:-configs/train/research.yaml}"
REPO_ROOT="${LLMBOOK_ROOT:-$SLURM_SUBMIT_DIR}"
cd "$REPO_ROOT"
mkdir -p logs

# --- rendezvous ------------------------------------------------------------
# The first node in the allocation is the rendezvous host. Resolving it from
# the nodelist rather than hardcoding it is what makes the script requeueable:
# a requeued job usually lands on different nodes.
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
# Derive the port from the job ID so two jobs on one node cannot collide.
MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export MASTER_ADDR MASTER_PORT

# --- NCCL ------------------------------------------------------------------
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_ASYNC_ERROR_HANDLING=1     # a hung collective should fail, not wait
export TORCH_NCCL_BLOCKING_WAIT=0
# Set these to your fabric. Wrong values do not error; they silently fall back
# to a slower transport, and the only symptom is throughput half of what the
# collective benchmark predicted.
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-^lo,docker}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"

export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / SLURM_GPUS_PER_NODE))
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

echo "job        $SLURM_JOB_ID  $SLURM_JOB_NAME"
echo "nodes      $SLURM_NNODES  ($SLURM_JOB_NODELIST)"
echo "rendezvous $MASTER_ADDR:$MASTER_PORT"
echo "config     $CONFIG"

# --- resume ----------------------------------------------------------------
# A multi-day run is a sequence of jobs, not one job. Resuming from whatever
# checkpoint is on disk makes requeue the normal path rather than the
# exceptional one.
OUT_DIR="${OUT_DIR:-out/research}"
RESUME_ARG=""
if [[ -f "$OUT_DIR/checkpoints/latest.pt" ]]; then
  RESUME_ARG="--resume $OUT_DIR/checkpoints/latest.pt"
  echo "resuming   $OUT_DIR/checkpoints/latest.pt"
fi

srun --kill-on-bad-exit=1 torchrun \
  --nnodes "$SLURM_NNODES" \
  --nproc-per-node "$SLURM_GPUS_PER_NODE" \
  --rdzv-id "$SLURM_JOB_ID" \
  --rdzv-backend c10d \
  --rdzv-endpoint "$MASTER_ADDR:$MASTER_PORT" \
  scripts/train_fsdp.py \
    --config "$CONFIG" \
    --out-dir "$OUT_DIR" \
    $RESUME_ARG
