#!/bin/bash
#SBATCH --job-name=llmbook-train-requeue
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --time=04:00:00              # short on purpose; see the note below
#SBATCH --signal=B:USR1@600          # warn 10 minutes before the wall clock
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#
# Chapter 22 (Infrastructure, Cost, and Failure Handling).
#
#   sbatch scripts/slurm/requeue_wrapper.sbatch configs/train/research.yaml
#
# A time-limited, requeue-safe wrapper. Short jobs schedule sooner than long
# ones on a busy cluster and are the only shape that works on preemptible
# capacity, so a two-week run is submitted as a chain of four-hour ones that
# each resume from the last checkpoint.
#
# The mechanism is the pre-timeout signal. Slurm sends USR1 ten minutes before
# the wall clock; the handler asks the trainer to checkpoint and exit cleanly,
# then requeues the job. Without it the job is SIGKILLed at the limit and
# loses everything since the last periodic checkpoint.

set -euo pipefail

CONFIG="${1:-configs/train/research.yaml}"
OUT_DIR="${OUT_DIR:-out/research}"
cd "${LLMBOOK_ROOT:-$SLURM_SUBMIT_DIR}"
mkdir -p logs "$OUT_DIR"

MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export MASTER_ADDR MASTER_PORT NCCL_ASYNC_ERROR_HANDLING=1 PYTHONUNBUFFERED=1

# The trainer polls for this file between steps and checkpoints when it
# appears. A file rather than a signal because the signal arrives at the batch
# script, not at the ranks, and forwarding it to every rank on every node is
# more moving parts than a shared filesystem write.
STOP_FILE="$OUT_DIR/STOP_AND_CHECKPOINT"
rm -f "$STOP_FILE"

on_timeout() {
  echo "$(date -Is) received USR1; asking the trainer to checkpoint and exit"
  touch "$STOP_FILE"
  # Give it the grace period the --signal flag bought us, then requeue
  # regardless: an unresponsive trainer must not block the chain.
  sleep 540
  echo "$(date -Is) requeueing job $SLURM_JOB_ID"
  scontrol requeue "$SLURM_JOB_ID"
}
trap on_timeout USR1

RESUME_ARG=""
if [[ -f "$OUT_DIR/checkpoints/latest.pt" ]]; then
  RESUME_ARG="--resume $OUT_DIR/checkpoints/latest.pt"
fi
echo "$(date -Is) attempt $SLURM_RESTART_COUNT, resume: ${RESUME_ARG:-none}"

srun --kill-on-bad-exit=1 torchrun \
  --nnodes "$SLURM_NNODES" \
  --nproc-per-node "$SLURM_GPUS_PER_NODE" \
  --rdzv-id "$SLURM_JOB_ID" \
  --rdzv-backend c10d \
  --rdzv-endpoint "$MASTER_ADDR:$MASTER_PORT" \
  scripts/train_fsdp.py \
    --config "$CONFIG" \
    --out-dir "$OUT_DIR" \
    $RESUME_ARG &

TRAIN_PID=$!
wait "$TRAIN_PID" || RC=$?
RC="${RC:-0}"

# Exit code 0 with the target step reached means done; anything else means the
# chain continues. Requeue only on the second case, or the chain never ends.
if [[ "$RC" -eq 0 ]] && [[ ! -f "$STOP_FILE" ]]; then
  echo "$(date -Is) run finished cleanly; not requeueing"
  exit 0
fi
echo "$(date -Is) exit $RC; requeueing"
scontrol requeue "$SLURM_JOB_ID"
