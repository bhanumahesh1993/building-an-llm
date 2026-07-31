#!/bin/bash
#SBATCH --job-name=llmbook-rl
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#
# Chapter 32 (Reinforcement Learning at Scale), disaggregated variant.
#
#   sbatch scripts/slurm/rl_disaggregated.sbatch configs/grpo/gsm8k.yaml
#
# Two node roles from one allocation: node 0 trains, node 1 serves rollouts.
# They are separated because their bottlenecks are different -- the trainer is
# compute-bound on large batches, the rollout fleet is memory-bandwidth-bound
# on single-token decode -- and colocating them means neither runs at a good
# operating point.
#
# The price of separating them is weight synchronization over the network on
# every policy update, which is why `--sync delta` exists and why the bitwise
# assertion in llmbook/rl/weight_sync.py is not optional.

set -euo pipefail

CONFIG="${1:-configs/grpo/gsm8k.yaml}"
cd "${LLMBOOK_ROOT:-$SLURM_SUBMIT_DIR}"
mkdir -p logs

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
TRAIN_NODE="${NODES[0]}"
ROLLOUT_NODE="${NODES[1]:-${NODES[0]}}"
ROLLOUT_PORT=$((30000 + SLURM_JOB_ID % 10000))

export PYTHONUNBUFFERED=1 NCCL_ASYNC_ERROR_HANDLING=1
export LLMBOOK_ROLLOUT_ENDPOINT="http://${ROLLOUT_NODE}:${ROLLOUT_PORT}"

echo "train node   $TRAIN_NODE"
echo "rollout node $ROLLOUT_NODE:$ROLLOUT_PORT"

# Rollout fleet first, and wait for it to answer. Starting the trainer against
# an endpoint that is not up yet produces a retry storm in the first step and
# a misleading "rollout latency" number for the whole run.
srun --nodes=1 --ntasks=1 --nodelist="$ROLLOUT_NODE" \
  python scripts/serve.py \
    --checkpoint "${POLICY:-out/sft-small/checkpoints/latest.pt}" \
    --host 0.0.0.0 --port "$ROLLOUT_PORT" \
    --max-batch 256 &
ROLLOUT_PID=$!

for _ in $(seq 1 120); do
  if curl -sf "$LLMBOOK_ROLLOUT_ENDPOINT/health" >/dev/null 2>&1; then
    echo "rollout fleet is up"
    break
  fi
  sleep 5
done

srun --nodes=1 --ntasks=1 --nodelist="$TRAIN_NODE" \
  torchrun --nproc-per-node "$SLURM_GPUS_PER_NODE" \
    scripts/run_rl_scale.py \
      --config "$CONFIG" \
      --async \
      --engine native \
      --sync delta \
      --rollout-nodes 1 --train-nodes 1

kill "$ROLLOUT_PID" 2>/dev/null || true
