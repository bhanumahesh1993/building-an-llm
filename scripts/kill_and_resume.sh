#!/usr/bin/env bash
# The Chapter 14 resume drill, as an executable assertion.
#
#   scripts/kill_and_resume.sh
#   scripts/kill_and_resume.sh --steps 400 --kill-at 150 --out out/resume-drill
#
# Start a run, kill it mid-step with SIGKILL, resume from the last checkpoint,
# and prove the loss curve continues rather than restarting.
#
# The failure this catches is a checkpoint that saves the model and the
# optimizer but not the dataloader position or the RNG state. Such a run
# resumes without error, reports a plausible loss, and quietly retrains on
# data it has already seen -- which is invisible in the loss curve and shows up
# only as a model that memorized its first shard.
#
# SIGKILL, not SIGTERM, on purpose. A graceful shutdown handler is not what a
# preemption gives you, and the contract has to hold without one.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
STEPS=300
KILL_AT=120
CKPT_EVERY=25
OUT="out/resume-drill"
TOLERANCE=0.35

usage() {
  sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Options:
  --steps N        total optimizer steps for the run      (default: 300)
  --kill-at N      step at which to send SIGKILL          (default: 120)
  --ckpt-every N   checkpoint interval                    (default: 25)
  --out DIR        run directory                          (default: out/resume-drill)
  --tolerance F    allowed loss jump across the resume    (default: 0.35)
  -h, --help       show this message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --steps) STEPS="$2"; shift 2 ;;
    --kill-at) KILL_AT="$2"; shift 2 ;;
    --ckpt-every) CKPT_EVERY="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --tolerance) TOLERANCE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

METRICS="$OUT/metrics.jsonl"
LATEST="$OUT/checkpoints/latest.pt"

# read_metric <field> [-- last record only]
read_metric() {
  "$PYTHON" - "$METRICS" "$1" <<'PY'
import json, sys
path, field = sys.argv[1], sys.argv[2]
value = None
try:
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            values = rec.get("values", rec)
            if field == "step":
                value = rec.get("step", values.get("step"))
            elif field in values:
                value = values[field]
except FileNotFoundError:
    pass
print("" if value is None else value)
PY
}

echo "=== resume drill: $STEPS steps, SIGKILL near step $KILL_AT ==="
rm -rf "$OUT"
mkdir -p "$OUT"

echo
echo "--- phase 1: start the run and kill it mid-step ---"
"$PYTHON" scripts/train.py \
  --demo \
  --max-steps "$STEPS" \
  --out-dir "$OUT" \
  --override "train.ckpt_every=$CKPT_EVERY" "train.log_every=10" \
  >"$OUT/phase1.log" 2>&1 &
TRAIN_PID=$!

# Poll the metric log rather than sleeping a fixed time: the drill has to work
# on a laptop and on an H100, and those differ by two orders of magnitude in
# step time.
DEADLINE=$((SECONDS + 900))
while true; do
  if ! kill -0 "$TRAIN_PID" 2>/dev/null; then
    echo "run exited before reaching step $KILL_AT; see $OUT/phase1.log" >&2
    tail -20 "$OUT/phase1.log" >&2
    exit 1
  fi
  CURRENT="$(read_metric step)"
  if [[ -n "$CURRENT" && "${CURRENT%.*}" -ge "$KILL_AT" ]]; then
    break
  fi
  if (( SECONDS > DEADLINE )); then
    echo "timed out waiting for step $KILL_AT" >&2
    kill -9 "$TRAIN_PID" 2>/dev/null || true
    exit 1
  fi
  sleep 1
done

PRE_STEP="$(read_metric step)"
PRE_LOSS="$(read_metric loss)"
kill -9 "$TRAIN_PID" 2>/dev/null || true
wait "$TRAIN_PID" 2>/dev/null || true
echo "killed at step ${PRE_STEP%.*}, loss $PRE_LOSS"

if [[ ! -f "$LATEST" ]]; then
  echo "FAIL: no checkpoint at $LATEST after $PRE_STEP steps" >&2
  echo "  ckpt_every=$CKPT_EVERY may be larger than the steps completed" >&2
  exit 1
fi

CKPT_STEP="$("$PYTHON" -c "
import json, sys
print(json.load(open('$OUT/checkpoints/meta.json'))['step'])
")"
echo "last checkpoint: step $CKPT_STEP"

echo
echo "--- phase 2: resume from the checkpoint ---"
mv "$METRICS" "$OUT/metrics-before-kill.jsonl"
"$PYTHON" scripts/train.py \
  --demo \
  --max-steps "$STEPS" \
  --out-dir "$OUT" \
  --resume "$LATEST" \
  --override "train.ckpt_every=$CKPT_EVERY" "train.log_every=10" \
  >"$OUT/phase2.log" 2>&1

# The metric stream is flat JSON per line: {"step": .., "loss": .., ...}.
first_metric() {
  "$PYTHON" - "$METRICS" "$1" <<'PY'
import json, sys
path, field = sys.argv[1], sys.argv[2]
with open(path) as fh:
    for line in fh:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        values = rec.get("values", rec)
        print(rec.get("step") if field == "step" else values.get(field, ""))
        break
PY
}

POST_FIRST_STEP="$(first_metric step)"
POST_FIRST_LOSS="$(first_metric loss)"
POST_LAST_STEP="$(read_metric step)"
POST_LAST_LOSS="$(read_metric loss)"

echo
echo "--- assertions ---"
"$PYTHON" - <<PY
import sys

ckpt_step = $CKPT_STEP
first_step = $POST_FIRST_STEP
pre_loss = float("$PRE_LOSS")
first_loss = float("$POST_FIRST_LOSS")
last_step = int(float("$POST_LAST_STEP"))
last_loss = float("$POST_LAST_LOSS")
tolerance = float("$TOLERANCE")
total = $STEPS

failures = []

# 1. The resumed run picks up after the checkpoint rather than at zero.
if first_step <= ckpt_step:
    failures.append(
        f"resumed run logged step {first_step}, which is not after the "
        f"checkpoint at step {ckpt_step}: the step counter did not restore"
    )

# 2. The loss continues rather than jumping back toward the initial value.
#    A model-only checkpoint passes assertion 1 and fails this one.
if first_loss > pre_loss + tolerance:
    failures.append(
        f"loss jumped from {pre_loss:.4f} before the kill to {first_loss:.4f} "
        f"after the resume, beyond the {tolerance} tolerance: optimizer state, "
        "RNG state, or the dataloader position did not restore"
    )

# 3. The run finishes the budget it was given, not a fresh one.
if last_step != total:
    failures.append(
        f"run ended at step {last_step}, expected {total}: max_steps is being "
        "counted from the resume point rather than from the start"
    )

print(f"  checkpoint step        {ckpt_step}")
print(f"  first step after resume {first_step}")
print(f"  loss before kill        {pre_loss:.4f}")
print(f"  loss after resume       {first_loss:.4f}  (delta {first_loss - pre_loss:+.4f})")
print(f"  final step / loss       {last_step} / {last_loss:.4f}")
print()

if failures:
    for f in failures:
        print(f"FAIL: {f}")
    sys.exit(1)
print("PASS: the loss curve continued across a SIGKILL and a resume.")
PY

echo
echo "logs:     $OUT/phase1.log  $OUT/phase2.log"
echo "metrics:  $OUT/metrics-before-kill.jsonl  $METRICS"
