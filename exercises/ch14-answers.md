# Chapter 14 — The Complete Training Loop — answers

Run `scripts/kill_and_resume.sh` (or `make resume-drill`) before reading these;
it is the executable form of questions 1 and 5.

**1. The resume contract, and the five categories of state.**

**Contract:** a run resumed from a checkpoint must produce the same loss
trajectory it would have produced had it never been interrupted.

The five categories:

1. **Model parameters** — and buffers, which are easy to forget.
2. **Optimizer state** — Adam's two moment estimates per parameter, plus the
   step counter that drives bias correction.
3. **Scheduler state** — the step count the learning rate is computed from.
4. **Data position** — which shard, which offset, which epoch, and the shuffle
   permutation that produced the order.
5. **RNG state** — Python, NumPy, and Torch (and CUDA per device), because
   dropout masks and any data-order sampling draw from them.

Miss the first three and the run visibly breaks. Miss the last two and it
resumes cleanly, reports a plausible loss, and silently retrains on data it
has already seen — which is the failure the drill exists to catch.

**2. `os.replace` versus writing to the final path.**

`torch.save` to the final path writes incrementally. If the process dies
partway — OOM kill, preemption, node failure — the file at the destination is
**truncated but present**, and the run that wrote it has usually already
rotated away the last good checkpoint. You discover the corruption when you
try to resume, which is the worst possible time.

Writing to `<path>.tmp` in the same directory and then calling `os.replace` is
atomic on POSIX and on same-volume Windows renames: any observer sees either
the old file or the new one, never a partial one. Same directory matters
because a cross-device rename is not atomic and raises instead.

The directory `fsync` adds durability of the *rename itself*. `os.replace`
updates the directory entry, and that update sits in the page cache until the
kernel flushes it. A power loss after the rename returns but before the
directory is flushed can leave the directory entry pointing at the old inode,
so the atomic swap is undone. `fsync` on the directory forces the metadata to
stable storage, which turns "atomic with respect to other processes" into
"atomic with respect to power loss".

**3. Stable at `accum_steps=4`, diverges at 16.**

The global batch quadrupled, so the effective learning rate is now too high
for the new batch size — but more precisely, the **warmup is now four times
shorter in optimizer steps** if `max_steps` was left unchanged, and the
schedule's `total_steps` no longer matches the run. The model takes its
largest learning rate before it has left the initialization regime.

One-line fix: scale the learning rate for the new batch, most commonly by
$\sqrt{4} = 2$ under the square-root rule (or by 4 under the linear rule if
you are still in the small-batch regime), and lengthen warmup proportionally.
If you want the single most defensible one-liner: keep the learning rate and
multiply `warmup_steps` by the accumulation change — under-warming is the
mechanism, and it is free to fix.

**4. Why BF16 needs no loss scaling.**

FP16 allocates 5 bits to the exponent, giving a smallest normal value of
about $6 \times 10^{-5}$. Gradients in a large model routinely fall below
that and flush to zero, so the loss is multiplied by a large constant before
the backward pass to lift them into range and divided out before the step.

BF16 allocates 8 exponent bits — identical to FP32 — so its smallest normal
value is about $1.2 \times 10^{-38}$. Gradients that would be subnormal in
FP16 are ordinary BF16 numbers. There is nothing to lift, so there is nothing
to scale, and with it goes the `GradScaler`, the dynamic scale, the skipped
steps, and the clip-after-unscale ordering bug.

The price is 7 mantissa bits instead of 10, which is absorbed by the FP32
master weights inside the optimizer.

**5. Dropping optimizer state to save 60% of storage.**

Tell them: **that is not a checkpoint, it is an export.** Resuming from
weights alone restarts Adam's moment estimates at zero, so the first few
hundred steps after every resume take effectively arbitrary update directions
at full learning rate — the loss visibly spikes, and on a run that resumes
often (spot capacity, a 4-hour scheduler limit) you pay that spike repeatedly.
Bias correction also restarts, which makes the first updates much larger than
intended.

They are right in two circumstances. First, for the **final** artifact: once a
run is finished, the optimizer state is dead weight and the published
checkpoint should not carry it. Second, for **retention policy**: keep
optimizer state on the last few checkpoints and strip it from the older ones
you are keeping only as a record. `configs/train/research.yaml` sets
`keep_last: 5` for exactly that reason, and Chapter 22's budget shows that
checkpoint storage on a two-week run is a real line item — just not one worth
paying for with resume correctness.
