# Chapter 6 — Building the Data Pipeline — answers

**1. Why normalization precedes both dedup stages.**

Exact deduplication hashes the document; near-duplicate detection shingles it.
Both operate on the byte or token sequence, so any difference that survives
into that sequence produces a different hash and a different shingle set —
and the documents are then treated as distinct even though they are the same
text.

Classes of difference normalization removes:

- **Unicode normal form.** `é` as U+00E9 versus `e` + U+0301 are different
  byte sequences and identical text. NFC folds them.
- **Whitespace.** Trailing spaces, CRLF versus LF, non-breaking spaces,
  runs of spaces from HTML rendering.
- **Invisible and compatibility characters.** Zero-width joiners, soft
  hyphens, BOM marks, and the full-width forms of ASCII punctuation.
- **Boilerplate that varies mechanically.** Session IDs in URLs, timestamps
  in footers, and "Page 3 of 47" markers — the parts of a mirror that differ
  from the original for no semantic reason.

Skip normalization and the dedup pass reports an honest-looking survival rate
while leaving every mirror in the corpus.

**2. LSH candidate probability.**

With $k = b \cdot r$ minhashes arranged as $b$ bands of $r$ rows: two
documents with Jaccard similarity $J$ agree on any single minhash with
probability $J$; they agree on **all $r$ rows of one band** with probability
$J^r$; they fail to match in a given band with probability $1 - J^r$; they
fail in every band with probability $(1 - J^r)^b$. So

$$P(\text{candidate}) = 1 - (1 - J^{r})^{b}$$

The curve is steep because it is an S-curve composed of two exponentials
pulling in opposite directions. $J^r$ suppresses low similarities sharply
(raising a number below 1 to the $r$-th power), and the outer $1 - (\cdot)^b$
amplifies anything that survives even one band. The inflection sits near
$J \approx (1/b)^{1/r}$, and around it the transition from "almost never a
candidate" to "almost always" happens over a narrow band of $J$.

**3. Choosing $b$ and $r$ at $k = 128$, threshold 0.8.**

Solve $(1/b)^{1/r} \approx 0.8$ subject to $br = 128$. Trying the divisors:
$b = 9, r = 14$ is not a divisor pair of 128; among exact factorizations,
$b = 16, r = 8$ gives a threshold of $(1/16)^{1/8} = 0.71$, and
$b = 8, r = 16$ gives $(1/8)^{1/16} = 0.88$. Sixteen bands of eight rows is
the closer practical choice below 0.8, and `_optimal_param` in
`llmbook/data/dedup.py` solves the same optimization numerically without
requiring an exact factorization (it lands near 9 bands of 13 rows for 0.8,
using 117 of the 128 permutations).

Halving the threshold to 0.4 moves the inflection far left, so the candidate
set explodes. Concretely, the number of pairs above the curve grows with the
number of document pairs whose similarity exceeds 0.4, which on web text is
orders of magnitude more than those above 0.8 — the candidate volume can grow
by two or three orders of magnitude, and the verification step (which computes
actual Jaccard on each candidate) becomes the pipeline's bottleneck.

**4. Why the contamination index is built over the eval sets.**

Because the eval sets are small and the training corpus is enormous, and the
index has to fit in memory to be queried at corpus scale. Indexing 5,000
HellaSwag contexts as 13-grams gives a structure of a few million entries;
indexing 10 billion tokens of FineWeb gives one of billions.

The query direction follows from that: you stream the *training corpus* past
the *eval index*, testing each training n-gram for membership. That is one
pass over the large thing and constant memory, versus building a giant index
and querying it a few thousand times. It also gives the number you actually
want — the fraction of each eval set that appears in training — as a direct
count rather than an inference.

**5. Why computing loader position from the step number makes resume testable.**

If the loader's position is *derived* — shard index and offset computed as a
pure function of `(step, seed, rank, world_size)` — then resume is checkable
without running anything: seek to step $n$ from a cold start and from a
resume, and assert the two produce identical batches. It is a property test
over a function.

If the position is instead *stored* as iterator state, the correctness of
resume depends on whether every piece of that state was serialized: the
shuffle permutation, the epoch counter, the buffer contents, the RNG that
generated the permutation, and any prefetch already in flight. Missing one is
silent — the run resumes, the loss looks fine, and the data order is subtly
wrong. You cannot test for it without a reference to compare against, and the
reference is exactly the derived-position implementation you did not write.

`llmbook/data/loader.py` takes the derived approach for this reason, and
`tests/test_loader_resume.py` asserts batch-for-batch equality across a
simulated restart.
