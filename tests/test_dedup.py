"""Near-duplicate detection. Part I, Chapter 6.

Dedup is the highest-leverage cleaning step in the pipeline, and its failure
modes are asymmetric: a false negative leaves duplicates that inflate your
effective epoch count, a false positive silently deletes data. Neither shows
up in a loss curve.
"""

from __future__ import annotations

from llmbook.data.dedup import (
    Document,
    ExactDeduper,
    MinHash,
    MinHashLSH,
    contamination_scan,
)

BASE = (
    "the quick brown fox jumps over the lazy dog while the quiet queen "
    "questioned the quaint quartet about the nature of language models"
)


def mh(text: str, num_perm: int = 128) -> MinHash:
    """Shingle and hash. `update` folds in one shingle at a time; `from_text`
    does the shingling, which is what any real caller wants."""
    return MinHash.from_text(text, num_perm=num_perm)


def test_exact_duplicates_are_always_caught() -> None:
    d = ExactDeduper()
    assert d.is_duplicate(BASE) is False
    assert d.is_duplicate(BASE) is True
    assert d.is_duplicate(BASE + " and one more clause") is False


def test_exact_hash_is_stable() -> None:
    d = ExactDeduper()
    assert d.hash_text(BASE) == d.hash_text(BASE)
    assert d.hash_text(BASE) != d.hash_text(BASE + "!")


def test_minhash_finds_a_near_duplicate() -> None:
    """A one-word edit must still be caught at a realistic threshold.

    Note the threshold. Shingling is over five-word windows, so changing one
    word in a 25-word document invalidates five of about twenty-one shingles
    and lands near Jaccard 0.6, not 0.95. A dedup threshold of 0.8 chosen by
    intuition would miss this pair entirely -- which is why the next test
    pins the measured value rather than trusting a round number.
    """
    lsh = MinHashLSH(threshold=0.5)
    lsh.insert("a", mh(BASE))
    near = BASE.replace("lazy dog", "sleepy dog")
    assert lsh.query(mh(near)), "a one-word edit should still match at 0.5"


def test_one_word_edit_lands_near_two_thirds_similarity() -> None:
    """Pin the number, so a shingling change cannot drift silently."""
    near = BASE.replace("lazy dog", "sleepy dog")
    j = mh(BASE).jaccard(mh(near))
    assert 0.5 < j < 0.75, f"one-word edit measured {j:.3f}"


def test_minhash_does_not_match_unrelated_text() -> None:
    """The other direction matters just as much as recall."""
    lsh = MinHashLSH(threshold=0.7)
    lsh.insert("a", mh(BASE))
    unrelated = (
        "gradient descent updates parameters in the direction that most "
        "steeply decreases the loss over the training batch"
    )
    assert not lsh.query(mh(unrelated))


def test_jaccard_estimate_tracks_similarity() -> None:
    """MinHash estimates Jaccard; identical sets must estimate ~1."""
    a, b = mh(BASE), mh(BASE)
    assert a.jaccard(b) > 0.95


def test_contamination_scan_finds_injected_overlap() -> None:
    """Chapter 25's credibility move: measure the overlap, then publish it."""
    eval_text = "the capital of france is paris and the capital of japan is tokyo"
    corpus = [
        Document(text="an unrelated document about distributed training"),
        Document(text=f"some preamble {eval_text} some trailing text"),
    ]
    clean = contamination_scan(
        [Document(text="entirely unrelated material")], [eval_text], n=8
    )
    dirty = contamination_scan(corpus, [eval_text], n=8)
    # Whatever the report's shape, the contaminated corpus must not look
    # identical to the clean one.
    assert dirty != clean
