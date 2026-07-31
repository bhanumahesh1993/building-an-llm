"""Speculative decoding preserves the target distribution. Statistically.

Chapter 41 (Speculative and Accelerated Decoding).

The correctness claim here is distributional, so the test is distributional:
sample tens of thousands of continuations through the speculative decoder and
through plain decoding from the same target, and compare the two empirical
distributions with a chi-squared statistic at a fixed seed.

The drafter is deliberately terrible. That is the right choice rather than a
convenience, because a bad drafter makes the rejection branch fire constantly
and therefore actually exercises the residual sampling, which a good drafter
would barely touch. The theory says a bad drafter costs speed and cannot cost
correctness; this is what checks it.

Everything runs on CPU in seconds, with no GPU and no network.
"""

from __future__ import annotations

from collections import Counter

import pytest
import torch

from llmbook.optimize.speculative import (
    BF16_RIDGE_H100,
    SpecStats,
    SpeculativeConfig,
    SpeculativeDecoder,
    TreeNode,
    TreeVerifier,
    accept_or_resample,
    acceptance_probability,
    ancestor_mask,
    break_even_alpha,
    build_tree,
    expected_tokens_per_round,
    free_gamma_at_batch,
    optimal_gamma,
    speculative_round,
    speedup,
    total_variation,
)

VOCAB = 5

# chi-squared upper tail at df = VOCAB**2 - 1 = 24. The 0.999 quantile is
# about 51.2; 70 leaves room for the estimator's own noise at 20k samples
# without being so loose that a real distribution bug would slip through --
# a decoder that resampled from p instead of the residual moves this
# statistic into the thousands.
CHI2_LIMIT = 70.0


class MarkovModel:
    """A one-token-memory model: ``table[last]`` is the next distribution.

    Small enough that the exact target distribution over a two-token
    continuation is computable in closed form, which is what makes the
    equivalence checkable rather than merely plausible.
    """

    def __init__(self, table: torch.Tensor) -> None:
        self.table = table                             # (V, V) rows sum to 1

    def step(self, ids: torch.Tensor) -> torch.Tensor:
        """Draft interface: ``(1, T)`` in, ``(V,)`` out."""
        return self.table[int(ids[0, -1])]

    def forward_positions(self, ids: torch.Tensor, n: int) -> torch.Tensor:
        """Target interface: distributions for the last ``n`` positions.

        Position ``i`` of the result is conditioned on ``ids[..., L - n + i]``,
        which for ``n = gamma + 1`` makes ``p[0]`` the distribution following
        the prompt and ``p[gamma]`` the bonus token's.
        """
        length = ids.shape[1]
        rows = [self.table[int(ids[0, length - n + i])] for i in range(n)]
        return torch.stack(rows, dim=0)                # (n, V)


def random_table(seed: int, sharpness: float = 1.0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(VOCAB, VOCAB, generator=gen) * sharpness
    return torch.softmax(logits, dim=-1)


def chi_squared(observed: Counter[tuple[int, ...]], expected: dict[tuple[int, ...], float],
                n: int) -> float:
    stat = 0.0
    for cell, prob in expected.items():
        want = prob * n
        if want < 1e-9:
            continue
        got = observed.get(cell, 0)
        stat += (got - want) ** 2 / want
    return stat


# ---------------------------------------------------------------------------
# The acceptance test
# ---------------------------------------------------------------------------


def test_acceptance_rate_is_one_minus_total_variation() -> None:
    """The identity that tells you what a drafter should be trained against."""
    for seed in range(50):
        gen = torch.Generator().manual_seed(seed)
        p = torch.softmax(torch.randn(32, generator=gen), dim=-1)
        q = torch.softmax(torch.randn(32, generator=gen) * 3, dim=-1)
        assert acceptance_probability(p, q) == pytest.approx(
            1.0 - total_variation(p, q), abs=1e-6
        )


def test_single_position_output_is_distributed_as_the_target() -> None:
    """The two-line proof, measured.

    ``q`` is chosen to be far from ``p`` so the rejection branch fires most of
    the time and the residual sampling is what is actually under test.
    """
    gen = torch.Generator().manual_seed(0)
    p = torch.softmax(torch.randn(VOCAB, generator=gen), dim=-1)
    q = torch.softmax(torch.randn(VOCAB, generator=gen) * 4, dim=-1)
    n = 40_000
    counts: Counter[tuple[int, ...]] = Counter()
    for _ in range(n):
        x = int(torch.multinomial(q, 1, generator=gen))
        _, tok = accept_or_resample(p, q, x, generator=gen)
        counts[(tok,)] += 1
    expected = {(i,): float(p[i]) for i in range(VOCAB)}
    assert chi_squared(counts, expected, n) < CHI2_LIMIT
    # And the drafter really was bad, so the residual branch was exercised.
    assert acceptance_probability(p, q) < 0.6


def test_speculative_matches_plain_decoding_over_two_tokens() -> None:
    """The full loop, not just one position.

    Two emitted tokens from a Markov target, drafted by a deliberately wrong
    model, against the target's own closed-form joint. This is the property
    the chapter says must hold "exactly, with a two-line proof".
    """
    target = MarkovModel(random_table(0))
    draft = MarkovModel(random_table(99, sharpness=4.0))
    prefix = torch.tensor([[0]])

    expected = {
        (a, b): float(target.table[0, a] * target.table[a, b])
        for a in range(VOCAB)
        for b in range(VOCAB)
    }

    n = 20_000
    dec = SpeculativeDecoder(target, draft, SpeculativeConfig(gamma=3, seed=1234))
    counts: Counter[tuple[int, ...]] = Counter()
    for _ in range(n):
        out = dec.generate(prefix, 2)
        counts[(int(out[0, 1]), int(out[0, 2]))] += 1

    assert chi_squared(counts, expected, n) < CHI2_LIMIT
    # The acceptance rate is measured and reported, which is the other half of
    # what the chapter asks for: correctness is free, speed is not.
    assert 0.0 < dec.stats.alpha < 1.0
    assert dec.stats.tokens_per_round > 1.0
    assert len(dec.stats.alpha_by_position()) == 3


def test_plain_decoding_control_passes_the_same_test() -> None:
    """The control. Without it, a chi-squared limit that is simply too loose
    would let the previous test pass for the wrong reason."""
    target = MarkovModel(random_table(0))
    gen = torch.Generator().manual_seed(7)
    expected = {
        (a, b): float(target.table[0, a] * target.table[a, b])
        for a in range(VOCAB)
        for b in range(VOCAB)
    }
    n = 20_000
    counts: Counter[tuple[int, ...]] = Counter()
    for _ in range(n):
        a = int(torch.multinomial(target.table[0], 1, generator=gen))
        b = int(torch.multinomial(target.table[a], 1, generator=gen))
        counts[(a, b)] += 1
    assert chi_squared(counts, expected, n) < CHI2_LIMIT


def test_greedy_speculative_is_token_identical_to_greedy_baseline() -> None:
    """At temperature 0 the guarantee strengthens from distributional equality
    to exact equality. Any difference here is a bug, not a tolerance."""
    target = MarkovModel(random_table(3))
    draft = MarkovModel(random_table(11, sharpness=3.0))
    for start in range(VOCAB):
        prefix = torch.tensor([[start]])
        dec = SpeculativeDecoder(
            target, draft, SpeculativeConfig(gamma=4, temperature=0.0)
        )
        got = dec.generate(prefix, 6)[0, 1:].tolist()

        want, last = [], start
        for _ in range(6):
            last = int(target.table[last].argmax())
            want.append(last)
        assert got == want


def test_a_uniform_drafter_still_preserves_the_distribution() -> None:
    """"For any draft distribution whatsoever" includes one that knows
    nothing at all."""
    target = MarkovModel(random_table(5))
    draft = MarkovModel(torch.full((VOCAB, VOCAB), 1.0 / VOCAB))
    prefix = torch.tensor([[2]])
    expected = {(a,): float(target.table[2, a]) for a in range(VOCAB)}

    n = 20_000
    torch.manual_seed(4)
    counts: Counter[tuple[int, ...]] = Counter()
    for _ in range(n):
        out = speculative_round(target, draft, prefix, gamma=2)
        counts[(out[0],)] += 1
    assert chi_squared(counts, expected, n) < 30.0


# ---------------------------------------------------------------------------
# The bookkeeping
# ---------------------------------------------------------------------------


def test_fully_accepted_round_emits_gamma_plus_one() -> None:
    """The bonus token half of all implementations omit.

    With ``q`` identical to ``p`` every draft is accepted, so the round must
    return ``gamma + 1`` tokens. Returning ``gamma`` means the target's
    already-computed distribution at the last position is being thrown away.
    """
    table = random_table(2)
    target = MarkovModel(table)
    draft = MarkovModel(table)                        # a perfect drafter
    torch.manual_seed(0)
    prefix = torch.tensor([[1]])
    for gamma in (1, 3, 5):
        lengths = [
            len(speculative_round(target, draft, prefix, gamma))
            for _ in range(200)
        ]
        assert max(lengths) == gamma + 1


def test_cache_length_after_a_round_is_prefix_plus_emitted() -> None:
    """Both caches, not just the target's. Forgetting the draft's is the
    single most common implementation bug and its only symptom is a slowly
    drifting acceptance rate."""
    from llmbook.model.kv_cache import KVCache, PagedKVCache

    target = MarkovModel(random_table(0))
    draft = MarkovModel(random_table(9, sharpness=3.0))
    paged = PagedKVCache(
        n_layer=1, n_blocks=64, block_size=4, n_kv_head=1, head_dim=2
    )
    paged.add_sequence(0)
    paged.lengths[0] = 0
    dense = KVCache(
        n_layer=1, max_batch=1, max_seq_len=64, n_kv_head=1, head_dim=2
    )
    dec = SpeculativeDecoder(
        target,
        draft,
        SpeculativeConfig(gamma=4, seed=7),
        target_cache=paged,
        draft_cache=dense,
    )
    prefix = torch.tensor([[0]])
    # Stand in for what prefill and the draft steps actually wrote: the
    # prefix, plus an entry for every one of the gamma drafted positions.
    # That is the state a real round leaves behind, and truncating it is the
    # whole job of the rollback.
    paged._reserve(0, 1 + 4)
    paged.lengths[0] = 1 + 4
    dense._seq_len = 1 + 4

    emitted = dec.round(prefix)
    assert len(emitted) <= 4 + 1
    assert paged.lengths[0] == prefix.shape[1] + len(emitted)
    assert dense.seq_len == prefix.shape[1] + len(emitted)
    # The blocks past the accepted prefix went back to the allocator rather
    # than being copied anywhere, which is what makes rollback cheap.
    assert len(paged.block_tables[0]) == -(-(1 + len(emitted)) // 4)


def test_stats_separate_alpha_from_tokens_per_round() -> None:
    """Tokens per round rises mechanically with gamma; alpha does not.

    Reporting only the first is how a change that made the pair *worse* gets
    recorded as an improvement.
    """
    stats = SpecStats()
    for k, ok in [(0, True), (1, True), (2, False)]:
        stats.observe(k, ok)
    stats.rounds, stats.drafted, stats.accepted, stats.emitted = 1, 3, 2, 3
    assert stats.alpha == pytest.approx(2 / 3)
    assert stats.tokens_per_round == pytest.approx(3.0)
    assert stats.alpha_by_position() == [1.0, 1.0, 0.0]
    assert stats.as_dict()["alpha"] == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# The arithmetic
# ---------------------------------------------------------------------------


def test_expected_tokens_matches_the_closed_form() -> None:
    for alpha in (0.0, 0.3, 0.7, 0.9):
        for gamma in (1, 2, 4, 8):
            direct = sum(alpha**i for i in range(gamma + 1))
            assert expected_tokens_per_round(alpha, gamma) == pytest.approx(direct)
    assert expected_tokens_per_round(1.0, 5) == 6.0


def test_speedup_reproduces_the_chapters_numbers() -> None:
    """The figures Chapter 41 quotes, to the precision it quotes them."""
    assert speedup(0.7, 2, 0.1) == pytest.approx(1.83, abs=0.01)
    assert speedup(0.7, 4, 0.1) == pytest.approx(1.98, abs=0.01)
    assert speedup(0.7, 8, 0.1) == pytest.approx(1.78, abs=0.01)
    assert speedup(0.9, 4, 0.1) == pytest.approx(2.93, abs=0.01)
    assert speedup(0.9, 8, 0.1) == pytest.approx(3.40, abs=0.01)


def test_break_even_rises_with_draft_length() -> None:
    """Longer drafts buy more when they work and waste more when they do not."""
    assert break_even_alpha(2, 0.1) == pytest.approx(0.17, abs=0.01)
    assert break_even_alpha(4, 0.1) == pytest.approx(0.29, abs=0.01)
    assert break_even_alpha(8, 0.1) == pytest.approx(0.45, abs=0.01)
    assert break_even_alpha(4, 0.3) == pytest.approx(0.57, abs=0.01)


def test_optimal_gamma_depends_on_alpha() -> None:
    """The curves cross, so gamma cannot be chosen before alpha is measured."""
    assert optimal_gamma(0.5, 0.1) < optimal_gamma(0.9, 0.1)


def test_speedup_respects_its_own_ceiling() -> None:
    for alpha in (0.5, 0.8, 0.99):
        for gamma in (1, 4, 16):
            ceiling = (gamma + 1) / (1 + gamma * 0.1)
            assert speedup(alpha, gamma, 0.1) <= ceiling + 1e-9


def test_free_gamma_shrinks_with_batch() -> None:
    """The hardware bound is far above where the statistics allow, at batch 1,
    and it is the batch that eats the budget."""
    assert free_gamma_at_batch(1) >= 290
    assert free_gamma_at_batch(32) == int(BF16_RIDGE_H100 // 32) - 1
    assert not SpeculativeConfig(max_batch_size=8).enabled_at(16)
    assert SpeculativeConfig(max_batch_size=8).enabled_at(4)


# ---------------------------------------------------------------------------
# Tree verification
# ---------------------------------------------------------------------------


def test_build_tree_packs_shared_prefixes_once() -> None:
    nodes, paths = build_tree([[1, 2], [1, 3], [4, 5]])
    assert len(nodes) == 5                            # not 6: "1" is shared
    assert paths[0][0] == paths[1][0]
    assert nodes[paths[0][0]].parent == -1


def test_ancestor_mask_hides_siblings() -> None:
    """Each node attends to the shared prefix and its own chain, nothing else.

    Without that, two branches of the tree contaminate each other and the
    single verification pass scores continuations that were never proposed.
    """
    nodes, _ = build_tree([[1, 2], [1, 3], [4, 5]])
    mask = ancestor_mask(nodes, prefix_len=2)
    allowed = mask == 0.0
    assert allowed.shape == (2 + len(nodes), 2 + len(nodes))
    for i in range(len(nodes)):
        row = 2 + i
        assert bool(allowed[row, :2].all())           # the whole prefix
        assert bool(allowed[row, row])                # itself
    left, right = 2 + 1, 2 + 3                        # "2" under "1", and "4"
    assert not bool(allowed[left, right])
    assert not bool(allowed[right, left])


def test_tree_verification_matches_sequential_under_a_fixed_seed() -> None:
    """A one-candidate tree must reduce exactly to sequential verification.

    Same seed, same random draws, same tokens. If they differ, the tree
    descent is consuming randomness in a different order, which is the shape
    of bug that makes the tree path subtly non-equivalent.
    """
    gen_seed = 31
    p_root = torch.softmax(torch.randn(VOCAB, generator=torch.Generator().manual_seed(1)), -1)
    p_nodes = [
        torch.softmax(
            torch.randn(VOCAB, generator=torch.Generator().manual_seed(10 + i)), -1
        )
        for i in range(2)
    ]
    q_nodes = [
        torch.softmax(
            torch.randn(VOCAB, generator=torch.Generator().manual_seed(20 + i)) * 4, -1
        )
        for i in range(2)
    ]
    candidate = [1, 3]
    nodes = [
        TreeNode(token=candidate[0], parent=-1, depth=0),
        TreeNode(token=candidate[1], parent=0, depth=1),
    ]

    verifier = TreeVerifier(
        SpeculativeConfig(), torch.Generator().manual_seed(gen_seed)
    )
    tree_out = verifier.verify(nodes, p_root, p_nodes, q_nodes)

    gen = torch.Generator().manual_seed(gen_seed)
    seq_out: list[int] = []
    p = p_root
    for depth, node in enumerate(nodes):
        ok, tok = accept_or_resample(p, q_nodes[depth], node.token, generator=gen)
        seq_out.append(tok)
        if not ok:
            break
        p = p_nodes[depth]
    else:
        seq_out.append(int(torch.multinomial(p, 1, generator=gen)))

    assert tree_out == seq_out


def test_tree_verification_preserves_the_target_distribution() -> None:
    """Several siblings at one position, and the output is still ``p``.

    Each rejection subtracts the rejected proposal from the target and
    renormalizes, so the residual after the last sibling is exactly what the
    sequential test would have sampled from.
    """
    gen = torch.Generator().manual_seed(0)
    p_root = torch.softmax(torch.randn(VOCAB, generator=gen), dim=-1)
    q = torch.softmax(torch.randn(VOCAB, generator=gen) * 4, dim=-1)

    n = 20_000
    verifier = TreeVerifier(SpeculativeConfig(), gen)
    counts: Counter[tuple[int, ...]] = Counter()
    for _ in range(n):
        # The siblings must be independent draws from q for the scheme to be
        # exact. Top-k candidates are correlated by construction and give a
        # relaxation instead, which is documented on ``verify``.
        tokens = torch.multinomial(q, 3, replacement=True, generator=gen)
        nodes = [
            TreeNode(token=int(t), parent=-1, depth=0) for t in tokens
        ]
        p_nodes = [p_root] * len(nodes)
        q_nodes = [q] * len(nodes)
        counts[(verifier.verify(nodes, p_root, p_nodes, q_nodes)[0],)] += 1
    expected = {(i,): float(p_root[i]) for i in range(VOCAB)}
    assert chi_squared(counts, expected, n) < 30.0


def test_medusa_heads_draft_and_build_a_tree() -> None:
    from llmbook.optimize.medusa_heads import (
        MedusaConfig,
        MedusaHeads,
        medusa_loss,
        medusa_tree,
    )

    torch.manual_seed(0)
    cfg = MedusaConfig(n_heads=3, n_embd=16, vocab_size=VOCAB, top_k=2, tree_paths=4)
    heads = MedusaHeads(cfg).eval()
    with torch.no_grad():
        probs = heads.draft(torch.randn(16))
    assert probs.shape == (3, VOCAB)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(3))

    nodes, paths, draft_probs = medusa_tree(probs, cfg)
    assert len(paths) <= cfg.tree_paths
    assert len(draft_probs) == len(nodes)
    assert all(node.depth < cfg.n_heads for node in nodes)

    hidden = torch.randn(2, 8, 16)
    with torch.no_grad():
        logits = heads(hidden)
    assert logits.shape == (2, 3, 8, VOCAB)
    targets = torch.randint(0, VOCAB, (2, 8))
    assert float(medusa_loss(logits, targets)) > 0.0
