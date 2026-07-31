"""Pruning: the pattern, the shapes, and the mask that must not drift.

Chapter 40 (Pruning and Sparsity).

Four properties:

* ``two_four_mask`` keeps exactly two of every four along the reduction axis,
  because that is what the hardware's pattern *is* and a mask that is merely
  50% sparse on average will be silently rejected by the sparse kernel;
* structured removal preserves the output shape, and a pruned-and-shrunk MLP
  matches the masked-but-unshrunk one to floating-point tolerance, which is
  the correctness contract of the index arithmetic;
* the mask survives a hundred optimizer steps with weight decay enabled,
  which is the re-growth bug caught mechanically rather than noticed later
  as "we shipped a 43%-sparse model that claimed to be 50%";
* recovery fine-tuning against the unpruned teacher beats no recovery, which
  is the only claim that justifies the recovery stage existing.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from llmbook.model import GPT, GPTConfig
from llmbook.model.block import Block
from llmbook.optimize.prune import (
    MaskSet,
    PruneReport,
    activation_score,
    channel_scores,
    drop_layers,
    layer_importance,
    magnitude_score,
    measure_sparsity,
    n_m_mask,
    nm_bytes_ratio,
    prune_ffn_channels,
    prune_kv_heads,
    shrink_in,
    shrink_out,
    two_four_mask,
    unstructured_mask,
)
from llmbook.optimize.recover import RecoveryConfig, distillation_loss, recover


def tiny_config(**kw: object) -> GPTConfig:
    base = {
        "vocab_size": 97,
        "block_size": 32,
        "n_layer": 2,
        "n_head": 4,
        "n_kv_head": 2,
        "attn_impl": "gqa",
        "n_embd": 32,
        "dropout": 0.0,
        "use_flash": False,
    }
    base.update(kw)
    return GPTConfig(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------


def test_two_four_keeps_exactly_two_of_every_four() -> None:
    torch.manual_seed(0)
    w = torch.randn(16, 64)
    mask = two_four_mask(w, w.abs())
    groups = mask.reshape(16, 16, 4).sum(dim=-1)
    assert torch.equal(groups, torch.full_like(groups, 2))


@pytest.mark.parametrize(("n", "m"), [(1, 4), (2, 4), (2, 8), (4, 8)])
def test_n_m_keeps_exactly_n_of_every_m(n: int, m: int) -> None:
    torch.manual_seed(0)
    w = torch.randn(8, 64)
    mask = n_m_mask(w, w.abs(), n, m)
    groups = mask.reshape(8, 64 // m, m).sum(dim=-1)
    assert torch.equal(groups, torch.full_like(groups, n))


def test_n_m_keeps_the_highest_scoring_of_each_group() -> None:
    """The pattern is the hardware's; the content is whatever saliency you
    believe in. Passing a different score must change which weights survive."""
    w = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    by_magnitude = two_four_mask(w, w.abs())
    assert by_magnitude.tolist() == [[False, False, True, True]]
    reversed_score = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    by_activation = two_four_mask(w, reversed_score)
    assert by_activation.tolist() == [[True, True, False, False]]


def test_two_four_rejects_a_bad_shape() -> None:
    with pytest.raises(AssertionError, match="multiple of 4"):
        two_four_mask(torch.randn(4, 6), torch.randn(4, 6))


def test_nm_byte_ratio_is_the_number_from_the_hook() -> None:
    """0.5625, so 1.78x -- against 4-bit quantization's 3.76x. That comparison
    is the chapter's whole ordering argument, so it is a test."""
    assert nm_bytes_ratio(2, 4, 16) == pytest.approx(0.5625)
    int4_g128 = 4.125 / 16
    assert int4_g128 < nm_bytes_ratio(2, 4, 16)


def test_unstructured_floor_protects_a_small_layer() -> None:
    """A global threshold meeting a systematically small layer would empty it."""
    torch.manual_seed(0)
    scores = {
        "big": torch.rand(100, 100) + 1.0,       # all scores above 1
        "small": torch.rand(10, 10) * 0.01,      # all scores near zero
    }
    masks = unstructured_mask(scores, sparsity=0.5, floor=0.6)
    removed = {k: float((~m).float().mean()) for k, m in masks.items()}
    assert removed["small"] <= 0.6 + 1e-6
    assert removed["small"] > 0.0


def test_activation_score_reweights_by_channel_norm() -> None:
    """A modest weight on a loud channel outranks a large one on a quiet one."""
    w = torch.tensor([[1.0, 3.0]])
    x = torch.tensor([[10.0, 0.01], [10.0, 0.01]])
    plain = magnitude_score(w)
    aware = activation_score(w, x)
    assert plain[0, 1] > plain[0, 0]             # magnitude prefers column 1
    assert aware[0, 0] > aware[0, 1]             # salience prefers column 0


def test_channel_scores_reduce_to_one_per_unit() -> None:
    torch.manual_seed(0)
    w = torch.randn(12, 20)
    assert channel_scores(magnitude_score(w), axis=0).shape == (20,)
    assert channel_scores(magnitude_score(w), axis=1).shape == (12,)


# ---------------------------------------------------------------------------
# Structured removal
# ---------------------------------------------------------------------------


def test_shrink_out_and_in_are_inverse_views() -> None:
    torch.manual_seed(0)
    layer = nn.Linear(8, 6, bias=True)
    idx = torch.tensor([0, 2, 4])
    smaller = shrink_out(layer, idx)
    assert smaller.weight.shape == (3, 8)
    assert smaller.bias is not None and smaller.bias.shape == (3,)
    narrower = shrink_in(layer, torch.tensor([1, 3]))
    assert narrower.weight.shape == (6, 2)


def test_structured_pruning_preserves_output_shape() -> None:
    torch.manual_seed(0)
    cfg = tiny_config()
    block = Block(cfg, 0).eval()
    x = torch.randn(2, 5, cfg.n_embd)
    hidden = block.mlp.down_proj.in_features
    keep = torch.zeros(hidden, dtype=torch.bool)
    keep[: hidden // 2] = True
    prune_ffn_channels(block, keep)
    with torch.no_grad():
        out, _ = block(x)
    assert out.shape == (2, 5, cfg.n_embd)
    assert block.mlp.down_proj.in_features == hidden // 2
    assert block.mlp.hidden_dim == hidden // 2


def test_shrunk_mlp_matches_masked_mlp() -> None:
    """The correctness contract of structured removal.

    Zeroing the pruned hidden channels and physically deleting them must
    compute the same function. Any real difference means the index arithmetic
    is wrong, and it will show up as a model that is subtly worse rather than
    as a crash.
    """
    torch.manual_seed(0)
    cfg = tiny_config()
    block = Block(cfg, 0).eval()
    x = torch.randn(2, 5, cfg.n_embd)
    hidden = block.mlp.down_proj.in_features
    keep = torch.zeros(hidden, dtype=torch.bool)
    keep[::2] = True

    masked = Block(cfg, 0).eval()
    masked.load_state_dict(block.state_dict())
    with torch.no_grad():
        masked.mlp.down_proj.weight.mul_(keep.to(torch.float32).unsqueeze(0))
        want, _ = masked(x)

    prune_ffn_channels(block, keep)
    with torch.no_grad():
        got, _ = block(x)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_pruning_kv_heads_takes_the_whole_query_group() -> None:
    """With grouped-query attention the index sets are coupled: dropping a
    key-value head drops the query heads attached to it, and the resulting
    counts still have to divide."""
    torch.manual_seed(0)
    cfg = tiny_config(n_head=4, n_kv_head=2, attn_impl="gqa")
    block = Block(cfg, 0).eval()
    attn = block.attn
    assert attn.n_head == 4 and attn.n_kv_head == 2

    keep = torch.tensor([True, False])
    prune_kv_heads(attn, keep)
    assert attn.n_kv_head == 1
    assert attn.n_head == 2                      # the whole group went
    assert attn.n_head % attn.n_kv_head == 0
    with torch.no_grad():
        out, _ = block(torch.randn(2, 5, cfg.n_embd))
    assert out.shape == (2, 5, cfg.n_embd)


def test_dropping_layers_renumbers_the_cache_indices() -> None:
    """A block whose ``layer_idx`` still points at its old slot reads another
    layer's KV cache, which is a wrong answer rather than a crash."""
    torch.manual_seed(0)
    cfg = tiny_config(n_layer=4)
    model = GPT(cfg).eval()
    kept = drop_layers(model.blocks, [1])
    assert len(kept) == 3
    assert [b.layer_idx for b in kept] == [0, 1, 2]
    assert [b.attn.layer_idx for b in kept] == [0, 1, 2]


def test_layer_importance_ranks_blocks() -> None:
    torch.manual_seed(0)
    cfg = tiny_config(n_layer=3)
    model = GPT(cfg).eval()
    scores = layer_importance(model.blocks, torch.randn(1, 6, cfg.n_embd))
    assert scores.shape == (3,)
    assert bool((scores >= 0).all())


# ---------------------------------------------------------------------------
# The re-growth bug
# ---------------------------------------------------------------------------


def test_mask_survives_a_hundred_steps_with_weight_decay() -> None:
    """Momentum plus weight decay revive pruned weights. Re-apply every step.

    The control half of this test is the point: without the re-application the
    same run drifts off the target sparsity, so a passing assertion here is
    evidence the hook is doing something rather than that the optimizer is
    harmless.
    """
    torch.manual_seed(0)
    layer = nn.Linear(16, 16, bias=False)
    mask = two_four_mask(layer.weight.data, layer.weight.data.abs())
    with torch.no_grad():
        layer.weight.mul_(mask)
    masks = MaskSet({"weight": mask})

    opt = torch.optim.SGD(layer.parameters(), lr=0.1, momentum=0.9, weight_decay=0.1)
    x = torch.randn(32, 16)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        layer(x).pow(2).mean().backward()
        opt.step()
        masks.apply(layer)
    assert masks.overall_sparsity(layer) == pytest.approx(0.5)
    groups = (layer.weight.data != 0).reshape(16, 4, 4).sum(dim=-1)
    assert torch.equal(groups, torch.full_like(groups, 2))

    # And the control: the same run without re-application drifts.
    torch.manual_seed(0)
    loose = nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        loose.weight.mul_(mask)
    opt = torch.optim.SGD(loose.parameters(), lr=0.1, momentum=0.9, weight_decay=0.1)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        loose(x).pow(2).mean().backward()
        opt.step()
    assert float((loose.weight.data == 0).float().mean()) < 0.5


def test_measure_sparsity_reports_per_tensor() -> None:
    """Measure it from the weights. Never trust the ratio you asked for."""
    w = torch.zeros(4, 4)
    w[0, 0] = 1.0
    assert measure_sparsity({"w": w})["w"] == pytest.approx(15 / 16)


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------


def test_distillation_loss_is_zero_for_identical_logits() -> None:
    torch.manual_seed(0)
    logits = torch.randn(8, 32)
    assert float(distillation_loss(logits, logits, 2.0)) == pytest.approx(0.0, abs=1e-6)


def test_recovery_beats_no_recovery() -> None:
    """The only claim that justifies the recovery stage.

    A pruned student is distilled from its unpruned parent for a short run;
    its agreement with the teacher must improve. Measured as the distillation
    loss itself, because that is exactly the quantity recovery optimizes and
    a downstream score at this scale would be noise.
    """
    torch.manual_seed(0)
    cfg = tiny_config()
    teacher = GPT(cfg).eval()
    student = GPT(cfg)
    student.load_state_dict(teacher.state_dict())

    # 1:4 across every projection, which is a large enough perturbation that
    # the recovery has something to recover. At 2:4 on one matrix the tiny
    # model's logits barely move and the test would measure noise.
    masks = MaskSet()
    for name, param in student.named_parameters():
        if param.dim() != 2 or "embed" in name or "lm_head" in name:
            continue
        mask = n_m_mask(param.data, param.data.abs(), 1, 4)
        with torch.no_grad():
            param.mul_(mask)
        masks.add(name, mask)
    assert masks.masks, "the test needs at least one masked tensor"

    ids = torch.randint(0, cfg.vocab_size, (4, 16))
    targets = torch.randint(0, cfg.vocab_size, (4, 16))

    def gap(model: GPT) -> float:
        with torch.no_grad():
            s = model(ids).logits.reshape(-1, cfg.vocab_size)
            t = teacher(ids).logits.reshape(-1, cfg.vocab_size)
        return float(distillation_loss(s, t, 2.0))

    before = gap(student)
    trace = recover(
        student,
        teacher,
        [(ids, targets)] * 40,
        masks,
        RecoveryConfig(data_mixture="pretraining-like", lr=1e-2, log_every=10),
    )
    after = gap(student)
    assert after < before
    assert trace, "recovery must log its sparsity trace"
    # And the mask held throughout, which is what makes the number meaningful.
    assert masks.overall_sparsity(student) == pytest.approx(0.75)


def test_recovery_respects_the_token_budget() -> None:
    torch.manual_seed(0)
    cfg = tiny_config()
    teacher = GPT(cfg).eval()
    student = GPT(cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    batches = [(ids, ids)] * 100
    trace = recover(
        student,
        teacher,
        batches,
        None,
        RecoveryConfig(data_mixture="test", token_budget=48, log_every=1),
    )
    assert trace[-1].tokens <= 48 + ids.numel()


def test_prune_report_carries_all_three_numbers() -> None:
    """A post-recovery score alone describes the method plus an unstated
    amount of training. Three numbers or it is not interpretable."""
    report = PruneReport(
        granularity="2:4",
        sparsity=0.5,
        post_prune_score=0.41,
        recovery_tokens=50_000_000,
        post_recovery_score=0.58,
        eval_config_hash="deadbeef",
    )
    payload = report.as_dict()
    assert payload["recovery_gain"] == pytest.approx(0.17)
    assert payload["recovery_tokens"] == 50_000_000
    assert payload["eval_config"] == "deadbeef"


# ---------------------------------------------------------------------------
# The CLI driver
# ---------------------------------------------------------------------------


def test_benchmark_reports_no_speedup_without_sparse_tensor_cores() -> None:
    """The honest answer on a CPU, and the chapter's point rather than a bug.

    Zeros in a dense tensor cost exactly what any other number costs. Run this
    on your own card before pruning a whole model, not after.
    """
    from llmbook.optimize.prune import benchmark_pattern

    out = benchmark_pattern("2:4", device="cpu")
    assert "byte ratio       0.5625" in out
    assert "1.78x bandwidth" in out
    assert "no sparse tensor cores" in out
    assert "3.76x byte reduction" in out


def test_run_writes_all_three_numbers(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    from llmbook.optimize.prune import run

    summary = run(
        {
            "config": "tiny",
            "pattern": "2:4",
            "out": str(tmp_path / "p"),
            "recover_steps": 5,
        },
        recover=True,
    )
    assert "measured sparsity 0.5000" in summary
    payload = json.loads((tmp_path / "p" / "prune_report.json").read_text())
    for key in (
        "post_prune_score",
        "recovery_tokens",
        "post_recovery_score",
        "recovery_gain",
    ):
        assert key in payload
    assert payload["teacher_state_hash"]
    assert payload["measured_sparsity"]


def test_dry_run_writes_nothing_and_names_the_worst_layer() -> None:
    from llmbook.optimize.prune import run

    out = run({"config": "tiny", "pattern": "unstructured", "sparsity": 0.5},
              dry_run=True)
    assert "dry run: nothing written" in out
    assert "most sparse" in out
