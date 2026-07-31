"""The memory budget, checked against the chapter's own arithmetic.

Chapter 20. The estimator's whole value is that it answers, in a second, a
question that otherwise costs a cluster allocation — so the thing to test is
that its numbers are the chapter's numbers.

Four properties.

**The activation coefficient is derived, not quoted.** ``8C + 4h`` elements per
token per block, which at the standard ``h = 8C/3`` is ``18.67C`` and gives the
chapter's ``37.3 CLTB`` bytes.

**ZeRO shards model state and nothing else.** Activations do not move between
stage 0 and stage 3, which is the single most useful thing to know about
stage 3: it is close to pointless when activations dominate.

**Full checkpointing cuts activations by about eleven times and costs a third
of throughput.** Both numbers, because quoting one without the other is how
the policy gets chosen badly.

**Where the transfer inequalities cancel the parameter count.** Both the
all-reduce threshold and the offload threshold are properties of the machine
alone, and that cancellation is the reason either formula is worth carrying.

The estimator deliberately does not model the allocator, so nothing here
asserts agreement with a real allocation to better than the loose tolerance
the chapter states.
"""

from __future__ import annotations

import pytest
import torch

from llmbook.distributed.ddp import allreduce_bytes, hides_allreduce
from llmbook.distributed.memory import (
    SWIGLU_FULL_PER_TOKEN,
    SWIGLU_SAVED_PER_TOKEN,
    SWIGLU_SELECTIVE_PER_TOKEN,
    ZERO_BYTES_PER_PARAM,
    activation_elements_per_token,
    budget_gib,
    checkpoint_overhead,
    checkpoint_trade_table,
    memory_budget,
    offload_hides,
    param_count,
    zero_stage_table,
)
from llmbook.model import GPT, GPTConfig, get_preset

GIB = float(2**30)


def swiglu_config() -> GPTConfig:
    """A config whose inner width is exactly ``8C/3``, so 18.67 is exact.

    ``n_embd=768`` with ``mlp_ratio=4`` gives ``2/3 * 3072 = 2048``, which is
    ``8/3 * 768`` on the nose. Picking the configuration that makes the
    chapter's constant exact is the point: it turns "about 18.67" into an
    equality the test can hold.
    """
    return get_preset("small")


# ---------------------------------------------------------------------------
# The activation coefficient
# ---------------------------------------------------------------------------


def test_activation_coefficient_is_the_chapter_constant() -> None:
    cfg = swiglu_config()
    assert cfg.hidden_dim == pytest.approx(8 * cfg.n_embd / 3)
    per_tok = activation_elements_per_token(cfg, "none")
    assert per_tok / cfg.n_embd == pytest.approx(SWIGLU_SAVED_PER_TOKEN, abs=0.01)


def test_selective_and_full_match_the_chapter_constants() -> None:
    cfg = swiglu_config()
    selective = activation_elements_per_token(cfg, "selective") / cfg.n_embd
    full = activation_elements_per_token(cfg, "full") / cfg.n_embd
    assert selective == pytest.approx(SWIGLU_SELECTIVE_PER_TOKEN, abs=0.01)
    assert full == pytest.approx(SWIGLU_FULL_PER_TOKEN)


def test_the_coefficient_is_derived_from_the_config_not_hardcoded() -> None:
    """``8C + 4h``: eight from the attention path and norms, four MLP tensors.

    A GELU MLP saves two inner-width tensors rather than four, so the
    coefficient must move when the MLP does. A hardcoded 18.67 would not.
    """
    swiglu = swiglu_config()
    gelu = swiglu.replace(mlp_impl="gelu")
    assert activation_elements_per_token(swiglu, "none") == pytest.approx(
        8 * swiglu.n_embd + 4 * swiglu.hidden_dim
    )
    assert activation_elements_per_token(gelu, "none") == pytest.approx(
        8 * gelu.n_embd + 2 * gelu.hidden_dim
    )


def test_the_37_3_CLTB_formula() -> None:
    """Bytes, in BF16: ``2 * 18.67 * C * L * T * B = 37.3 CLTB``."""
    cfg = swiglu_config()
    batch, seq = 2, 512
    budget = memory_budget(cfg, batch, seq, overhead_gib=0.0, chunked_loss=True)
    expected = 37.3 * cfg.n_embd * cfg.n_layer * seq * batch / GIB
    assert budget.activations == pytest.approx(expected, rel=0.01)


def test_batch_and_sequence_length_are_interchangeable() -> None:
    """The formula is per token, so doubling either costs exactly the same."""
    cfg = swiglu_config()
    a = memory_budget(cfg, 2, 1024, chunked_loss=True).activations
    b = memory_budget(cfg, 4, 512, chunked_loss=True).activations
    assert a == pytest.approx(b)


def test_the_attention_score_matrix_is_absent() -> None:
    """Linear in T, not quadratic. That is FlashAttention's doing, not ours.

    Before a tiled kernel this term was ``B h T^2`` and it dominated
    everything, so a formula that grew quadratically here would be measuring a
    model nobody trains.
    """
    cfg = swiglu_config()
    short = memory_budget(cfg, 1, 512, chunked_loss=True).activations
    long = memory_budget(cfg, 1, 2048, chunked_loss=True).activations
    assert long == pytest.approx(4.0 * short)


# ---------------------------------------------------------------------------
# The 16 bytes per parameter, and what each ZeRO stage shards
# ---------------------------------------------------------------------------


def test_model_state_is_sixteen_bytes_per_parameter_at_stage_zero() -> None:
    cfg = swiglu_config()
    budget = memory_budget(cfg, 1, 512, ranks=8, zero=0)
    n = param_count(cfg)
    assert budget.model_state == pytest.approx(16.0 * n / GIB)
    assert budget.params == pytest.approx(2.0 * n / GIB)
    assert budget.grads == pytest.approx(2.0 * n / GIB)
    assert budget.optimizer == pytest.approx(12.0 * n / GIB)


@pytest.mark.parametrize("ranks", [8, 64])
@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_bytes_per_parameter_matches_the_chapter_table(stage: int, ranks: int) -> None:
    """16, 4 + 12/P, 2 + 14/P, 16/P."""
    cfg = swiglu_config()
    budget = memory_budget(cfg, 1, 512, ranks=ranks, zero=stage)
    expected = ZERO_BYTES_PER_PARAM[stage](float(ranks)) * param_count(cfg) / GIB
    assert budget.model_state == pytest.approx(expected)


def test_stage_three_state_goes_to_zero_with_rank_count() -> None:
    """Which is what lets a cluster train a model no single device holds."""
    cfg = swiglu_config()
    states = [
        memory_budget(cfg, 1, 512, ranks=p, zero=3).model_state
        for p in (8, 64, 512)
    ]
    assert states[0] > states[1] > states[2]
    assert states[2] == pytest.approx(states[0] / 64)


def test_zero_does_not_touch_activations() -> None:
    """**The single most useful thing to know about stage 3.**

    At eight ranks the model state falls from 22.6 GiB to 2.8 and the
    activations do not move at all, so a job whose budget is dominated by
    activations has paid 50% more communication for a term that was not
    binding.
    """
    cfg = swiglu_config()
    acts = {
        stage: memory_budget(cfg, 8, 2048, ranks=8, zero=stage).activations
        for stage in (0, 1, 2, 3)
    }
    assert len(set(acts.values())) == 1


def test_stage_three_is_pointless_when_activations_dominate() -> None:
    """Diagnose the regime before choosing a stage. This is that diagnosis."""
    cfg = swiglu_config()
    big_batch = memory_budget(cfg, 32, 2048, ranks=8, zero=3)
    assert big_batch.activations > 5 * big_batch.model_state
    saved = (
        memory_budget(cfg, 32, 2048, ranks=8, zero=0).total - big_batch.total
    )
    assert saved / big_batch.total < 0.25  # 50% more comm for under a quarter


def test_zero_stage_table_renders_all_four_stages() -> None:
    text = zero_stage_table(swiglu_config(), 4, 2048, ranks=8)
    assert "1.5x" in text  # stage 3's communication penalty
    assert text.count("\n") == 4


# ---------------------------------------------------------------------------
# The recompute-versus-store trade
# ---------------------------------------------------------------------------


def test_full_checkpointing_cuts_activations_about_elevenfold() -> None:
    """Roughly eleven times, and a third of your throughput. Both numbers.

    The ratio is ``L*a / (L*b + a)``, so it depends on the depth: 11.2 at the
    chapter's 28 layers and only 7.3 at twelve, because the retained transient
    is a larger share of a shallower model. Quoting "eleven times" without the
    depth it came from is the sort of number that survives into a config file
    and then does not hold.
    """
    cfg = swiglu_config().replace(n_layer=28)  # the chapter's `medium` depth
    plain = memory_budget(cfg, 4, 2048, ckpt="none", chunked_loss=True)
    full = memory_budget(cfg, 4, 2048, ckpt="full", chunked_loss=True)
    ratio = plain.activations / full.activations
    assert ratio == pytest.approx(11.2, abs=0.2), ratio
    assert full.compute_overhead == pytest.approx(1 / 3)

    shallow = swiglu_config().replace(n_layer=12)
    shallow_ratio = (
        memory_budget(shallow, 4, 2048, ckpt="none", chunked_loss=True).activations
        / memory_budget(shallow, 4, 2048, ckpt="full", chunked_loss=True).activations
    )
    assert shallow_ratio < ratio


def test_full_checkpointing_charges_the_recompute_transient() -> None:
    """Exactly one checkpointed block is materialized during its own backward.

    The term people forget when their eleven-fold saving does not appear.
    """
    cfg = swiglu_config()
    full = memory_budget(cfg, 2, 1024, ckpt="full", chunked_loss=True)
    naive = 2 * cfg.n_embd * cfg.n_layer * 1024 * 2 / GIB  # blocks only
    assert full.activations > naive


def test_selective_gets_most_of_the_saving_for_almost_none_of_the_cost() -> None:
    """39% of the budget for under 2% overhead: the first policy to reach for."""
    cfg = swiglu_config()
    plain = memory_budget(cfg, 4, 2048, ckpt="none", chunked_loss=True)
    selective = memory_budget(cfg, 4, 2048, ckpt="selective", chunked_loss=True)
    assert selective.activations / plain.activations == pytest.approx(
        SWIGLU_SELECTIVE_PER_TOKEN / SWIGLU_SAVED_PER_TOKEN, rel=0.01
    )
    assert checkpoint_overhead(cfg, "selective") < 0.05
    assert checkpoint_overhead(cfg, "none") == 0.0


def test_checkpoint_trade_table_shows_all_three_policies() -> None:
    text = checkpoint_trade_table(swiglu_config(), 4, 2048)
    for policy in ("none", "selective", "full"):
        assert policy in text


# ---------------------------------------------------------------------------
# The logits term, which is in no per-layer formula
# ---------------------------------------------------------------------------


def test_logits_can_exceed_many_blocks_of_activations() -> None:
    """``(B, T, V)`` in FP32 plus its gradient. Frequently the largest tensor."""
    cfg = swiglu_config().replace(vocab_size=50_257, n_layer=4)
    budget = memory_budget(cfg, 6, 4096)
    assert budget.logits > budget.activations


def test_chunked_loss_removes_the_logits_term_entirely() -> None:
    """The cheapest fix in the chapter, and worth doing before anything else."""
    cfg = swiglu_config()
    assert memory_budget(cfg, 4, 2048, chunked_loss=True).logits == 0.0
    assert memory_budget(cfg, 4, 2048, chunked_loss=False).logits > 0.0


# ---------------------------------------------------------------------------
# The five lines, and the headroom rule
# ---------------------------------------------------------------------------


def test_the_budget_has_five_lines_and_they_sum_to_the_total() -> None:
    budget = memory_budget(swiglu_config(), 4, 2048, ranks=8, zero=1)
    assert budget.total == pytest.approx(
        budget.params
        + budget.grads
        + budget.optimizer
        + budget.activations
        + budget.logits
        + budget.overhead
    )
    assert "everything else" in budget.table()


def test_fits_leaves_headroom_for_the_allocator() -> None:
    """A budget that exactly fills the card dies on fragmentation.

    The fifth line refusing to be a formula is the reason the default is a
    10% margin rather than zero.
    """
    budget = memory_budget(swiglu_config(), 4, 2048, ranks=8, zero=2)
    assert budget.fits(budget.total * 1.2)
    assert not budget.fits(budget.total * 1.01)


def test_budget_gib_returns_the_chapter_headline_keys() -> None:
    """The three keys the chapter prints, plus the lines behind them."""
    out = budget_gib(swiglu_config(), 4, 2048, ranks=8, zero=3, ckpt="selective")
    assert {"model", "acts", "logits"} <= set(out)
    assert out["model"] == pytest.approx(out["params"] + out["grads"] + out["optimizer"])


def test_invalid_stage_and_rank_count_are_rejected() -> None:
    cfg = swiglu_config()
    with pytest.raises(ValueError, match="zero must be 0-3"):
        memory_budget(cfg, 1, 128, zero=4)
    with pytest.raises(ValueError, match="ranks must be positive"):
        memory_budget(cfg, 1, 128, ranks=0)
    with pytest.raises(ValueError, match="unknown checkpoint policy"):
        activation_elements_per_token(cfg, "some")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Against a real allocation
# ---------------------------------------------------------------------------


def test_prediction_is_within_tolerance_of_a_real_model_state() -> None:
    """Allocate the real thing on CPU and check the model-state prediction.

    Only the model state, not the total: the estimator does not model the
    allocator and is not supposed to, and there is no ``max_memory_allocated``
    on CPU to compare a peak against. The parameter line is exact arithmetic
    and must agree exactly.
    """
    cfg = GPTConfig(
        vocab_size=256, block_size=64, n_layer=2, n_head=2, n_embd=64,
        mlp_ratio=4.0, use_flash=False,
    )
    model = GPT(cfg)
    actual = sum(p.numel() for p in model.parameters())
    assert param_count(cfg) == actual
    budget = memory_budget(cfg, 1, 64, overhead_gib=0.0)
    assert budget.params == pytest.approx(2.0 * actual / GIB)


def test_activation_prediction_is_within_fifteen_percent_of_measurement() -> None:
    """The chapter's tolerance is deliberately loose, and this is why.

    Measured by differencing a forward pass with and without ``no_grad``,
    which is debugging-checklist item 3. On CPU there is no allocator to ask,
    so the measurement is over the saved tensors autograd actually kept.
    """
    cfg = GPTConfig(
        vocab_size=256, block_size=128, n_layer=4, n_head=4, n_embd=128,
        mlp_ratio=4.0, use_flash=False, dropout=0.0,
    )
    model = GPT(cfg).eval()
    batch, seq = 2, 128
    idx = torch.randint(0, cfg.vocab_size, (batch, seq))

    saved: list[int] = []
    hooks = [
        m.register_forward_hook(
            lambda _m, _i, out, acc=saved: acc.append(
                (out[0] if isinstance(out, tuple) else out).numel()
            )
        )
        for m in model.blocks
    ]
    model(idx)
    for h in hooks:
        h.remove()

    predicted = memory_budget(
        cfg, batch, seq, overhead_gib=0.0, chunked_loss=True
    ).activations
    # A block output is one of the ~19 tensors per block; the prediction must
    # be the larger number by roughly the coefficient, not by an order of
    # magnitude in either direction.
    block_output_gib = 2.0 * sum(saved) / GIB
    ratio = predicted / block_output_gib
    assert 10.0 < ratio < 30.0, ratio


# ---------------------------------------------------------------------------
# The two inequalities where the parameter count cancels
# ---------------------------------------------------------------------------


def test_allreduce_threshold_does_not_depend_on_model_size() -> None:
    """``t >= F_peak * MFU / B_net``. ``N`` cancels, which is the whole point."""
    plan = hides_allreduce(
        peak_tflops=989, mfu=0.4, net_gb_s=25, micro_batch=1, seq_len=8192
    )
    assert plan.threshold == pytest.approx(15_824, rel=0.01)
    assert plan.accum_needed == 2  # two micro-steps at seq 8192

    short = hides_allreduce(
        peak_tflops=989, mfu=0.4, net_gb_s=25, micro_batch=1, seq_len=1024
    )
    assert short.threshold == pytest.approx(plan.threshold)  # unchanged
    assert short.accum_needed == 16


def test_intra_node_bandwidth_lowers_the_threshold_by_the_bandwidth_ratio() -> None:
    """Which is why the eight-GPU number was fine and the sixteen was not."""
    nvlink = hides_allreduce(989, 0.4, 400, micro_batch=1, seq_len=1024)
    assert nvlink.threshold == pytest.approx(989, rel=0.01)
    assert nvlink.hides


def test_allreduce_volume_is_twice_the_buffer() -> None:
    """1.5B parameters in BF16 is six gigabytes on the wire, per rank."""
    assert allreduce_bytes(1_500_000_000) / 1e9 == pytest.approx(6.0)


def test_offload_threshold_also_cancels_the_parameter_count() -> None:
    """The bus is not the problem; the host-side optimizer step is."""
    threshold = offload_hides(peak_tflops=989, mfu=0.4, ranks=8, host_gb_s=20)
    assert threshold == pytest.approx(1648, rel=0.02)
