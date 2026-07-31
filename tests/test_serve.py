"""The serving contract: scheduler, API surface, streaming, limits, rollout.

Chapters 34 (sampling), 36 (the engine), 37 (the API).

The four scheduler properties Chapter 36 names:

* a queued request enters on the same step a finished one leaves, because
  retiring happens before admission;
* no step exceeds the chunked-prefill budget regardless of prompt length;
* a sequence preempted mid-generation and resumed produces the same tokens as
  an uninterrupted run, which is Chapter 35's equivalence property extended to
  the scheduler;
* one ``StepMetrics`` per step including empty ones, because a gap in the
  series is indistinguishable from a stall.

And the four API contracts from Chapter 37: the response schema validates,
the SSE frames are well formed and terminate with ``[DONE]``, a request over
the context limit is rejected *before* the engine sees it, and a disconnect
frees the KV blocks and still writes the usage entry.

Everything runs against the app object with a test client, on CPU, with no GPU,
no network, and no listening socket.
"""

from __future__ import annotations

import asyncio
import json
import logging

import pytest
import torch

from llmbook.model import GPT, GPTConfig
from llmbook.serve.api import (
    FINISH_REASONS,
    ApiKeyStore,
    AsyncEngine,
    ByteBackedTokenizer,
    IncrementalDetokenizer,
    KeyInfo,
    Metrics,
    RateLimiter,
    ServerConfig,
    Usage,
    UsageLedger,
    context_length_error,
    create_app,
    final_delta,
    new_api_key,
)
from llmbook.serve.engine import (
    EngineConfig,
    InferenceEngine,
    Request,
    StepMetrics,
    plan_capacity,
    request_cost,
)
from llmbook.serve.rollout import (
    DegradationLadder,
    Gate,
    GateKind,
    RegistryEntry,
    RolloutController,
    RolloutState,
    ScalingSignals,
    WeightedRouter,
)
from llmbook.serve.sampler import SamplingParams, sample_from_logits
from llmbook.tokenizer.bpe import ByteTokenizer

pytest.importorskip("fastapi", reason="the serving extra is not installed")
from fastapi.testclient import TestClient


def tiny_config(**kw: object) -> GPTConfig:
    base = {
        "vocab_size": 256,
        "block_size": 256,
        "n_layer": 2,
        "n_head": 2,
        "n_embd": 32,
        "dropout": 0.0,
        "use_flash": False,
    }
    base.update(kw)
    return GPTConfig(**base)  # type: ignore[arg-type]


def build_engine(**kw: object) -> InferenceEngine:
    torch.manual_seed(0)
    model = GPT(tiny_config()).eval()
    defaults = {
        "max_tokens_per_step": 16,
        "max_running": 4,
        "block_size": 8,
        "n_blocks": 128,
        "max_model_len": 256,
    }
    defaults.update(kw)
    return InferenceEngine(model, EngineConfig(**defaults))  # type: ignore[arg-type]


@pytest.fixture()
def client() -> TestClient:
    engine = AsyncEngine(build_engine(), ByteTokenizer(), "llmbook-tiny")
    app = create_app(
        engine, ServerConfig(model_name="llmbook-tiny", context_length=256)
    )
    with TestClient(app) as test_client:
        test_client.app_engine = engine  # type: ignore[attr-defined]
        yield test_client


# ---------------------------------------------------------------------------
# Chapter 34: sampling
# ---------------------------------------------------------------------------


def test_temperature_zero_is_deterministic() -> None:
    """At temperature 0 sampling is exactly argmax, so the same logits give
    the same token every time.

    Note what this does *not* say: an end-to-end request is not thereby
    deterministic, because batching changes the reduction order and therefore
    changes the logits themselves.
    """
    torch.manual_seed(0)
    logits = torch.randn(4, 97)
    params = SamplingParams(temperature=0.0)
    first = sample_from_logits(logits, params)
    for _ in range(20):
        assert torch.equal(sample_from_logits(logits, params), first)
    torch.testing.assert_close(first, logits.argmax(dim=-1, keepdim=True))


def test_temperature_zero_ignores_the_seed() -> None:
    logits = torch.randn(2, 32)
    params = SamplingParams(temperature=0.0)
    a = sample_from_logits(logits, params, generator=torch.Generator().manual_seed(1))
    b = sample_from_logits(logits, params, generator=torch.Generator().manual_seed(2))
    assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# Chapter 36: the scheduler
# ---------------------------------------------------------------------------


def test_finished_frees_before_admit() -> None:
    """A queued request enters on the same step a finished one leaves.

    Reversing the two costs one step of latency per request for no reason, and
    it is invisible in every metric except this one.
    """
    engine = build_engine(max_running=1, max_tokens_per_step=8)
    params = SamplingParams(temperature=0.0, max_tokens=2)
    engine.add_request(Request("a", [1, 2, 3], params))
    engine.add_request(Request("b", [4, 5, 6], params))

    steps_with_both = 0
    while engine.has_work:
        before_finished = len(engine.finished)
        engine.step()
        if len(engine.finished) > before_finished and engine.running:
            # The step that retired one sequence also admitted the next.
            steps_with_both += 1
    assert steps_with_both >= 1
    assert len(engine.finished) == 2


@pytest.mark.parametrize("budget", [4, 8, 16])
def test_chunked_prefill_bounds_step_tokens(budget: int) -> None:
    """No step exceeds the budget, regardless of prompt length.

    That is what converts an unbounded inter-token-latency tail into a tunable
    constant: a 4,000-token prompt no longer shows up as a hole in every other
    user's stream.
    """
    engine = build_engine(max_tokens_per_step=budget, max_running=4)
    params = SamplingParams(temperature=0.0, max_tokens=3)
    for i, length in enumerate((60, 5, 33)):
        engine.add_request(Request(f"r{i}", list(range(1, length + 1)), params))
    engine.run_until_complete()

    assert engine.metrics, "the engine must emit metrics"
    for row in engine.metrics:
        assert row.n_prefill_tokens + row.n_running <= budget
    assert max(row.n_prefill_tokens for row in engine.metrics) > 0
    # A 60-token prompt could not have been prefilled in one step at any of
    # these budgets, so chunking really happened.
    assert sum(1 for row in engine.metrics if row.n_prefill_tokens > 0) > 1


def test_preempt_and_resume_is_equivalent() -> None:
    """Preempt a sequence mid-generation, resume it, and get the same tokens.

    Chapter 35's cache-equals-recompute property, extended to the scheduler.
    Recompute preemption re-prefills prompt plus everything generated so far,
    so the resumed sequence conditions on exactly the same prefix it would
    have had; if it does not, the output silently diverges after the first
    eviction and nothing in the metrics says so.
    """
    params = SamplingParams(temperature=0.0, max_tokens=12)
    prompts = [list(range(1, 9)), list(range(20, 28)), list(range(40, 48))]

    roomy = build_engine(block_size=4, n_blocks=64, max_running=3)
    for i, prompt in enumerate(prompts):
        roomy.add_request(Request(f"r{i}", prompt, params))
    roomy.run_until_complete()
    reference = {s.request.request_id: s.output_ids for s in roomy.finished.values()}
    assert roomy.total_preemptions == 0
    assert not roomy.has_work

    # The same work through a pool three sequences cannot all fit in. Twelve
    # blocks of four tokens is 48 token-slots against the 60 the three
    # sequences eventually want, so the scheduler has to evict somebody.
    tight = build_engine(
        block_size=4, n_blocks=12, max_running=3, admission_reserve_blocks=0
    )
    for i, prompt in enumerate(prompts):
        tight.add_request(Request(f"r{i}", prompt, params))
    tight.run_until_complete()
    got = {s.request.request_id: s.output_ids for s in tight.finished.values()}

    assert tight.total_preemptions > 0, "the tight pool must actually preempt"
    assert not tight.has_work
    assert got == reference
    assert any(s.n_preemptions > 0 for s in tight.finished.values())
    assert any(row.preempted > 0 for row in tight.metrics)


def test_metrics_emitted_every_step() -> None:
    """One record per step, including the empty ones.

    A gap in the series is indistinguishable from a stall, so the record is
    written from a context manager that the early return in ``step`` cannot
    skip past.
    """
    engine = build_engine()
    params = SamplingParams(temperature=0.0, max_tokens=2)
    engine.add_request(Request("a", [1, 2, 3], params))
    n = 0
    while engine.has_work:
        engine.step()
        n += 1
    engine.step()                                # a deliberately empty step
    n += 1
    assert len(engine.metrics) == n
    assert [row.step_id for row in engine.metrics] == list(range(n))
    assert isinstance(engine.metrics[-1], StepMetrics)
    assert engine.metrics[-1].n_running == 0
    assert all(row.step_seconds >= 0.0 for row in engine.metrics)


def test_kv_utilization_returns_to_zero() -> None:
    """Every block a finished sequence held goes back to the allocator."""
    engine = build_engine()
    params = SamplingParams(temperature=0.0, max_tokens=4)
    for i in range(3):
        engine.add_request(Request(f"r{i}", [1, 2, 3, 4], params))
    engine.run_until_complete()
    assert engine.kv_utilization() == 0.0
    assert engine.snapshot()["queue_depth"] == 0


def test_engine_refuses_a_request_it_can_never_serve() -> None:
    engine = build_engine(max_model_len=32)
    with pytest.raises(ValueError, match="but this model supports 32"):
        engine.add_request(
            Request("x", list(range(30)), SamplingParams(max_tokens=16))
        )


def test_abort_frees_blocks_and_retires_the_sequence() -> None:
    engine = build_engine()
    seq = engine.add_request(
        Request("a", [1, 2, 3, 4], SamplingParams(temperature=0.0, max_tokens=64))
    )
    engine.step()
    engine.step()
    assert engine.kv_utilization() > 0.0
    assert engine.abort(seq.seq_id)
    assert engine.kv_utilization() == 0.0
    assert engine.finished[seq.seq_id].finish_reason == "abort"
    assert not engine.abort(seq.seq_id)          # already gone


def test_capacity_plan_adds_headroom() -> None:
    """SLO to batch size to per-replica rate to replica count.

    The gap between the full-utilization count and the provisioned one is the
    difference between an SLO met at the 99th percentile and one met on
    average, because waiting time grows without bound as utilization
    approaches one.
    """
    plan = plan_capacity(
        itl_slo_s=0.025,
        demand_requests_per_s=30.0,
        mean_output_tokens=300,
        a=0.005,
        c=0.001,
        target_utilization=0.7,
    )
    assert plan.itl_ms <= 25.0 + 1e-6
    assert plan.replicas_with_headroom > plan.replicas_at_full


def test_output_tokens_cost_more_than_input_tokens() -> None:
    """The roofline, not a margin decision: a prefill token is amortized
    across a compute-bound burst and a decode token carries its share of a
    full weight sweep."""
    kw = {
        "replica_cost_per_hour": 4.0,
        "prefill_fraction": 0.3,
        "prefill_tokens_per_hour": 40_000_000.0,
        "decode_tokens_per_hour": 3_000_000.0,
    }
    long_prompt = request_cost(4000, 50, **kw)
    long_answer = request_cost(50, 4000, **kw)
    assert long_answer > long_prompt
    cached = request_cost(4000, 50, cached_prompt_tokens=3900, cached_discount=0.1, **kw)
    assert cached < long_prompt


# ---------------------------------------------------------------------------
# Chapter 37: detokenization
# ---------------------------------------------------------------------------


def test_incremental_detokenizer_never_emits_half_a_character() -> None:
    """A multi-byte character split across tokens must not become a diamond.

    This is the bug that appears *only* when streaming, which is what makes it
    confusing to diagnose: the non-streaming response for the same prompt is
    correct, because it decodes the whole byte string at once.
    """
    tok = ByteBackedTokenizer(ByteTokenizer())
    detok = IncrementalDetokenizer(tok)
    text = "héllo — 世界 👋 á"
    ids = ByteTokenizer().encode(text)
    out = "".join(detok.push(i) for i in ids)
    assert out + detok.flush() == text
    assert "�" not in out


@pytest.mark.parametrize(
    "text", ["ascii", "日本語のテキスト", "emoji 🎉🎊", "combining áé"]
)
def test_streamed_text_equals_whole_string_decode(text: str) -> None:
    tok = ByteBackedTokenizer(ByteTokenizer())
    detok = IncrementalDetokenizer(tok)
    ids = ByteTokenizer().encode(text)
    streamed = "".join(detok.push(i) for i in ids) + detok.flush()
    assert streamed == ByteTokenizer().decode(ids)


def test_final_delta_rejects_an_illegal_finish_reason() -> None:
    """``finish_reason`` takes four values and nothing else. Populating it
    with something almost right is worse than omitting it, because clients
    parse it confidently and are wrong silently."""
    for reason in FINISH_REASONS:
        assert final_delta("id", "m", reason)["choices"][0]["finish_reason"] == reason
    with pytest.raises(ValueError, match="finish_reason must be one of"):
        final_delta("id", "m", "done")


# ---------------------------------------------------------------------------
# Chapter 37: the API contract
# ---------------------------------------------------------------------------


def validate_chat_response(body: dict) -> None:
    """The published response schema, as an assertion rather than a comment."""
    assert body["object"] == "chat.completion"
    assert isinstance(body["id"], str) and body["id"]
    assert isinstance(body["created"], int)
    assert isinstance(body["model"], str) and body["model"]
    assert len(body["choices"]) == 1
    choice = body["choices"][0]
    assert choice["index"] == 0
    assert choice["message"]["role"] == "assistant"
    assert isinstance(choice["message"]["content"], str)
    assert choice["finish_reason"] in FINISH_REASONS
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["prompt_tokens"] > 0
    assert "cached_tokens" in usage["prompt_tokens_details"]


def test_openai_schema_contract(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "llmbook-tiny",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 6,
            "temperature": 0.0,
            # Fields we accept and ignore. Rejecting these with a 400 would
            # break clients for no benefit.
            "n": 1,
            "user": "someone",
            "response_format": {"type": "text"},
        },
    )
    assert response.status_code == 200
    validate_chat_response(response.json())
    assert response.headers["x-request-id"]


def test_response_names_the_model_that_served_it(client: TestClient) -> None:
    """Not the model that was asked for. Under Chapter 36's degradation ladder
    these differ, and echoing the request is a lie the client cannot detect."""
    engine = AsyncEngine(build_engine(), ByteTokenizer(), "llmbook-tiny")
    app = create_app(
        engine,
        ServerConfig(
            model_name="llmbook-tiny",
            served_model="llmbook-tiny-int4",
            context_length=256,
        ),
    )
    with TestClient(app) as degraded:
        body = degraded.post(
            "/v1/chat/completions",
            json={
                "model": "llmbook-tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 3,
            },
        ).json()
    assert body["model"] == "llmbook-tiny-int4"


def parse_sse(text: str) -> tuple[list[dict], bool]:
    """Split an SSE body into payloads, asserting the framing as it goes."""
    assert text.endswith("\n\n"), "every frame ends with a blank line"
    raw = [chunk for chunk in text.split("\n\n") if chunk]
    assert raw, "an empty stream is not a stream"
    saw_done = raw[-1] == "data: [DONE]"
    payloads = []
    for chunk in raw[:-1] if saw_done else raw:
        assert chunk.startswith("data: "), f"bad frame prefix: {chunk[:20]!r}"
        payloads.append(json.loads(chunk.removeprefix("data: ")))
    return payloads, saw_done


def test_stream_frames_are_wellformed(client: TestClient) -> None:
    """One role frame, at least one content frame, exactly one non-null
    finish_reason, a usage frame when asked for, and ``[DONE]`` last.

    The terminator is the fix for the chapter's opening bug: without it a
    finished response and a dropped connection are the same bytes on the wire,
    so the SDK retries and the user watches the answer regenerate.
    """
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "llmbook-tiny",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["cache-control"] == "no-cache"

    frames, saw_done = parse_sse(response.text)
    assert saw_done, "the stream must terminate with data: [DONE]"

    roles = [f for f in frames if f["choices"] and "role" in f["choices"][0]["delta"]]
    contents = [
        f for f in frames if f["choices"] and "content" in f["choices"][0]["delta"]
    ]
    finals = [
        f for f in frames if f["choices"] and f["choices"][0]["finish_reason"]
    ]
    usages = [f for f in frames if not f["choices"]]

    assert len(roles) == 1
    assert roles[0]["choices"][0]["delta"]["role"] == "assistant"
    assert len(contents) >= 1
    assert len(finals) == 1
    assert finals[0]["choices"][0]["finish_reason"] in FINISH_REASONS
    assert finals[0]["choices"][0]["delta"] == {}
    assert len(usages) == 1
    assert usages[0]["usage"]["completion_tokens"] > 0
    assert all(f["object"] == "chat.completion.chunk" for f in frames)
    assert len({f["id"] for f in frames}) == 1
    assert all(f["choices"][0]["index"] == 0 for f in frames if f["choices"])


def test_usage_frame_is_omitted_unless_requested(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "llmbook-tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": True,
        },
    )
    frames, saw_done = parse_sse(response.text)
    assert saw_done
    assert not [f for f in frames if not f["choices"]]


def test_streamed_text_matches_the_non_streaming_body(client: TestClient) -> None:
    """They must be byte-identical, which is what catches a detokenizer that
    merges or splits emissions."""
    payload = {
        "model": "llmbook-tiny",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "temperature": 0.0,
    }
    plain = client.post("/v1/chat/completions", json=payload).json()
    frames, _ = parse_sse(
        client.post("/v1/chat/completions", json={**payload, "stream": True}).text
    )
    streamed = "".join(
        f["choices"][0]["delta"]["content"]
        for f in frames
        if f["choices"] and "content" in f["choices"][0]["delta"]
    )
    assert streamed == plain["choices"][0]["message"]["content"]


def test_context_limit_rejects_before_prefill(client: TestClient) -> None:
    """400 naming the limit, and the engine received no submission.

    That last assertion is what proves validation runs before the GPU. A
    request that is admitted, prefilled, and only then fails has already cost
    you the prefill.
    """
    engine: AsyncEngine = client.app_engine  # type: ignore[attr-defined]
    before = engine.n_submitted
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "llmbook-tiny",
            "messages": [{"role": "user", "content": "x" * 400}],
            "max_tokens": 64,
        },
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "context_length_exceeded"
    assert error["param"] == "messages"
    # The message carries the limit, the observed value, and the shortfall.
    assert "256" in error["message"]
    assert "64" in error["message"]
    assert "Reduce either by at least" in error["message"]
    assert engine.n_submitted == before


def test_context_error_message_carries_all_three_numbers() -> None:
    err = context_length_error(n_prompt=7900, max_tokens=512, limit=8192)
    assert "8,192" in err.message
    assert "7,900" in err.message
    assert "512" in err.message
    assert "8,412" in err.message
    assert "220" in err.message


def test_unknown_model_is_a_404(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-nonexistent",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert response.status_code == 404
    assert response.json()["error"]["type"] == "model_not_found"


def test_out_of_range_parameters_are_rejected(client: TestClient) -> None:
    """A validator that accepts ``temperature: -3`` produces gibberish rather
    than an error, which is the wrong place for the failure to surface."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "llmbook-tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": -3.0,
        },
    )
    assert response.status_code == 422


def test_models_and_probes(client: TestClient) -> None:
    listing = client.get("/v1/models").json()
    assert listing["data"][0]["id"] == "llmbook-tiny"
    assert client.get("/healthz").status_code == 200
    assert client.get("/startupz").status_code == 200
    # Readiness runs a real one-token decode, not just a TCP answer.
    assert client.get("/readyz").status_code == 200


def test_readiness_fails_while_the_weights_load(client: TestClient) -> None:
    engine: AsyncEngine = client.app_engine  # type: ignore[attr-defined]
    engine.loading = True
    try:
        assert client.get("/readyz").status_code == 503
        assert client.get("/startupz").status_code == 503
        # Liveness still passes: the process is fine, it is just not ready.
        assert client.get("/healthz").status_code == 200
    finally:
        engine.loading = False


def test_readiness_fails_when_the_smoke_test_cannot_generate(
    client: TestClient,
) -> None:
    """The check that separates a real readiness probe from a theatrical one.

    A process can have its weights resident and still be unable to generate,
    because the device context is wedged or a kernel is missing for this card.
    Here the failure is injected; on a GPU it arrives on its own.
    """
    engine: AsyncEngine = client.app_engine  # type: ignore[attr-defined]
    original = engine._smoke

    def wedged() -> None:
        raise RuntimeError("CUDA context is wedged")

    engine._smoke = wedged            # type: ignore[method-assign]
    engine._smoke_ok = False
    engine._smoke_at = 0.0
    try:
        assert client.get("/readyz").status_code == 503
    finally:
        engine._smoke = original      # type: ignore[method-assign]
        engine._smoke_ok = False
        engine._smoke_at = 0.0


def test_metrics_endpoint_renders_prometheus_text(client: TestClient) -> None:
    client.post(
        "/v1/chat/completions",
        json={
            "model": "llmbook-tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
        },
    )
    body = client.get("/metrics").text
    assert "# TYPE llmbook_requests_total counter" in body
    assert 'llmbook_requests_total{route="chat",status="200"}' in body
    assert "llmbook_ttft_seconds_bucket" in body
    # Histogram buckets straddle the SLO thresholds, or the histogram cannot
    # answer the only question it will be asked.
    assert 'le="0.4"' in body and 'le="0.5"' in body


def test_completions_endpoint(client: TestClient) -> None:
    response = client.post(
        "/v1/completions",
        json={"model": "llmbook-tiny", "prompt": "once", "max_tokens": 4},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "text_completion"
    assert body["choices"][0]["finish_reason"] in FINISH_REASONS
    assert body["usage"]["total_tokens"] > 0


# ---------------------------------------------------------------------------
# Chapter 37: disconnect, auth, limits, usage
# ---------------------------------------------------------------------------


def test_disconnect_frees_blocks() -> None:
    """Drop the client mid-stream: the sequence aborts, the blocks come back,
    and a usage entry is written for what was generated.

    Exercised against the streaming generator directly, because closing it is
    exactly what an ASGI server does when the client vanishes, and it is the
    ``finally`` block rather than the HTTP layer that has to do the work.
    """
    from llmbook.serve.api import ChatRequest, Message, stream_chat

    engine = AsyncEngine(build_engine(), ByteTokenizer(), "llmbook-tiny")
    ledger = UsageLedger()

    async def scenario() -> None:
        await engine.start()
        try:
            req = ChatRequest(
                model="llmbook-tiny",
                messages=[Message(role="user", content="hello")],
                max_tokens=200,
                stream=True,
            )
            frames = stream_chat(
                req,
                engine,
                prompt_ids=list(range(1, 12)),
                params=SamplingParams(temperature=0.0, max_tokens=200),
                request_id="chatcmpl-test",
                model_name="llmbook-tiny",
                on_done=lambda _sid, done: ledger.record(
                    "chatcmpl-test", "t", "llmbook-tiny", done.usage,
                    done.finish_reason,
                ),
            )
            got = 0
            async for _frame in frames:
                got += 1
                if got >= 4:                     # the client walks away
                    break
            await frames.aclose()
        finally:
            await engine.stop()

    asyncio.run(scenario())

    assert engine.engine.kv_utilization() == 0.0
    assert not engine.engine.running
    assert len(ledger.entries) == 1
    entry = ledger.entries[0]
    assert entry.usage.prompt_tokens == 11
    assert entry.usage.completion_tokens > 0
    # Far short of max_tokens: the generation really was cut off.
    assert entry.usage.completion_tokens < 200


def test_auth_rejects_a_bad_key() -> None:
    keys = ApiKeyStore()
    key, _ = new_api_key()
    keys.add(key, KeyInfo(prefix=key[:12], owner="tenant"))
    engine = AsyncEngine(build_engine(), ByteTokenizer(), "llmbook-tiny")
    app = create_app(engine, ServerConfig(context_length=256), keys=keys)
    payload = {
        "model": "llmbook-tiny",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 3,
    }
    with TestClient(app) as authed:
        assert authed.post("/v1/chat/completions", json=payload).status_code == 401
        bad = {"Authorization": "Bearer sk-llmbook-wrong"}
        assert authed.post(
            "/v1/chat/completions", json=payload, headers=bad
        ).status_code == 401
        good = {"Authorization": f"Bearer {key}"}
        assert authed.post(
            "/v1/chat/completions", json=payload, headers=good
        ).status_code == 200


def test_rate_limit_returns_429_with_retry_after() -> None:
    keys = ApiKeyStore()
    key, _ = new_api_key()
    keys.add(key, KeyInfo(prefix=key[:12], owner="tenant", rpm=2, tpm=1e9))
    engine = AsyncEngine(build_engine(), ByteTokenizer(), "llmbook-tiny")
    app = create_app(engine, ServerConfig(context_length=256), keys=keys)
    headers = {"Authorization": f"Bearer {key}"}
    payload = {
        "model": "llmbook-tiny",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 3,
    }
    with TestClient(app) as limited:
        codes = [
            limited.post(
                "/v1/chat/completions", json=payload, headers=headers
            ).status_code
            for _ in range(4)
        ]
        assert codes[:2] == [200, 200]
        assert codes[2] == 429
        last = limited.post("/v1/chat/completions", json=payload, headers=headers)
        assert last.json()["error"]["type"] == "rate_limit_exceeded"
        assert int(last.headers["Retry-After"]) >= 1
        assert "the limit is 2" in last.json()["error"]["message"]


def test_limit_headers_appear_on_success(client: TestClient) -> None:
    keys = ApiKeyStore()
    key, _ = new_api_key()
    keys.add(key, KeyInfo(prefix=key[:12], owner="tenant", rpm=100, tpm=100_000))
    engine = AsyncEngine(build_engine(), ByteTokenizer(), "llmbook-tiny")
    app = create_app(engine, ServerConfig(context_length=256), keys=keys)
    with TestClient(app) as authed:
        response = authed.post(
            "/v1/chat/completions",
            json={
                "model": "llmbook-tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 3,
            },
            headers={"Authorization": f"Bearer {key}"},
        )
    assert response.headers["x-ratelimit-limit-requests"] == "100"
    assert int(response.headers["x-ratelimit-remaining-tokens"]) < 100_000


def test_token_limiter_reserves_then_refunds() -> None:
    """A client declaring a large ``max_tokens`` and using little of it pays a
    temporary reservation, not a permanent charge. It costs them concurrency,
    not money."""
    limiter = RateLimiter()
    info = KeyInfo(prefix="p", owner="tenant", rpm=1000, tpm=1000)
    limiter.reserve(info, 900)
    assert int(limiter.headers(info)["x-ratelimit-remaining-tokens"]) < 200
    limiter.refund(info, 900, 50)
    assert int(limiter.headers(info)["x-ratelimit-remaining-tokens"]) > 800
    # The reservation is real while it is held.
    limiter.reserve(info, 800)
    with pytest.raises(Exception, match="Rate limit reached for tokens"):
        limiter.reserve(info, 800)


def test_api_key_never_reaches_the_logs(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    """Credentials leak into logs through paths nobody predicted, most often
    an exception handler that dumps the request. This is the assertion rather
    than the code review."""
    from llmbook.serve.api import RedactAuthorization

    key, _ = new_api_key()
    logger = logging.getLogger("llmbook.test.redaction")
    logger.addFilter(RedactAuthorization())
    with caplog.at_level(logging.INFO, logger="llmbook.test.redaction"):
        logger.info("request failed: Authorization: Bearer %s", key)
    assert caplog.records
    for record in caplog.records:
        assert key not in record.getMessage()


def test_usage_ledger_totals() -> None:
    ledger = UsageLedger()
    ledger.record("a", "t", "m", Usage(10, 5), "stop")
    ledger.record("b", "t", "m", Usage(3, 7, cached_tokens=2), "length")
    totals = ledger.totals()
    assert totals.prompt_tokens == 13
    assert totals.completion_tokens == 12
    assert totals.total_tokens == 25
    assert totals.cached_tokens == 2
    assert [e.finish_reason for e in ledger.entries] == ["stop", "length"]


def test_metrics_histogram_buckets_straddle_the_slo() -> None:
    metrics = Metrics()
    for value in (0.01, 0.02, 0.03, 0.9):
        metrics.ttft.observe(value)
    assert metrics.ttft.total == 4
    assert metrics.ttft.quantile(0.5) <= 0.05
    assert "llmbook_ttft_seconds_count 4" in metrics.render()


# ---------------------------------------------------------------------------
# Chapter 36: the fleet
# ---------------------------------------------------------------------------


def entry(name: str, **kw: object) -> RegistryEntry:
    base = {
        "name": name,
        "checkpoint_digest": f"sha256:{name}",
        "tokenizer": "bpe-32k",
        "chat_template": "v1",
        "engine": "llmbook",
        "engine_version": "1.0.0",
        "precision": "bf16",
        "context_length": 8192,
        "hardware": "1xA100",
        "eval_report_id": "eval-1",
        "license": "apache-2.0",
    }
    base.update(kw)
    return RegistryEntry(**base)  # type: ignore[arg-type]


def test_router_is_stable_per_session() -> None:
    """Session affinity, so every turn lands on the arm holding that
    conversation's prefix cache. Without it, prefill cost grows quadratically
    in the number of turns for no reason at all."""
    router = WeightedRouter({"incumbent": 0.9, "candidate": 0.1})
    for session in ("s1", "s2", "s3"):
        assert len({router.route(session) for _ in range(50)}) == 1
    shares = router.measured_shares([f"session-{i}" for i in range(4000)])
    assert shares["candidate"] == pytest.approx(0.1, abs=0.02)


def test_undeployable_candidate_is_refused() -> None:
    """An entry missing its evaluation report or its license does not deploy,
    which is a policy CI can enforce rather than a review meeting."""
    with pytest.raises(ValueError, match="missing eval_report_id"):
        RolloutController(entry("v1"), entry("v2", eval_report_id=None), [])


def test_rollout_ramps_and_completes() -> None:
    controller = RolloutController(
        entry("v1"), entry("v2"), [Gate("error_rate", 0.01)], bake_windows=1
    )
    healthy = {"error_rate": 0.001, "ttft_p99_s": 0.2, "win_rate": 0.5}
    for _ in range(len(controller.stages)):
        controller.observe(healthy, requests_in_window=1000)
    assert controller.state is RolloutState.COMPLETE
    assert controller.share == 1.0
    assert not controller.incumbent_warm      # safe to reclaim now


def test_two_breached_windows_roll_back_and_one_does_not() -> None:
    """One window is noise. Requiring two costs one window of exposure and
    removes most false rollbacks."""
    controller = RolloutController(
        entry("v1"),
        entry("v2"),
        [Gate("itl_p99_s", 0.025, windows=2)],
        bake_windows=1,
    )
    good, bad = {"itl_p99_s": 0.01}, {"itl_p99_s": 0.09}
    controller.observe(good, requests_in_window=1000)     # shadow -> 1%
    controller.observe(bad, requests_in_window=1000)
    assert controller.state is not RolloutState.ROLLED_BACK
    controller.observe(good, requests_in_window=1000)     # the counter resets
    assert controller.state is not RolloutState.ROLLED_BACK
    controller.observe(bad, requests_in_window=1000)
    event = controller.observe(bad, requests_in_window=1000)
    assert controller.state is RolloutState.ROLLED_BACK
    assert event.action == "rollback"
    assert "itl_p99_s" in event.reason and "0.025" in event.reason
    assert controller.share == 0.0
    assert controller.router.weights["v1"] == 1.0
    assert controller.incumbent_warm           # keep it loaded for the retry
    assert controller.exposure_requests > 0
    # A rolled-back controller does not quietly resume.
    assert controller.observe({"itl_p99_s": 0.001}).action == "noop"


def test_quality_gates_do_not_fire_at_one_percent() -> None:
    """A 1% canary has told you nothing about quality, so gating on it is a
    rollback triggered by noise."""
    gate = Gate("win_rate", 0.45, higher_is_worse=False, kind=GateKind.QUALITY)
    assert not gate.applies_at(0.01)
    assert gate.applies_at(0.25)
    controller = RolloutController(
        entry("v1"), entry("v2"), [gate], bake_windows=1
    )
    controller.observe({"win_rate": 0.1}, requests_in_window=100)   # -> 1%
    controller.observe({"win_rate": 0.1}, requests_in_window=100)
    controller.observe({"win_rate": 0.1}, requests_in_window=100)
    assert controller.state is not RolloutState.ROLLED_BACK


def test_registry_diff_shows_exactly_the_intended_field() -> None:
    diff = entry("v1").diff(entry("v1", precision="int4"))
    assert set(diff) == {"precision"}
    assert diff["precision"] == ("bf16", "int4")


def test_degradation_ladder_reports_the_substituted_model() -> None:
    """Degradation is legitimate. Silent degradation is a correctness bug."""
    ladder = DegradationLadder(small_variant="llmbook-tiny-int4")
    assert ladder.rung(0.5) == "normal"
    assert ladder.rung(0.86) == "disable_speculation"
    assert ladder.rung(0.96) == "route_to_small_variant"
    assert ladder.rung(0.995) == "refuse"
    assert ladder.served_model("llmbook-tiny", 0.5) == "llmbook-tiny"
    assert ladder.served_model("llmbook-tiny", 0.96) == "llmbook-tiny-int4"


def test_autoscaler_reads_queue_wait_not_gpu_utilization() -> None:
    """A control input that does not vary across the range you are trying to
    control cannot control it."""
    busy = ScalingSignals(queue_depth=40, p95_queue_wait_s=0.3, kv_utilization=0.95)
    assert busy.scale_decision(ttft_budget_s=0.5) == "up"
    idle = ScalingSignals(p95_queue_wait_s=0.001, kv_utilization=0.1)
    assert idle.scale_decision(ttft_budget_s=0.5) == "down"
    assert any("preemption" in alert for alert in
               ScalingSignals(preemptions_per_minute=3).alerts())
    assert any("kv utilization" in alert for alert in busy.alerts())


# ---------------------------------------------------------------------------
# Optional dependencies, and the CLI drivers
# ---------------------------------------------------------------------------


def test_api_module_imports_without_fastapi() -> None:
    """The serving extra is optional and the module must not need it.

    The CPU test suite is the repository's correctness contract, so a module
    that raises ``ImportError`` at import time when an extra is missing takes
    the whole suite down with it. ``create_app`` is where the requirement
    surfaces, and it says which extra to install rather than failing three
    frames down inside starlette.
    """
    import builtins
    import importlib
    import sys

    blocked = {"fastapi", "starlette", "pydantic", "uvicorn", "prometheus_client"}
    real_import = builtins.__import__

    def guard(name: str, *args: object, **kwargs: object) -> object:
        if name.split(".")[0] in blocked:
            raise ImportError(f"blocked for the test: {name}")
        return real_import(name, *args, **kwargs)

    saved = {m: sys.modules[m] for m in list(sys.modules) if m.split(".")[0] in blocked}
    saved["llmbook.serve.api"] = sys.modules["llmbook.serve.api"]
    builtins.__import__ = guard
    try:
        for name in list(sys.modules):
            if name.split(".")[0] in blocked or name == "llmbook.serve.api":
                del sys.modules[name]
        degraded = importlib.import_module("llmbook.serve.api")
        assert degraded._HAS_FASTAPI is False
        # The schemas, the framing, the detokenizer and the metrics all still
        # work, because none of them are pydantic's or fastapi's.
        assert degraded.ChatRequest.__name__ == "ChatRequest"
        frame = degraded._frame(degraded.role_delta("id", "m", 0))
        assert frame.startswith("data: ") and frame.endswith("\n\n")
        assert "llmbook_ttft_seconds_bucket" in degraded.Metrics().render()
        with pytest.raises(RuntimeError, match="serving extra is not installed"):
            degraded.create_app(None)
    finally:
        builtins.__import__ = real_import
        for name in list(sys.modules):
            if name.split(".")[0] in blocked or name == "llmbook.serve.api":
                del sys.modules[name]
        sys.modules.update(saved)


def test_metrics_fall_back_without_prometheus_client() -> None:
    """The fallback renders the same text exposition format.

    prometheus-client is not a dependency of the CPU suite, so the registry
    here is the pure-Python one and this is the path the tests exercise. It is
    honest about what it is rather than pretending to be a full client.
    """
    metrics = Metrics()
    metrics.requests.inc(route="chat", status="200")
    metrics.rate_limited.inc(dimension="tokens")
    body = metrics.render()
    assert body.endswith("\n")
    assert 'llmbook_requests_total{route="chat",status="200"} 1' in body
    assert 'llmbook_rate_limited_total{dimension="tokens"} 1' in body
    assert "# TYPE llmbook_in_flight_requests gauge" in body


def test_build_engine_and_self_check() -> None:
    """``scripts/serve.py --check`` runs generation with no HTTP layer."""
    from llmbook.serve.engine import build_engine, self_check

    engine = build_engine(
        config="tiny", max_batch=4, max_model_len=64, kv_blocks=64, block_size=8
    )
    assert engine.cfg.max_model_len == 64
    assert engine.tokenizer is not None
    summary = self_check(engine)
    assert "finish_reason" in summary
    assert "preemptions      0" in summary


def test_build_app_warns_when_the_key_variable_is_unset(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unset key means unauthenticated, which is fine on a laptop and not
    fine anywhere else, so the absence is logged rather than silent."""
    import os

    from llmbook.serve.api import build_app
    from llmbook.serve.engine import build_engine

    engine = build_engine(config="tiny", max_batch=2, max_model_len=64)
    var = "LLMBOOK_TEST_KEY_THAT_IS_UNSET"
    assert var not in os.environ
    with caplog.at_level(logging.WARNING, logger="llmbook.serve.api"):
        app = build_app(engine, api_key_env=var)
    assert any(var in record.getMessage() for record in caplog.records)
    with TestClient(app) as driven:
        assert driven.get("/healthz").status_code == 200


def test_simulate_rolls_back_a_degrading_candidate() -> None:
    """Chapter 36 Exercise 5, as a test: the controller returns the candidate
    to zero and reports the exposure between the breach and the rollback."""
    from llmbook.serve.rollout import simulate

    bad = simulate(duration=900, error_rate=0.05, seed=7)
    assert "rolled_back" in bad
    assert "final share        0" in bad
    assert "exposure after breach" in bad

    good = simulate(duration=900, error_rate=0.0, seed=7)
    assert "complete" in good
    assert "final share        1" in good


def test_grammar_dead_end_is_raised_not_swallowed() -> None:
    """No legal continuation is a compiler bug, not a model failure.

    Falling back to unconstrained sampling here would return output that does
    not parse to a caller who asked for output that does, with no signal that
    the constraint was dropped.
    """
    from llmbook.serve.sampler import GrammarDeadEnd, masked_logits

    logits = torch.randn(2, 8)
    allowed = torch.zeros(2, 8, dtype=torch.bool)
    allowed[:, 3] = True
    out = masked_logits(logits, allowed)
    assert torch.isfinite(out[:, 3]).all()
    assert bool(torch.isinf(out[:, :3]).all())

    allowed[1] = False
    with pytest.raises(GrammarDeadEnd, match="no legal continuation"):
        masked_logits(logits, allowed)


def test_penalty_window_bounds_what_the_penalties_see() -> None:
    """A token seen once four thousand tokens ago should stop being penalised.

    Without the window the model starts avoiding common words it has every
    reason to reuse, which reads as a model that has become oddly stilted late
    in a long answer.
    """
    from llmbook.serve.sampler import process_logits

    logits = torch.zeros(1, 6)
    history = torch.tensor([[1, 1, 1, 5]])
    wide = process_logits(
        logits, SamplingParams(presence_penalty=1.0, penalty_window=None), history
    )
    narrow = process_logits(
        logits, SamplingParams(presence_penalty=1.0, penalty_window=1), history
    )
    assert float(wide[0, 1]) < 0.0            # token 1 is in the full history
    assert float(narrow[0, 1]) == 0.0         # but outside the window
    assert float(narrow[0, 5]) < 0.0          # the last token still counts


# ---------------------------------------------------------------------------
# build_engine argument handling
# ---------------------------------------------------------------------------


def test_build_engine_accepts_none_for_optional_limits() -> None:
    """`make serve` with no flags must start, not TypeError.

    scripts/serve.py passes its argparse values through unconditionally, so
    an absent --max-model-len arrives as None. That reached
    `min(max_model_len, block_size)` and raised

        TypeError: '<' not supported between instances of 'int' and 'NoneType'

    before the socket was bound -- meaning the one command Chapter 37 tells
    a reader to run died on a fresh checkout. None means "no explicit
    limit", so it now falls back to the model's own block size.
    """
    from llmbook.serve.engine import build_engine

    engine = build_engine(
        config="configs/model/tiny.yaml", max_model_len=None, kv_blocks=None
    )
    assert engine.cfg.max_model_len > 0
    assert engine.cfg.n_blocks > 0


def test_build_engine_still_honours_explicit_limits() -> None:
    """The None fallback must not swallow a value the caller did set."""
    from llmbook.serve.engine import build_engine

    engine = build_engine(
        config="configs/model/tiny.yaml", max_model_len=32, kv_blocks=16
    )
    assert engine.cfg.max_model_len == 32
    assert engine.cfg.n_blocks == 16
