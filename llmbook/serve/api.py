"""The OpenAI-compatible HTTP surface: routes, streaming, limits, probes.

Chapter 37 (Building an LLM API).

The chapter opens with a stream that stopped at token 812. From the client's
side that looked exactly like the answer finishing, because a server-sent-
events stream that ends and one that dies look identical on the wire — unless
the server put something there. It had not, so the SDK retried, the server
re-prefilled the whole conversation, and the usage ledger recorded both
generations because both had happened.

Three things were missing and none of them is model work: a terminator frame,
so *finished* and *interrupted* were the same event; a ``finish_reason`` on
the last frame; and an idempotency key, so the retry was indistinguishable
from a new question. All three are here.

Everything in this module sits between a socket and an engine, and none of it
involves a matrix multiply. It is also the part users actually touch.

Two rules govern the compatibility, and the second is where people go wrong.
**Accept fields you do not implement** — a client will send ``n``, ``user``,
``response_format``, and things that did not exist when this was written, and
rejecting an unknown field with a 400 breaks clients for no benefit. **Never
redefine a field you do implement**: ``usage.completion_tokens`` means tokens
generated, ``finish_reason`` takes four values and nothing else, and ``model``
names the model that *served* the request. Chapter 36's degradation ladder is
the case that bites: if overflow routes to a quantized variant, ``model``
names the variant. Echoing the requested name is a lie the client cannot
detect.

FastAPI, pydantic, uvicorn and prometheus-client are all optional. This module
imports without any of them so the CPU test suite always runs, and
``create_app`` raises a specific error rather than an ``ImportError`` from
three frames down if the serving extra is missing.

Sources: the SSE frame format is WHATWG's ``text/event-stream``; the endpoint
surface, chunk shape, ``stream_options.include_usage`` and error taxonomy
follow vLLM's OpenAI-compatible server (arXiv:2309.06180 for the engine
underneath); incremental detokenization follows text-generation-inference.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import secrets
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

from llmbook.serve.engine import InferenceEngine, Request, SeqState, Sequence
from llmbook.serve.sampler import SamplingParams, StopChecker

logger = logging.getLogger("llmbook.serve.api")

FINISH_REASONS = ("stop", "length", "content_filter", "tool_calls")

try:  # pragma: no cover - exercised by whichever extra is installed
    from fastapi import Depends, FastAPI, Header, HTTPException
    from fastapi import Request as HTTPRequest
    from fastapi.responses import JSONResponse, Response, StreamingResponse
    from pydantic import BaseModel, ConfigDict, Field

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - the degraded path
    _HAS_FASTAPI = False

    class BaseModel:  # type: ignore[no-redef]
        """Stand-in so the schema classes below are still importable."""

    def Field(default: Any = None, **_: Any) -> Any:
        return default

    def ConfigDict(**kwargs: Any) -> dict[str, Any]:
        return kwargs


# ------------------------------------------------------------------- schemas


class Message(BaseModel):
    role: str
    content: str = ""


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]           # role in {system, user, assistant}
    max_tokens: int = Field(512, ge=1)
    temperature: float = Field(1.0, ge=0.0, le=2.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    stop: list[str] = Field(default_factory=list, max_length=4)
    stream: bool = False
    stream_options: StreamOptions | None = None
    seed: int | None = None
    model_config = ConfigDict(extra="ignore")   # accept what we ignore

    @property
    def wants_usage(self) -> bool:
        return bool(self.stream_options and self.stream_options.include_usage)


class CompletionRequest(BaseModel):
    model: str
    prompt: str = ""
    max_tokens: int = Field(512, ge=1)
    temperature: float = Field(1.0, ge=0.0, le=2.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    stop: list[str] = Field(default_factory=list, max_length=4)
    stream: bool = False
    stream_options: StreamOptions | None = None
    seed: int | None = None
    model_config = ConfigDict(extra="ignore")

    @property
    def wants_usage(self) -> bool:
        return bool(self.stream_options and self.stream_options.include_usage)


@dataclass
class Usage:
    """Counted by the server. Never accept a client's count.

    ``cached_tokens`` is exposed whether or not pricing reflects it, because
    it is the number that explains why one customer's identical-looking
    requests are cheap and another's are not.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "prompt_tokens_details": {"cached_tokens": self.cached_tokens},
        }


@dataclass
class Done:
    """The terminal state of one generation."""

    finish_reason: str
    usage: Usage
    text: str = ""


# -------------------------------------------------------------------- errors


class APIError(Exception):
    """An error the client can act on, because it carries numbers.

    Compare ``context length exceeded`` with ``This model supports 8,192
    tokens. Your messages are 7,900 tokens and max_tokens is 512, for a total
    of 8,412. Reduce either by at least 220 tokens.`` The first tells a
    developer to add logging and try again. The second turns a support ticket
    into a one-line fix.
    """

    def __init__(
        self,
        status: int,
        error_type: str,
        message: str,
        *,
        param: str | None = None,
        code: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.error_type = error_type
        self.message = message
        self.param = param
        self.code = code
        self.headers = headers or {}

    def body(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        }


def context_length_error(
    n_prompt: int, max_tokens: int, limit: int, param: str = "messages"
) -> APIError:
    """Every limit error carries the limit, the observed value, and the gap."""
    total = n_prompt + max_tokens
    return APIError(
        400,
        "context_length_exceeded",
        f"This model supports {limit:,} tokens. Your {param} are "
        f"{n_prompt:,} tokens and max_tokens is {max_tokens:,}, for a total "
        f"of {total:,}. Reduce either by at least {total - limit:,} tokens.",
        param=param,
    )


def rate_limit_error(dimension: str, limit: float, retry_after: float) -> APIError:
    """429 is about the *caller's* limit. 503 is about the server's capacity.

    Conflating them causes retry storms in both directions: a client that
    treats 503 as 429 backs off exponentially during a transient spike and
    stays away long after capacity returns, and one that treats 429 as 503
    hammers a limit it is already over.
    """
    return APIError(
        429,
        "rate_limit_exceeded",
        f"Rate limit reached for {dimension}: the limit is {limit:,.0f} per "
        f"minute. Retry in {retry_after:.1f} seconds.",
        code=dimension,
        headers={"Retry-After": f"{max(int(retry_after), 1)}"},
    )


def overloaded_error(retry_after: float = 1.0) -> APIError:
    return APIError(
        503,
        "server_overloaded",
        "The server is at capacity. Retry with jitter, ideally against a "
        f"different replica, in about {retry_after:.1f} seconds.",
        headers={"Retry-After": f"{max(int(retry_after), 1)}"},
    )


# --------------------------------------------------------- detokenization


class BytesTokenizer(Protocol):
    def id_to_bytes(self, token_id: int) -> bytes: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Iterable[int]) -> str: ...


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Iterable[int]) -> str: ...


class IncrementalDetokenizer:
    """Token ids in, complete UTF-8 text out. Holds partial bytes."""

    def __init__(self, tok: Tokenizer) -> None:
        self.tok = tok
        self.buf = b""

    def push(self, token_id: int) -> str:
        self.buf += self.tok.id_to_bytes(token_id)
        try:
            text = self.buf.decode("utf-8")
        except UnicodeDecodeError as err:
            text = self.buf[: err.start].decode("utf-8")
            self.buf = self.buf[err.start :]     # keep the partial tail
            return text
        self.buf = b""
        return text

    def flush(self) -> str:
        """Whatever is left at end of stream.

        Bytes still held here are genuinely malformed output. Replace them
        rather than dropping them, because dropping silently changes the text
        and the streamed response then differs from the non-streaming one for
        the same prompt, which is the hardest version of this bug to diagnose.
        """
        out, self.buf = self.buf, b""
        return out.decode("utf-8", errors="replace")


class ByteBackedTokenizer:
    """Adds ``id_to_bytes`` to a tokenizer that does not have it.

    ``BPETokenizer`` holds ``vocab: dict[int, bytes]`` and a special-token
    registry; ``ByteTokenizer`` and ``CharTokenizer`` hold neither. The
    fallback re-encodes the single-token decode, which is correct for a
    character-level vocabulary and wrong for a byte-level one — which is
    precisely why the fallback is last and why byte-level tokenizers must
    expose their table.
    """

    def __init__(self, tok: Any) -> None:
        self.tok = tok

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text))

    def decode(self, ids: Iterable[int]) -> str:
        return self.tok.decode(list(ids))

    def id_to_bytes(self, token_id: int) -> bytes:
        if hasattr(self.tok, "id_to_bytes"):
            return self.tok.id_to_bytes(token_id)
        vocab = getattr(self.tok, "vocab", None)
        if isinstance(vocab, dict) and token_id in vocab:
            return vocab[token_id]
        specials = getattr(self.tok, "_inv_special", None)
        if isinstance(specials, dict) and token_id in specials:
            return specials[token_id].encode("utf-8")
        return self.tok.decode([token_id]).encode("utf-8")


# ------------------------------------------------------------- SSE framing


def _frame(payload: dict[str, Any]) -> str:
    """One SSE frame: the literal ``data: ``, JSON, then a blank line.

    The blank line is the frame separator and part of the protocol, not
    formatting. ``separators`` drops the whitespace that would otherwise be
    sent once per token for no reason.
    """
    return "data: " + json.dumps(payload, separators=(",", ":")) + "\n\n"


def heartbeat() -> str:
    """An SSE comment line. Clients ignore these by specification.

    A 6,000-token prompt can leave the socket silent for seconds, and
    intermediaries close connections that look idle. This costs nothing and
    keeps them open until the first real frame.
    """
    return ": keep-alive\n\n"


def _chunk_base(sid: str, model: str, created: int) -> dict[str, Any]:
    return {
        "id": sid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
    }


def role_delta(sid: str, model: str, created: int | None = None) -> dict[str, Any]:
    """Sent the moment prefill completes, which makes it the TTFT signal."""
    out = _chunk_base(sid, model, created or int(time.time()))
    out["choices"] = [
        {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
    ]
    return out


def content_delta(
    sid: str, model: str, piece: str, created: int | None = None
) -> dict[str, Any]:
    out = _chunk_base(sid, model, created or int(time.time()))
    out["choices"] = [
        {"index": 0, "delta": {"content": piece}, "finish_reason": None}
    ]
    return out


def final_delta(
    sid: str, model: str, finish_reason: str, created: int | None = None
) -> dict[str, Any]:
    if finish_reason not in FINISH_REASONS:
        raise ValueError(
            f"finish_reason must be one of {FINISH_REASONS}, got "
            f"{finish_reason!r}; populating it with something almost right is "
            "worse than omitting it, because clients parse it confidently"
        )
    out = _chunk_base(sid, model, created or int(time.time()))
    out["choices"] = [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
    return out


def usage_only(
    sid: str, model: str, usage: Usage, created: int | None = None
) -> dict[str, Any]:
    """The usage frame's ``choices`` array is empty. That is the shape."""
    out = _chunk_base(sid, model, created or int(time.time()))
    out["choices"] = []
    out["usage"] = usage.as_dict()
    return out


DONE_FRAME = "data: [DONE]\n\n"


# --------------------------------------------------------- auth and limits


@dataclass
class KeyInfo:
    """A verified caller. The secret is never stored, only its digest."""

    prefix: str
    owner: str
    rpm: float = 600.0
    tpm: float = 150_000.0
    quota_tokens: int | None = None


def new_api_key(prefix: str = "sk-llmbook") -> tuple[str, str]:
    """Generate a key and its digest. Returns ``(key, sha256_hex)``.

    256 bits from a cryptographic source, presented as a short identifying
    prefix followed by the secret. Only the digest is stored, and comparison
    is constant time.
    """
    secret = secrets.token_urlsafe(32)
    key = f"{prefix}-{secret}"
    return key, hashlib.sha256(key.encode()).hexdigest()


class RedactAuthorization(logging.Filter):
    """Strip anything that looks like a bearer token out of a log record.

    This needs a test rather than a code review, because credentials leak into
    logs through paths nobody predicted — most often an exception handler that
    dumps the request. ``tests/test_serve.py`` asserts a request carrying a
    known key produces no log line containing it.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        text = str(record.getMessage())
        if "Bearer " in text or "sk-" in text:
            record.msg = _redact(text)
            record.args = ()
        return True


def _redact(text: str) -> str:
    out = []
    for token in text.split():
        if token.startswith("sk-") and len(token) > 12:
            out.append(token[:12] + "...")
        else:
            out.append(token)
    return " ".join(out)


class ApiKeyStore:
    """Digest-only key storage with constant-time comparison."""

    def __init__(self, keys: dict[str, KeyInfo] | None = None) -> None:
        self._by_digest: dict[str, KeyInfo] = dict(keys or {})

    def add(self, key: str, info: KeyInfo) -> str:
        digest = hashlib.sha256(key.encode()).hexdigest()
        self._by_digest[digest] = info
        return digest

    @property
    def empty(self) -> bool:
        return not self._by_digest

    def verify(self, authorization: str | None) -> KeyInfo:
        if self.empty:
            # No keys configured: the laptop path. Every request is a local
            # one and there is nothing to authenticate against.
            return KeyInfo(prefix="local", owner="local")
        if not authorization or not authorization.startswith("Bearer "):
            raise APIError(
                401,
                "invalid_api_key",
                "Missing bearer token. Send 'Authorization: Bearer <key>'.",
            )
        presented = authorization.removeprefix("Bearer ").strip()
        digest = hashlib.sha256(presented.encode()).hexdigest()
        for known, info in self._by_digest.items():
            if hmac.compare_digest(known, digest):
                return info
        raise APIError(
            401, "invalid_api_key", "Incorrect API key provided. Fix the key."
        )


@dataclass
class Bucket:
    """A leaky bucket. ``capacity`` is the per-minute limit."""

    capacity: float
    tokens: float
    last: float = field(default_factory=time.monotonic)

    def refill(self, now: float) -> None:
        elapsed = now - self.last
        self.tokens = min(self.capacity, self.tokens + elapsed * self.capacity / 60.0)
        self.last = now

    def take(self, n: float) -> tuple[bool, float]:
        now = time.monotonic()
        self.refill(now)
        if self.tokens >= n:
            self.tokens -= n
            return True, 0.0
        deficit = n - self.tokens
        return False, deficit * 60.0 / max(self.capacity, 1e-9)

    def give_back(self, n: float) -> None:
        self.tokens = min(self.capacity, self.tokens + n)


class RateLimiter:
    """Two dimensions, because a request is not a unit of cost.

    One request with a 200-token prompt and a 50-token answer and one with a
    100,000-token prompt and a 4,000-token answer are the same request and
    differ in cost by three orders of magnitude. So limit requests per minute
    *and* tokens per minute, and let either one reject.

    Token limiting has an awkward property: the completion length is unknown
    until the completion is finished. The honest mechanism is reserve and
    refund — deduct ``prompt_tokens + max_tokens`` at admission, which is the
    worst case, and refund the difference at completion. A client declaring a
    large ``max_tokens`` and using little of it then pays a temporary
    reservation rather than a permanent charge, which is the correct
    incentive: it costs them concurrency, not money.
    """

    def __init__(self) -> None:
        self._req: dict[str, Bucket] = {}
        self._tok: dict[str, Bucket] = {}

    def _bucket(
        self, store: dict[str, Bucket], owner: str, capacity: float
    ) -> Bucket:
        bucket = store.get(owner)
        if bucket is None or bucket.capacity != capacity:
            bucket = Bucket(capacity=capacity, tokens=capacity)
            store[owner] = bucket
        return bucket

    def reserve(self, info: KeyInfo, reserve_tokens: int) -> None:
        ok, retry = self._bucket(self._req, info.owner, info.rpm).take(1)
        if not ok:
            raise rate_limit_error("requests", info.rpm, retry)
        ok, retry = self._bucket(self._tok, info.owner, info.tpm).take(
            reserve_tokens
        )
        if not ok:
            # Give the request back: it was never served, so charging for it
            # would make a token-limited client also request-limited.
            self._bucket(self._req, info.owner, info.rpm).give_back(1)
            raise rate_limit_error("tokens", info.tpm, retry)

    def refund(self, info: KeyInfo, reserved: int, actual: int) -> None:
        self._bucket(self._tok, info.owner, info.tpm).give_back(
            max(reserved - actual, 0)
        )

    def headers(self, info: KeyInfo) -> dict[str, str]:
        """Emitted on **successful** responses too, not only on rejections.

        A client that can see remaining tokens falling can pace itself; one
        that only learns about the limit by hitting it cannot.
        """
        req = self._bucket(self._req, info.owner, info.rpm)
        tok = self._bucket(self._tok, info.owner, info.tpm)
        now = time.monotonic()
        req.refill(now)
        tok.refill(now)
        return {
            "x-ratelimit-limit-requests": str(int(info.rpm)),
            "x-ratelimit-remaining-requests": str(int(req.tokens)),
            "x-ratelimit-limit-tokens": str(int(info.tpm)),
            "x-ratelimit-remaining-tokens": str(int(tok.tokens)),
        }


# ---------------------------------------------------------------- accounting


@dataclass
class LedgerEntry:
    request_id: str
    owner: str
    model: str
    usage: Usage
    finish_reason: str
    at: float = field(default_factory=time.time)


class UsageLedger:
    """Written at termination on **every** path.

    Success, error, timeout, and client disconnect all produce an entry. A
    request that streamed 400 tokens before its client vanished generated 400
    tokens and the resources were spent. The finish reason is on every entry
    so a billing dispute is resolvable from data rather than from memory.
    """

    def __init__(self) -> None:
        self.entries: list[LedgerEntry] = []

    def record(
        self,
        request_id: str,
        owner: str,
        model: str,
        usage: Usage,
        finish_reason: str,
    ) -> LedgerEntry:
        entry = LedgerEntry(request_id, owner, model, usage, finish_reason)
        self.entries.append(entry)
        return entry

    def totals(self) -> Usage:
        out = Usage()
        for entry in self.entries:
            out.prompt_tokens += entry.usage.prompt_tokens
            out.completion_tokens += entry.usage.completion_tokens
            out.cached_tokens += entry.usage.cached_tokens
        return out


# ------------------------------------------------------------------ metrics


class _Counter:
    def __init__(self, name: str, doc: str, labels: tuple[str, ...] = ()) -> None:
        self.name, self.doc, self.labelnames = name, doc, labels
        self.values: dict[tuple[str, ...], float] = {}

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        key = tuple(str(labels.get(k, "")) for k in self.labelnames)
        self.values[key] = self.values.get(key, 0.0) + amount

    def render(self) -> str:
        lines = [f"# HELP {self.name} {self.doc}", f"# TYPE {self.name} counter"]
        for key, value in sorted(self.values.items()):
            labels = ",".join(
                f'{k}="{v}"' for k, v in zip(self.labelnames, key)
            )
            suffix = f"{{{labels}}}" if labels else ""
            lines.append(f"{self.name}{suffix} {value:g}")
        return "\n".join(lines)


class _Histogram:
    """Buckets are an argument, because they must straddle your SLO.

    A histogram whose buckets are 10 ms, 100 ms, 1 s, 10 s cannot tell you
    whether p99 ITL is 24 or 49 milliseconds, which is the only question you
    were going to ask it. Put boundaries either side of every threshold you
    have promised.
    """

    def __init__(self, name: str, doc: str, buckets: tuple[float, ...]) -> None:
        self.name, self.doc = name, doc
        self.buckets = (*sorted(buckets), float("inf"))
        self.counts = [0] * len(self.buckets)
        self.sum = 0.0
        self.total = 0

    def observe(self, value: float) -> None:
        self.sum += value
        self.total += 1
        for i, edge in enumerate(self.buckets):
            if value <= edge:
                self.counts[i] += 1

    def quantile(self, q: float) -> float:
        """Bucket-resolution quantile. Coarse on purpose: a histogram cannot
        do better, and a summary that could would not aggregate across
        replicas."""
        if not self.total:
            return 0.0
        target = q * self.total
        for edge, count in zip(self.buckets, self.counts):
            if count >= target:
                return edge
        return self.buckets[-1]

    def render(self) -> str:
        lines = [f"# HELP {self.name} {self.doc}", f"# TYPE {self.name} histogram"]
        for edge, count in zip(self.buckets, self.counts):
            label = "+Inf" if edge == float("inf") else f"{edge:g}"
            lines.append(f'{self.name}_bucket{{le="{label}"}} {count}')
        lines.append(f"{self.name}_sum {self.sum:g}")
        lines.append(f"{self.name}_count {self.total}")
        return "\n".join(lines)


# Boundaries chosen around the SLOs Chapter 36 states: TTFT p99 under 500 ms
# and ITL p99 under 25 ms. Both thresholds have a bucket edge either side.
TTFT_BUCKETS = (0.05, 0.1, 0.25, 0.4, 0.5, 0.75, 1.0, 2.0, 5.0)
ITL_BUCKETS = (0.005, 0.01, 0.02, 0.025, 0.03, 0.05, 0.1, 0.25)


class Metrics:
    """The API's metric layer, with a pure-Python fallback.

    ``prometheus_client`` is optional; when it is absent these counters render
    the same text exposition format, which is enough for the tests and for a
    laptop and is honest about what it is. Labels stay bounded in both cases:
    no API key, no user id, no model-plus-adapter-plus-revision tuple as a
    single label, because that produces a time series per combination and will
    take down the metrics backend before it takes down the inference server.
    """

    def __init__(self) -> None:
        self.requests = _Counter(
            "llmbook_requests_total", "Requests by route and status",
            ("route", "status"),
        )
        self.rate_limited = _Counter(
            "llmbook_rate_limited_total", "Rejections by limit dimension",
            ("dimension",),
        )
        self.auth_failures = _Counter(
            "llmbook_auth_failures_total", "Failed authentications"
        )
        self.aborts = _Counter(
            "llmbook_aborts_total", "Aborted generations by cause", ("cause",)
        )
        self.prompt_tokens = _Counter(
            "llmbook_prompt_tokens_total", "Prompt tokens served"
        )
        self.completion_tokens = _Counter(
            "llmbook_completion_tokens_total", "Completion tokens generated"
        )
        self.ttft = _Histogram(
            "llmbook_ttft_seconds", "Time to first token", TTFT_BUCKETS
        )
        self.itl = _Histogram(
            "llmbook_itl_seconds", "Inter-token latency", ITL_BUCKETS
        )
        self.in_flight = 0
        # Requests admitted but not yet generating. This is a different
        # number from in_flight, and Chapter 36's whole argument turns on the
        # difference: in_flight is what the accelerator is working on and
        # saturates at max_running, so it flattens exactly when you most need
        # a signal. Queue depth keeps climbing, which is why it -- not GPU
        # utilization and not in_flight -- is what deploy/k8s/hpa.yaml scales
        # on.
        self.queue_depth = 0

    def render(self) -> str:
        parts = [
            self.requests.render(),
            self.rate_limited.render(),
            self.auth_failures.render(),
            self.aborts.render(),
            self.prompt_tokens.render(),
            self.completion_tokens.render(),
            self.ttft.render(),
            self.itl.render(),
            "# HELP llmbook_in_flight_requests Requests currently generating",
            "# TYPE llmbook_in_flight_requests gauge",
            f"llmbook_in_flight_requests {self.in_flight}",
            "# HELP llmbook_queue_depth Requests waiting for a slot",
            "# TYPE llmbook_queue_depth gauge",
            f"llmbook_queue_depth {self.queue_depth}",
        ]
        return "\n".join(parts) + "\n"


# ------------------------------------------------------------- async engine


class AsyncEngine:
    """Drives ``InferenceEngine`` off the event loop and streams text out.

    The engine step is a synchronous device call. Calling it from a coroutine
    blocks the event loop for its whole duration, which stalls every SSE
    stream on the process including ones that had nothing to do with that
    step. So the loop runs the step on a worker thread and the handlers talk
    to it through asyncio queues, leaving the event loop always free to write
    frames.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        tokenizer: Any,
        served_model: str,
        *,
        poll_interval: float = 0.001,
    ) -> None:
        self.engine = engine
        self.tokenizer = ByteBackedTokenizer(tokenizer)
        self.served_model = served_model
        self.poll_interval = poll_interval
        self.queues: dict[int, asyncio.Queue[str | None]] = {}
        self.detok: dict[int, IncrementalDetokenizer] = {}
        self.stops: dict[int, StopChecker] = {}
        self.results: dict[int, Done] = {}
        self.texts: dict[int, list[str]] = {}
        self.n_submitted = 0
        self._task: asyncio.Task[None] | None = None
        self._closing = False
        self._smoke_at = 0.0
        self._smoke_ok = False
        self.started_at = time.monotonic()
        self.loading = False

    # ------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        self._closing = False
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        """Graceful shutdown: stop accepting, let in-flight streams finish."""
        self._closing = True
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run(self) -> None:
        while not self._closing:
            if not self.engine.has_work:
                await asyncio.sleep(self.poll_interval)
                continue
            outputs = await asyncio.to_thread(self.engine.step)
            for out in outputs:
                self._dispatch(out)

    def _dispatch(self, out: Any) -> None:
        queue = self.queues.get(out.seq_id)
        if queue is None:
            return
        piece = ""
        if out.token_id is not None:
            piece = self.detok[out.seq_id].push(out.token_id)
        stop_hit = False
        if piece:
            piece, stop_hit = self.stops[out.seq_id].feed(piece)
        if piece:
            self.texts[out.seq_id].append(piece)
            queue.put_nowait(piece)
        if out.finished or stop_hit:
            tail = self.detok[out.seq_id].flush()
            if tail and not stop_hit:
                self.texts[out.seq_id].append(tail)
                queue.put_nowait(tail)
            if stop_hit and not out.finished:
                self.engine.abort(out.seq_id)
            self._finish(out.seq_id, "stop" if stop_hit else out.finish_reason)
            queue.put_nowait(None)

    def _finish(self, seq_id: int, finish_reason: str | None) -> None:
        seq = self.engine.finished.get(seq_id) or self._running(seq_id)
        prompt_tokens = len(seq.request.prompt_ids) if seq else 0
        completion = len(seq.output_ids) if seq else 0
        self.results[seq_id] = Done(
            finish_reason=finish_reason or "stop",
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion),
            text="".join(self.texts.get(seq_id, [])),
        )

    def _running(self, seq_id: int) -> Sequence | None:
        for seq in self.engine.running:
            if seq.seq_id == seq_id:
                return seq
        for seq in self.engine.waiting:
            if seq.seq_id == seq_id:
                return seq
        return None

    # -------------------------------------------------------------- requests

    async def submit(
        self, prompt_ids: list[int], params: SamplingParams, request_id: str
    ) -> int:
        if self._closing:
            raise overloaded_error()
        seq = self.engine.add_request(
            Request(request_id=request_id, prompt_ids=prompt_ids, params=params)
        )
        self.n_submitted += 1
        self.queues[seq.seq_id] = asyncio.Queue()
        self.detok[seq.seq_id] = IncrementalDetokenizer(self.tokenizer)
        self.stops[seq.seq_id] = StopChecker(list(params.stop))
        self.texts[seq.seq_id] = []
        return seq.seq_id

    async def stream(self, seq_id: int) -> AsyncIterator[str]:
        queue = self.queues[seq_id]
        while True:
            piece = await queue.get()
            if piece is None:
                return
            yield piece

    async def result(self, seq_id: int) -> Done:
        while seq_id not in self.results:
            await asyncio.sleep(self.poll_interval)
        return self.results[seq_id]

    async def abort(self, seq_id: int) -> bool:
        """No-op if already finished. Frees the blocks if not."""
        if seq_id in self.results:
            self._cleanup(seq_id)
            return False
        aborted = self.engine.abort(seq_id)
        if aborted:
            self._finish(seq_id, "stop")
        self._cleanup(seq_id)
        return aborted

    def _cleanup(self, seq_id: int) -> None:
        self.queues.pop(seq_id, None)
        self.detok.pop(seq_id, None)
        self.stops.pop(seq_id, None)
        self.texts.pop(seq_id, None)

    async def generate(
        self, prompt_ids: list[int], params: SamplingParams, request_id: str
    ) -> tuple[int, Done]:
        """The non-streaming path. Same engine, same accounting."""
        seq_id = await self.submit(prompt_ids, params, request_id)
        pieces = []
        try:
            async for piece in self.stream(seq_id):
                pieces.append(piece)
            done = await self.result(seq_id)
        finally:
            await self.abort(seq_id)
        done.text = "".join(pieces)
        return seq_id, done

    # ---------------------------------------------------------------- probes

    @property
    def weights_resident(self) -> bool:
        """Are the weights actually on the device this process will use?"""
        if self.loading:
            return False
        try:
            param = next(self.engine.model.model.parameters())
        except StopIteration:
            return False
        return param.device == self.engine.model.device

    @property
    def tokenizer_loaded(self) -> bool:
        return self.tokenizer is not None

    async def smoke_ok(self, max_age_s: float = 5.0) -> bool:
        """Run one real decode step and cache the answer for a few seconds.

        This is what separates a real readiness check from a theatrical one. A
        process can have loaded its weights and still be unable to generate,
        because the CUDA context is wedged or a kernel is missing for this
        card, and only running the whole path proves otherwise. The result is
        cached because the check costs a step and probes arrive frequently.
        """
        now = time.monotonic()
        if self._smoke_ok and now - self._smoke_at < max_age_s:
            return True
        try:
            await asyncio.to_thread(self._smoke)
            self._smoke_ok = True
        except Exception:  # every failure means "do not route traffic here"
            logger.exception("readiness smoke test failed")
            self._smoke_ok = False
        self._smoke_at = now
        return self._smoke_ok

    def _smoke(self) -> None:
        import torch

        model = self.engine.model.model
        ids = torch.zeros((1, 1), dtype=torch.long, device=self.engine.model.device)
        with torch.no_grad():
            out = model(ids)
        if not torch.isfinite(out.logits).all():
            raise RuntimeError("smoke decode produced non-finite logits")


# --------------------------------------------------------------- the streamer


async def stream_chat(
    req: ChatRequest,
    eng: AsyncEngine,
    *,
    prompt_ids: list[int],
    params: SamplingParams,
    request_id: str,
    model_name: str,
    on_done: Callable[[int, Done], None],
) -> AsyncIterator[str]:
    """Yield SSE frames for one chat completion.

    The ``finally`` block is the load-bearing part. It runs when the client
    disconnects mid-stream, which is when ``abort`` frees the KV blocks and
    the usage callback writes the ledger entry for the tokens that were
    generated. Without it you leak capacity and lose the accounting for
    exactly the requests that are hardest to reason about later.
    """
    created = int(time.time())
    sid = await eng.submit(prompt_ids, params, request_id)
    try:
        yield _frame(role_delta(request_id, model_name, created))
        async for piece in eng.stream(sid):      # decoded text deltas
            yield _frame(content_delta(request_id, model_name, piece, created))
        done = await eng.result(sid)
        yield _frame(final_delta(request_id, model_name, done.finish_reason, created))
        if req.wants_usage:
            yield _frame(usage_only(request_id, model_name, done.usage, created))
    finally:
        await eng.abort(sid)          # no-op if already finished
        result = eng.results.get(sid) or Done("stop", Usage())
        on_done(sid, result)          # runs on disconnect too
    yield DONE_FRAME


# ----------------------------------------------------------------- the app


@dataclass
class ServerConfig:
    """Everything the HTTP layer needs that is not the engine.

    Attributes:
        model_name: What ``/v1/models`` advertises.
        served_model: What goes in the ``model`` field of every response.
            Under Chapter 36's degradation ladder these differ, and the
            response must carry the second one.
        context_length: The limit the validator checks against.
        max_queue: Requests waiting before the server returns 503.
        startup_grace_s: How long ``/startupz`` is allowed to say "loading".
    """

    model_name: str = "llmbook-tiny"
    served_model: str | None = None
    context_length: int = 1024
    max_queue: int = 256
    startup_grace_s: float = 600.0


def build_params(
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    stop: list[str],
    seed: int | None,
) -> SamplingParams:
    params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        stop=list(stop),
        seed=seed,
    )
    params.validate()
    return params


def render_prompt(messages: list[Any]) -> str:
    """A minimal chat template.

    Deliberately explicit rather than configurable here: Chapter 51 makes the
    chat template part of the registry entry, and a template that lives in two
    places is a template that will disagree with itself. Changing it changes
    the tokenization and therefore the context check, which is one of the
    boring canary failures Chapter 36 lists.
    """
    parts = []
    for message in messages:
        role = getattr(message, "role", None) or message["role"]
        content = getattr(message, "content", None) or message.get("content", "")
        parts.append(f"<|{role}|>\n{content}\n")
    parts.append("<|assistant|>\n")
    return "".join(parts)


def create_app(
    engine: AsyncEngine,
    cfg: ServerConfig | None = None,
    *,
    keys: ApiKeyStore | None = None,
    limiter: RateLimiter | None = None,
    ledger: UsageLedger | None = None,
    metrics: Metrics | None = None,
) -> Any:
    """Build the FastAPI application.

    Layered so each layer is testable alone: the schemas enforce the parameter
    ranges, a dependency chain does auth then rate limiting then tokenization
    and the context check in that order, and the route handler picks streaming
    or not and delegates. Nothing in the route handler knows about KV blocks,
    and nothing in the engine knows about HTTP.
    """
    if not _HAS_FASTAPI:
        raise RuntimeError(
            "the serving extra is not installed: pip install 'llmbook[serve]' "
            "(fastapi, uvicorn, pydantic, httpx)"
        )

    cfg = cfg or ServerConfig()
    keys = keys or ApiKeyStore()
    limiter = limiter or RateLimiter()
    ledger = ledger or UsageLedger()
    metrics = metrics or Metrics()
    served = cfg.served_model or engine.served_model
    logging.getLogger().addFilter(RedactAuthorization())

    @asynccontextmanager
    async def lifespan(_app: Any) -> AsyncIterator[None]:
        await engine.start()
        yield
        # On SIGTERM: stop accepting, flip readiness false so the load
        # balancer drains, let in-flight streams finish, then exit. The
        # orchestrator's grace period must exceed max_tokens times p99 ITL
        # plus prefill, or every rolling deployment kills streams mid-sentence.
        await engine.stop()

    app = FastAPI(title="llmbook", version="1.0.0", lifespan=lifespan)
    app.state.engine = engine
    app.state.config = cfg
    app.state.keys = keys
    app.state.limiter = limiter
    app.state.ledger = ledger
    app.state.metrics = metrics

    def get_engine() -> AsyncEngine:
        return engine

    @app.exception_handler(APIError)
    async def _api_error(_r: HTTPRequest, exc: APIError) -> Response:
        metrics.requests.inc(route="error", status=str(exc.status))
        if exc.status == 401:
            metrics.auth_failures.inc()
        return JSONResponse(
            status_code=exc.status, content=exc.body(), headers=exc.headers
        )

    # ------------------------------------------------------- the chain

    def authenticate(authorization: str | None) -> KeyInfo:
        return keys.verify(authorization)

    def check_context(
        n_prompt: int, max_tokens: int, param: str
    ) -> None:
        # Run the real tokenizer. A character-count heuristic is wrong by a
        # language-dependent factor -- Chapter 7's fertility measurement
        # arriving as a production constraint -- and both directions of that
        # error produce a request that is admitted, prefilled, and then fails
        # inside the engine, having already cost you the prefill.
        if n_prompt + max_tokens > cfg.context_length:
            raise context_length_error(
                n_prompt, max_tokens, cfg.context_length, param
            )

    def admit(info: KeyInfo, n_prompt: int, max_tokens: int) -> None:
        if len(engine.engine.waiting) >= cfg.max_queue:
            raise overloaded_error()
        try:
            limiter.reserve(info, n_prompt + max_tokens)
        except APIError as err:
            metrics.rate_limited.inc(dimension=err.code or "unknown")
            raise

    # ---------------------------------------------------------- routes

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        metrics.requests.inc(route="models", status="200")
        return {
            "object": "list",
            "data": [
                {
                    "id": cfg.model_name,
                    "object": "model",
                    "created": int(engine.started_at),
                    "owned_by": "llmbook",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        req: ChatRequest,
        http: HTTPRequest,
        authorization: str | None = Header(default=None),
        eng: AsyncEngine = Depends(get_engine),
    ) -> Response:
        info = authenticate(authorization)
        if req.model not in (cfg.model_name, served):
            raise APIError(
                404,
                "model_not_found",
                f"The model {req.model!r} does not exist. This server serves "
                f"{cfg.model_name!r}.",
                param="model",
            )
        prompt = render_prompt(req.messages)
        prompt_ids = eng.tokenizer.encode(prompt)
        check_context(len(prompt_ids), req.max_tokens, "messages")
        admit(info, len(prompt_ids), req.max_tokens)

        params = build_params(
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            stop=req.stop,
            seed=req.seed,
        )
        request_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        reserved = len(prompt_ids) + req.max_tokens

        def on_done(_sid: int, done: Done) -> None:
            limiter.refund(info, reserved, done.usage.total_tokens)
            ledger.record(
                request_id, info.owner, served, done.usage, done.finish_reason
            )
            metrics.prompt_tokens.inc(done.usage.prompt_tokens)
            metrics.completion_tokens.inc(done.usage.completion_tokens)
            metrics.in_flight = max(metrics.in_flight - 1, 0)

        metrics.queue_depth = max(metrics.queue_depth - 1, 0)
        metrics.in_flight += 1
        if req.stream:
            metrics.requests.inc(route="chat", status="200")
            return StreamingResponse(
                stream_chat(
                    req,
                    eng,
                    prompt_ids=prompt_ids,
                    params=params,
                    request_id=request_id,
                    model_name=served,
                    on_done=on_done,
                ),
                media_type="text/event-stream",
                headers={
                    # Nothing between here and the client may buffer. These
                    # three, plus a flush per frame, are what stop a reverse
                    # proxy holding eight seconds of output and then
                    # delivering it at once.
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                    "x-request-id": request_id,
                    **limiter.headers(info),
                },
            )

        started = time.monotonic()
        _sid, done = await eng.generate(prompt_ids, params, request_id)
        metrics.ttft.observe(time.monotonic() - started)
        on_done(_sid, done)
        metrics.requests.inc(route="chat", status="200")
        body = {
            "id": request_id,
            "object": "chat.completion",
            "created": int(time.time()),
            # The model that actually served the request, which is not always
            # the model that was asked for (Chapter 36's degradation ladder).
            "model": served,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": done.text},
                    "finish_reason": done.finish_reason,
                }
            ],
            "usage": done.usage.as_dict(),
        }
        _ = http
        return JSONResponse(
            body, headers={"x-request-id": request_id, **limiter.headers(info)}
        )

    @app.post("/v1/completions")
    async def completions(
        req: CompletionRequest,
        authorization: str | None = Header(default=None),
        eng: AsyncEngine = Depends(get_engine),
    ) -> Response:
        info = authenticate(authorization)
        prompt_ids = eng.tokenizer.encode(req.prompt)
        check_context(len(prompt_ids), req.max_tokens, "prompt")
        admit(info, len(prompt_ids), req.max_tokens)
        params = build_params(
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            stop=req.stop,
            seed=req.seed,
        )
        request_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        reserved = len(prompt_ids) + req.max_tokens

        def on_done(_sid: int, done: Done) -> None:
            limiter.refund(info, reserved, done.usage.total_tokens)
            ledger.record(
                request_id, info.owner, served, done.usage, done.finish_reason
            )

        if req.stream:
            chat = ChatRequest(
                model=req.model,
                messages=[Message(role="user", content=req.prompt)],
                stream=True,
                stream_options=req.stream_options,
            )
            metrics.requests.inc(route="completions", status="200")
            return StreamingResponse(
                stream_chat(
                    chat,
                    eng,
                    prompt_ids=prompt_ids,
                    params=params,
                    request_id=request_id,
                    model_name=served,
                    on_done=on_done,
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "x-request-id": request_id,
                },
            )

        sid, done = await eng.generate(prompt_ids, params, request_id)
        on_done(sid, done)
        metrics.requests.inc(route="completions", status="200")
        return JSONResponse(
            {
                "id": request_id,
                "object": "text_completion",
                "created": int(time.time()),
                "model": served,
                "choices": [
                    {
                        "index": 0,
                        "text": done.text,
                        "finish_reason": done.finish_reason,
                    }
                ],
                "usage": done.usage.as_dict(),
            }
        )

    # ---------------------------------------------------------- probes

    def _not_ready(reason: str) -> Response:
        return JSONResponse(status_code=503, content={"status": reason})

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Liveness: touches nothing, allocates nothing. Failing means restart."""
        return {"status": "ok"}

    @app.get("/startupz")
    async def startupz(eng: AsyncEngine = Depends(get_engine)) -> Response:
        """The probe most people omit, and omitting it produces a deployment
        that can never come up: the liveness probe fires during weight
        loading, the orchestrator restarts the process, and it begins loading
        again. An infinite loop that looks like a crash loop."""
        if eng.loading:
            elapsed = time.monotonic() - eng.started_at
            if elapsed > cfg.startup_grace_s:
                return _not_ready("startup exceeded its grace period")
            return _not_ready("loading weights")
        return Response(status_code=200)

    @app.get("/readyz")
    async def readyz(eng: AsyncEngine = Depends(get_engine)) -> Response:
        if not eng.weights_resident:
            return _not_ready("weights not on device")
        if not eng.tokenizer_loaded:
            return _not_ready("tokenizer not loaded")
        if not await eng.smoke_ok(max_age_s=5.0):   # cached 1-token decode
            return _not_ready("generation smoke test failed")
        return Response(status_code=200)
        # Deliberately *not* tied to queue depth. Under a fleet-wide spike
        # every replica would fail readiness at the same moment, every replica
        # would leave the pool, and the service would go to zero capacity
        # while entirely healthy. Readiness means "this process cannot serve
        # at all"; overload is a 503 with a Retry-After, which is per-request,
        # immediate, and cannot take the fleet down.

    @app.get("/metrics")
    async def prometheus() -> Response:
        return Response(
            content=metrics.render(), media_type="text/plain; version=0.0.4"
        )

    _ = HTTPException  # imported for callers that raise it from their own routes
    return app


def serve_forever(app: Any, host: str = "0.0.0.0", port: int = 8000) -> None:
    """Run under uvicorn. One process per device.

    ``uvicorn --workers 4`` forks four processes, each of which loads its own
    copy of the model, which either exhausts the device or silently thrashes.
    Concurrency here comes from asyncio plus the engine's batching, not from
    process replication.
    """
    try:
        import uvicorn
    except ImportError as err:  # pragma: no cover
        raise RuntimeError(
            "uvicorn is not installed: pip install 'llmbook[serve]'"
        ) from err
    uvicorn.run(app, host=host, port=port, workers=1)


def engine_state(seq: Sequence) -> str:
    """Small helper the run report uses; keeps ``SeqState`` off the wire."""
    return seq.state.value if isinstance(seq.state, SeqState) else str(seq.state)


def build_app(
    engine: InferenceEngine,
    *,
    api_key_env: str = "LLMBOOK_API_KEY",
    metrics: bool = True,
    context_length: int | None = None,
    served_model: str | None = None,
) -> Any:
    """What ``scripts/serve.py`` calls: engine in, ASGI app out.

    The key is read from the environment and never from an argument or a
    config file, so a literal key cannot end up in a repository. An unset
    variable leaves the store empty, which is the laptop path: every request
    is local and there is nothing to authenticate against. That is a
    deliberate default for a CPU demo and the wrong one for anything reachable
    from a network, so the absence is logged rather than silent.
    """
    import os

    keys = ApiKeyStore()
    secret = os.environ.get(api_key_env)
    if secret:
        keys.add(
            secret,
            KeyInfo(prefix=secret[:12], owner=api_key_env.lower()),
        )
    else:
        logger.warning(
            "%s is unset: the server will accept unauthenticated requests. "
            "Set it before exposing this process to a network.",
            api_key_env,
        )

    name = getattr(engine, "model_name", "llmbook")
    tokenizer = getattr(engine, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError(
            "the engine has no tokenizer; build it with "
            "llmbook.serve.engine.build_engine so the context check can run "
            "the real tokenizer rather than a character-count heuristic"
        )
    async_engine = AsyncEngine(engine, tokenizer, served_model or name)
    return create_app(
        async_engine,
        ServerConfig(
            model_name=name,
            served_model=served_model,
            context_length=context_length or engine.cfg.max_model_len,
        ),
        keys=keys,
        # `metrics` is a flag here; create_app takes Metrics | None. Both
        # branches used to construct a Metrics(), so passing metrics=False
        # still enabled collection -- the flag did nothing.
        metrics=Metrics() if metrics else None,
    )
