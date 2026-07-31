# Where this server differs from the OpenAI API

Part III, Chapter 37.

The chapter's argument for compatibility is that every client, SDK, and tool
in the ecosystem already speaks this surface, so compatibility is
distribution. The argument for *this document* is the other half: a
compatible-ish server that never says where it differs costs its users more
than an honestly incompatible one, because they discover each gap in
production.

So this is the pinned list. It is deliberately specific, and it says "not
supported" rather than "coming soon" wherever that is the truth.

**As of this build.** Verify against the running server's `/v1/models` and
the version in its `X-Llmbook-Version` response header.

## Supported

| Endpoint | Notes |
|---|---|
| `POST /v1/chat/completions` | Streaming and non-streaming |
| `POST /v1/completions` | Legacy text completion |
| `GET /v1/models` | Lists the single served model |
| `GET /health` | Process liveness; does not touch the model |
| `GET /ready` | Model loaded and accelerator context live |
| `GET /metrics` | Prometheus exposition |

## Supported request fields

`model`, `messages`, `prompt`, `max_tokens`, `max_completion_tokens`,
`temperature`, `top_p`, `stream`, `stop`, `seed`, `n` (values above 1 are
rejected, see below), `frequency_penalty`, `presence_penalty`,
`logit_bias`, `user`.

**Extensions**, namespaced so a strict client can ignore them: `top_k`,
`min_p`, `repetition_penalty`, `grammar` (Chapter 34's constrained decoding).

## Not supported, and why

| Field or endpoint | Behaviour | Why |
|---|---|---|
| `n > 1` | 400 with the limit named | Multiple completions share a prefill but multiply KV cache; the engine schedules one sequence per request. Send *n* requests. |
| `logprobs`, `top_logprobs` | Ignored, flagged in the response | The engine does not retain per-token distributions after sampling; keeping them would hold the full logit row per token. |
| `tools`, `tool_choice`, `functions` | 400 | Tool calling is a prompt-level contract here, not a server feature. See Chapter 47 and `llmbook/agent/tools.py`. |
| `response_format: json_schema` | 400 | Use the `grammar` extension, which enforces at the sampler rather than validating after the fact. |
| Audio, image, embeddings, files, batch, assistants | 404 | Out of scope for a text-generation server. |
| Organization and project headers | Ignored | No multi-tenant billing model. |

## Behavioural differences

**`seed` does not guarantee reproducibility.** It seeds the sampler, and the
sampler is not the only source of variation: continuous batching means your
request's logits depend on which other requests share its step, and kernel
reduction order is not seeded at all. Chapter 34 covers this; it is a property
of batched GPU inference, not a defect here. Temperature 0 plus batch size 1
is reproducible on fixed hardware.

**`stop` matching runs on decoded text, not tokens.** A stop string may not
align with a token boundary, so the server buffers up to the length of the
longest stop string before emitting. Output is therefore slightly behind the
generator, by design.

**Usage counts are exact, not estimated.** `prompt_tokens` and
`completion_tokens` come from the tokenizer, not a heuristic. They may differ
from another provider's count for identical text, because the tokenizer
differs.

**`finish_reason` distinguishes `length` from `stop`.** A client that cannot
tell "the model finished" from "the model hit `max_tokens`" will retry or
truncate wrongly, so this field is always populated.

**Errors name the limit.** A context overflow returns the request's token
count and the model's limit, not a generic 400.
