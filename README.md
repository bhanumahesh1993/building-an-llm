# Building an LLM — companion code

Working code for **Building an LLM**, Volume 4 of The Production AI Series by Bhanu Mahesh (PlugAI), published in three parts:

- **Part I — Foundations** (Chapters 1–17): data, tokenizers, and training a transformer from scratch
- **Part II — Scale and Alignment** (Chapters 18–33): distributed training, evaluation, and post-training
- **Part III — Serving and Release** (Chapters 34–51): inference, optimization, and shipping a model

One repository serves all three parts, because the code is one continuous build.

MIT licensed. Nothing to buy, no registration, no access code.

---

## Install

```bash
git clone https://github.com/bhanumahesh1993/building-an-llm
cd building-an-llm
python -m venv .venv && source .venv/bin/activate
pip install -e .
make check-env      # reports your Python, PyTorch, accelerator, and hardware track
```

Python 3.11+. CPU is enough for the test suite and both single-file models.

## Quickstart

```bash
python part1_bigram/bigram.py              # the smallest honest language model
python part3_nanogpt/train_nanogpt.py      # a real transformer, ~1 min on CPU
pytest                                     # the correctness contract
```

The bigram prints its initial loss next to `ln(vocab_size)` — the first sanity check in the book, and the one that catches a broken loss before it wastes a run.

---

## The progressive build

The repository is arranged so nothing is ever thrown away. The same model grows in three visible stages.

**1. `part1_bigram/bigram.py`** — under 150 lines. An embedding table and nothing else: no attention, no blocks, no positions. Token `i` looks up row `i` and that row *is* the logits. It exists to make next-token prediction concrete before any transformer machinery arrives, and its ceiling — it cannot learn anything depending on more than one character of history — is the motivation for everything after it.

**2. `part3_nanogpt/gpt.py`** — roughly 350 lines, still one file, no abstractions, nothing imported from `llmbook`. A complete decoder-only transformer with RoPE, RMSNorm, SwiGLU, causal masking, and weight tying. Read it once, top to bottom, and you have read a transformer.

**3. `llmbook/`** — the same model refactored into something installable, configurable, and tested. The refactor comes *after* the manual implementation, never before. That ordering is the rule the whole repository follows: implement the mechanism by hand, then abstract it, and never abstract something the reader has not yet written.

When the packaged version confuses you, diff it against `part3_nanogpt/gpt.py`. The mechanism is identical; only the packaging differs.

---

## What is implemented

Complete. Every path the three books print resolves, every named test exists
and passes, and every `make` target the books name runs.

| Package | Chapters | What it holds |
|--------------------------------|--------------------|------------------------------------|
| `llmbook/tokenizer/` | 7 | Byte-level BPE: train, encode, decode, serialize |
| `llmbook/data/` | 5-6, 48 | Extract, filter, MinHash/LSH dedup, shards, streaming loader, provenance manifests, synthesis |
| `llmbook/model/` | 9-12, 21, 35, 44-45, 49 | Config, MHA/GQA/MLA, RoPE with scaling, RMSNorm, SwiGLU, MoE, KV cache, tiled attention, linear and hybrid attention |
| `llmbook/train/` | 13-15, 22 | Trainer, objective, schedules, AdamW and Muon, atomic checkpointing with sharding and checksums |
| `llmbook/distributed/` | 19-20 | DDP with the accumulation guard, FSDP2, tensor and pipeline parallel, the memory budget per ZeRO stage |
| `llmbook/eval/` | 23-26, 45 | Perplexity, the two scoring modes as disjoint paths, harness, pass@k, bootstrap, the ten-field eval config, contamination, safety, judge, long context |
| `llmbook/posttrain/` | 27-33, 39, 42 | SFT with assistant-only masking, preference data, reward models, DPO and its five variants, GRPO, verifiable rewards, distillation, LoRA/QLoRA, constitutional |
| `llmbook/rl/` | 32 | Rollout workers, partial rollouts, weight sync, train/infer mismatch, reward server, sandbox, async loop, observability |
| `llmbook/serve/` | 34, 36-37 | Sampler, paged engine with continuous batching, OpenAI-compatible API, canary rollout |
| `llmbook/optimize/` | 38, 40-41 | Quantization (GPTQ/AWQ/SmoothQuant, INT8/INT4/NF4/MXFP4), pruning, recovery, speculative decoding |
| `llmbook/rag/` | 43 | Chunking, indexes, retrieval, reranking, assembly, separate retrieval and answer scoring |
| `llmbook/agent/` | 47 | Tool registry, ReAct loop, capabilities, injection guard |
| `llmbook/multimodal/` | 46 | Patchify, projector, collator, staged unfreezing |
| `llmbook/release/` | 50-51 | safetensors export with sharding, GGUF, quant matrix, model card, licence check, hub publish, release gate |
| `llmbook/utils/` | 4 | Config, logging, environment, seeding, run records, benchmarking |

Roughly 42,000 lines of implementation across 15 packages, plus 26 scripts,
25 configs, 8 notebooks, and a test suite of **1,033 cases** that runs on CPU
with no GPU and no network in about 30 seconds.

**What is deliberately not implemented**, so you are not surprised:

- Expert and context parallelism are costed in Chapter 19 but not coded.
- The `lm-eval` and LightEval adapters raise with instructions rather than
  wrapping those harnesses; `llmbook/eval/baselines.py` explains why.
- The Triton kernel path falls back to an exact reference implementation
  when Triton or CUDA is missing, and says so at runtime.
- `SubprocessSandbox` is not container-grade isolation, and its module
  docstring states exactly what it does and does not defend against.

## Chapter to code

### Part I — Foundations

| Chapter | Code |
|--------------------------------------------|--------------------------------------------|
| 1. What Is an LLM? | `part1_bigram/bigram.py`, `make check-env` |
| 4. PyTorch for LLM Development | `llmbook/utils/` |
| 5. Understanding LLM Training Data | `configs/data/` |
| 6. Building the Data Pipeline | `llmbook/data/{extract,filters,dedup,shard,loader}.py` |
| 7. Tokenization from Scratch | `llmbook/tokenizer/{bpe,io}.py`, `tests/test_tokenizer.py` |
| 9. Embeddings and Position | `llmbook/model/rope.py` |
| 10. Self-Attention from First Principles | `llmbook/model/attention.py` |
| 11. Transformer Blocks | `llmbook/model/{norm,mlp,block}.py` |
| 12. Building a GPT-Style Model | `part3_nanogpt/gpt.py`, `llmbook/model/{config,gpt}.py` |
| 14. The Complete Training Loop | `llmbook/train/{trainer,determinism}.py` |
| 15. Optimization Algorithms | `llmbook/train/{optim,schedules}.py` |
| 17. Training Stability and Debugging | `tests/`, trainer monitoring hooks |

### Part II — Scale and Alignment

| Chapter | Code |
|--------------------------------------------|--------------------------------------------|
| 19–20. Distributed and memory-efficient training | `llmbook/distributed/` |
| 23–26. Evaluation | `llmbook/eval/` |
| 27–31. SFT, preferences, RLHF, DPO, GRPO | `llmbook/posttrain/` |
| 32. Reinforcement Learning at Scale | `llmbook/rl/` |

### Part III — Serving and Release

| Chapter | Code |
|--------------------------------------------|--------------------------------------------|
| 34. Autoregressive Generation | `llmbook/serve/sampler.py` |
| 35. KV Caching | `llmbook/model/kv_cache.py` |
| 36–37. Serving and the API | `llmbook/serve/{engine,api}.py` |
| 38–41. Quantization, distillation, pruning, speculation | `llmbook/optimize/`, `llmbook/posttrain/distill.py` |
| 42. PEFT | `llmbook/posttrain/lora.py` |
| 43. RAG | `llmbook/rag/` |
| 44. Mixture-of-Experts | `llmbook/model/moe.py` |
| 50–51. Release and distribution | `llmbook/release/` |

---

## The test suite is the contract

`pytest` runs on CPU with no GPU and no network, in seconds. These are not coverage tests; each one encodes a property the book argues for, and each has caught a real defect.

| Test | What it proves |
|--------------------------------------------|--------------------------------------------|
| `test_tokenizer.py::test_round_trip` | `decode(encode(x)) == x` over Unicode, code, emoji, RTL, and combining marks |
| `test_tokenizer.py::test_training_is_deterministic` | Two tokenizers trained on one corpus agree exactly |
| `test_model.py::test_untrained_loss_is_ln_vocab` | An untrained model's cross-entropy is about `ln(V)` |
| `test_model.py::test_attention_is_causal` | Perturbing token *t+1* cannot change the logits at *t* |
| `test_model.py::test_kv_cache_matches_full_recompute` | Cached incremental decode equals full recomputation |
| `test_model.py::test_can_overfit_single_batch` | The loop can drive one batch to near-zero loss |
| `test_model.py::test_gqa_with_one_group_equals_mha` | GQA with one group per head is exactly MHA |

The round-trip test found a real bug on its first run: Python's `\w` includes the underscore while GPT-2's `\p{L}`/`\p{N}` do not, so in the stdlib pre-tokenization pattern an underscore matched no branch at all and was silently dropped. `snake_case` encoded and decoded back as `snakecase`, with no error anywhere. That is the class of defect these tests exist for — silent, plausible, and invisible in a loss curve.

---

## Hardware

Every script states what it needs. `make check-env` tells you which track you are on.

| Track | Hardware | What it can do |
|--------------------------------|--------------------|--------------------------------|
| Local | Consumer GPU or Apple Silicon | Both single-file models, the tokenizer, the data pipeline, the whole test suite, 5M–125M parameter training |
| Cloud | 1–8× A100/H100 80GB | 125M–1.5B dense, small MoE, SFT and preference tuning |
| Research | Multiple nodes, real interconnect | 1B+ dense, distributed training, RL at scale |

---

## Contributing

Issues and pull requests welcome, particularly for bugs in the teaching code — a defect here is a defect in the book. Keep the style rules in `CLAUDE.md`: type hints, no hidden magic, and every new module ships a test.

## License and attributions

MIT. See `LICENSE`.

The progressive-build structure is inspired by Andrej Karpathy's nanoGPT and nanochat (MIT), which remain the clearest minimal references in this space; the code here is written independently for this book. Techniques are cited to their primary sources in each chapter's Sources section. Where a design follows a published paper, the paper is named in the module docstring.
