"""llmbook — companion package for *Building an LLM* (vols 4-6).

The book's progressive build lives here. Read ``part1_bigram/bigram.py`` and
``part3_nanogpt/gpt.py`` first; this package is the same model after it grew a
config, a trainer, a serving engine, and tests.

Subpackages map to book parts:

* ``tokenizer`` — byte-level BPE (Ch7)
* ``data``      — extract, filter, dedup, shard, load (Ch5-6)
* ``model``     — config, attention, RoPE, norms, MLP, MoE, blocks, GPT, KV
                  cache (Ch9-12, 35, 44, 45)
* ``train``     — trainer, schedules, optimizers, determinism (Ch14-17)
* ``distributed`` — DDP, FSDP2, tensor and pipeline parallelism (Ch19-20)
* ``eval``      — harness, perplexity, safety, published-baseline comparison
                  (Ch23-26)
* ``posttrain`` — SFT, DPO family, reward models, GRPO, LoRA, distillation
                  (Ch27-33, 39, 42)
* ``rl``        — the systems layer of RL post-training (Ch32)
* ``optimize``  — quantization, pruning, speculative decoding (Ch38-41)
* ``serve``     — engine, sampler, OpenAI-compatible API (Ch34-37)
* ``release``   — export, GGUF, quant matrix, model card, license, publish
                  (Ch50-51)
* ``rag``       — chunking, retrieval, reranking (Ch43)
* ``utils``     — logging, config, run records (Ch4)
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
