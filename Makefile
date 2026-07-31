# Building an LLM -- companion code.
#
# Every target the book prints is here, and every target either does real work
# or fails with a message naming what is missing. A target that silently does
# nothing is worse than no target: it teaches the reader that the command
# worked.
#
#   make            list the targets, grouped by part
#   make check-env  run this first; it works on a bare CPU laptop
#
# Targets that need a package still being written fail with the chapter that
# writes it. See the status table in README.md.

# Resolve an interpreter rather than assuming `python` exists. On macOS and
# on most current Linux distributions there is only `python3`; a bare
# `python` is a Windows/conda convention or an old virtualenv. Hardcoding it
# made `make check-env` -- the first command the book tells a reader to run --
# fail with "make: python: No such file or directory", which reads like a
# broken repository rather than a missing alias. An activated virtualenv still
# wins, because its bin directory is first on PATH.
PYTHON  ?= $(shell command -v python 2>/dev/null || command -v python3 2>/dev/null || echo python3)
PYTEST  ?= $(PYTHON) -m pytest
RUFF    ?= $(PYTHON) -m ruff
SCRIPTS := scripts

# Overridable on the command line: `make plan-compute MODEL=medium TOKENS=140e9`
MODEL       ?= small
TOKENS      ?= 20e9
CORPUS      ?= tinystories
CKPT        ?= out/small/checkpoints/latest.pt
SFT_CKPT    ?= out/sft-small/checkpoints/latest.pt
RELEASE_DIR ?= artifacts/release
SHARDS      ?= data/shards/$(CORPUS)
BATCH       ?= 8
SEQ         ?= 1024

# Run a test file if it exists, otherwise say which chapter writes it. pytest's
# own "file or directory not found" does not tell a reader whether they broke
# something or reached ahead of the build.
define run_test
@if [ -f tests/$(1) ]; then \
	$(PYTEST) tests/$(1); \
else \
	echo "tests/$(1) has not landed yet."; \
	echo "  It is written in $(2)."; \
	echo "  See the per-package status table in README.md."; \
	exit 1; \
fi
endef

# Refuse to run against a checkpoint that is not there, and say how to make one.
define need_file
@if [ ! -e "$(1)" ]; then \
	echo "missing: $(1)"; \
	echo "  $(2)"; \
	exit 1; \
fi
endef

.DEFAULT_GOAL := help

# ============================================================== housekeeping

.PHONY: help
help:
	@echo "Building an LLM -- companion code"
	@echo ""
	@echo "start here"
	@echo "  check-env         report Python, PyTorch, accelerator, memory, track"
	@echo "  test              the CPU correctness suite (seconds, no network)"
	@echo "  lint / format     ruff check / ruff format"
	@echo ""
	@echo "Part I -- Foundations (Ch 1-17)"
	@echo "  train-bigram      the smallest honest language model"
	@echo "  train-tokenizer   byte-level BPE + the fertility report"
	@echo "  prepare-data      extract, filter, dedup, tokenize, shard"
	@echo "  data-tiny         a small TinyStories corpus end to end"
	@echo "  data-fineweb      the single-shard FineWeb-EDU build"
	@echo "  data-check        validate every corpus manifest"
	@echo "  dataset-card      render a dataset card (CORPUS=tinystories)"
	@echo "  train-tiny        a two-minute CPU run with checkpoint and resume"
	@echo "  train-small       the book's reference pretraining run"
	@echo "  train-moe         the sparse variant (Ch44 config, Ch14 loop)"
	@echo "  sanity            the pre-flight drills; run before any paid run"
	@echo "  profile           a profiler trace from a tiny model"
	@echo "  plan-compute      exaflops, hours, and dollars (MODEL=, TOKENS=)"
	@echo "  plot-schedule     render an LR schedule before spending on it"
	@echo "  resume-drill      kill a run mid-step and prove the curve continues"
	@echo "  ablate-pos        rope vs nope vs learned, at 1x/2x/4x length"
	@echo "  bench-seq         recurrence vs attention scaling"
	@echo "  bench-hardware    bandwidth, throughput, ridge point (reports/)"
	@echo ""
	@echo "Part II -- Scale and Alignment (Ch 18-33)"
	@echo "  train-fsdp        distributed pretraining (needs torchrun)"
	@echo "  bench-collectives all-reduce bandwidth at every message size"
	@echo "  bench-memory      the activation-checkpointing trade curve"
	@echo "  bench-attention   the fused-attention benchmark table"
	@echo "  plan-budget       the itemized run budget (MODEL=, TOKENS=)"
	@echo "  eval-ppl          perplexity and bits per byte per slice"
	@echo "  eval-suite        the default task suite on the current checkpoint"
	@echo "  eval-sensitivity  the five-template study"
	@echo "  eval-config-hash  print the frozen eval-config hash"
	@echo "  bench-baselines   the reproducible comparison report"
	@echo "  sft-small         turn the base model into an assistant"
	@echo "  prefs-audit       diagnose a preference set before training on it"
	@echo "  reward-model      train and evaluate the reward model"
	@echo "  dpo-small         direct preference optimization"
	@echo "  grpo-arith        GRPO on synthetic arithmetic (laptop)"
	@echo "  grpo-gsm8k        GRPO on GSM8K (GPU)"
	@echo "  rl-scale          the colocated RL loop"
	@echo "  rl-scale-async    the disaggregated RL loop"
	@echo "  cai-data          build the constitutional supervised + preference sets"
	@echo "  safety-eval       run every probe family; write reports/safety-*.md"
	@echo "  cards             regenerate the model and system cards"
	@echo ""
	@echo "Part III -- Serving and Release (Ch 34-51)"
	@echo "  serve             run the engine behind the API (CPU-capable)"
	@echo "  bench-frontier    sweep batch size; write the throughput plot"
	@echo "  bench-serving     end-to-end latency and throughput"
	@echo "  simulate-fleet    router and canary controller, no GPU needed"
	@echo "  quantize          quantize a checkpoint and write quant_report.json"
	@echo "  quant-report      render the accuracy/size/latency table"
	@echo "  distill-tiny      distil the small model into the tiny one"
	@echo "  prune-small       prune, recover, and report all three numbers"
	@echo "  spec-bench        measured acceptance rate and speedup"
	@echo "  lora-small        LoRA fine-tune on a laptop"
	@echo "  qlora-7b          QLoRA fine-tune on one consumer GPU"
	@echo "  rag-demo          index this repo's docs and query them"
	@echo "  extend-context    the staged 1K-to-8K extension"
	@echo "  agent-demo        a two-tool bounded agent loop"
	@echo "  agent-redteam     the prompt-injection corpus"
	@echo "  synth             one round of synthetic data generation"
	@echo "  license-check     resolve every input's licence; exits non-zero"
	@echo "  release-package   export, quantize, measure, card, assemble"
	@echo "  check-release     the release gate; the whole of Part III as an exit code"
	@echo ""
	@echo "  make clean        remove caches and build products"
	@echo "  make clean-runs   also remove out/ and artifacts/ (destructive)"

.PHONY: check-env
check-env:
	@$(PYTHON) $(SCRIPTS)/check_env.py --verbose

.PHONY: test
test:
	$(PYTEST)

.PHONY: lint
lint:
	$(RUFF) check .

.PHONY: format
format:
	$(RUFF) format .
	$(RUFF) check --fix .

.PHONY: typecheck
typecheck:
	$(PYTHON) -m mypy llmbook

.PHONY: clean
clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info
	find . -type d -name __pycache__ -not -path './.venv/*' -exec rm -rf {} +
	find . -type f -name '*.py[co]' -not -path './.venv/*' -delete
	@echo "caches removed. `make clean-runs` also deletes out/ and artifacts/."

.PHONY: clean-runs
clean-runs: clean
	rm -rf out artifacts reports
	@echo "runs, artifacts, and reports removed. data/ was left alone."

# ================================================== Part I -- Foundations

.PHONY: train-bigram
train-bigram:
	$(PYTHON) part1_bigram/bigram.py

.PHONY: train-tokenizer tokenizer
tokenizer: train-tokenizer
train-tokenizer:
	@mkdir -p artifacts
	$(PYTHON) $(SCRIPTS)/train_tokenizer.py --demo

.PHONY: prepare-data
prepare-data:
	$(PYTHON) $(SCRIPTS)/prepare_data.py --demo

.PHONY: data-tiny
data-tiny:
	$(call need_file,data/raw/tinystories,download the corpus first; see configs/data/tinystories.yaml for the dataset id)
	$(PYTHON) $(SCRIPTS)/prepare_data.py \
		--config configs/data/tinystories.yaml \
		--input data/raw/tinystories \
		--out-dir data/shards/tinystories \
		--report reports/data-tinystories.md

.PHONY: data-fineweb
data-fineweb:
	$(call need_file,data/raw/fineweb-edu,download the corpus first; see configs/data/fineweb.yaml for the dataset id)
	$(PYTHON) $(SCRIPTS)/prepare_data.py \
		--config configs/data/fineweb.yaml \
		--input data/raw/fineweb-edu \
		--out-dir data/shards/fineweb-edu \
		--report reports/data-fineweb.md

.PHONY: data-check
data-check:
	$(PYTHON) -c "import sys; sys.path.insert(0,'.'); \
		from llmbook.data.manifest import check_corpus; \
		sys.exit(check_corpus('configs/data'))"

.PHONY: dataset-card
dataset-card:
	$(PYTHON) -c "import sys; sys.path.insert(0,'.'); \
		from llmbook.data.manifest import render_dataset_card; \
		print(render_dataset_card('$(CORPUS)'))"

.PHONY: train-tiny
train-tiny:
	$(PYTHON) $(SCRIPTS)/train.py --demo --out-dir out/tiny \
		--override train.ckpt_every=50

.PHONY: train-small
train-small:
	$(PYTHON) $(SCRIPTS)/train.py --config configs/train/local.yaml

.PHONY: train-moe
train-moe:
	$(PYTHON) $(SCRIPTS)/train.py --config configs/train/cloud.yaml \
		--model configs/model/moe.yaml --out-dir out/moe

.PHONY: moe-collapse
moe-collapse:
	$(PYTHON) $(SCRIPTS)/train.py --model configs/model/moe.yaml \
		--out-dir out/moe-collapse --max-steps 2000 \
		--override model.moe_aux_free=false model.moe_aux_loss_coef=0.0 \
		train.log_every=100

.PHONY: resume-drill
resume-drill:
	PYTHON=$(PYTHON) bash $(SCRIPTS)/kill_and_resume.sh

.PHONY: sanity
sanity:
	@echo "--- pre-flight: run this before any run you intend to pay for ---"
	$(PYTHON) $(SCRIPTS)/check_env.py
	$(PYTEST) -q
	$(PYTHON) $(SCRIPTS)/train.py --demo --max-steps 60 --out-dir out/sanity
	@echo "sanity passed"

.PHONY: profile
profile:
	$(PYTHON) -c "import sys; sys.path.insert(0,'.'); \
		from llmbook.utils.profiling import profile_steps; profile_steps()"

.PHONY: plan-compute
plan-compute:
	$(PYTHON) $(SCRIPTS)/plan_compute.py --model $(MODEL) --tokens $(TOKENS)

.PHONY: plan-budget
plan-budget:
	$(PYTHON) $(SCRIPTS)/plan_compute.py --model $(MODEL) --tokens $(TOKENS) \
		--full-budget

.PHONY: plot-schedule
plot-schedule:
	$(PYTHON) $(SCRIPTS)/plot_schedule.py --config configs/train/local.yaml

.PHONY: ablate-pos
ablate-pos:
	$(PYTHON) -m llmbook.model.rope --ablate --lengths 1 2 4

.PHONY: bench-seq
bench-seq:
	@mkdir -p artifacts/bench
	$(PYTHON) -m jupyter nbconvert --to notebook --execute \
		notebooks/08_recurrence_vs_attention.ipynb \
		--output-dir artifacts/bench --output 08_executed.ipynb

.PHONY: bench-hardware
bench-hardware:
	@mkdir -p reports
	$(PYTHON) $(SCRIPTS)/bench_hardware.py --model $(MODEL) \
		--batch $(BATCH) --seq $(SEQ) --out reports/hardware.md

.PHONY: bench-attention
bench-attention:
	$(PYTHON) -m llmbook.model.flash_triton --benchmark

# --- the Part I test groups -------------------------------------------------

.PHONY: test-math
test-math:
	$(call run_test,test_math_foundations.py,Chapter 2 (Mathematical Foundations))

.PHONY: test-grad
test-grad:
	$(call run_test,test_grad_check.py,Chapters 3 and 11 (deep learning and blocks))

.PHONY: test-model
test-model:
	$(PYTEST) tests/test_model.py

.PHONY: test-attention
test-attention:
	$(call run_test,test_attention.py,Chapter 10 (Self-Attention))

.PHONY: test-cache
test-cache:
	$(call run_test,test_kv_cache.py,Chapter 35 (KV Caching))

.PHONY: test-determinism
test-determinism:
	$(call run_test,test_determinism.py,Chapter 14 (The Complete Training Loop))

.PHONY: test-optim
test-optim:
	$(call run_test,test_optim.py,Chapter 15 (Optimization Algorithms))

.PHONY: test-objective
test-objective:
	$(call run_test,test_loss_sanity.py,Chapter 13 (The Training Objective))

.PHONY: test-seq-bench
test-seq-bench:
	$(call run_test,test_seq_bench.py,Chapter 8 (Recurrence vs Attention))

# ============================================ Part II -- Scale and Alignment

.PHONY: train-fsdp
train-fsdp:
	@echo "launch with torchrun; --plan sizes the run without launching it"
	$(PYTHON) $(SCRIPTS)/train_fsdp.py --config configs/train/cloud.yaml --plan

.PHONY: bench-collectives
bench-collectives:
	$(PYTHON) -m torch.distributed.run --nproc-per-node 2 \
		$(SCRIPTS)/bench_hardware.py --collectives

.PHONY: bench-memory
bench-memory:
	$(PYTHON) -m llmbook.distributed.memory --config configs/model/$(MODEL).yaml \
		--batch 4 --seq 4096 --ranks 8 --zero 3 --sweep-checkpointing

.PHONY: eval-ppl
eval-ppl:
	$(call need_file,$(CKPT),train one first with `make train-small`)
	$(PYTHON) $(SCRIPTS)/evaluate.py --perplexity --checkpoint $(CKPT) \
		--shards $(SHARDS)

.PHONY: eval-suite
eval-suite:
	$(PYTHON) $(SCRIPTS)/evaluate.py --config configs/eval/default.yaml \
		--checkpoint $(CKPT)

.PHONY: eval-sensitivity
eval-sensitivity:
	$(PYTHON) $(SCRIPTS)/evaluate.py --config configs/eval/default.yaml \
		--checkpoint $(CKPT) --sensitivity

.PHONY: eval-config-hash
eval-config-hash:
	$(PYTHON) $(SCRIPTS)/evaluate.py --config configs/eval/default.yaml --print-hash

.PHONY: bench-baselines eval-baselines
eval-baselines: bench-baselines
bench-baselines:
	$(PYTHON) $(SCRIPTS)/benchmark_vs_baselines.py \
		--config configs/eval/default.yaml --checkpoint $(CKPT) \
		--contamination

.PHONY: benchmark
benchmark: bench-baselines

.PHONY: sft-small
sft-small:
	$(PYTHON) $(SCRIPTS)/run_sft.py --config configs/sft/small.yaml --base $(CKPT)

.PHONY: prefs-audit
prefs-audit:
	$(PYTHON) $(SCRIPTS)/build_prefs.py audit --input data/prefs/labelled.jsonl

.PHONY: reward-model
reward-model:
	$(PYTHON) $(SCRIPTS)/run_ppo.py --train-reward-model \
		--config configs/prefs/default.yaml

.PHONY: dpo-small
dpo-small:
	$(PYTHON) $(SCRIPTS)/run_dpo.py --config configs/dpo/default.yaml \
		--base $(SFT_CKPT) --precompute

.PHONY: grpo-arith
grpo-arith:
	$(PYTHON) $(SCRIPTS)/run_grpo.py --config configs/grpo/arith.yaml

.PHONY: grpo-gsm8k
grpo-gsm8k:
	$(PYTHON) $(SCRIPTS)/run_grpo.py --config configs/grpo/gsm8k.yaml \
		--policy $(SFT_CKPT)

.PHONY: rl-scale
rl-scale:
	$(PYTHON) $(SCRIPTS)/run_rl_scale.py --config configs/grpo/gsm8k.yaml --colocated

.PHONY: rl-scale-async
rl-scale-async:
	$(PYTHON) $(SCRIPTS)/run_rl_scale.py --config configs/grpo/gsm8k.yaml --async

.PHONY: cai-data
cai-data:
	$(PYTHON) $(SCRIPTS)/build_cai_data.py \
		--constitution configs/constitution/default.yaml

.PHONY: constitution-check
constitution-check:
	$(PYTHON) $(SCRIPTS)/build_cai_data.py \
		--constitution configs/constitution/default.yaml --check-fixtures

.PHONY: safety-eval
safety-eval:
	@mkdir -p reports
	$(PYTHON) -c "import sys; sys.path.insert(0,'.'); \
		from llmbook.eval.safety import run_probes; \
		sys.exit(run_probes('configs/safety/default.yaml', '$(CKPT)'))"

.PHONY: cards
cards:
	$(PYTHON) $(SCRIPTS)/make_model_card.py --run out/small \
		--out out/small/MODEL_CARD.md
	$(PYTHON) $(SCRIPTS)/make_model_card.py --run out/small --system-card \
		--out out/small/SYSTEM_CARD.md

.PHONY: synth
synth:
	$(PYTHON) -m llmbook.data.synth --config configs/model/tiny.yaml --round

.PHONY: synth-report
synth-report:
	$(PYTHON) -m llmbook.data.synth --report

# --- the Part II test groups ------------------------------------------------

.PHONY: test-distributed
test-distributed:
	$(call run_test,test_distributed_smoke.py,Chapters 19-20 (distributed training))

.PHONY: test-chat-template
test-chat-template:
	$(call run_test,test_chat_template.py,Chapter 27 (Supervised Fine-Tuning))

.PHONY: test-reward-model
test-reward-model:
	$(call run_test,test_reward_model.py,Chapter 29 (Reward Modeling and PPO))

.PHONY: test-dpo
test-dpo:
	$(call run_test,test_dpo.py,Chapter 30 (Direct Preference Optimization))

.PHONY: test-grpo
test-grpo:
	$(call run_test,test_grpo.py,Chapter 31 (Reasoning and GRPO))

.PHONY: test-cai
test-cai:
	$(call run_test,test_constitutional.py,Chapter 33 (Constitutional AI))

# ========================================= Part III -- Serving and Release

.PHONY: serve
serve:
	$(PYTHON) $(SCRIPTS)/serve.py --config configs/model/tiny.yaml

.PHONY: bench-frontier
bench-frontier:
	@mkdir -p artifacts/bench
	$(PYTHON) $(SCRIPTS)/simulate_fleet.py --rps 200 --replicas 8 \
		--out artifacts/bench/frontier.csv --plot

.PHONY: bench-serving
bench-serving:
	$(PYTHON) $(SCRIPTS)/simulate_fleet.py --rps 50 --duration 120 \
		--out artifacts/bench/serving.csv

.PHONY: simulate-fleet
simulate-fleet:
	$(PYTHON) $(SCRIPTS)/simulate_fleet.py --rps 40 --canary 0.05 \
		--error-rate 0.02

.PHONY: quantize quantize-small
quantize-small: quantize
quantize:
	$(call need_file,$(CKPT),train one first with `make train-small`)
	$(PYTHON) $(SCRIPTS)/quantize.py --checkpoint $(CKPT) \
		--method awq --bits 4 --group-size 128 --evaluate

.PHONY: quant-report
quant-report:
	$(PYTHON) $(SCRIPTS)/quantize.py --report artifacts/quant/$(MODEL)-int4

.PHONY: distill-tiny
distill-tiny:
	$(PYTHON) -m llmbook.posttrain.distill --config configs/distill/default.yaml

.PHONY: distill-onpolicy
distill-onpolicy:
	$(PYTHON) -m llmbook.posttrain.distill --config configs/distill/default.yaml \
		--on-policy

.PHONY: prune-small
prune-small:
	$(PYTHON) $(SCRIPTS)/prune.py --config configs/prune/default.yaml \
		--checkpoint $(CKPT) --recover

.PHONY: prune-bench
prune-bench:
	$(PYTHON) $(SCRIPTS)/prune.py --benchmark --pattern 2:4

.PHONY: spec-bench
spec-bench:
	$(PYTHON) -m llmbook.optimize.speculative --benchmark --target $(CKPT)

.PHONY: lora-small
lora-small:
	$(PYTHON) $(SCRIPTS)/run_lora_sft.py --config configs/peft/lora.yaml \
		--base $(CKPT)

.PHONY: qlora-7b
qlora-7b:
	$(PYTHON) $(SCRIPTS)/run_lora_sft.py --config configs/peft/qlora.yaml --qlora

.PHONY: rag-demo
rag-demo:
	$(PYTHON) -m llmbook.rag --demo --corpus docs

.PHONY: rag-eval
rag-eval:
	$(PYTHON) -m llmbook.rag.evaluate --corpus docs

.PHONY: extend-context
extend-context:
	$(PYTHON) -m llmbook.eval.long_context --extend --checkpoint $(CKPT) \
		--stages 1024 2048 4096 8192

.PHONY: ctx-report
ctx-report:
	$(PYTHON) -m llmbook.eval.long_context --cost-table \
		--config configs/model/$(MODEL).yaml

.PHONY: bench-linear
bench-linear:
	$(PYTHON) -m llmbook.model.linear_attn --benchmark

.PHONY: mm-align
mm-align:
	$(PYTHON) -m llmbook.multimodal.stages --stage 1 \
		--config configs/model/tiny.yaml

.PHONY: mm-eval
mm-eval:
	$(PYTHON) -m llmbook.multimodal --evaluate --blind-baseline

.PHONY: agent-demo
agent-demo:
	$(PYTHON) -m llmbook.agent --demo --checkpoint $(CKPT)

.PHONY: agent-redteam
agent-redteam:
	$(call run_test,test_injection_guard.py,Chapter 47 (Agentic Systems))

.PHONY: license-check
license-check:
	$(PYTHON) -c "import sys; sys.path.insert(0,'.'); \
		from llmbook.release.license_check import main; \
		sys.exit(main('configs/release/license_policy.yaml', '$(RELEASE_DIR)'))"

.PHONY: release release-package
release: release-package
release-package:
	$(call need_file,$(CKPT),train one first with `make train-small`)
	$(PYTHON) $(SCRIPTS)/release_package.py --checkpoint $(CKPT) \
		--out $(RELEASE_DIR)

.PHONY: check-release
check-release:
	$(PYTHON) $(SCRIPTS)/check_release.py $(RELEASE_DIR)

.PHONY: gguf-matrix
gguf-matrix:
	$(PYTHON) $(SCRIPTS)/release_package.py --checkpoint $(CKPT) \
		--out $(RELEASE_DIR) --gguf --variants bf16 int8 int4

.PHONY: evaluate
evaluate: eval-suite

.PHONY: test-serve
test-serve:
	$(call run_test,test_serve.py,Chapters 34 and 37 (sampling and the API))

# The whole sequence, in the order Chapter 48 prints it. It is a long run and
# it is meant to be: this is the capstone.
.PHONY: platform
platform: check-env train-bigram test train-tokenizer prepare-data train-small \
	sft-small dpo-small grpo-gsm8k quantize serve bench-baselines safety-eval \
	cards release-package check-release
