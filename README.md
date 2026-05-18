# scienceqa-multimodal-agent

**Portfolio Project 2 — AI/ML Engineer**  
A vision-language ReAct agent that reads scientific diagrams, figures, and charts to answer multiple-choice questions on ScienceQA. Built on Qwen2-VL-7B-Instruct with LoRA SFT, trained on ASU Sol A100 cluster via SLURM.

> **Repo 1:** [gsm8k-react-agent](https://github.com/ngangada/gsm8k-react-agent) — Math reasoning with GRPO on Qwen3-8B  
> **Repo 2 (this):** Multimodal ReAct agent, ScienceQA, Qwen2-VL-7B + LoRA SFT → GRPO (v2)

---

## What this project does

The agent receives a scientific multiple-choice question (optionally with an image — a diagram, chart, or figure) and reasons through it step by step using a ReAct loop. At each step it can call one of three tools:

| Tool | What it does |
|------|-------------|
| **ImageAnalyzer** | Asks Qwen2-VL to describe or analyse the attached image |
| **Calculator** | Evaluates math expressions safely via sympy / numexpr |
| **CodeExecutor** | Runs restricted Python snippets (no filesystem/network access) |

The loop continues — **Thought → Action → Observation → Thought…** — until the model outputs a `Final Answer: (X)` or hits the step limit. Answers are scored by exact match against the correct choice letter.

---

## Architecture overview

```
Question + Image
      │
      ▼
┌─────────────────────────────────────────────────┐
│              MultimodalReActAgent               │
│                  (loop.py)                      │
│                                                 │
│  ┌─────────────┐     ┌───────────────────────┐  │
│  │  AgentMemory│◄───►│  Qwen2-VL-7B-Instruct │  │
│  │  (memory.py)│     │  + LoRA adapter       │  │
│  └─────────────┘     └───────────────────────┘  │
│         │                       │               │
│         │ messages              │ raw text      │
│         ▼                       ▼               │
│  ┌─────────────┐     ┌───────────────────────┐  │
│  │ ToolRegistry│     │   OutputParser        │ │
│  │ (tools.py)  │     │   (parser.py)         │ │
│  └──────┬──────┘     └───────────────────────┘  │
│         │                                       │
│   ┌─────┴──────────────────────┐                │
│   │  ImageAnalyzer │ Calculator │ CodeExecutor  │
│   └────────────────────────────┘                │
└─────────────────────────────────────────────────┘
      │
      ▼
  AgentTrace → scoring.py → predictions.jsonl → W&B
```

### Key design decisions

**Why ReAct?** The agent can look at an image multiple times with different questions (e.g. "what is the x-axis label?" then "what is the peak value?"), compute derived quantities with Calculator, and reason across multiple steps before committing to an answer. Direct greedy decoding can't do this.

**Why Qwen2-VL-7B?** It is one of the strongest open vision-language models at the 7B scale, supports Flash Attention 2, handles variable image resolutions natively via its dynamic patch scheme, and fits on a single A100 80GB with LoRA SFT.

**Why LoRA?** Full fine-tuning of a 7B VLM requires ~4× A100s. LoRA (r=64) on the language backbone only adds ~200MB of trainable weights, drops VRAM from ~60GB to ~45GB for the optimizer, and still adapts the model effectively to the ScienceQA task style.

**No LangGraph, no APIs.** Everything runs locally. The ReAct loop is hand-rolled in `loop.py` (~177 lines), giving full control over the message format, truncation strategy, and tool dispatch.

---

## Repository structure

```
scienceqa-multimodal-agent/
│
├── configs/                        # All configuration files
│   ├── model_config.yaml           # Model path, dtype, quantization, memory notes
│   ├── sft_config.yaml             # LoRA hyperparams + training args
│   ├── eval_config.yaml            # Eval split, metrics, output paths
│   ├── agent_config.yaml           # ReAct loop settings + tool toggles
│   ├── slurm_00_data.sh            # SLURM: download + preprocess dataset (CPU)
│   ├── slurm_01_train.sh           # SLURM: SFT training (1× A100 80GB, 12h)
│   ├── slurm_02_run_agent.sh       # SLURM: agent inference on test split (4h)
│   └── slurm_03_eval.sh            # SLURM: direct-decode evaluation (2h)
│
├── scripts/                        # Entry-point executables
│   ├── load_data.py                # Download ScienceQA, save as Arrow shards
│   ├── inspect_dataset.py          # Print schema + example rows for sanity check
│   ├── train_sft.py                # Orchestrate SFT: preprocess → train → save
│   ├── run_agent.py                # Run ReAct agent on a split, save predictions
│   ├── eval.py                     # Direct-decode baseline evaluation
│   └── export_model.py             # Merge LoRA into base model for deployment
│
├── src/
│   ├── agent/                      # The ReAct agent
│   │   ├── loop.py                 # Main ReAct loop (Think→Act→Observe cycles)
│   │   ├── tools.py                # ImageAnalyzer, Calculator, CodeExecutor, ToolRegistry
│   │   ├── memory.py               # In-context message buffer with FIFO truncation
│   │   ├── parser.py               # Regex parser: raw text → ParsedStep (action/final)
│   │   ├── prompt_templates.py     # All prompt strings (SFT + ReAct); pure functions
│   │   └── reward.py               # Reward functions for v2 GRPO (exact_match, format, efficiency)
│   │
│   ├── data/                       # Data pipeline
│   │   ├── schema.py               # Typed dataclasses: ScienceQASample, AgentTrace, TraceStep
│   │   ├── loader.py               # HF Dataset → ScienceQASample iterator
│   │   ├── preprocessor.py         # ScienceQASample → model input tensors (Qwen2-VL format)
│   │   └── collator.py             # Custom DataCollator: pads text + stacks pixel_values
│   │
│   ├── training/                   # SFT training components
│   │   ├── sft_trainer.py          # Wires model + LoRA + dataset + callbacks into HF Trainer
│   │   ├── lora_config.py          # LoraConfig builder (target modules for Qwen2-VL)
│   │   ├── callbacks.py            # W&B per-subject logging + checkpoint audit callbacks
│   │   └── checkpoint.py           # save_adapter / load_adapter / merge_and_save helpers
│   │
│   ├── evaluation/                 # Evaluation components
│   │   ├── metrics.py              # exact_match, subject_accuracy, grade_accuracy, image_vs_text
│   │   ├── scoring.py              # AgentTrace → flat result dict → JSONL writer/loader
│   │   └── evaluator.py            # DirectDecodeEvaluator (fast baseline, no ReAct)
│   │
│   └── utils/
│       ├── logging_utils.py        # Rich-formatted logger factory
│       ├── image_utils.py          # PIL helpers: resize, RGB convert, base64 encode
│       ├── device_utils.py         # get_device(), gpu_memory_gb(), log_gpu_memory()
│       ├── wandb_utils.py          # W&B init, artifact logging, prediction tables
│       └── math_utils.py           # normalize_answer(), is_numeric_string(), safe_divide()
│
├── tests/
│   ├── conftest.py                 # Shared fixtures (sample_with_image, sample_no_image, minimal_trace)
│   ├── unit/                       # 22 unit test files, 113 tests — no GPU, no network
│   │   ├── test_schema.py          # ScienceQASample, AgentTrace, TraceStep
│   │   ├── test_parser.py          # Regex parsing of model output
│   │   ├── test_memory.py          # FIFO truncation, message management
│   │   ├── test_reward.py          # exact_match, format, efficiency, combined rewards
│   │   ├── test_tools.py           # Calculator, CodeExecutor, ToolRegistry dispatch
│   │   ├── test_prompt_templates.py# SFT and ReAct prompt builders
│   │   ├── test_metrics.py         # Accuracy aggregation functions
│   │   ├── test_scoring.py         # score_trace, write/load predictions
│   │   ├── test_collator.py        # Padding + pixel_values stacking
│   │   ├── test_loader.py          # _row_to_sample edge cases
│   │   ├── test_preprocessor.py    # _find_answer_start, pixel limits
│   │   ├── test_image_utils.py     # resize, ensure_rgb, base64
│   │   ├── test_math_utils.py      # normalize_answer, safe_divide
│   │   ├── test_lora_config.py     # LoraConfig attributes
│   │   ├── test_callbacks.py       # WandbMetricsCallback, CheckpointCleanupCallback
│   │   ├── test_checkpoint.py      # save/load/merge mocked calls
│   │   ├── test_sft_trainer.py     # build_training_args
│   │   ├── test_evaluator.py       # _aggregate logic
│   │   ├── test_agent_loop.py      # AgentConfig, mocked model runs
│   │   ├── test_device_utils.py    # get_device, gpu_memory_gb
│   │   ├── test_logging_utils.py   # Logger factory
│   │   └── test_wandb_utils.py     # No-run guards
│   │
│   └── integration/                # 4 integration test files, 23 tests
│       ├── test_data_pipeline.py   # Collator with mixed image/text batches
│       ├── test_eval_pipeline.py   # Scoring + metrics end-to-end
│       ├── test_agent_e2e.py       # Agent loop with mocked generation
│       └── test_train_loop.py      # Training args + config integration
│
├── requirements.txt
├── setup.py
├── Makefile
├── .env.example
└── README.md
```

---

## How it works — step by step

### 1. Data pipeline (`scripts/load_data.py`)

Downloads `derek-thomas/ScienceQA` from HuggingFace Hub (21,208 examples across train / validation / test splits). Each example has:

- A question string and 3–5 multiple-choice options
- A 0-indexed correct answer
- A subject (`natural science`, `social science`, `language science`), topic, grade
- An optional PIL image (a diagram, chart, photograph, or figure)
- A lecture (background context) and solution (explanation of the correct answer)

The script saves each split as a HuggingFace Arrow dataset on disk so training jobs can load fast without re-downloading.

### 2. Preprocessing (`src/data/preprocessor.py`)

`ScienceQAPreprocessor.encode(sample)` converts a `ScienceQASample` into model input tensors using the Qwen2-VL processor:

1. Calls `build_sft_prompt(sample)` to build a chat message list in the format `[system, user, assistant]`
2. The user content includes an `{"type": "image"}` placeholder if the sample has an image
3. The processor's `apply_chat_template` renders this into a flat token sequence with the Qwen2 chat tokens (`<|im_start|>`, `<|im_end|>`, vision tokens)
4. For SFT, prompt tokens are masked with `-100` in `labels` so loss is only computed on the answer

### 3. SFT training (`scripts/train_sft.py`)

The training job runs on 1× A100 80GB for 3 epochs:

```
Model:       Qwen/Qwen2-VL-7B-Instruct  (bf16, Flash Attention 2)
LoRA:        r=64, alpha=128, dropout=0.05
Target mods: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
Batch:       2 per device × 8 gradient accumulation = 16 effective
LR:          2e-4 with cosine schedule, 5% warmup
Seq len:     2048 tokens
Optimizer:   AdamW fused
Eval:        every 200 steps on validation split (exact match accuracy)
Checkpoints: top-3 saved, best loaded at end
```

Memory breakdown at training time:
- Model weights (bf16): ~14 GB
- LoRA adapters: ~0.5 GB
- Frozen vision encoder: ~4 GB
- Optimizer states: ~28 GB
- Activations: ~25 GB
- **Total: ~72 GB** (fits A100 80GB with ~8 GB headroom)

### 4. ReAct agent loop (`src/agent/loop.py`)

The agent's `run(sample)` method executes the following cycle for up to `max_steps=8` iterations:

```
Step 0:  Build initial prompt  →  system + user(question + image) → AgentMemory
Step n:  Generate(messages)    →  raw text from Qwen2-VL
         parse_model_output()  →  ParsedStep(thought, action, action_input, final_answer)

         IF final_answer:      →  record trace, return AgentTrace
         IF action:            →  ToolRegistry.call(action, input, image=image)
                                  →  observation string
                               →  memory.add_assistant_turn(raw_text)
                               →  memory.add_observation(tool_name, observation)
                               →  go to step n+1
         ELSE:                 →  model didn't follow format; try extract_answer_letter()
```

**Memory management:** `AgentMemory` stores the growing messages list and applies FIFO truncation if the number of observation turns exceeds `max_observations=10`. This prevents context length blowout on complex multi-step problems.

**Parser:** `parse_model_output()` uses regexes to extract the three expected fields. If the model outputs `Final Answer: (B)` it sets `is_final=True`. If it outputs `Action: Calculator\nAction Input: 2**10` it sets `action="Calculator"`. The `extract_answer_letter()` fallback handles cases where the model answers with a bare letter like `"B"`.

### 5. Tools (`src/agent/tools.py`)

**ImageAnalyzer** — passes the current sample's PIL image back through Qwen2-VL with the tool's question as the new user prompt. The model + processor are shared (not reloaded), so this is just another forward pass.

**Calculator** — first tries `sympy.sympify()` for symbolic expressions (handles `sqrt(144)`, `integrate(x**2, (x,0,3))`, `sin(pi/6)`). Falls back to `numexpr.evaluate()` for numeric expressions. Blocks `import`, `__`, `open`, `exec`, `eval`, `os.`, `sys.` patterns before executing.

**CodeExecutor** — compiles user code through `RestrictedPython.compile_restricted()`, which statically blocks filesystem and network access. Runs in a namespace that exposes only `math`, `statistics`, and captures `print()` output via a `StringIO` redirect.

### 6. Evaluation (`scripts/eval.py` and `scripts/run_agent.py`)

Two evaluation modes:

**Direct decode** (`eval.py`) — prompts the model to output the answer letter directly (greedy, no tools). Fast (1 forward pass per example), good for checking SFT quality before running the agent.

**Agent evaluation** (`run_agent.py`) — full ReAct loop on the test split. Outputs a `predictions.jsonl` with per-example breakdowns. W&B receives:
- Running accuracy (logged every 100 examples)
- Final exact match accuracy
- Per-subject breakdown (natural science / social science / language science)
- Per-grade breakdown (grade 1–12)
- Image vs text-only accuracy split
- A W&B Table of the first 200 predictions for qualitative review

### 7. Rewards (`src/agent/reward.py`) — v2 GRPO scaffold

Three reward signals are computed and logged during evaluation (v1). In v2 they will become the GRPO training signal:

| Reward | Formula | Range |
|--------|---------|-------|
| `exact_match_reward` | 1.0 if predicted letter == correct letter | {0, 1} |
| `format_reward` | Score for Thought/Action/Final Answer structure | [0, 1] |
| `efficiency_reward` | Bonus for solving in fewer steps (correct only) | [0, 0.5] |
| `combined_reward` | 1.0×exact + 0.1×format + 0.05×efficiency | [0, ~1.55] |

---

## Dataset

| Property | Value |
|----------|-------|
| Name | ScienceQA |
| HF ID | `derek-thomas/ScienceQA` |
| Size | 21,208 examples |
| Train / Val / Test | 12,726 / 4,241 / 4,241 |
| Subjects | Natural Science, Social Science, Language Science |
| Grades | Grade 1 – Grade 12 + College |
| Image % | ~48% of examples have an image |
| Answer format | 0-indexed multiple choice (2–5 options) |
| Extra fields | lecture, solution, topic, category, skill |

---

## Environment setup

```bash
# Clone and enter repo
git clone https://github.com/ngangada/scienceqa-multimodal-agent
cd scienceqa-multimodal-agent

# Reuse the existing conda env from Repo 1
conda activate ~/envs/gsm8k_agent

# Install additional dependencies
pip install -r requirements.txt

# Copy and fill environment variables
cp .env.example .env
# Edit .env: add WANDB_API_KEY and HF_TOKEN
```

---

## Running on ASU Sol (SLURM)

All paths are pre-configured for `user=ngangada`, `account=grp_cbaral`, scratch at `/scratch/ngangada/portfolio/scienceqa-multimodal-agent`.

```bash
# Step 0 — Download and preprocess dataset (CPU job, ~30 min)
sbatch configs/slurm_00_data.sh

# Step 1 — SFT training (1× A100 80GB, ~10–12 hours)
sbatch configs/slurm_01_train.sh

# Step 2 — Run ReAct agent on test split (~3–4 hours)
ADAPTER_PATH=/scratch/ngangada/portfolio/scienceqa-multimodal-agent/outputs/best_checkpoint \
sbatch configs/slurm_02_run_agent.sh

# Step 3 — Direct-decode evaluation baseline (~1–2 hours)
ADAPTER_PATH=/scratch/ngangada/portfolio/scienceqa-multimodal-agent/outputs/best_checkpoint \
sbatch configs/slurm_03_eval.sh
```

Check job status and logs:
```bash
squeue -u ngangada
tail -f /scratch/ngangada/portfolio/scienceqa-multimodal-agent/logs/train_<JOBID>.out
```

---

## Running locally (smoke test)

```bash
# Download a small slice of data
python scripts/load_data.py \
  --output_dir /tmp/sqadata \
  --max_samples 100

# Inspect it
python scripts/inspect_dataset.py --data_dir /tmp/sqadata

# Run tests (no GPU, no network required)
make test

# Count tests
make count-tests    # → 136
```

---

## Testing

```bash
make test             # all 136 tests with coverage report
make test-unit        # 113 unit tests only (fast, no GPU)
make test-integration # 23 integration tests
```

Test coverage by module:

| Module | Tests | File |
|--------|-------|------|
| `schema.py` | 8 | `test_schema.py` |
| `parser.py` | 10 | `test_parser.py` |
| `memory.py` | 9 | `test_memory.py` |
| `reward.py` | 8 | `test_reward.py` |
| `tools.py` | 12 | `test_tools.py` |
| `prompt_templates.py` | 8 | `test_prompt_templates.py` |
| `metrics.py` | 9 | `test_metrics.py` |
| `scoring.py` | 7 | `test_scoring.py` |
| `collator.py` | 5 | `test_collator.py` |
| `loader.py` | 5 | `test_loader.py` |
| `preprocessor.py` | 4 | `test_preprocessor.py` |
| `image_utils.py` | 6 | `test_image_utils.py` |
| `math_utils.py` | 6 | `test_math_utils.py` |
| `lora_config.py` | 4 | `test_lora_config.py` |
| `callbacks.py` | 3 | `test_callbacks.py` |
| `checkpoint.py` | 3 | `test_checkpoint.py` |
| `sft_trainer.py` | 3 | `test_sft_trainer.py` |
| `evaluator.py` | 2 | `test_evaluator.py` |
| `agent/loop.py` | 5 | `test_agent_loop.py` |
| utils (3 files) | 7 | `test_device/logging/wandb_utils.py` |
| Integration | 23 | `tests/integration/` |
| **Total** | **136** | |

---

## W&B logging

Every job logs to the `scienceqa-multimodal-agent` W&B project. Tracked metrics:

**Training:**
- `train/loss`, `train/learning_rate`, `train/grad_norm`
- `eval/exact_match` (checkpoint selection criterion)
- `eval/loss`

**Agent / Evaluation:**
- `running_accuracy` (every 100 examples)
- `final_accuracy`
- Per-subject accuracy (natural_science, social_science, language_science)
- Per-grade accuracy (grade_1 … grade_12, college)
- `has_image_accuracy`, `text_only_accuracy`
- Prediction table (first 200 rows): question, predicted, correct, is_correct, num_steps, tool_calls

---

## Exporting the model

To merge LoRA weights into the base model (for vLLM serving or HuggingFace Hub upload):

```bash
python scripts/export_model.py \
  --base_model Qwen/Qwen2-VL-7B-Instruct \
  --adapter_path /scratch/ngangada/portfolio/scienceqa-multimodal-agent/outputs/best_checkpoint \
  --output_dir /scratch/ngangada/portfolio/scienceqa-multimodal-agent/merged_model \
  --hf_cache_dir /scratch/ngangada/hf_cache
```

The merged model can be loaded without PEFT:
```python
from transformers import AutoModelForVision2Seq, AutoProcessor
model = AutoModelForVision2Seq.from_pretrained("./merged_model", torch_dtype=torch.bfloat16)
```

---

## Roadmap

**v1 (current) — SFT**
- [x] Qwen2-VL-7B-Instruct + LoRA SFT on ScienceQA
- [x] Multimodal ReAct agent with ImageAnalyzer / Calculator / CodeExecutor
- [x] Direct-decode baseline evaluator
- [x] Per-subject / per-grade / image-vs-text accuracy breakdowns
- [x] 136 tests, 0 syntax errors, full W&B logging

**v2 — GRPO**
- [ ] Group Relative Policy Optimization using `combined_reward()` from `reward.py`
- [ ] vLLM rollout generation for speed (same pattern as Repo 1)
- [ ] Reward shaping: penalise redundant tool calls
- [ ] HuggingFace Hub release of merged model

---

## Stack

| Component | Library / Version |
|-----------|------------------|
| Model | Qwen2-VL-7B-Instruct |
| Framework | transformers 4.51.3 |
| Fine-tuning | PEFT (LoRA) |
| Training loop | HuggingFace Trainer |
| Vision utils | qwen-vl-utils, Pillow |
| Math safety | sympy, numexpr |
| Code safety | RestrictedPython |
| Experiment tracking | W&B |
| Dataset | HuggingFace datasets |
| Cluster | ASU Sol, SLURM, A100 80GB |
| Testing | pytest, pytest-cov, pytest-mock |

---

## Project structure rationale

Every module boundary has a single reason to exist:

- `schema.py` is the only place `ScienceQASample` is defined — no dict-key bugs anywhere else
- `prompt_templates.py` is the only place prompt strings live — changing a prompt updates both SFT and the agent simultaneously
- `parser.py` is separate from `loop.py` so parsing logic can be tested without running the model
- `memory.py` is separate from `loop.py` so truncation strategy can be tested and swapped independently
- `tools.py` tools are each independently testable — Calculator tests don't require an image
- `metrics.py` is separate from `evaluator.py` so aggregate functions can be used in both the Trainer callback and the standalone eval script
- `checkpoint.py` centralises adapter save/load/merge so no script duplicates this logic

---

*Built for the AI/ML engineer portfolio — ASU Sol A100 cluster, May 2026.*
