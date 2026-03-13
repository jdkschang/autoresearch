# CLAUDE.md — autoresearch

Autonomous pretraining research swarm. An LLM-driven framework where AI agents
autonomously modify, train, and evaluate neural network models to optimize
hyperparameters without human intervention.

## Project Structure

```
autoresearch/
├── train.py          # Model + optimizer + training loop (AGENT-EDITABLE)
├── prepare.py        # Data prep, tokenizer, dataloader, eval (READ-ONLY)
├── program.md        # Agent instructions & constraints (HUMAN-EDITED)
├── analysis.ipynb    # Jupyter notebook for analyzing experiment results
├── pyproject.toml    # Python project config & dependencies
├── uv.lock           # Locked dependency versions
├── .python-version   # Python 3.10
└── README.md         # Project overview & quick start
```

## Key Rules

- **Only modify `train.py`** — this is the sole file agents should edit.
- **Never modify `prepare.py`** — data loading, tokenization, and evaluation are fixed.
- **Never add dependencies** — only use packages already in `pyproject.toml`.
- **Never modify evaluation** — `evaluate_bpb()` in `prepare.py` is canonical.
- **Metric: `val_bpb`** (validation bits-per-byte) — lower is better, vocabulary-size independent.
- **Time budget: 5 minutes** of wall-clock training time (excludes startup/compilation/eval).

## Tech Stack

- **Python 3.10+** with **uv** package manager
- **PyTorch 2.9.1** (CUDA 12.8) — GPU-only, NVIDIA (tested on H100)
- **Flash Attention 3** via `kernels` package
- **tiktoken** / **rustbpe** for tokenization
- **pyarrow** for Parquet data I/O

## Commands

```bash
# Install dependencies
uv sync

# One-time data preparation (~2 min)
uv run prepare.py

# Run a training experiment (~5 min)
uv run train.py

# Run with output capture (standard for agent experiments)
uv run train.py > run.log 2>&1
```

There is no test suite. Validation is done via training runs producing `val_bpb`.

## Architecture Overview (train.py)

### Model: GPT-style transformer
- `GPTConfig` — dataclass controlling architecture (n_layer, n_head, n_embd, etc.)
- `CausalSelfAttention` — multi-head attention with RoPE, Flash Attention 3, windowed attention, optional value embeddings
- `MLP` — 4x expansion with ReLU-squared activation
- `Block` — attention + MLP with residual connections, per-layer scaling
- `GPT` — full model with softcapped logits, skip connections, value embeddings

### Optimizer: MuonAdamW (custom)
- **AdamW** for embeddings, unembedding, and scalar parameters
- **Muon** for matrix parameters (orthogonalization + variance reduction + cautious weight decay)
- Momentum scheduling (0.85 → 0.95), weight decay scheduling (initial → 0)

### Key Hyperparameters
| Parameter | Default | Description |
|-----------|---------|-------------|
| `DEPTH` | 8 | Number of transformer layers |
| `ASPECT_RATIO` | 64 | model_dim = depth * 64 |
| `HEAD_DIM` | 128 | Target head dimension |
| `TOTAL_BATCH_SIZE` | 2^19 | ~524K tokens/step |
| `MATRIX_LR` | 0.04 | Muon learning rate |
| `EMBEDDING_LR` | 0.6 | Token embedding LR (Adam) |
| `UNEMBEDDING_LR` | 0.004 | Output head LR (Adam) |
| `WEIGHT_DECAY` | 0.2 | Cautious weight decay |
| `WARMDOWN_RATIO` | 0.5 | Cooldown fraction |
| `WINDOW_PATTERN` | "SSSL" | Attention window pattern (S=half, L=full) |

### Training Loop Behavior
- Gradient accumulation to reach `TOTAL_BATCH_SIZE`
- Loss explosion detection: NaN or loss > 100 triggers immediate failure
- Runs exactly 5 minutes, stops after step 10 minimum
- Outputs structured metrics to stdout (parsed by agents)

### Output Metrics
```
val_bpb:          float   # THE metric (lower = better)
training_seconds: float   # wall-clock training time
peak_vram_mb:     float   # peak GPU memory
mfu_percent:      float   # model FLOPs utilization
total_tokens_M:   float   # millions of tokens processed
num_steps:        int     # optimizer steps taken
num_params_M:     float   # model parameters (millions)
depth:            int     # number of layers
```

## Experiment Workflow

1. Read `program.md` for current research goals and constraints
2. Modify `train.py` with a specific hypothesis
3. Run `uv run train.py > run.log 2>&1` (max 10 min timeout)
4. Parse `val_bpb` from output
5. If improvement: keep changes, commit with description
6. If regression or crash: revert changes, log result
7. Record result in `results.tsv` (commit, val_bpb, memory_gb, status, description)
8. Repeat

## Data & Caching

- Dataset: [climbmix-400b](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle) (Parquet shards)
- Cache location: `~/.cache/autoresearch/` (data shards + tokenizer)
- Constants: `MAX_SEQ_LEN=2048`, `VOCAB_SIZE=8192`, `TIME_BUDGET=300s`
- Dataloader uses BOS-token-aligned, best-fit packing (no padding, 100% utilization)

## Branching Convention

- Experimental runs go on `autoresearch/<tag>` branches
- One commit per experiment with a short description
- `results.tsv` is gitignored (local tracking only)

## No CI/CD or Linting

There are no CI pipelines, linting configs, or formatting tools configured.
Code quality is maintained through simplicity — prefer clean, minimal changes
over complex optimizations. The `program.md` specifies a simplicity criterion:
prefer simpler code and penalize ugly complexity.
