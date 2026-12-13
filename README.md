# DataForge Align

[![CI](https://github.com/mehtama1234/dataforge-align/actions/workflows/ci.yml/badge.svg)](https://github.com/mehtama1234/dataforge-align/actions/workflows/ci.yml)

[Portfolio Hub](https://mehtama1234.github.io/ai-engineering-portfolio/) · [Flagship Showcase](https://mehtama1234.github.io/ai-engineering-portfolio/flagships.html) · [12-Slide Deck](https://mehtama1234.github.io/ai-engineering-portfolio/deck.html) · [1-Page Brief](https://mehtama1234.github.io/ai-engineering-portfolio/one-pager.html) · [Live Production Mesh](https://github.com/mehtama1234/ai-platform-mesh)

Post-training data hygiene, train/eval contamination auditing, preference-pair quality diagnostics, DPO/LoRA training, and a cryptographically hash-chained ablation ledger.

## Capabilities

1. **Exact & MinHash/LSH Deduplication (`src/dataforge_align/dedup.py`)**: Two-stage deduplicator combining exact SHA-256 normalized text hashing with deterministic banded MinHash + Locality-Sensitive Hashing (configurable shingle size, permutation count, LSH bands, and Jaccard threshold).
2. **Train/Eval Contamination & Leakage Auditor (`src/dataforge_align/leakage.py`)**: Audits training corpora against locked holdout evaluation sets using exact SHA-256 matching, configurable n-gram overlap (default 8-gram and 13-gram), and fuzzy shingle Jaccard similarity, emitting a structured quarantine report.
3. **Preference-Pair Quality Auditor (`src/dataforge_align/pref_audit.py`)**: Checks DPO/RLHF pairs for chosen-vs-rejected length-bias correlation, sycophancy/refusal imbalance, suspected label flips, chosen-vs-rejected similarity collisions, and empty or truncated completions.
4. **DPO Preference Training & GPU Launcher (`src/dataforge_align/trainer.py`)**:
   - `cpu_preference_smoke` (`--backend cpu-dpo`): Real NumPy two-layer Bradley-Terry MLP optimized via Adam on the exact DPO loss across a KL-penalty $\beta$ sweep, comparing uncleaned vs. cleaned training data on a locked holdout set (win-rate, holdout DPO loss, and Bernoulli KL divergence).
   - `gpu_trl_lora` (`--backend trl-gpu`): `peft` + `trl` QLoRA/LoRA DPO/GRPO launcher (implemented; no GPU run is recorded yet) with ready-to-run YAML configs for `Qwen2.5-7B-Instruct` and `Llama-3.1-8B-Instruct` in `configs/`, gated on the hygiene & leakage audit.
5. **Hash-Chained Ablation Ledger (`src/dataforge_align/ledger.py`)**: Append-only JSON ledger (`experiments/ablation_ledger.json`) chaining each run's SHA-256 entry hash to `prev_hash` (`GENESIS` at entry 0) along with dataset SHA-256 digests, hyperparameters, leakage rate, win-rate delta, and KL divergence.
6. **FastAPI Signal-Desk Workbench (`src/dataforge_align/api.py`)**: REST endpoints (`GET /health`, `POST /v1/audit/dataset`, `POST /v1/train/smoke`, `GET /v1/ledger`) plus a zero-CDN Signal-Desk HTML UI at `GET /`.

## Measured Results (`cpu_preference_smoke`)

All metrics below were measured directly on this repository's curated `datasets/preferences_raw.jsonl` (49 rows with deliberate exact duplicates, near-duplicates, holdout leaks, label flips, collisions, and truncated completions) evaluated against the locked `datasets/holdout_eval.jsonl` (16 pairs).

> **Execution Scope Note**: The numbers below are from the **`cpu_preference_smoke`** backend (2-layer Bradley-Terry MLP over deterministic hashed lexical + alignment features, trained with Adam on the DPO objective). They are **not** 7B/8B LLM GPU benchmarks. To run 7B/8B QLoRA/LoRA post-training on a CUDA node, install optional GPU dependencies (`uv pip install -e ".[gpu]"`) and launch `--backend trl-gpu` (`gpu_trl_lora`) with `configs/qwen25_7b_qlora_dpo.yaml` or `configs/llama31_8b_lora_grpo.yaml`.

### 1. Data Hygiene & Contamination Audit (`dataforge-align audit`)

| Stage / Metric | Measured Value |
| --- | ---: |
| Raw training records | 49 |
| Exact SHA-256 duplicates removed | 3 |
| MinHash + LSH near-duplicates removed (J = 0.782–0.815) | 3 |
| Duplicate rate | 12.24% (6 / 49) |
| Holdout contamination quarantined (1 exact, 3 13-gram) | 4 |
| Leakage rate (post-dedup) | 9.30% (4 / 43) |
| Suspected label flips dropped (sycophancy/refusal in chosen) | 5 |
| Chosen/rejected similarity collisions dropped | 2 |
| Empty or truncated completions dropped | 2 |
| Length-preference Pearson correlation ($r$) | 0.5425 |
| Clean records retained | 30 (61.22%) |

### 2. CPU DPO KL-Penalty $\beta$ Sweep (`cpu_preference_smoke`, 90 epochs, lr=0.04, seed=42)

| $\beta$ | Uncleaned Holdout Loss | Cleaned Holdout Loss | Uncleaned Win-Rate | Cleaned Win-Rate | Win-Rate $\Delta$ | Cleaned KL Divergence |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.4146 | 0.2817 | 100.0% | 100.0% | +0.0 pp | 0.1516 |
| 0.10 | 0.3482 | 0.1721 | 87.5% | 100.0% | +12.5 pp | 0.2794 |
| 0.25 | 0.3550 | 0.0965 | 87.5% | 100.0% | +12.5 pp | 0.4082 |
| **0.50** | **0.3925** | **0.0660** | **81.25%** | **100.0%** | **+18.75 pp** | **0.4701** |

At the lowest cleaned holdout DPO loss ($\beta = 0.50$), cleaning the dataset improves holdout win-rate from **81.25% to 100.0% (+18.75 percentage points)** and reduces holdout DPO loss from **0.3925 to 0.0660**. On the uncleaned corpus, larger $\beta$ values amplify the 5 label-flip noise pairs and degrade holdout accuracy.

## Quickstart

```bash
uv venv
uv pip install -e ".[dev]"

# 1. Run test suite (21 unit, MinHash/LSH, leakage, preference, DPO, ledger, API & CLI tests)
uv run pytest -q

# 2. Run dataset hygiene & contamination audit
uv run dataforge-align audit \
  --dataset datasets/preferences_raw.jsonl \
  --holdout datasets/holdout_eval.jsonl

# 3. Run CPU DPO beta sweep and append to the hash-chained ablation ledger
uv run dataforge-align train-smoke \
  --dataset datasets/preferences_raw.jsonl \
  --holdout datasets/holdout_eval.jsonl \
  --ledger experiments/ablation_ledger.json

# 4. Verify cryptographic ledger chain integrity
uv run dataforge-align verify-ledger --ledger experiments/ablation_ledger.json

# 5. Launch FastAPI Signal-Desk Workbench (http://127.0.0.1:8050)
uv run dataforge-align serve --host 127.0.0.1 --port 8050
```

### GPU Launch (`gpu_trl_lora`, not yet run)

On a CUDA-enabled machine:

```bash
uv pip install -e ".[gpu]"
uv run dataforge-align train-smoke \
  --backend trl-gpu \
  --config configs/qwen25_7b_qlora_dpo.yaml \
  --dataset datasets/preferences_raw.jsonl \
  --holdout datasets/holdout_eval.jsonl
```

## Repository Layout

```text
dataforge-align/
├── .github/workflows/ci.yml        # GitHub Actions CI (pytest + CLI audit + ledger verify)
├── configs/
│   ├── cpu_dpo_smoke.yaml          # CPU preference smoke config (cpu_preference_smoke)
│   ├── qwen25_7b_qlora_dpo.yaml    # Qwen2.5-7B-Instruct 4-bit QLoRA + DPO (gpu_trl_lora)
│   └── llama31_8b_lora_grpo.yaml   # Llama-3.1-8B-Instruct LoRA + GRPO (gpu_trl_lora)
├── datasets/
│   ├── preferences_raw.jsonl       # Curated preference pairs with deliberate defects
│   ├── sft_raw.jsonl               # Curated SFT dataset with dupes and a holdout leak
│   └── holdout_eval.jsonl          # Locked 16-pair holdout benchmark
├── experiments/
│   └── ablation_ledger.json        # SHA-256 hash-chained ablation ledger
├── src/dataforge_align/
│   ├── api.py                      # FastAPI workbench + zero-CDN Signal-Desk UI
│   ├── cli.py                      # dataforge-align CLI
│   ├── dedup.py                    # Exact SHA-256 + MinHash/LSH near-duplicate detector
│   ├── io_utils.py                 # Canonical JSONL I/O and SHA-256 hashing
│   ├── leakage.py                  # Exact, 8/13-gram & fuzzy Jaccard contamination auditor
│   ├── ledger.py                   # Cryptographically hash-chained ablation ledger
│   ├── pipeline.py                 # Unified hygiene audit orchestrator
│   ├── pref_audit.py               # Preference-pair quality & bias auditor
│   └── trainer.py                  # NumPy DPO MLP trainer + TRL/PEFT GPU launcher
├── tests/                          # 21 pytest unit & integration tests
├── Dockerfile
└── pyproject.toml
```
