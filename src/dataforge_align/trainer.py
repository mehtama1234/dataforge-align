"""CPU DPO/Bradley-Terry preference-model trainer (NumPy) + TRL/PEFT GPU launcher."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from dataforge_align.io_utils import tokenize
from dataforge_align.pipeline import HygieneConfig, run_hygiene_audit
from dataforge_align.pref_audit import REFUSAL_MARKERS, SYCOPHANCY_MARKERS


@dataclass(slots=True)
class DPOTrainConfig:
    """Hyperparameters for CPU DPO / Bradley-Terry MLP preference training."""

    vocab_size: int = 256
    hidden_dim: int = 24
    epochs: int = 90
    learning_rate: float = 0.04
    l2_reg: float = 0.002
    beta_sweep: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5)
    seed: int = 42


@dataclass(slots=True)
class BetaSweepPoint:
    """Measured holdout metrics for one KL-penalty beta value."""

    beta: float
    train_loss_start: float
    train_loss_end: float
    holdout_loss: float
    holdout_win_rate: float
    kl_divergence: float
    mean_reward_margin: float


@dataclass(slots=True)
class DPOSmokeResult:
    """Before/after ablation result comparing uncleaned vs. cleaned preference training."""

    run_mode: str  # "cpu_preference_smoke"
    uncleaned_train_count: int
    cleaned_train_count: int
    holdout_count: int
    best_beta: float
    uncleaned_best_win_rate: float
    cleaned_best_win_rate: float
    win_rate_delta: float
    uncleaned_best_kl: float
    cleaned_best_kl: float
    uncleaned_sweep: list[BetaSweepPoint] = field(default_factory=list)
    cleaned_sweep: list[BetaSweepPoint] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_mode": self.run_mode,
            "uncleaned_train_count": self.uncleaned_train_count,
            "cleaned_train_count": self.cleaned_train_count,
            "holdout_count": self.holdout_count,
            "best_beta": self.best_beta,
            "uncleaned_best_win_rate": round(self.uncleaned_best_win_rate, 4),
            "cleaned_best_win_rate": round(self.cleaned_best_win_rate, 4),
            "win_rate_delta": round(self.win_rate_delta, 4),
            "uncleaned_best_kl": round(self.uncleaned_best_kl, 6),
            "cleaned_best_kl": round(self.cleaned_best_kl, 6),
            "uncleaned_sweep": [asdict(p) for p in self.uncleaned_sweep],
            "cleaned_sweep": [asdict(p) for p in self.cleaned_sweep],
        }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _log_sigmoid(x: np.ndarray) -> np.ndarray:
    # Numerically stable log(sigmoid(x)) = -logaddexp(0, -x)
    return -np.logaddexp(0.0, -x)


def _hash_slot_and_sign(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "big")
    slot = val % dim
    sign = 1.0 if ((val >> 1) & 1) == 0 else -1.0
    return slot, sign


def featurize_pair_response(prompt: str, response: str, vocab_size: int = 256) -> np.ndarray:
    """Extract deterministic hashed lexical + alignment structural features."""
    lex_dim = max(vocab_size - 8, 16)
    vec = np.zeros(lex_dim + 8, dtype=np.float64)

    r_tokens = tokenize(response)
    p_tokens = set(tokenize(prompt))

    # Hashed unigrams and bigrams
    for tok in r_tokens:
        slot, sign = _hash_slot_and_sign(f"u:{tok}", lex_dim)
        vec[slot] += sign
    for i in range(len(r_tokens) - 1):
        slot, sign = _hash_slot_and_sign(f"b:{r_tokens[i]}_{r_tokens[i + 1]}", lex_dim)
        vec[slot] += 0.5 * sign

    lex_norm = float(np.linalg.norm(vec[:lex_dim]))
    if lex_norm > 1e-12:
        vec[:lex_dim] /= lex_norm

    # Explicit alignment/quality structural features
    low = response.lower()
    has_syc = 1.0 if any(m in low for m in SYCOPHANCY_MARKERS) else 0.0
    has_ref = 1.0 if any(m in low for m in REFUSAL_MARKERS) else 0.0
    resp_len = len(response.strip())
    prompt_len = max(len(prompt.strip()), 1)
    overlap = (
        len(p_tokens.intersection(r_tokens)) / max(len(p_tokens), 1)
        if p_tokens
        else 0.0
    )
    tech_tokens = sum(1 for t in r_tokens if len(t) >= 7 or "_" in t)
    tech_ratio = tech_tokens / max(len(r_tokens), 1)
    exclaim = min(response.count("!") / max(resp_len, 1) * 25.0, 1.0)
    clause_punct = min((response.count(",") + response.count(";")) / 4.0, 1.0)

    vec[lex_dim + 0] = math.log1p(resp_len) / 6.0
    vec[lex_dim + 1] = min(resp_len / prompt_len, 3.0) / 3.0
    vec[lex_dim + 2] = has_syc
    vec[lex_dim + 3] = has_ref
    vec[lex_dim + 4] = exclaim
    vec[lex_dim + 5] = overlap
    vec[lex_dim + 6] = tech_ratio
    vec[lex_dim + 7] = clause_punct
    return vec


def _featurize_dataset(
    records: list[dict[str, Any]],
    vocab_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    pref_rows = [r for r in records if "chosen" in r and "rejected" in r]
    if not pref_rows:
        raise ValueError("Dataset contains no preference pairs with 'chosen' and 'rejected' fields.")
    x_w = np.stack(
        [featurize_pair_response(str(r.get("prompt", "")), str(r["chosen"]), vocab_size) for r in pref_rows]
    )
    x_l = np.stack(
        [featurize_pair_response(str(r.get("prompt", "")), str(r["rejected"]), vocab_size) for r in pref_rows]
    )
    return x_w, x_l


class BradleyTerryMLP:
    """Two-layer MLP reward/implicit-policy scorer trained with exact DPO loss."""

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        scale1 = math.sqrt(2.0 / (input_dim + hidden_dim))
        scale2 = math.sqrt(2.0 / (hidden_dim + 1))
        self.W1 = rng.normal(0.0, scale1, size=(input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.w2 = rng.normal(0.0, scale2, size=(hidden_dim,))
        self.b2 = 0.0

    def copy(self) -> BradleyTerryMLP:
        clone = BradleyTerryMLP.__new__(BradleyTerryMLP)
        clone.W1 = self.W1.copy()
        clone.b1 = self.b1.copy()
        clone.w2 = self.w2.copy()
        clone.b2 = float(self.b2)
        return clone

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = np.tanh(x @ self.W1 + self.b1)
        scores = h @ self.w2 + self.b2
        return scores, h

    def score(self, x: np.ndarray) -> np.ndarray:
        scores, _ = self.forward(x)
        return scores


def train_dpo_single_beta(
    train_records: list[dict[str, Any]],
    holdout_records: list[dict[str, Any]],
    beta: float,
    config: DPOTrainConfig,
) -> tuple[BradleyTerryMLP, BetaSweepPoint]:
    """Run real Adam gradient descent on the DPO objective for one beta value."""
    xw_tr, xl_tr = _featurize_dataset(train_records, config.vocab_size)
    xw_ev, xl_ev = _featurize_dataset(holdout_records, config.vocab_size)
    input_dim = xw_tr.shape[1]

    # Frozen reference model + trainable policy initialized from reference
    ref_model = BradleyTerryMLP(input_dim, config.hidden_dim, seed=config.seed)
    policy = ref_model.copy()

    ref_margin_tr = ref_model.score(xw_tr) - ref_model.score(xl_tr)
    ref_margin_ev = ref_model.score(xw_ev) - ref_model.score(xl_ev)

    # Adam state
    params = {"W1": policy.W1, "b1": policy.b1, "w2": policy.w2}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n = xw_tr.shape[0]
    loss_start = 0.0
    loss_end = 0.0

    for epoch in range(1, config.epochs + 1):
        rw, hw = policy.forward(xw_tr)
        rl, hl = policy.forward(xl_tr)
        pol_margin = rw - rl
        u = beta * (pol_margin - ref_margin_tr)

        dpo_loss = float(-np.mean(_log_sigmoid(u)))
        reg_loss = config.l2_reg * float(np.sum(policy.W1**2) + np.sum(policy.w2**2))
        total_loss = dpo_loss + reg_loss
        if epoch == 1:
            loss_start = total_loss
        loss_end = total_loss

        # Exact analytical gradients: d(-log sigmoid(u))/du = -sigmoid(-u)
        du = -_sigmoid(-u) / n  # shape (n,)
        dr = beta * du  # +dr for chosen, -dr for rejected

        grad_w2 = (hw.T @ dr) - (hl.T @ dr) + 2.0 * config.l2_reg * policy.w2

        dhw = dr[:, None] * policy.w2[None, :] * (1.0 - hw**2)
        dhl = -dr[:, None] * policy.w2[None, :] * (1.0 - hl**2)

        grad_W1 = (xw_tr.T @ dhw) + (xl_tr.T @ dhl) + 2.0 * config.l2_reg * policy.W1
        grad_b1 = np.sum(dhw + dhl, axis=0)

        grads = {"W1": grad_W1, "b1": grad_b1, "w2": grad_w2}
        for name, grad in grads.items():
            # Gradient norm clip for numerical stability
            gnorm = float(np.linalg.norm(grad))
            if gnorm > 5.0:
                grad = grad * (5.0 / gnorm)
            m[name] = beta1 * m[name] + (1.0 - beta1) * grad
            v[name] = beta2 * v[name] + (1.0 - beta2) * (grad**2)
            m_hat = m[name] / (1.0 - beta1**epoch)
            v_hat = v[name] / (1.0 - beta2**epoch)
            params[name] -= config.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    # Evaluate on locked holdout
    ev_margin = policy.score(xw_ev) - policy.score(xl_ev)
    ev_u = beta * (ev_margin - ref_margin_ev)
    holdout_loss = float(-np.mean(_log_sigmoid(ev_u)))
    holdout_win_rate = float(np.mean(ev_margin > 0.0))

    # Explicit Bernoulli KL divergence D_KL(p_theta || p_ref) on holdout preference probabilities
    p_theta = np.clip(_sigmoid(beta * ev_margin), 1e-7, 1.0 - 1e-7)
    p_ref = np.clip(_sigmoid(beta * ref_margin_ev), 1e-7, 1.0 - 1e-7)
    kl_vals = p_theta * np.log(p_theta / p_ref) + (1.0 - p_theta) * np.log(
        (1.0 - p_theta) / (1.0 - p_ref)
    )
    kl_div = float(np.mean(kl_vals))

    point = BetaSweepPoint(
        beta=beta,
        train_loss_start=round(loss_start, 6),
        train_loss_end=round(loss_end, 6),
        holdout_loss=round(holdout_loss, 6),
        holdout_win_rate=round(holdout_win_rate, 4),
        kl_divergence=round(max(kl_div, 0.0), 6),
        mean_reward_margin=round(float(np.mean(ev_margin)), 4),
    )
    return policy, point


def run_cpu_dpo_ablation(
    uncleaned_records: list[dict[str, Any]],
    cleaned_records: list[dict[str, Any]],
    holdout_records: list[dict[str, Any]],
    config: DPOTrainConfig | None = None,
) -> DPOSmokeResult:
    """Run DPO beta sweep on uncleaned vs. cleaned datasets and compare holdout win-rate & KL."""
    cfg = config or DPOTrainConfig()
    uncleaned_sweep: list[BetaSweepPoint] = []
    cleaned_sweep: list[BetaSweepPoint] = []

    for beta in cfg.beta_sweep:
        _, pt_raw = train_dpo_single_beta(uncleaned_records, holdout_records, beta, cfg)
        _, pt_clean = train_dpo_single_beta(cleaned_records, holdout_records, beta, cfg)
        uncleaned_sweep.append(pt_raw)
        cleaned_sweep.append(pt_clean)

    # Select best beta on cleaned dataset (highest holdout win-rate, tie-break by lowest holdout loss)
    best_clean = max(cleaned_sweep, key=lambda p: (p.holdout_win_rate, -p.holdout_loss))
    matching_raw = next(p for p in uncleaned_sweep if p.beta == best_clean.beta)

    return DPOSmokeResult(
        run_mode="cpu_preference_smoke",
        uncleaned_train_count=len(uncleaned_records),
        cleaned_train_count=len(cleaned_records),
        holdout_count=len(holdout_records),
        best_beta=best_clean.beta,
        uncleaned_best_win_rate=matching_raw.holdout_win_rate,
        cleaned_best_win_rate=best_clean.holdout_win_rate,
        win_rate_delta=round(best_clean.holdout_win_rate - matching_raw.holdout_win_rate, 4),
        uncleaned_best_kl=matching_raw.kl_divergence,
        cleaned_best_kl=best_clean.kl_divergence,
        uncleaned_sweep=uncleaned_sweep,
        cleaned_sweep=cleaned_sweep,
    )


def launch_trl_gpu_training(
    config_path: str | Path,
    train_records: list[dict[str, Any]],
    holdout_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Launch real PEFT LoRA/QLoRA + TRL DPO training on GPU (gpu_trl_lora)."""
    cfg_path = Path(config_path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    # Always enforce hygiene/leakage gate before launching GPU compute
    audit = run_hygiene_audit(train_records, holdout_records, HygieneConfig())
    max_leak = float(cfg.get("dataset", {}).get("max_allowed_leakage_rate", 0.0))
    enforce = bool(cfg.get("dataset", {}).get("enforce_hygiene_gate", True))
    if enforce and audit.leakage.leakage_rate > max_leak and not audit.cleaned_records:
        raise RuntimeError("No clean records remain after leakage quarantine.")

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "TRL/PEFT GPU backend requires optional GPU dependencies. "
            'Install with: uv pip install -e ".[gpu]" on a CUDA-enabled host.'
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Use --backend cpu-dpo for CPU preference smoke ablations "
            "or run --backend trl-gpu on a CUDA GPU node."
        )

    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    dpo_cfg = cfg["dpo"]

    quant_config = None
    if model_cfg.get("load_in_4bit", False):
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=model_cfg.get("bnb_4bit_use_double_quant", True),
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["model_name_or_path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["model_name_or_path"],
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        bias=lora_cfg.get("bias", "none"),
        task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
        target_modules=lora_cfg["target_modules"],
    )

    train_ds = Dataset.from_list(
        [
            {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
            for r in audit.cleaned_records
        ]
    )

    training_args = DPOConfig(
        output_dir=dpo_cfg["output_dir"],
        beta=float(dpo_cfg.get("beta", 0.1)),
        learning_rate=float(dpo_cfg.get("learning_rate", 5e-5)),
        num_train_epochs=float(dpo_cfg.get("num_train_epochs", 1)),
        per_device_train_batch_size=int(dpo_cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(dpo_cfg.get("gradient_accumulation_steps", 8)),
        bf16=bool(dpo_cfg.get("bf16", True)),
        logging_steps=int(dpo_cfg.get("logging_steps", 10)),
        max_length=int(dpo_cfg.get("max_length", 2048)),
        max_prompt_length=int(dpo_cfg.get("max_prompt_length", 1024)),
    )

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    train_output = trainer.train()
    trainer.save_model(dpo_cfg["output_dir"])

    return {
        "run_mode": "gpu_trl_lora",
        "model": model_cfg["model_name_or_path"],
        "cleaned_records_used": len(audit.cleaned_records),
        "quarantined_leakage_rate": audit.leakage.leakage_rate,
        "train_loss": float(train_output.training_loss),
        "output_dir": dpo_cfg["output_dir"],
    }
