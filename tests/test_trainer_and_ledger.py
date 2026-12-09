"""Tests for CPU DPO/Bradley-Terry gradient descent trainer and hash-chained Ablation Ledger."""

import json
from pathlib import Path

import pytest

from dataforge_align.io_utils import load_jsonl
from dataforge_align.ledger import AblationLedger
from dataforge_align.pipeline import HygieneConfig, run_hygiene_audit
from dataforge_align.trainer import (
    DPOTrainConfig,
    launch_trl_gpu_training,
    run_cpu_dpo_ablation,
    train_dpo_single_beta,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dpo_gradient_descent_reduces_loss_and_computes_nonnegative_kl() -> None:
    train = load_jsonl(REPO_ROOT / "datasets" / "preferences_raw.jsonl")
    holdout = load_jsonl(REPO_ROOT / "datasets" / "holdout_eval.jsonl")
    audit = run_hygiene_audit(train, holdout, HygieneConfig())

    cfg = DPOTrainConfig(epochs=60, learning_rate=0.04, beta_sweep=(0.1,), seed=42)
    _, pt = train_dpo_single_beta(audit.cleaned_records, holdout, beta=0.1, config=cfg)

    assert pt.train_loss_end < pt.train_loss_start
    assert pt.kl_divergence >= 0.0
    assert pt.holdout_win_rate >= 0.75


def test_cleaned_dataset_improves_holdout_win_rate_over_uncleaned() -> None:
    raw = load_jsonl(REPO_ROOT / "datasets" / "preferences_raw.jsonl")
    holdout = load_jsonl(REPO_ROOT / "datasets" / "holdout_eval.jsonl")
    audit = run_hygiene_audit(raw, holdout, HygieneConfig())

    cfg = DPOTrainConfig(epochs=90, learning_rate=0.04, beta_sweep=(0.05, 0.1, 0.25, 0.5), seed=42)
    smoke = run_cpu_dpo_ablation(raw, audit.cleaned_records, holdout, cfg)

    assert smoke.run_mode == "cpu_preference_smoke"
    assert len(smoke.cleaned_sweep) == 4
    assert smoke.cleaned_best_win_rate >= smoke.uncleaned_best_win_rate
    assert smoke.cleaned_best_win_rate >= 0.85


def test_trl_gpu_launcher_fails_cleanly_without_gpu_stack() -> None:
    raw = load_jsonl(REPO_ROOT / "datasets" / "preferences_raw.jsonl")
    holdout = load_jsonl(REPO_ROOT / "datasets" / "holdout_eval.jsonl")
    cfg_path = REPO_ROOT / "configs" / "qwen25_7b_qlora_dpo.yaml"

    with pytest.raises(RuntimeError, match="GPU|CUDA"):
        launch_trl_gpu_training(cfg_path, raw, holdout)


def test_ablation_ledger_hash_chain_and_tamper_detection(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ablation_ledger.json"
    ledger = AblationLedger(ledger_path)

    e1 = ledger.append_entry(
        run_mode="cpu_preference_smoke",
        dataset_sha256="aaa111",
        cleaned_dataset_sha256="bbb222",
        holdout_sha256="ccc333",
        hyperparameters={"epochs": 90, "beta_sweep": [0.1]},
        duplicate_rate=0.12,
        leakage_rate=0.08,
        uncleaned_holdout_win_rate=0.75,
        cleaned_holdout_win_rate=0.9375,
        win_rate_delta=0.1875,
        kl_divergence=0.042,
        best_beta=0.1,
    )
    e2 = ledger.append_entry(
        run_mode="cpu_preference_smoke",
        dataset_sha256="aaa111",
        cleaned_dataset_sha256="ddd444",
        holdout_sha256="ccc333",
        hyperparameters={"epochs": 120, "beta_sweep": [0.25]},
        duplicate_rate=0.12,
        leakage_rate=0.0,
        uncleaned_holdout_win_rate=0.75,
        cleaned_holdout_win_rate=1.0,
        win_rate_delta=0.25,
        kl_divergence=0.061,
        best_beta=0.25,
    )

    assert e2.prev_hash == e1.entry_hash
    valid, errors = ledger.verify()
    assert valid is True
    assert errors == []

    # Tamper with a metric in entry 0 and verify detection
    raw_entries = json.loads(ledger_path.read_text(encoding="utf-8"))
    raw_entries[0]["cleaned_holdout_win_rate"] = 0.9999
    ledger_path.write_text(json.dumps(raw_entries, indent=2), encoding="utf-8")

    valid_after, errors_after = ledger.verify()
    assert valid_after is False
    assert any("tamper detected" in err for err in errors_after)
