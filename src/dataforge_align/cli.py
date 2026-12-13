"""Command-line interface for DataForge Align."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import uvicorn

from dataforge_align.dedup import DedupConfig
from dataforge_align.io_utils import load_jsonl, save_jsonl
from dataforge_align.leakage import LeakageConfig
from dataforge_align.ledger import AblationLedger
from dataforge_align.pipeline import HygieneConfig, run_hygiene_audit
from dataforge_align.trainer import (
    DPOTrainConfig,
    launch_trl_gpu_training,
    run_cpu_dpo_ablation,
)


def _cmd_audit(args: argparse.Namespace) -> int:
    train_records = load_jsonl(args.dataset)
    holdout_records = load_jsonl(args.holdout) if args.holdout else []

    cfg = HygieneConfig(
        dedup=DedupConfig(
            shingle_size=args.shingle_size,
            num_perm=args.num_perm,
            lsh_bands=args.lsh_bands,
            jaccard_threshold=args.dedup_threshold,
        ),
        leakage=LeakageConfig(
            ngram_sizes=tuple(args.ngram_sizes),
            jaccard_threshold=args.leakage_threshold,
        ),
    )
    report = run_hygiene_audit(train_records, holdout_records, cfg)

    if args.output_clean:
        save_jsonl(report.cleaned_records, args.output_clean)
    if args.output_quarantine:
        save_jsonl(report.leakage.quarantined_records, args.output_quarantine)

    print(json.dumps(report.to_summary_dict(), indent=2))
    return 0


def _cmd_train_smoke(args: argparse.Namespace) -> int:
    train_records = load_jsonl(args.dataset)
    holdout_records = load_jsonl(args.holdout)

    if args.backend == "trl-gpu":
        if not args.config:
            print("Error: --config is required for --backend trl-gpu", file=sys.stderr)
            return 2
        result = launch_trl_gpu_training(args.config, train_records, holdout_records)
        print(json.dumps(result, indent=2))
        return 0

    audit = run_hygiene_audit(train_records, holdout_records, HygieneConfig())
    train_cfg = DPOTrainConfig(
        epochs=args.epochs,
        learning_rate=args.lr,
        l2_reg=args.l2_reg,
        beta_sweep=tuple(args.betas),
        seed=args.seed,
    )
    smoke = run_cpu_dpo_ablation(train_records, audit.cleaned_records, holdout_records, train_cfg)

    ledger = AblationLedger(args.ledger)
    entry = ledger.append_entry(
        run_mode=smoke.run_mode,
        dataset_sha256=audit.raw_dataset_sha256,
        cleaned_dataset_sha256=audit.cleaned_dataset_sha256,
        holdout_sha256=audit.holdout_dataset_sha256,
        hyperparameters={
            "epochs": train_cfg.epochs,
            "learning_rate": train_cfg.learning_rate,
            "l2_reg": train_cfg.l2_reg,
            "beta_sweep": list(train_cfg.beta_sweep),
            "seed": train_cfg.seed,
        },
        duplicate_rate=audit.dedup.duplicate_rate,
        leakage_rate=audit.leakage.leakage_rate,
        uncleaned_holdout_win_rate=smoke.uncleaned_best_win_rate,
        cleaned_holdout_win_rate=smoke.cleaned_best_win_rate,
        win_rate_delta=smoke.win_rate_delta,
        kl_divergence=smoke.cleaned_best_kl,
        best_beta=smoke.best_beta,
    )

    payload = {
        "audit_summary": {
            "raw_count": audit.raw_count,
            "cleaned_count": audit.cleaned_count,
            "exact_duplicates_removed": audit.dedup.exact_duplicates_removed,
            "near_duplicates_removed": audit.dedup.near_duplicates_removed,
            "duplicate_rate": round(audit.dedup.duplicate_rate, 6),
            "contaminated_count": audit.leakage.contaminated_count,
            "leakage_rate": round(audit.leakage.leakage_rate, 6),
            "suspected_label_flips": len(audit.preference.suspected_label_flip_ids),
            "collisions": len(audit.preference.collision_ids),
            "empty_or_truncated": len(audit.preference.empty_or_truncated_ids),
        },
        "training": smoke.to_dict(),
        "ledger_entry": asdict(entry),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_verify_ledger(args: argparse.Namespace) -> int:
    ledger = AblationLedger(args.ledger)
    if not Path(args.ledger).exists():
        print(json.dumps({"ledger_path": args.ledger, "exists": False, "chain_valid": False}))
        return 1
    entries = ledger.load_entries()
    is_valid, errors = ledger.verify()
    print(
        json.dumps(
            {
                "ledger_path": str(ledger.path),
                "entry_count": len(entries),
                "chain_valid": is_valid,
                "errors": errors,
            },
            indent=2,
        )
    )
    return 0 if is_valid else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run(
        "dataforge_align.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataforge-align",
        description="Post-training data hygiene, leakage audit, DPO ablation & ledger CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # audit
    p_audit = sub.add_parser("audit", help="Run dedup, train/eval leakage, and preference audit.")
    p_audit.add_argument("--dataset", default="datasets/preferences_raw.jsonl")
    p_audit.add_argument("--holdout", default="datasets/holdout_eval.jsonl")
    p_audit.add_argument("--shingle-size", type=int, default=3)
    p_audit.add_argument("--num-perm", type=int, default=64)
    p_audit.add_argument("--lsh-bands", type=int, default=16)
    p_audit.add_argument("--dedup-threshold", type=float, default=0.78)
    p_audit.add_argument("--ngram-sizes", type=int, nargs="+", default=[8, 13])
    p_audit.add_argument("--leakage-threshold", type=float, default=0.55)
    p_audit.add_argument("--output-clean", default=None)
    p_audit.add_argument("--output-quarantine", default=None)
    p_audit.set_defaults(func=_cmd_audit)

    # train-smoke
    p_train = sub.add_parser(
        "train-smoke",
        help="Run CPU DPO beta sweep (cpu_preference_smoke) or GPU TRL/PEFT launcher (gpu_trl_lora).",
    )
    p_train.add_argument("--backend", choices=["cpu-dpo", "trl-gpu"], default="cpu-dpo")
    p_train.add_argument("--config", default=None, help="YAML config path (required for trl-gpu).")
    p_train.add_argument("--dataset", default="datasets/preferences_raw.jsonl")
    p_train.add_argument("--holdout", default="datasets/holdout_eval.jsonl")
    p_train.add_argument("--ledger", default="experiments/ablation_ledger.json")
    p_train.add_argument("--epochs", type=int, default=90)
    p_train.add_argument("--lr", type=float, default=0.04)
    p_train.add_argument("--l2-reg", type=float, default=0.002)
    p_train.add_argument("--betas", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5])
    p_train.add_argument("--seed", type=int, default=42)
    p_train.set_defaults(func=_cmd_train_smoke)

    # verify-ledger
    p_ver = sub.add_parser("verify-ledger", help="Verify cryptographic SHA-256 ledger chain.")
    p_ver.add_argument("--ledger", default="experiments/ablation_ledger.json")
    p_ver.set_defaults(func=_cmd_verify_ledger)

    # serve
    p_srv = sub.add_parser("serve", help="Launch FastAPI Signal-Desk workbench.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8050)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
