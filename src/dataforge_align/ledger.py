"""Cryptographically SHA-256 hash-chained Ablation Ledger."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENESIS_HASH = "GENESIS"


@dataclass(slots=True)
class LedgerEntry:
    """Single immutable experiment record in the hash-chained ablation ledger."""

    entry_id: str
    timestamp_utc: str
    run_mode: str  # "cpu_preference_smoke" | "gpu_trl_lora"
    dataset_sha256: str
    cleaned_dataset_sha256: str
    holdout_sha256: str
    hyperparameters: dict[str, Any]
    duplicate_rate: float
    leakage_rate: float
    uncleaned_holdout_win_rate: float
    cleaned_holdout_win_rate: float
    win_rate_delta: float
    kl_divergence: float
    best_beta: float
    prev_hash: str
    entry_hash: str = ""

    def payload_without_hash(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("entry_hash", None)
        return data

    def compute_hash(self) -> str:
        canonical = json.dumps(
            self.payload_without_hash(),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AblationLedger:
    """Append-only JSON ledger with SHA-256 hash chaining and tamper verification."""

    def __init__(self, path: str | Path = "experiments/ablation_ledger.json") -> None:
        self.path = Path(path)

    def load_entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            raise ValueError(f"Ledger at {self.path} must be a JSON array.")
        return data

    def append_entry(
        self,
        *,
        run_mode: str,
        dataset_sha256: str,
        cleaned_dataset_sha256: str,
        holdout_sha256: str,
        hyperparameters: dict[str, Any],
        duplicate_rate: float,
        leakage_rate: float,
        uncleaned_holdout_win_rate: float,
        cleaned_holdout_win_rate: float,
        win_rate_delta: float,
        kl_divergence: float,
        best_beta: float,
    ) -> LedgerEntry:
        entries = self.load_entries()
        prev_hash = entries[-1]["entry_hash"] if entries else GENESIS_HASH
        entry_num = len(entries) + 1
        entry = LedgerEntry(
            entry_id=f"exp_{entry_num:04d}",
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            run_mode=run_mode,
            dataset_sha256=dataset_sha256,
            cleaned_dataset_sha256=cleaned_dataset_sha256,
            holdout_sha256=holdout_sha256,
            hyperparameters=hyperparameters,
            duplicate_rate=round(duplicate_rate, 6),
            leakage_rate=round(leakage_rate, 6),
            uncleaned_holdout_win_rate=round(uncleaned_holdout_win_rate, 4),
            cleaned_holdout_win_rate=round(cleaned_holdout_win_rate, 4),
            win_rate_delta=round(win_rate_delta, 4),
            kl_divergence=round(kl_divergence, 6),
            best_beta=best_beta,
            prev_hash=prev_hash,
        )
        entry.entry_hash = entry.compute_hash()
        entries.append(asdict(entry))

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as fh:
            json.dump(entries, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        return entry

    def verify(self) -> tuple[bool, list[str]]:
        """Verify prev_hash linkage and SHA-256 digest of every entry in the ledger."""
        entries = self.load_entries()
        errors: list[str] = []
        expected_prev = GENESIS_HASH

        for idx, raw in enumerate(entries):
            actual_prev = raw.get("prev_hash")
            if actual_prev != expected_prev:
                errors.append(
                    f"Entry {idx} ({raw.get('entry_id', '?')}): prev_hash mismatch "
                    f"(expected {expected_prev[:12]}..., got {str(actual_prev)[:12]}...)"
                )

            payload = {k: v for k, v in raw.items() if k != "entry_hash"}
            canonical = json.dumps(
                payload,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            recomputed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            stored = raw.get("entry_hash", "")
            if recomputed != stored:
                errors.append(
                    f"Entry {idx} ({raw.get('entry_id', '?')}): entry_hash tamper detected "
                    f"(recomputed {recomputed[:12]}..., stored {str(stored)[:12]}...)"
                )
            expected_prev = stored

        return (len(errors) == 0), errors
