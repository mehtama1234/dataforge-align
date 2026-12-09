"""Unified post-training data hygiene pipeline (dedup + leakage + preference audit)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from dataforge_align.dedup import DedupConfig, DedupResult, deduplicate_records
from dataforge_align.io_utils import sha256_records
from dataforge_align.leakage import LeakageConfig, QuarantineReport, audit_leakage
from dataforge_align.pref_audit import (
    PreferenceAuditConfig,
    PreferenceAuditReport,
    audit_preferences,
)


@dataclass(slots=True)
class HygieneConfig:
    """Combined configuration for full dataset hygiene auditing and filtering."""

    dedup: DedupConfig = field(default_factory=DedupConfig)
    leakage: LeakageConfig = field(default_factory=LeakageConfig)
    preference: PreferenceAuditConfig = field(default_factory=PreferenceAuditConfig)
    drop_collision_pairs: bool = True
    drop_empty_or_truncated: bool = True
    drop_suspected_label_flips: bool = True
    drop_length_outliers: bool = False


@dataclass(slots=True)
class DatasetAuditReport:
    """End-to-end audit report combining dedup, leakage, and preference quality checks."""

    raw_count: int
    cleaned_count: int
    removed_total: int
    raw_dataset_sha256: str
    cleaned_dataset_sha256: str
    holdout_dataset_sha256: str
    dedup: DedupResult
    leakage: QuarantineReport
    preference: PreferenceAuditReport
    cleaned_records: list[dict[str, Any]] = field(default_factory=list)
    dropped_by_preference_audit: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "raw_count": self.raw_count,
            "cleaned_count": self.cleaned_count,
            "removed_total": self.removed_total,
            "retention_rate": round(self.cleaned_count / self.raw_count, 4) if self.raw_count else 0.0,
            "raw_dataset_sha256": self.raw_dataset_sha256,
            "cleaned_dataset_sha256": self.cleaned_dataset_sha256,
            "holdout_dataset_sha256": self.holdout_dataset_sha256,
            "dedup": self.dedup.to_summary_dict(),
            "leakage": self.leakage.to_summary_dict(),
            "preference": self.preference.to_summary_dict(),
            "dropped_by_preference_audit": list(self.dropped_by_preference_audit),
        }


def run_hygiene_audit(
    train_records: list[dict[str, Any]],
    holdout_records: list[dict[str, Any]] | None = None,
    config: HygieneConfig | None = None,
) -> DatasetAuditReport:
    """Execute exact + MinHash/LSH dedup, train/eval leakage quarantine, and preference audit."""
    cfg = config or HygieneConfig()
    holdout = holdout_records or []

    raw_sha = sha256_records(train_records)
    holdout_sha = sha256_records(holdout) if holdout else ""

    # Stage 1: Exact SHA-256 + MinHash/LSH near-duplicate removal
    dedup_res = deduplicate_records(train_records, cfg.dedup)

    # Stage 2: Train/eval contamination & leakage quarantine
    leakage_res = audit_leakage(dedup_res.kept_records, holdout, cfg.leakage)

    # Stage 3: Preference-pair quality audit on decontaminated records
    pref_res = audit_preferences(leakage_res.clean_records, cfg.preference)

    drop_ids: set[str] = set()
    if cfg.drop_collision_pairs:
        drop_ids.update(pref_res.collision_ids)
    if cfg.drop_empty_or_truncated:
        drop_ids.update(pref_res.empty_or_truncated_ids)
    if cfg.drop_suspected_label_flips:
        drop_ids.update(pref_res.suspected_label_flip_ids)
    if cfg.drop_length_outliers:
        drop_ids.update(pref_res.length_outlier_ids)

    cleaned_records = [
        rec for rec in leakage_res.clean_records if str(rec.get("id", "")) not in drop_ids
    ]
    cleaned_sha = sha256_records(cleaned_records)

    return DatasetAuditReport(
        raw_count=len(train_records),
        cleaned_count=len(cleaned_records),
        removed_total=len(train_records) - len(cleaned_records),
        raw_dataset_sha256=raw_sha,
        cleaned_dataset_sha256=cleaned_sha,
        holdout_dataset_sha256=holdout_sha,
        dedup=dedup_res,
        leakage=leakage_res,
        preference=pref_res,
        cleaned_records=cleaned_records,
        dropped_by_preference_audit=sorted(drop_ids),
    )
