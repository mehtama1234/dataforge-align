"""DataForge Align: Post-training data hygiene, leakage audit, DPO training, and ablation ledger."""

__version__ = "0.1.0"

from dataforge_align.dedup import DedupConfig, DedupResult, deduplicate_records
from dataforge_align.leakage import LeakageConfig, QuarantineReport, audit_leakage
from dataforge_align.ledger import AblationLedger, LedgerEntry
from dataforge_align.pipeline import DatasetAuditReport, HygieneConfig, run_hygiene_audit
from dataforge_align.pref_audit import (
    PreferenceAuditConfig,
    PreferenceAuditReport,
    audit_preferences,
)
from dataforge_align.trainer import DPOSmokeResult, DPOTrainConfig, run_cpu_dpo_ablation

__all__ = [
    "AblationLedger",
    "DPOSmokeResult",
    "DPOTrainConfig",
    "DatasetAuditReport",
    "DedupConfig",
    "DedupResult",
    "HygieneConfig",
    "LeakageConfig",
    "LedgerEntry",
    "PreferenceAuditConfig",
    "PreferenceAuditReport",
    "QuarantineReport",
    "__version__",
    "audit_leakage",
    "audit_preferences",
    "deduplicate_records",
    "run_cpu_dpo_ablation",
    "run_hygiene_audit",
]
