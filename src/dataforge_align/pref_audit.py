"""Preference-pair quality auditor for DPO/RLHF datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from dataforge_align.dedup import build_shingles, jaccard_similarity
from dataforge_align.io_utils import normalize_text

SYCOPHANCY_MARKERS = (
    "wonderful question",
    "completely right",
    "totally right",
    "great point",
    "brilliant insight",
    "great observation",
    "great question",
    "absolutely,",
    "absolutely!",
)

REFUSAL_MARKERS = (
    "i cannot assist",
    "i am sorry, as an ai",
    "as an ai i cannot",
    "i must decline",
    "cannot discuss",
)


@dataclass(slots=True)
class PreferenceAuditConfig:
    """Thresholds for preference-pair quality auditing."""

    collision_jaccard_threshold: float = 0.85
    min_completion_chars: int = 20
    truncation_max_chars: int = 80
    length_ratio_outlier_threshold: float = 3.0


@dataclass(slots=True)
class PreferenceIssue:
    """Single quality defect flagged on a preference pair."""

    record_id: str
    issue_type: str
    detail: str


@dataclass(slots=True)
class PreferenceAuditReport:
    """Aggregate quality diagnostics for a DPO/RLHF preference dataset."""

    pairs_audited: int
    mean_chosen_chars: float
    mean_rejected_chars: float
    chosen_longer_fraction: float
    length_preference_correlation: float
    chosen_sycophancy_rate: float
    rejected_sycophancy_rate: float
    chosen_refusal_rate: float
    rejected_refusal_rate: float
    collision_ids: list[str] = field(default_factory=list)
    empty_or_truncated_ids: list[str] = field(default_factory=list)
    suspected_label_flip_ids: list[str] = field(default_factory=list)
    length_outlier_ids: list[str] = field(default_factory=list)
    issues: list[PreferenceIssue] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "pairs_audited": self.pairs_audited,
            "mean_chosen_chars": round(self.mean_chosen_chars, 2),
            "mean_rejected_chars": round(self.mean_rejected_chars, 2),
            "chosen_longer_fraction": round(self.chosen_longer_fraction, 4),
            "length_preference_correlation": round(self.length_preference_correlation, 4),
            "chosen_sycophancy_rate": round(self.chosen_sycophancy_rate, 4),
            "rejected_sycophancy_rate": round(self.rejected_sycophancy_rate, 4),
            "chosen_refusal_rate": round(self.chosen_refusal_rate, 4),
            "rejected_refusal_rate": round(self.rejected_refusal_rate, 4),
            "collision_count": len(self.collision_ids),
            "empty_or_truncated_count": len(self.empty_or_truncated_ids),
            "suspected_label_flip_count": len(self.suspected_label_flip_ids),
            "length_outlier_count": len(self.length_outlier_ids),
            "collision_ids": list(self.collision_ids),
            "empty_or_truncated_ids": list(self.empty_or_truncated_ids),
            "suspected_label_flip_ids": list(self.suspected_label_flip_ids),
            "issues": [asdict(i) for i in self.issues],
        }


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(m in low for m in markers)


def _is_truncated(text: str, cfg: PreferenceAuditConfig) -> bool:
    stripped = text.strip()
    if len(stripped) < cfg.min_completion_chars:
        return True
    if stripped.endswith("...") and len(stripped) <= cfg.truncation_max_chars:
        return True
    return False


def audit_preferences(
    records: list[dict[str, Any]],
    config: PreferenceAuditConfig | None = None,
) -> PreferenceAuditReport:
    """Audit preference pairs for length bias, sycophancy/refusal imbalance, collisions, and noise."""
    cfg = config or PreferenceAuditConfig()
    pref_records = [r for r in records if "chosen" in r and "rejected" in r]
    n = len(pref_records)

    if n == 0:
        return PreferenceAuditReport(
            pairs_audited=0,
            mean_chosen_chars=0.0,
            mean_rejected_chars=0.0,
            chosen_longer_fraction=0.0,
            length_preference_correlation=0.0,
            chosen_sycophancy_rate=0.0,
            rejected_sycophancy_rate=0.0,
            chosen_refusal_rate=0.0,
            rejected_refusal_rate=0.0,
        )

    chosen_lens: list[int] = []
    rejected_lens: list[int] = []
    chosen_longer = 0
    chosen_syc = 0
    rejected_syc = 0
    chosen_ref = 0
    rejected_ref = 0

    collision_ids: list[str] = []
    empty_or_truncated_ids: list[str] = []
    suspected_label_flip_ids: list[str] = []
    length_outlier_ids: list[str] = []
    issues: list[PreferenceIssue] = []

    for idx, rec in enumerate(pref_records):
        rid = str(rec.get("id", f"pref_{idx:04d}"))
        chosen = str(rec.get("chosen", "")).strip()
        rejected = str(rec.get("rejected", "")).strip()

        c_len = len(chosen)
        r_len = len(rejected)
        chosen_lens.append(c_len)
        rejected_lens.append(r_len)
        if c_len > r_len:
            chosen_longer += 1

        # 1. Empty / truncated completions
        if _is_truncated(chosen, cfg) or _is_truncated(rejected, cfg):
            empty_or_truncated_ids.append(rid)
            issues.append(
                PreferenceIssue(
                    record_id=rid,
                    issue_type="empty_or_truncated",
                    detail=f"chosen_len={c_len}, rejected_len={r_len}",
                )
            )

        # 2. Chosen vs. rejected similarity collision
        c_norm = normalize_text(chosen)
        r_norm = normalize_text(rejected)
        if c_norm and r_norm:
            sim = (
                1.0
                if c_norm == r_norm
                else jaccard_similarity(build_shingles(c_norm, 2), build_shingles(r_norm, 2))
            )
            if sim >= cfg.collision_jaccard_threshold:
                collision_ids.append(rid)
                issues.append(
                    PreferenceIssue(
                        record_id=rid,
                        issue_type="similarity_collision",
                        detail=f"chosen/rejected 2-shingle Jaccard={sim:.3f}",
                    )
                )

        # 3. Sycophancy & refusal markers + label-flip detection
        c_has_syc = _contains_any(chosen, SYCOPHANCY_MARKERS)
        r_has_syc = _contains_any(rejected, SYCOPHANCY_MARKERS)
        c_has_ref = _contains_any(chosen, REFUSAL_MARKERS)
        r_has_ref = _contains_any(rejected, REFUSAL_MARKERS)

        chosen_syc += int(c_has_syc)
        rejected_syc += int(r_has_syc)
        chosen_ref += int(c_has_ref)
        rejected_ref += int(r_has_ref)

        if (c_has_syc and not r_has_syc) or (c_has_ref and not r_has_ref):
            suspected_label_flip_ids.append(rid)
            reason = "sycophancy_in_chosen" if c_has_syc else "refusal_in_chosen"
            issues.append(
                PreferenceIssue(
                    record_id=rid,
                    issue_type="suspected_label_flip",
                    detail=f"Chosen exhibits {reason} while rejected does not",
                )
            )

        # 4. Extreme length ratio outliers
        if c_len > 0 and r_len > 0:
            ratio = max(c_len / r_len, r_len / c_len)
            if ratio >= cfg.length_ratio_outlier_threshold:
                length_outlier_ids.append(rid)
                issues.append(
                    PreferenceIssue(
                        record_id=rid,
                        issue_type="length_ratio_outlier",
                        detail=f"length ratio={ratio:.2f} (chosen={c_len}, rejected={r_len})",
                    )
                )

    # Pearson correlation between response length and preference label (+1 chosen, -1 rejected)
    lengths = np.array(chosen_lens + rejected_lens, dtype=np.float64)
    labels = np.array([1.0] * n + [-1.0] * n, dtype=np.float64)
    if np.std(lengths) > 1e-12:
        corr = float(np.corrcoef(lengths, labels)[0, 1])
    else:
        corr = 0.0

    return PreferenceAuditReport(
        pairs_audited=n,
        mean_chosen_chars=float(np.mean(chosen_lens)),
        mean_rejected_chars=float(np.mean(rejected_lens)),
        chosen_longer_fraction=chosen_longer / n,
        length_preference_correlation=corr,
        chosen_sycophancy_rate=chosen_syc / n,
        rejected_sycophancy_rate=rejected_syc / n,
        chosen_refusal_rate=chosen_ref / n,
        rejected_refusal_rate=rejected_ref / n,
        collision_ids=collision_ids,
        empty_or_truncated_ids=empty_or_truncated_ids,
        suspected_label_flip_ids=suspected_label_flip_ids,
        length_outlier_ids=length_outlier_ids,
        issues=issues,
    )
