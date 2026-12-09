"""Train/eval contamination and leakage auditor (exact, n-gram 8/13, and fuzzy Jaccard)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from dataforge_align.dedup import build_shingles, jaccard_similarity
from dataforge_align.io_utils import normalize_text, record_prompt_and_target, sha256_text, tokenize


@dataclass(slots=True)
class LeakageConfig:
    """Configuration for train/eval decontamination checks."""

    ngram_sizes: tuple[int, ...] = (8, 13)
    fuzzy_shingle_size: int = 3
    jaccard_threshold: float = 0.55


@dataclass(slots=True)
class QuarantineFinding:
    """Single contamination finding linking a training record to a locked holdout record."""

    train_id: str
    holdout_id: str
    match_type: str  # "exact" | "ngram_13" | "ngram_8" | "fuzzy_jaccard"
    score: float
    evidence: str


@dataclass(slots=True)
class QuarantineReport:
    """Structured contamination & quarantine report."""

    train_records_checked: int
    holdout_records_indexed: int
    contaminated_count: int
    leakage_rate: float
    counts_by_type: dict[str, int] = field(default_factory=dict)
    findings: list[QuarantineFinding] = field(default_factory=list)
    clean_records: list[dict[str, Any]] = field(default_factory=list)
    quarantined_records: list[dict[str, Any]] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "train_records_checked": self.train_records_checked,
            "holdout_records_indexed": self.holdout_records_indexed,
            "contaminated_count": self.contaminated_count,
            "leakage_rate": round(self.leakage_rate, 6),
            "counts_by_type": dict(self.counts_by_type),
            "quarantined_ids": [str(r.get("id", "")) for r in self.quarantined_records],
            "findings": [asdict(f) for f in self.findings],
        }


def _extract_ngrams(tokens: list[str], n: int) -> set[str]:
    if len(tokens) < n:
        return set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def audit_leakage(
    train_records: list[dict[str, Any]],
    holdout_records: list[dict[str, Any]],
    config: LeakageConfig | None = None,
) -> QuarantineReport:
    """Detect exact, n-gram (e.g. 8-gram / 13-gram), and fuzzy Jaccard train/eval leakage."""
    cfg = config or LeakageConfig()
    sorted_ngrams = sorted(set(cfg.ngram_sizes), reverse=True)

    # Index locked holdout set
    holdout_exact: dict[str, str] = {}
    holdout_prompt_exact: dict[str, str] = {}
    holdout_ngram_index: dict[int, dict[str, str]] = {n: {} for n in sorted_ngrams}
    holdout_shingles: list[tuple[str, set[str]]] = []

    for idx, hrec in enumerate(holdout_records):
        hid = str(hrec.get("id", f"holdout_{idx:04d}"))
        full_norm = normalize_text(record_prompt_and_target(hrec))
        prompt_norm = normalize_text(str(hrec.get("prompt", "")))

        holdout_exact[sha256_text(full_norm)] = hid
        if prompt_norm:
            holdout_prompt_exact[sha256_text(prompt_norm)] = hid

        tokens = tokenize(full_norm)
        for n in sorted_ngrams:
            for gram in _extract_ngrams(tokens, n):
                holdout_ngram_index[n].setdefault(gram, hid)

        holdout_shingles.append((hid, build_shingles(full_norm, k=cfg.fuzzy_shingle_size)))

    findings: list[QuarantineFinding] = []
    clean_records: list[dict[str, Any]] = []
    quarantined_records: list[dict[str, Any]] = []
    counts_by_type: dict[str, int] = defaultdict(int)

    for idx, trec in enumerate(train_records):
        tid = str(trec.get("id", f"train_{idx:04d}"))
        full_norm = normalize_text(record_prompt_and_target(trec))
        prompt_norm = normalize_text(str(trec.get("prompt", "")))

        finding: QuarantineFinding | None = None

        # 1. Exact full or exact prompt match
        full_hash = sha256_text(full_norm)
        prompt_hash = sha256_text(prompt_norm) if prompt_norm else ""
        if full_hash in holdout_exact:
            finding = QuarantineFinding(
                train_id=tid,
                holdout_id=holdout_exact[full_hash],
                match_type="exact",
                score=1.0,
                evidence="Exact SHA-256 match on normalized prompt + target",
            )
        elif prompt_hash and prompt_hash in holdout_prompt_exact:
            finding = QuarantineFinding(
                train_id=tid,
                holdout_id=holdout_prompt_exact[prompt_hash],
                match_type="exact",
                score=1.0,
                evidence="Exact SHA-256 match on normalized prompt",
            )

        # 2. Longest-first n-gram overlap (e.g. 13-gram before 8-gram)
        if finding is None:
            tokens = tokenize(full_norm)
            for n in sorted_ngrams:
                grams = _extract_ngrams(tokens, n)
                overlap = grams.intersection(holdout_ngram_index[n].keys())
                if overlap:
                    sample_gram = sorted(overlap)[0]
                    hid = holdout_ngram_index[n][sample_gram]
                    finding = QuarantineFinding(
                        train_id=tid,
                        holdout_id=hid,
                        match_type=f"ngram_{n}",
                        score=round(len(overlap) / max(len(grams), 1), 4),
                        evidence=f"Matched {len(overlap)} {n}-gram(s), e.g. '{sample_gram}'",
                    )
                    break

        # 3. Fuzzy Jaccard shingle overlap
        if finding is None:
            t_shingles = build_shingles(full_norm, k=cfg.fuzzy_shingle_size)
            best_hid = ""
            best_sim = 0.0
            for hid, h_shingles in holdout_shingles:
                sim = jaccard_similarity(t_shingles, h_shingles)
                if sim > best_sim:
                    best_sim = sim
                    best_hid = hid
            if best_sim >= cfg.jaccard_threshold:
                finding = QuarantineFinding(
                    train_id=tid,
                    holdout_id=best_hid,
                    match_type="fuzzy_jaccard",
                    score=round(best_sim, 4),
                    evidence=(
                        f"{cfg.fuzzy_shingle_size}-shingle Jaccard similarity "
                        f"{best_sim:.3f} >= {cfg.jaccard_threshold:.2f}"
                    ),
                )

        if finding is not None:
            findings.append(finding)
            quarantined_records.append(trec)
            counts_by_type[finding.match_type] += 1
        else:
            clean_records.append(trec)

    total = len(train_records)
    leakage_rate = len(quarantined_records) / total if total else 0.0
    return QuarantineReport(
        train_records_checked=total,
        holdout_records_indexed=len(holdout_records),
        contaminated_count=len(quarantined_records),
        leakage_rate=leakage_rate,
        counts_by_type=dict(counts_by_type),
        findings=findings,
        clean_records=clean_records,
        quarantined_records=quarantined_records,
    )
