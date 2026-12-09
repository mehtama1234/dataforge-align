"""Exact SHA-256 and MinHash + LSH near-duplicate detection for post-training datasets."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from dataforge_align.io_utils import normalize_text, record_text, sha256_text, tokenize

_MERSENNE_PRIME = (1 << 61) - 1


@dataclass(slots=True)
class DedupConfig:
    """Configuration for exact SHA-256 and MinHash + LSH deduplication."""

    shingle_size: int = 3
    num_perm: int = 64
    lsh_bands: int = 16
    jaccard_threshold: float = 0.78
    seed: int = 42

    def __post_init__(self) -> None:
        if self.shingle_size < 1:
            raise ValueError("shingle_size must be >= 1")
        if self.num_perm < 4:
            raise ValueError("num_perm must be >= 4")
        if self.lsh_bands < 1 or self.num_perm % self.lsh_bands != 0:
            raise ValueError("num_perm must be evenly divisible by lsh_bands")
        if not (0.0 < self.jaccard_threshold <= 1.0):
            raise ValueError("jaccard_threshold must be in (0, 1]")


@dataclass(slots=True)
class DuplicateMatch:
    """A single detected exact or near-duplicate record."""

    duplicate_id: str
    kept_id: str
    match_type: str  # "exact_sha256" | "minhash_lsh"
    jaccard: float


@dataclass(slots=True)
class DedupResult:
    """Summary and outputs of exact + MinHash/LSH deduplication."""

    total_records: int
    unique_records: int
    exact_duplicates_removed: int
    near_duplicates_removed: int
    duplicate_rate: float
    matches: list[DuplicateMatch] = field(default_factory=list)
    kept_records: list[dict[str, Any]] = field(default_factory=list)
    removed_ids: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "total_records": self.total_records,
            "unique_records": self.unique_records,
            "exact_duplicates_removed": self.exact_duplicates_removed,
            "near_duplicates_removed": self.near_duplicates_removed,
            "duplicate_rate": round(self.duplicate_rate, 6),
            "removed_ids": list(self.removed_ids),
            "matches": [asdict(m) for m in self.matches],
        }


def build_shingles(text: str, k: int = 3) -> set[str]:
    """Generate k-word shingles from normalized text; falls back to full text for short inputs."""
    tokens = tokenize(text)
    if not tokens:
        return set()
    if len(tokens) < k:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Compute exact Jaccard similarity between two shingle sets."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    union_len = len(a | b)
    return len(a & b) / union_len if union_len else 0.0


def _shingle_hash64(shingle: str) -> int:
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % _MERSENNE_PRIME


class MinHashLSH:
    """Deterministic MinHash signature generator and banded LSH index."""

    def __init__(self, config: DedupConfig | None = None) -> None:
        self.config = config or DedupConfig()
        rng = np.random.default_rng(self.config.seed)
        # Universal hash parameters a * x + b mod p (using uint64-safe Mersenne prime)
        self._a = rng.integers(1, _MERSENNE_PRIME, size=self.config.num_perm, dtype=np.uint64)
        self._b = rng.integers(0, _MERSENNE_PRIME, size=self.config.num_perm, dtype=np.uint64)
        self._rows_per_band = self.config.num_perm // self.config.lsh_bands
        self._buckets: list[dict[bytes, list[int]]] = [
            defaultdict(list) for _ in range(self.config.lsh_bands)
        ]

    def signature(self, shingles: set[str]) -> np.ndarray:
        """Compute MinHash signature vector of shape (num_perm,)."""
        if not shingles:
            return np.full(self.config.num_perm, _MERSENNE_PRIME, dtype=np.uint64)
        hashed = np.fromiter(
            (_shingle_hash64(s) for s in shingles),
            dtype=np.uint64,
            count=len(shingles),
        )
        # Compute (a * x + b) % p cleanly in Python object ints to avoid uint64 overflow
        a_list = [int(v) for v in self._a]
        b_list = [int(v) for v in self._b]
        h_list = [int(v) for v in hashed]
        sig = np.empty(self.config.num_perm, dtype=np.uint64)
        p = _MERSENNE_PRIME
        for i in range(self.config.num_perm):
            ai = a_list[i]
            bi = b_list[i]
            sig[i] = min((ai * x + bi) % p for x in h_list)
        return sig

    def query_and_insert(self, doc_idx: int, sig: np.ndarray) -> set[int]:
        """Return candidate indices sharing at least one LSH band bucket, then insert doc_idx."""
        candidates: set[int] = set()
        r = self._rows_per_band
        for band_idx in range(self.config.lsh_bands):
            start = band_idx * r
            band_key = sig[start : start + r].tobytes()
            bucket = self._buckets[band_idx][band_key]
            if bucket:
                candidates.update(bucket)
            bucket.append(doc_idx)
        return candidates


def deduplicate_records(
    records: list[dict[str, Any]],
    config: DedupConfig | None = None,
) -> DedupResult:
    """Remove exact SHA-256 duplicates first, then MinHash + LSH near-duplicates."""
    cfg = config or DedupConfig()
    seen_sha: dict[str, str] = {}
    lsh = MinHashLSH(cfg)

    kept_records: list[dict[str, Any]] = []
    kept_ids: list[str] = []
    kept_shingles: list[set[str]] = []
    matches: list[DuplicateMatch] = []
    removed_ids: list[str] = []
    exact_removed = 0
    near_removed = 0

    for idx, rec in enumerate(records):
        rec_id = str(rec.get("id", f"row_{idx:04d}"))
        norm = normalize_text(record_text(rec))
        digest = sha256_text(norm)

        if digest in seen_sha:
            exact_removed += 1
            removed_ids.append(rec_id)
            matches.append(
                DuplicateMatch(
                    duplicate_id=rec_id,
                    kept_id=seen_sha[digest],
                    match_type="exact_sha256",
                    jaccard=1.0,
                )
            )
            continue

        shingles = build_shingles(norm, k=cfg.shingle_size)
        sig = lsh.signature(shingles)
        candidates = lsh.query_and_insert(len(kept_records), sig)

        best_match_idx: int | None = None
        best_jaccard = 0.0
        for cand_idx in candidates:
            if cand_idx >= len(kept_shingles):
                continue
            sim = jaccard_similarity(shingles, kept_shingles[cand_idx])
            if sim >= cfg.jaccard_threshold and sim > best_jaccard:
                best_jaccard = sim
                best_match_idx = cand_idx

        if best_match_idx is not None:
            near_removed += 1
            removed_ids.append(rec_id)
            matches.append(
                DuplicateMatch(
                    duplicate_id=rec_id,
                    kept_id=kept_ids[best_match_idx],
                    match_type="minhash_lsh",
                    jaccard=round(best_jaccard, 4),
                )
            )
            continue

        seen_sha[digest] = rec_id
        kept_records.append(rec)
        kept_ids.append(rec_id)
        kept_shingles.append(shingles)

    total = len(records)
    dup_rate = (exact_removed + near_removed) / total if total else 0.0
    return DedupResult(
        total_records=total,
        unique_records=len(kept_records),
        exact_duplicates_removed=exact_removed,
        near_duplicates_removed=near_removed,
        duplicate_rate=dup_rate,
        matches=matches,
        kept_records=kept_records,
        removed_ids=removed_ids,
    )
