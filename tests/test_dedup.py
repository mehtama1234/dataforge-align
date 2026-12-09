"""Tests for exact SHA-256 and MinHash + LSH near-duplicate detection."""

from pathlib import Path

import pytest

from dataforge_align.dedup import (
    DedupConfig,
    MinHashLSH,
    build_shingles,
    deduplicate_records,
    jaccard_similarity,
)
from dataforge_align.io_utils import load_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_exact_sha256_dedup_removes_identical_records() -> None:
    records = [
        {"id": "a", "prompt": "What is DPO?", "chosen": "Direct Preference Optimization.", "rejected": "No."},
        {"id": "b", "prompt": "  what is dpo? ", "chosen": "Direct Preference Optimization.", "rejected": "No."},
        {"id": "c", "prompt": "What is LoRA?", "chosen": "Low-Rank Adaptation.", "rejected": "No."},
    ]
    res = deduplicate_records(records)
    assert res.total_records == 3
    assert res.exact_duplicates_removed == 1
    assert res.near_duplicates_removed == 0
    assert res.unique_records == 2
    assert res.removed_ids == ["b"]
    assert res.matches[0].match_type == "exact_sha256"


def test_minhash_lsh_detects_near_duplicates_missed_by_sha256() -> None:
    base_text = (
        "Bound the connection pool size and max_overflow explicitly, set a strict "
        "pool_timeout, and always release connections via async context managers."
    )
    near_text = (
        "Bound the connection pool size and max_overflow explicitly, set a strict "
        "pool_timeout, and always release connections via async context managers cleanly."
    )
    records = [
        {"id": "r1", "prompt": "How to prevent pool exhaustion?", "completion": base_text},
        {"id": "r2", "prompt": "How to prevent pool exhaustion?", "completion": near_text},
        {
            "id": "r3",
            "prompt": "How do Raft quorums prevent split-brain writes?",
            "completion": "Require a strict majority quorum for leader election and log commits.",
        },
    ]
    res = deduplicate_records(records, DedupConfig(shingle_size=3, num_perm=64, lsh_bands=16, jaccard_threshold=0.75))
    assert res.exact_duplicates_removed == 0
    assert res.near_duplicates_removed == 1
    assert res.removed_ids == ["r2"]
    assert res.matches[0].match_type == "minhash_lsh"
    assert res.matches[0].jaccard >= 0.75


def test_minhash_signature_is_deterministic_and_preserves_distinct_docs() -> None:
    lsh1 = MinHashLSH(DedupConfig(num_perm=64, lsh_bands=16, seed=123))
    lsh2 = MinHashLSH(DedupConfig(num_perm=64, lsh_bands=16, seed=123))
    shingles = build_shingles("exponential backoff with full jitter prevents thundering herd", k=3)
    assert (lsh1.signature(shingles) == lsh2.signature(shingles)).all()
    assert jaccard_similarity(shingles, shingles) == 1.0
    assert jaccard_similarity(shingles, set()) == 0.0


def test_dedup_config_validation() -> None:
    with pytest.raises(ValueError, match="evenly divisible"):
        DedupConfig(num_perm=64, lsh_bands=10)
    with pytest.raises(ValueError, match="jaccard_threshold"):
        DedupConfig(jaccard_threshold=1.5)


def test_curated_preferences_dataset_catches_exact_and_near_duplicates() -> None:
    records = load_jsonl(REPO_ROOT / "datasets" / "preferences_raw.jsonl")
    res = deduplicate_records(records)
    assert res.exact_duplicates_removed >= 3
    assert res.near_duplicates_removed >= 3
    assert "pref_031_exact_dup" in res.removed_ids
    assert "pref_034_near_dup" in res.removed_ids
