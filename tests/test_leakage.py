"""Tests for train/eval contamination and leakage auditing."""

from pathlib import Path

from dataforge_align.io_utils import load_jsonl
from dataforge_align.leakage import LeakageConfig, audit_leakage

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_exact_leakage_is_quarantined() -> None:
    holdout = [
        {"id": "h1", "prompt": "What is Argon2id?", "chosen": "A memory-hard password hashing function."}
    ]
    train = [
        {"id": "t1", "prompt": "What is Argon2id?", "chosen": "A memory-hard password hashing function."},
        {"id": "t2", "prompt": "What is Redis?", "chosen": "An in-memory key-value data store."},
    ]
    report = audit_leakage(train, holdout)
    assert report.contaminated_count == 1
    assert report.counts_by_type["exact"] == 1
    assert [r["id"] for r in report.quarantined_records] == ["t1"]
    assert [r["id"] for r in report.clean_records] == ["t2"]


def test_ngram_8_and_13_leakage_detection() -> None:
    holdout = [
        {
            "id": "h_dpo",
            "prompt": "Explain DPO beta.",
            "chosen": (
                "The reference policy anchors log probabilities while beta controls the "
                "KL divergence penalty preventing reward hacking and distribution collapse."
            ),
        }
    ]
    train = [
        {
            "id": "t_13gram",
            "prompt": "Different prompt entirely about alignment.",
            "chosen": (
                "During training, the reference policy anchors log probabilities while beta "
                "controls the KL divergence penalty preventing reward hacking."
            ),
        },
        {
            "id": "t_8gram",
            "prompt": "Short question on RLHF.",
            "chosen": (
                "Always ensure that beta controls the KL divergence penalty preventing reward "
                "drift in production."
            ),
        },
        {
            "id": "t_clean",
            "prompt": "How does TCP congestion control work?",
            "chosen": "Slow start and AIMD adjust the congestion window based on packet loss.",
        },
    ]
    report = audit_leakage(train, holdout, LeakageConfig(ngram_sizes=(8, 13), jaccard_threshold=0.9))
    by_id = {f.train_id: f.match_type for f in report.findings}
    assert by_id["t_13gram"] == "ngram_13"
    assert by_id["t_8gram"] == "ngram_8"
    assert "t_clean" not in by_id


def test_fuzzy_jaccard_leakage_detection() -> None:
    holdout = [
        {
            "id": "h_mem",
            "prompt": "How to diagnose a memory leak in a Python worker process?",
            "chosen": "Enable tracemalloc snapshots across steady intervals, inspect top allocation diffs and uncollected cycles, and verify bounded caches.",
        }
    ]
    train = [
        {
            "id": "t_fuzzy",
            "prompt": "How to diagnose a memory leak in Python worker processes?",
            "chosen": "Enable tracemalloc snapshots across steady intervals, inspect top allocation diffs and uncollected cycles, and check bounded caches.",
        }
    ]
    report = audit_leakage(train, holdout, LeakageConfig(ngram_sizes=(20,), jaccard_threshold=0.50))
    assert report.contaminated_count == 1
    assert report.findings[0].match_type == "fuzzy_jaccard"


def test_curated_dataset_quarantines_all_four_deliberate_leaks() -> None:
    train = load_jsonl(REPO_ROOT / "datasets" / "preferences_raw.jsonl")
    holdout = load_jsonl(REPO_ROOT / "datasets" / "holdout_eval.jsonl")
    report = audit_leakage(train, holdout)
    quarantined_ids = {r["id"] for r in report.quarantined_records}
    assert {
        "pref_037_leak_exact",
        "pref_038_leak_ngram8",
        "pref_039_leak_ngram13",
        "pref_040_leak_fuzzy",
    }.issubset(quarantined_ids)
    assert report.leakage_rate > 0.0
