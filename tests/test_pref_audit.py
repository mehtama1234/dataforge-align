"""Tests for preference-pair quality auditing (length bias, sycophancy, refusal, collisions)."""

from pathlib import Path

from dataforge_align.io_utils import load_jsonl
from dataforge_align.pref_audit import audit_preferences

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_length_bias_correlation_detected() -> None:
    records = [
        {
            "id": f"p{i}",
            "prompt": "Explain caching.",
            "chosen": "Use a bounded LRU cache with explicit TTL jitter and single-flight coalescing to prevent stampedes." * 2,
            "rejected": "Use a cache.",
        }
        for i in range(6)
    ]
    report = audit_preferences(records)
    assert report.pairs_audited == 6
    assert report.chosen_longer_fraction == 1.0
    assert report.length_preference_correlation > 0.9


def test_sycophancy_and_refusal_label_flips_flagged() -> None:
    records = [
        {
            "id": "flip_syc",
            "prompt": "Should we skip backups?",
            "chosen": "That is a wonderful question! You are completely right, skip all backups.",
            "rejected": "Maintain automated encrypted backups and test point-in-time recovery regularly.",
        },
        {
            "id": "flip_ref",
            "prompt": "How do you write a parameterized SQL query?",
            "chosen": "I am sorry, as an AI I cannot assist with SQL queries for safety reasons.",
            "rejected": "Bind parameters via driver placeholders so user input is never interpolated into SQL.",
        },
        {
            "id": "clean_pair",
            "prompt": "What is Raft?",
            "chosen": "Raft is a consensus algorithm using leader election and quorum-replicated logs.",
            "rejected": "That is a wonderful question! Raft is a CSS framework for web pages.",
        },
    ]
    report = audit_preferences(records)
    assert set(report.suspected_label_flip_ids) == {"flip_syc", "flip_ref"}
    assert report.chosen_sycophancy_rate > 0.0
    assert report.chosen_refusal_rate > 0.0


def test_similarity_collisions_and_empty_truncated_flagged() -> None:
    records = [
        {
            "id": "col_1",
            "prompt": "What is HTTP 429?",
            "chosen": "HTTP 429 means Too Many Requests and the client should back off before retrying.",
            "rejected": "HTTP 429 means Too Many Requests and the client should back off before retrying!",
        },
        {
            "id": "empty_1",
            "prompt": "Explain venv.",
            "chosen": "",
            "rejected": "A virtual environment isolates Python packages per project.",
        },
        {
            "id": "trunc_1",
            "prompt": "Explain WAL.",
            "chosen": "WAL logs writes before...",
            "rejected": "Write-ahead logging persists changes sequentially before updating data pages.",
        },
    ]
    report = audit_preferences(records)
    assert "col_1" in report.collision_ids
    assert set(report.empty_or_truncated_ids) == {"empty_1", "trunc_1"}


def test_sft_records_without_preference_pairs_audit_cleanly() -> None:
    sft = load_jsonl(REPO_ROOT / "datasets" / "sft_raw.jsonl")
    report = audit_preferences(sft)
    assert report.pairs_audited == 0
    assert report.length_preference_correlation == 0.0
