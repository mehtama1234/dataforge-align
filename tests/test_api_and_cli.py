"""FastAPI TestClient and CLI end-to-end tests for DataForge Align."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from dataforge_align.api import create_app
from dataforge_align.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_health_and_signal_desk_ui_zero_cdn(tmp_path: Path) -> None:
    app = create_app(default_ledger_path=str(tmp_path / "ledger.json"))
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    html = r_ui.text
    assert "DataForge Align" in html
    assert "Signal Desk" in html
    assert "cdn.jsdelivr.net" not in html
    assert "unpkg.com" not in html
    assert "fonts.googleapis.com" not in html


def test_api_audit_dataset_endpoint(tmp_path: Path) -> None:
    app = create_app(default_ledger_path=str(tmp_path / "ledger.json"))
    client = TestClient(app)

    res = client.post(
        "/v1/audit/dataset",
        json={
            "train_path": str(REPO_ROOT / "datasets" / "preferences_raw.jsonl"),
            "holdout_path": str(REPO_ROOT / "datasets" / "holdout_eval.jsonl"),
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["raw_count"] == 49
    assert body["cleaned_count"] < body["raw_count"]
    assert body["dedup"]["exact_duplicates_removed"] >= 3
    assert body["dedup"]["near_duplicates_removed"] >= 3
    assert body["leakage"]["contaminated_count"] >= 4
    assert body["preference"]["suspected_label_flip_count"] >= 5


def test_api_train_smoke_and_ledger_verification(tmp_path: Path) -> None:
    ledger_file = tmp_path / "api_ledger.json"
    app = create_app(default_ledger_path=str(ledger_file))
    client = TestClient(app)

    res = client.post(
        "/v1/train/smoke",
        json={
            "train_path": str(REPO_ROOT / "datasets" / "preferences_raw.jsonl"),
            "holdout_path": str(REPO_ROOT / "datasets" / "holdout_eval.jsonl"),
            "ledger_path": str(ledger_file),
            "epochs": 60,
            "beta_sweep": [0.1, 0.25],
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["training"]["run_mode"] == "cpu_preference_smoke"
    assert body["ledger_entry"]["entry_id"] == "exp_0001"

    r_ledger = client.get("/v1/ledger")
    assert r_ledger.status_code == 200
    lbody = r_ledger.json()
    assert lbody["entry_count"] == 1
    assert lbody["chain_valid"] is True


def test_cli_audit_train_smoke_and_verify_ledger(tmp_path: Path, capsys) -> None:
    ledger_file = tmp_path / "cli_ledger.json"
    clean_out = tmp_path / "clean.jsonl"
    quarantine_out = tmp_path / "quarantine.jsonl"

    rc1 = cli_main(
        [
            "audit",
            "--dataset",
            str(REPO_ROOT / "datasets" / "preferences_raw.jsonl"),
            "--holdout",
            str(REPO_ROOT / "datasets" / "holdout_eval.jsonl"),
            "--output-clean",
            str(clean_out),
            "--output-quarantine",
            str(quarantine_out),
        ]
    )
    assert rc1 == 0
    assert clean_out.exists()
    assert quarantine_out.exists()
    audit_json = json.loads(capsys.readouterr().out)
    assert audit_json["leakage"]["contaminated_count"] >= 4

    rc2 = cli_main(
        [
            "train-smoke",
            "--dataset",
            str(REPO_ROOT / "datasets" / "preferences_raw.jsonl"),
            "--holdout",
            str(REPO_ROOT / "datasets" / "holdout_eval.jsonl"),
            "--ledger",
            str(ledger_file),
            "--epochs",
            "50",
            "--betas",
            "0.1",
            "0.25",
        ]
    )
    assert rc2 == 0
    smoke_json = json.loads(capsys.readouterr().out)
    assert smoke_json["training"]["run_mode"] == "cpu_preference_smoke"

    rc3 = cli_main(["verify-ledger", "--ledger", str(ledger_file)])
    assert rc3 == 0
    ver_json = json.loads(capsys.readouterr().out)
    assert ver_json["chain_valid"] is True
