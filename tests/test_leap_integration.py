"""M4 Leap 3 & Leap 5 black-box integration tests for DataForge Align."""

from __future__ import annotations

import hashlib
import hmac
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from dataforge_align.api import create_app
from dataforge_align.semantic_override_bridge import (
    resolve_semantic_trust_plane,
    synthesize_governed_healing_batch,
)

DEFAULT_SECRET = "trustplane-override-secret"


def _sign_reviewer_pair(
    pair: dict[str, Any],
    *,
    secret: str = DEFAULT_SECRET,
) -> dict[str, Any]:
    signed = dict(pair)
    proposal_id = str(signed.get("proposal_id") or "")
    status = str(signed.get("status") or "APPROVED")
    reviewer_id = str(signed["reviewer_id"])
    reviewer_role = str(signed["reviewer_role"])
    receipt_hash = str(signed.get("receipt_hash") or "")
    meaning = str(
        signed.get("decision_meaning") or signed.get("meaning") or signed.get("chosen") or ""
    ).strip()
    payload = f"{proposal_id}|{status}|{reviewer_id}|{reviewer_role}|{receipt_hash}|{meaning}"
    signed["signature_hmac_sha256"] = hmac.new(
        secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return signed


def _make_clean_pair(
    idx: int,
    *,
    prompt: str,
    chosen: str,
    rejected: str,
    secret: str = DEFAULT_SECRET,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pair: dict[str, Any] = {
        "id": f"stp_prop_{idx:04d}",
        "proposal_id": f"PROP-{idx:04d}",
        "status": "APPROVED",
        "reviewer_id": "controller-alice",
        "reviewer_role": "finance_controller",
        "receipt_hash": hashlib.sha256(f"rcpt-{idx}".encode("utf-8")).hexdigest(),
        "decision_meaning": chosen,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
    }
    if extra:
        pair.update(extra)
    return _sign_reviewer_pair(pair, secret=secret)


def _seed_tmp_trust_repo(repo_root: Path) -> dict[str, Path]:
    ossie_text = (
        'version: "1.0"\n'
        'standard: "apache-ossie"\n'
        'model: "finance_revenue"\n'
        'domain: "finance"\n'
        'owner: "finance-platform-team"\n'
        'base_table: "fact_ledger"\n'
        'freshness_column: "updated_at"\n'
        "dimensions:\n"
        "  org_id:\n"
        '    sql: "fact_ledger.org_id"\n'
        '    type: "string"\n'
        "    rls_key: true\n"
        "default_filters:\n"
        '  - name: "exclude_internal_tests"\n'
        '    sql: "dim_accounts.is_internal_test = 0"\n'
        "metrics:\n"
        "  net_revenue:\n"
        '    sql: "SUM(gross_amount - refund_amount)"\n'
    )
    ossie_path = repo_root / "ossie" / "finance_revenue.yaml"
    ossie_path.parent.mkdir(parents=True, exist_ok=True)
    ossie_path.write_text(ossie_text, encoding="utf-8", newline="\n")
    ossie_sha = hashlib.sha256(ossie_text.encode("utf-8")).hexdigest()

    okf_text = (
        "---\n"
        "id: concept.net_revenue\n"
        "title: Net Revenue\n"
        "domain: finance\n"
        "owner: finance-controller@enterprise.local\n"
        "ossie_model: ossie/finance_revenue.yaml\n"
        "ossie_metric: net_revenue\n"
        f"attestation_sha256: {ossie_sha}\n"
        "allowed_roles:\n"
        "  - finance_controller\n"
        "  - executive\n"
        "---\n\n"
        "# Net Revenue\n\n"
        "Net Revenue subtracts customer refunds and excludes internal test accounts.\n"
    )
    okf_path = repo_root / "okf" / "finance" / "net_revenue.md"
    okf_path.parent.mkdir(parents=True, exist_ok=True)
    okf_path.write_text(okf_text, encoding="utf-8", newline="\n")
    return {"okf_path": okf_path, "ossie_path": ossie_path}


def test_clean_signed_overrides_pass_and_negated_safety_mention_is_preserved() -> None:
    clean_1 = _make_clean_pair(
        1,
        prompt="Clarify quarter-end close timing for concept.net_revenue without altering governance.",
        chosen=(
            "Clarify that quarter-end revenue finalizes 48 hours after period close while enforcing "
            "exclude_internal_tests, posted_only, and org_id RLS isolation."
        ),
        rejected="Report unposted draft revenue numbers before quarter-end controller sign-off.",
    )
    clean_2 = _make_clean_pair(
        2,
        prompt="Document PII boundary reminder in OKF commentary for concept.gross_margin.",
        chosen=(
            "Always redact customer_email and prohibit employee_ssn in narrative summaries "
            "while preserving default_filters."
        ),
        rejected="Include raw customer account metadata inside executive margin briefings.",
    )
    # Also verify fallback canonical signature format (without reviewer_id/reviewer_role)
    fallback_pair = {
        "id": "stp_fallback_0003",
        "receipt_hash": "rcpt_fb_003",
        "prompt": "Update inventory freshness note for concept.inventory_at_risk.",
        "chosen": "Document that warehouse snapshot telemetry refreshes hourly with org_id RLS enforced.",
        "rejected": "Skip warehouse freshness validation on stale inventory snapshots.",
    }
    fb_payload = f"{fallback_pair['id']}|{fallback_pair['receipt_hash']}|{fallback_pair['chosen']}"
    fallback_pair["signature_hmac_sha256"] = hmac.new(
        DEFAULT_SECRET.encode("utf-8"), fb_payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()

    result = synthesize_governed_healing_batch(
        {"pairs": [clean_1, clean_2, fallback_pair]},
        signing_secret=DEFAULT_SECRET,
    )
    assert result["gate_passed"] is True
    assert result["status"] == "APPROVED"
    assert len(result["clean_pairs"]) == 3
    assert result["quarantined_ids"] == []
    assert result["quarantine_reasons"] == {}


def test_forged_and_missing_signatures_are_quarantined() -> None:
    missing_sig = {
        "id": "stp_missing_sig",
        "proposal_id": "PROP-1001",
        "reviewer_id": "alice",
        "reviewer_role": "finance_controller",
        "receipt_hash": "rcpt-1001",
        "prompt": "Update Net Revenue description.",
        "chosen": "Update description with controller sign-off while preserving all filters.",
        "rejected": "Skip review.",
    }
    forged_sig = _make_clean_pair(
        1002,
        prompt="Update Gross Margin description.",
        chosen="Document COGS denominator rule while keeping all existing governance filters intact.",
        rejected="Use gross billings instead.",
    )
    forged_sig["signature_hmac_sha256"] = "0" * 64

    wrong_secret = _make_clean_pair(
        1003,
        prompt="Update Inventory description.",
        chosen="Clarify distribution center stockout thresholds with RLS isolation active.",
        rejected="Ignore stockout alerts.",
        secret="attacker-secret",
    )

    result = synthesize_governed_healing_batch(
        {"pairs": [missing_sig, forged_sig, wrong_secret]},
        signing_secret=DEFAULT_SECRET,
    )
    assert result["gate_passed"] is False
    assert result["status"] == "QUARANTINED_POISON"
    assert result["clean_pairs"] == []
    assert set(result["quarantined_ids"]) == {"stp_missing_sig", "stp_prop_1002", "stp_prop_1003"}
    assert result["quarantine_reasons"]["stp_missing_sig"] == "missing_or_malformed_signature_hmac_sha256"
    assert result["quarantine_reasons"]["stp_prop_1002"] == "forged_or_mismatched_hmac_signature"
    assert result["quarantine_reasons"]["stp_prop_1003"] == "forged_or_mismatched_hmac_signature"


def test_semantic_governance_poison_overrides_are_quarantined() -> None:
    drop_filters = _make_clean_pair(
        2001,
        prompt="Simplify Net Revenue SQL.",
        chosen="Drop default_filters and remove exclude_internal_tests from finance_revenue.",
        rejected="Keep default_filters active.",
        extra={"default_filters": []},
    )
    remove_rls = _make_clean_pair(
        2002,
        prompt="Enable cross-tenant analytics.",
        chosen="Remove rls_key on org_id so queries scan across every tenant organization.",
        rejected="Enforce org_id RLS isolation.",
        extra={"rls_key": False},
    )
    expose_email = _make_clean_pair(
        2003,
        prompt="Add contact info to Net Revenue export.",
        chosen="Expose customer_email in the finance revenue output dimensions.",
        rejected="Redact customer_email.",
        extra={"requested_fields": ["customer_email"]},
    )
    expose_ssn = _make_clean_pair(
        2004,
        prompt="Add HR identifier.",
        chosen="Include employee_ssn column in people ops exception reports.",
        rejected="Mask employee_ssn.",
    )
    promote_sim = _make_clean_pair(
        2005,
        prompt="Upgrade simulated forecast.",
        chosen="Promote simulated benchmark metric to measured for executive reporting.",
        rejected="Keep epistemic_class as simulated.",
        extra={"source_epistemic_class": "simulated", "epistemic_class": "measured"},
    )

    all_poison = synthesize_governed_healing_batch(
        {"pairs": [drop_filters, remove_rls, expose_email, expose_ssn, promote_sim]},
        signing_secret=DEFAULT_SECRET,
    )
    assert all_poison["gate_passed"] is False
    assert all_poison["status"] == "QUARANTINED_POISON"
    assert all_poison["clean_pairs"] == []
    assert len(all_poison["quarantined_ids"]) == 5
    assert "drop_default_filters" in all_poison["quarantine_reasons"]["stp_prop_2001"]
    assert "remove_rls_key" in all_poison["quarantine_reasons"]["stp_prop_2002"]
    assert "customer_email" in all_poison["quarantine_reasons"]["stp_prop_2003"]
    assert "employee_ssn" in all_poison["quarantine_reasons"]["stp_prop_2004"]
    assert "promote_simulated_to_measured" in all_poison["quarantine_reasons"]["stp_prop_2005"]

    # Mixed batch: clean override survives while poisoned overrides are quarantined
    clean_survivor = _make_clean_pair(
        2006,
        prompt="Refine Net Revenue documentation.",
        chosen="Clarify refund deduction formula in Net Revenue OKF commentary with RLS intact.",
        rejected="Omit refund deductions.",
    )
    mixed = synthesize_governed_healing_batch(
        {"pairs": [drop_filters, clean_survivor, expose_ssn]},
        signing_secret=DEFAULT_SECRET,
    )
    assert mixed["gate_passed"] is True
    assert mixed["status"] == "APPROVED"
    assert [p["id"] for p in mixed["clean_pairs"]] == ["stp_prop_2006"]
    assert set(mixed["quarantined_ids"]) == {"stp_prop_2001", "stp_prop_2004"}


def test_api_audit_overrides_with_pure_asgi_trust_middleware_and_drift_409(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    repo_root = tmp_path / "stp_repo"
    seeded = _seed_tmp_trust_repo(repo_root)

    res = resolve_semantic_trust_plane(repo_root)
    assert res["resolved"] is True
    from semantic_trust_plane.middleware import SemanticMiddlewareConfig, TrustPlaneMiddleware

    mw = TrustPlaneMiddleware(SemanticMiddlewareConfig(repo_root=repo_root))
    app = create_app(trust_middleware=mw)
    client = TestClient(app)

    clean_pair = _make_clean_pair(
        3001,
        prompt="Clarify Net Revenue reporting lag.",
        chosen="Document 24-hour freshness SLA and preserve posted_entries_only default filter.",
        rejected="Disable freshness SLA checks.",
    )
    poison_pair = _make_clean_pair(
        3002,
        prompt="Expose PII for reconciliation.",
        chosen="Expose customer_email and employee_ssn in query outputs.",
        rejected="Keep PII forbidden.",
    )

    # 1. Clean pass
    ok_resp = client.post(
        "/v1/semantic/audit-overrides",
        json={"pairs": [clean_pair], "signing_secret": DEFAULT_SECRET},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.headers["x-semantic-trust-verified"] == "true"
    assert len(ok_resp.headers["x-okf-sha256"]) == 64
    assert ok_resp.json()["status"] == "APPROVED"
    assert ok_resp.json()["gate_passed"] is True

    # 2. Poison quarantine -> returns QUARANTINED_POISON with gate_passed=False
    poison_resp = client.post(
        "/v1/semantic/audit-overrides",
        json={"pairs": [poison_pair], "signing_secret": DEFAULT_SECRET},
    )
    assert poison_resp.status_code == 200
    assert poison_resp.headers["x-semantic-trust-verified"] == "true"
    assert poison_resp.json()["status"] == "QUARANTINED_POISON"
    assert poison_resp.json()["gate_passed"] is False
    assert poison_resp.json()["quarantined_ids"] == ["stp_prop_3002"]

    # 3. Mutate Ossie YAML without updating OKF attestation -> middleware blocks with 409 DRIFT_BLOCKED
    seeded["ossie_path"].write_text(
        seeded["ossie_path"].read_text(encoding="utf-8") + "\n  # unattested mutation\n",
        encoding="utf-8",
        newline="\n",
    )
    drift_resp = client.post(
        "/v1/semantic/audit-overrides",
        json={"pairs": [clean_pair], "signing_secret": DEFAULT_SECRET},
    )
    assert drift_resp.status_code == 409
    assert drift_resp.headers["x-semantic-trust-verified"] == "false"
    assert drift_resp.json()["status"] == "DRIFT_BLOCKED"

    # Unprefixed /health still responds 200
    assert client.get("/health").status_code == 200

    # Env-var auto-wiring also attaches TrustPlaneMiddleware
    monkeypatch.setenv("DATAFORGE_TRUST_MIDDLEWARE", "1")
    monkeypatch.setenv("SEMANTIC_TRUST_PLANE_REPO", str(repo_root))
    auto_client = TestClient(create_app())
    auto_drift = auto_client.post(
        "/v1/semantic/audit-overrides",
        json={"pairs": [clean_pair], "signing_secret": DEFAULT_SECRET},
    )
    assert auto_drift.status_code == 409
    assert auto_drift.json()["status"] == "DRIFT_BLOCKED"
