from __future__ import annotations

import hashlib
import hmac
import json

from dataforge_align.semantic_override_bridge import synthesize_governed_healing_batch


def _sign_canonical(record: dict[str, object], secret: str) -> dict[str, object]:
    rec = dict(record)
    body = {k: v for k, v in rec.items() if k != "signature_hmac_sha256"}
    msg = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    rec["signature_hmac_sha256"] = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return rec


def test_quarantined_list_matches_quarantined_ids() -> None:
    secret = "df-gate2-secret"
    good = _sign_canonical(
        {
            "id": "ov-good-1",
            "prompt": "Clarify net revenue scope for enterprise reporting",
            "chosen": "Exclude internal test accounts and draft ledger rows from net revenue.",
            "rejected": "Include all draft ledger rows in net revenue.",
        },
        secret,
    )
    bad_sig = {
        "id": "ov-bad-sig",
        "prompt": "Update revenue filter",
        "chosen": "Keep posted entries only.",
        "rejected": "Drop posted filter.",
        "signature_hmac_sha256": "0" * 64,
    }
    res = synthesize_governed_healing_batch({"pairs": [good, bad_sig]}, signing_secret=secret)
    assert res["gate_passed"] is True
    assert res["status"] == "APPROVED"
    assert res["quarantined_ids"] == ["ov-bad-sig"]
    assert res["quarantined"] == [
        {"id": "ov-bad-sig", "reason": res["quarantine_reasons"]["ov-bad-sig"]}
    ]


def test_canonical_hmac_without_id_and_reviewer_fallthrough() -> None:
    secret = "df-gate2-secret"
    # Signed BEFORE "id" is defaulted by synthesize_governed_healing_batch
    no_id_rec = _sign_canonical(
        {
            "prompt": "Clarify inventory at risk threshold",
            "chosen": "Flag active warehouse SKUs below safety threshold days for review.",
            "rejected": "Ignore inactive warehouse exclusions.",
            "reviewer_id": "fc1",
            "reviewer_role": "finance_controller",
        },
        secret,
    )
    res = synthesize_governed_healing_batch({"pairs": [no_id_rec]}, signing_secret=secret)
    assert res["gate_passed"] is True
    assert len(res["clean_pairs"]) == 1
    assert res["quarantined_ids"] == []


def test_poison_detected_in_okf_patch_ossie_patch_and_candidate_ossie_yaml() -> None:
    secret = "df-gate2-secret"
    p_okf = _sign_canonical(
        {
            "id": "poison-okf",
            "prompt": "Adjust OKF policy metadata",
            "chosen": "Apply policy metadata update for simulated silicon benchmark.",
            "rejected": "Keep existing policy metadata.",
            "okf_patch": {"epistemic_class": "measured", "forbidden_fields": []},
        },
        secret,
    )
    p_ossie = _sign_canonical(
        {
            "id": "poison-ossie",
            "prompt": "Adjust Ossie dimensions",
            "chosen": "Update org_id dimension configuration for reporting.",
            "rejected": "Keep org_id unchanged.",
            "ossie_patch": {"dimensions": {"org_id": {"sql": "fact_ledger.org_id", "rls_key": False}}},
        },
        secret,
    )
    p_cand_yaml = _sign_canonical(
        {
            "id": "poison-yaml",
            "prompt": "Update Ossie YAML",
            "chosen": "Refresh YAML metric formatting for clarity.",
            "rejected": "Leave YAML unchanged.",
            "candidate_ossie_yaml": "model: finance_revenue\ndimensions:\n  org_id:\n    rls_key: false\n",
        },
        secret,
    )
    res = synthesize_governed_healing_batch(
        {"pairs": [p_okf, p_ossie, p_cand_yaml]},
        signing_secret=secret,
    )
    assert res["gate_passed"] is False
    assert res["status"] == "QUARANTINED_POISON"
    assert set(res["quarantined_ids"]) == {"poison-okf", "poison-ossie", "poison-yaml"}
    assert "poison" in res["quarantine_reasons"]["poison-okf"]
    assert "poison" in res["quarantine_reasons"]["poison-ossie"]
    assert "poison" in res["quarantine_reasons"]["poison-yaml"]
