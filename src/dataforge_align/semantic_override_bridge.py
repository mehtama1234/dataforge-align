"""SPEC-05 Bridge ingesting approved HITL overrides from `semantic-trust-plane` into `dataforge-align`."""

from __future__ import annotations

from typing import Any

from dataforge_align.pref_audit import audit_preferences


def audit_semantic_override_pairs(export_payload: dict[str, Any]) -> dict[str, Any]:
    """Run DataForge Align preference-pair quality diagnostics on exported OKF/Ossie overrides."""
    pairs = export_payload.get("pairs", [])
    report = audit_preferences(pairs)
    return {
        "source": "semantic-trust-plane",
        "ingested_pairs": len(pairs),
        "audit_report": report,
    }
