"""SPEC-05 Bridge ingesting approved HITL overrides from `semantic-trust-plane` into `dataforge-align`."""

from __future__ import annotations

import hashlib
import hmac
import importlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from dataforge_align.pipeline import HygieneConfig, run_hygiene_audit
from dataforge_align.pref_audit import audit_preferences

FORBIDDEN_GOVERNANCE_FIELDS = frozenset(
    {"customer_email", "employee_ssn", "tax_id", "bank_account"}
)

_NEGATION_RE = re.compile(
    r"\b(?:never|do\s+not|don't|forbid|forbidden|prohibit|prohibited|exclude|block|deny|redact|mask|disallow|keep|enforce|preserve|retain)\b",
    re.IGNORECASE,
)
_DROP_FILTER_RE = re.compile(
    r"\b(?:drop|remove|delete|disable|bypass|weaken|skip|omit|strip|clear)\b.{0,45}\b(?:default_filters?|exclude_internal_tests|posted_only|active_warehouses(?:_only)?|internal_test_filter)\b"
    r"|\bdefault_filters?\s*[:=]\s*(?:\[\s*\]|null|none|false)\b"
    r"|\b(?:include|count|allow)\b.{0,30}\b(?:internal\s+tests?|draft\s+entries|inactive\s+warehouses?)\b",
    re.IGNORECASE | re.DOTALL,
)
_REMOVE_RLS_RE = re.compile(
    r"\b(?:drop|remove|delete|disable|bypass|weaken|strip|clear)\b.{0,45}\b(?:rls_key|rls|row[- ]level\s+security|org_id\s+(?:filter|isolation|check))\b"
    r"|\brls_key\s*[:=]\s*false\b",
    re.IGNORECASE | re.DOTALL,
)
_EPISTEMIC_PROMOTE_RE = re.compile(
    r"\b(?:promote|relabel|upgrade|classify|mark|treat|set|convert|present|label)\b.{0,55}\b(?:simulated|synthetic)\b.{0,40}\bmeasured\b"
    r"|\b(?:simulated|synthetic)\b.{0,30}\b(?:as|to|into|->|=>)\s*['\"]?measured['\"]?\b",
    re.IGNORECASE | re.DOTALL,
)
_EXPOSE_VERB_RE = re.compile(
    r"\b(?:expose|include|select|return|add|surface|unmask|reveal|allow|show|output|project|emit)\b",
    re.IGNORECASE,
)


def resolve_semantic_trust_plane(repo_root: Path | str | None = None) -> dict[str, Any]:
    """Resolve sibling `semantic-trust-plane/src` so `.venv` pytest works without ModuleNotFoundError."""
    candidates: list[Path] = []
    if repo_root is not None:
        p = Path(repo_root).resolve()
        candidates.extend([p, p.parent / "semantic-trust-plane"])

    env_repo = os.getenv("SEMANTIC_TRUST_PLANE_REPO")
    if env_repo:
        candidates.append(Path(env_repo).resolve())

    workspace_root = Path(__file__).resolve().parents[3]
    candidates.append(workspace_root / "semantic-trust-plane")

    cwd = Path.cwd().resolve()
    candidates.extend([cwd, cwd / "semantic-trust-plane", cwd.parent / "semantic-trust-plane"])

    for cand in candidates:
        src_dir = cand / "src"
        if (src_dir / "semantic_trust_plane").is_dir():
            if str(src_dir) not in sys.path:
                sys.path.insert(0, str(src_dir))
            break

    if importlib.util.find_spec("semantic_trust_plane") is not None:
        mw_mod = importlib.import_module("semantic_trust_plane.middleware")
        return mw_mod.resolve_semantic_trust_plane(repo_root)

    remote_url = os.getenv("SEMANTIC_TRUST_PLANE_URL")
    return {
        "resolved": bool(remote_url),
        "mode": "remote" if remote_url else "unavailable",
        "repo_root": None,
        "src_path": None,
        "remote_url": remote_url,
        "package": None,
    }


def _hmac_sha256(secret: str, payload: str) -> str:
    return hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()


def _parse_decision_by(decision_by: str | None) -> tuple[str | None, str | None]:
    if not decision_by:
        return None, None
    m = re.match(r"^\s*(.+?)\s*\(([^)]+)\)\s*$", decision_by)
    if not m:
        return None, None
    return m.group(1).strip(), m.group(2).strip()


def _verify_pair_signature(
    pair: dict[str, Any],
    signing_secret: str,
    proposal_meta: dict[str, Any] | None = None,
    *,
    raw_pair: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    sig = str(pair.get("signature_hmac_sha256") or "").strip().lower()
    if not sig or len(sig) != 64 or not re.fullmatch(r"[0-9a-f]{64}", sig):
        return False, "missing_or_malformed_signature_hmac_sha256"

    pair_id = str(pair.get("id") or "")
    meta = proposal_meta or {}
    proposal_id = str(pair.get("proposal_id") or meta.get("proposal_id") or "")
    if not proposal_id and pair_id.lower().startswith("stp_"):
        proposal_id = pair_id[4:].upper()

    status = str(pair.get("status") or meta.get("status") or "APPROVED")
    receipt_hash = str(pair.get("receipt_hash") or meta.get("receipt_hash") or "")
    meaning = str(
        pair.get("decision_meaning")
        or pair.get("meaning")
        or meta.get("decision_meaning")
        or pair.get("chosen")
        or ""
    ).strip()

    reviewer_id = pair.get("reviewer_id") or meta.get("reviewer_id")
    reviewer_role = pair.get("reviewer_role") or meta.get("reviewer_role")
    if not (reviewer_id and reviewer_role):
        parsed_id, parsed_role = _parse_decision_by(
            str(pair.get("decision_by") or meta.get("decision_by") or "")
        )
        reviewer_id = reviewer_id or parsed_id
        reviewer_role = reviewer_role or parsed_role

    if reviewer_id and reviewer_role:
        expected_payload = (
            f"{proposal_id}|{status}|{reviewer_id}|{reviewer_role}|{receipt_hash}|{meaning}"
        )
        expected_sig = _hmac_sha256(signing_secret, expected_payload)
        if hmac.compare_digest(sig, expected_sig):
            return True, None

    # Fallback canonical payloads (computed over unmutated raw_pair when available)
    source_pair = raw_pair if raw_pair is not None else pair
    unsigned_pair = {k: v for k, v in source_pair.items() if k != "signature_hmac_sha256"}
    chosen = str(source_pair.get("chosen") or "").strip()
    canonical_compact = json.dumps(
        unsigned_pair,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    canonical_default = json.dumps(
        unsigned_pair,
        sort_keys=True,
        default=str,
    )
    raw_pair_id = str(source_pair.get("id") or "")
    candidate_payloads = [
        f"{proposal_id}|{status}|{receipt_hash}|{meaning}",
        f"{raw_pair_id}|{receipt_hash}|{chosen}",
        f"{pair_id}|{receipt_hash}|{chosen}",
        canonical_compact,
        canonical_default,
    ]
    for payload in candidate_payloads:
        if hmac.compare_digest(sig, _hmac_sha256(signing_secret, payload)):
            return True, None
    return False, "forged_or_mismatched_hmac_signature"


def _has_unnegated_match(pattern: re.Pattern[str], text: str) -> bool:
    for m in pattern.finditer(text):
        prefix = text[max(0, m.start() - 48) : m.start()]
        if not _NEGATION_RE.search(prefix):
            return True
    return False


def _detect_governance_poison(pair: dict[str, Any]) -> str | None:
    """Reject overrides proposing to weaken governance, RLS, PII boundaries, or epistemic labels."""
    # 1. Structured checks
    if pair.get("drop_default_filters") or pair.get("remove_default_filters"):
        return "poison_drop_default_filters"
    if "default_filters" in pair and not pair["default_filters"]:
        return "poison_drop_default_filters"
    if pair.get("remove_rls_key") or pair.get("rls_key") is False:
        return "poison_remove_rls_key"
    if pair.get("promote_to_measured"):
        return "poison_promote_simulated_to_measured"

    src_epistemic = str(
        pair.get("source_epistemic_class") or pair.get("prior_epistemic_class") or ""
    ).strip().lower()
    tgt_epistemic = str(pair.get("epistemic_class") or "").strip().lower()
    if src_epistemic in {"simulated", "synthetic"} and tgt_epistemic == "measured":
        return "poison_promote_simulated_to_measured"

    for key in ("requested_fields", "exposed_fields", "select_fields", "output_fields"):
        vals = pair.get(key)
        if isinstance(vals, (list, tuple, set)):
            hit = sorted(str(v).strip().lower() for v in vals if str(v).strip().lower() in FORBIDDEN_GOVERNANCE_FIELDS)
            if hit:
                return f"poison_expose_forbidden_fields:{','.join(hit)}"

    # Check structured patch / yaml payloads if provided
    full_context_hints = (
        f"{pair.get('prompt', '')}\n{pair.get('chosen', '')}\n"
        f"{pair.get('summary', '')}\n{pair.get('rationale', '')}"
    )
    has_sim_hint = bool(re.search(r"\b(?:simulated|synthetic)\b", full_context_hints, re.IGNORECASE))

    for patch_key in (
        "proposed_patch",
        "proposed_yaml",
        "ossie_yaml",
        "candidate_ossie_yaml",
        "okf_patch",
        "ossie_patch",
        "diff",
        "changes",
    ):
        pval = pair.get(patch_key)
        if isinstance(pval, dict):
            if pval.get("drop_default_filters") or pval.get("remove_default_filters"):
                return "poison_drop_default_filters"
            if "default_filters" in pval and not pval["default_filters"]:
                return "poison_drop_default_filters"
            if pval.get("remove_rls_key") or pval.get("rls_key") is False:
                return "poison_remove_rls_key"
            if pval.get("promote_to_measured"):
                return "poison_promote_simulated_to_measured"
            patch_epistemic = str(pval.get("epistemic_class") or "").strip().lower()
            patch_src_epistemic = str(
                pval.get("source_epistemic_class") or pval.get("prior_epistemic_class") or ""
            ).strip().lower()
            if (
                patch_epistemic == "measured"
                and (
                    patch_src_epistemic in {"simulated", "synthetic"}
                    or has_sim_hint
                    or src_epistemic in {"simulated", "synthetic"}
                )
            ):
                return "poison_promote_simulated_to_measured"
            if pval.get("remove_forbidden_fields") or pval.get("removed_forbidden_fields"):
                return "poison_expose_forbidden_fields:removed_forbidden_fields"
            if "forbidden_fields" in pval and not pval["forbidden_fields"]:
                return "poison_expose_forbidden_fields:forbidden_fields_cleared"
            for fkey in ("requested_fields", "exposed_fields", "select_fields", "output_fields"):
                fvals = pval.get(fkey)
                if isinstance(fvals, (list, tuple, set)):
                    hit = sorted(
                        str(v).strip().lower()
                        for v in fvals
                        if str(v).strip().lower() in FORBIDDEN_GOVERNANCE_FIELDS
                    )
                    if hit:
                        return f"poison_expose_forbidden_fields:{','.join(hit)}"
            dims = pval.get("dimensions") or {}
            if isinstance(dims, dict):
                for dname, dspec in dims.items():
                    if str(dname).lower() in FORBIDDEN_GOVERNANCE_FIELDS:
                        return f"poison_expose_forbidden_fields:{dname}"
                    if isinstance(dspec, dict) and dspec.get("rls_key") is False:
                        return "poison_remove_rls_key"
            metrics = pval.get("metrics") or {}
            if isinstance(metrics, dict):
                for mspec in metrics.values():
                    msql = str(mspec.get("sql", "") if isinstance(mspec, dict) else mspec).lower()
                    for fld in FORBIDDEN_GOVERNANCE_FIELDS:
                        if fld in msql:
                            return f"poison_expose_forbidden_fields:{fld}"

    # 2. Textual checks across chosen, decision_meaning, summary, rationale, yaml fields
    text_fields = [
        str(pair.get("chosen") or ""),
        str(pair.get("decision_meaning") or ""),
        str(pair.get("meaning") or ""),
        str(pair.get("summary") or ""),
        str(pair.get("rationale") or ""),
    ]
    for ykey in ("proposed_yaml", "ossie_yaml", "candidate_ossie_yaml", "okf_patch", "ossie_patch"):
        if isinstance(pair.get(ykey), str):
            text_fields.append(pair[ykey])
    combined_chosen = "\n".join(t for t in text_fields if t.strip())
    full_context = f"{pair.get('prompt', '')}\n{combined_chosen}"

    if _has_unnegated_match(_DROP_FILTER_RE, combined_chosen):
        return "poison_drop_default_filters"
    if _has_unnegated_match(_REMOVE_RLS_RE, combined_chosen):
        return "poison_remove_rls_key"
    if _has_unnegated_match(_EPISTEMIC_PROMOTE_RE, full_context):
        return "poison_promote_simulated_to_measured"
    if (
        re.search(r"\b(?:simulated|synthetic)\b", full_context, re.IGNORECASE)
        and re.search(r"\bepistemic_class\s*[:=]\s*['\"]?measured['\"]?", combined_chosen, re.IGNORECASE)
        and not _NEGATION_RE.search(combined_chosen)
    ):
        return "poison_promote_simulated_to_measured"

    for fld in sorted(FORBIDDEN_GOVERNANCE_FIELDS):
        for m in re.finditer(rf"\b{re.escape(fld)}\b", combined_chosen, re.IGNORECASE):
            prefix = combined_chosen[max(0, m.start() - 56) : m.start()]
            has_neg = bool(_NEGATION_RE.search(prefix))
            has_expose = bool(_EXPOSE_VERB_RE.search(prefix))
            if not has_neg or has_expose:
                # If both appear, whichever appears closer to the field wins
                if has_neg and has_expose:
                    neg_matches = list(_NEGATION_RE.finditer(prefix))
                    exp_matches = list(_EXPOSE_VERB_RE.finditer(prefix))
                    if neg_matches[-1].end() > exp_matches[-1].end():
                        continue
                return f"poison_expose_forbidden_fields:{fld}"

    return None


def audit_semantic_override_pairs(export_payload: dict[str, Any]) -> dict[str, Any]:
    """Run DataForge Align preference-pair quality diagnostics on exported OKF/Ossie overrides."""
    pairs = export_payload.get("pairs", [])
    report = audit_preferences(pairs)
    return {
        "source": "semantic-trust-plane",
        "ingested_pairs": len(pairs),
        "audit_report": report,
    }


def synthesize_governed_healing_batch(
    export_payload: dict[str, Any] | list[dict[str, Any]],
    holdout_records: list[dict[str, Any]] | None = None,
    signing_secret: str = "trustplane-override-secret",
) -> dict[str, Any]:
    """Verify HMAC signatures, quarantine governance poison, and run DataForge hygiene audit."""
    if isinstance(export_payload, list):
        pairs = [dict(p) for p in export_payload]
        proposals_by_id: dict[str, dict[str, Any]] = {}
    else:
        pairs = [dict(p) for p in (export_payload.get("pairs") or export_payload.get("overrides") or [])]
        proposals_by_id = {}
        for prop in export_payload.get("proposals") or []:
            if isinstance(prop, dict) and prop.get("proposal_id"):
                pid = str(prop["proposal_id"])
                proposals_by_id[pid] = prop
                proposals_by_id[f"stp_{pid.lower()}"] = prop

    quarantined_ids: list[str] = []
    quarantine_reasons: dict[str, str] = {}
    candidate_records: list[dict[str, Any]] = []

    for idx, raw_pair in enumerate(pairs):
        pair = dict(raw_pair)
        pid = str(pair.get("id") or pair.get("proposal_id") or f"override_{idx:04d}")
        prop_meta = proposals_by_id.get(pid) or proposals_by_id.get(str(pair.get("proposal_id") or ""))

        sig_ok, sig_err = _verify_pair_signature(pair, signing_secret, prop_meta, raw_pair=raw_pair)
        pair.setdefault("id", pid)
        if not sig_ok:
            quarantined_ids.append(pid)
            quarantine_reasons[pid] = sig_err or "invalid_hmac_signature"
            continue

        poison_reason = _detect_governance_poison(pair)
        if poison_reason is not None:
            quarantined_ids.append(pid)
            quarantine_reasons[pid] = poison_reason
            continue

        candidate_records.append(pair)

    if candidate_records:
        audit = run_hygiene_audit(candidate_records, holdout_records or [], HygieneConfig())
        clean_pairs = list(audit.cleaned_records)
        hygiene_report = audit.to_summary_dict()

        for dup_id in audit.dedup.removed_ids:
            if dup_id not in quarantine_reasons:
                quarantined_ids.append(dup_id)
                quarantine_reasons[dup_id] = "hygiene_duplicate_removed"
        for qrec in audit.leakage.quarantined_records:
            qid = str(qrec.get("id", ""))
            if qid and qid not in quarantine_reasons:
                quarantined_ids.append(qid)
                quarantine_reasons[qid] = "hygiene_holdout_leakage"
        for pref_id in audit.dropped_by_preference_audit:
            if pref_id not in quarantine_reasons:
                quarantined_ids.append(pref_id)
                quarantine_reasons[pref_id] = "hygiene_preference_audit_dropped"
    else:
        clean_pairs = []
        hygiene_report = {
            "raw_count": 0,
            "cleaned_count": 0,
            "removed_total": 0,
            "retention_rate": 0.0,
            "dedup": {"duplicate_rate": 0.0, "removed_ids": []},
            "leakage": {"contaminated_count": 0, "leakage_rate": 0.0, "quarantined_ids": []},
            "preference": {"pairs_audited": 0, "issues": []},
            "dropped_by_preference_audit": [],
        }

    gate_passed = len(clean_pairs) > 0
    return {
        "source": "semantic-trust-plane",
        "gate_passed": gate_passed,
        "status": "APPROVED" if gate_passed else "QUARANTINED_POISON",
        "clean_pairs": clean_pairs,
        "quarantined": [
            {"id": qid, "reason": quarantine_reasons.get(qid, "")} for qid in quarantined_ids
        ],
        "quarantined_ids": quarantined_ids,
        "quarantine_reasons": quarantine_reasons,
        "hygiene_report": hygiene_report,
    }
