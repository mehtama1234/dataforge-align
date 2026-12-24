"""FastAPI workbench and zero-CDN Signal-Desk UI for DataForge Align."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from dataforge_align import __version__
from dataforge_align.dedup import DedupConfig
from dataforge_align.guide_ui import mount_guide
from dataforge_align.io_utils import load_jsonl
from dataforge_align.leakage import LeakageConfig
from dataforge_align.ledger import AblationLedger
from dataforge_align.pipeline import HygieneConfig, run_hygiene_audit
from dataforge_align.semantic_override_bridge import (
    resolve_semantic_trust_plane,
    synthesize_governed_healing_batch,
)
from dataforge_align.trainer import DPOTrainConfig, run_cpu_dpo_ablation

DEFAULT_TRAIN_PATH = "datasets/preferences_raw.jsonl"
DEFAULT_HOLDOUT_PATH = "datasets/holdout_eval.jsonl"
DEFAULT_LEDGER_PATH = "experiments/ablation_ledger.json"


class AuditDatasetRequest(BaseModel):
    """Request payload for dataset hygiene & contamination auditing."""

    train_records: list[dict[str, Any]] | None = None
    holdout_records: list[dict[str, Any]] | None = None
    train_path: str = Field(default=DEFAULT_TRAIN_PATH)
    holdout_path: str = Field(default=DEFAULT_HOLDOUT_PATH)
    shingle_size: int = Field(default=3, ge=1, le=10)
    num_perm: int = Field(default=64, ge=8, le=256)
    lsh_bands: int = Field(default=16, ge=2, le=64)
    dedup_jaccard_threshold: float = Field(default=0.78, gt=0.0, le=1.0)
    leakage_ngram_sizes: list[int] = Field(default_factory=lambda: [8, 13])
    leakage_jaccard_threshold: float = Field(default=0.55, gt=0.0, le=1.0)
    drop_label_flips: bool = True


class TrainSmokeRequest(BaseModel):
    """Request payload for CPU DPO preference-model beta sweep & ledger logging."""

    train_records: list[dict[str, Any]] | None = None
    holdout_records: list[dict[str, Any]] | None = None
    train_path: str = Field(default=DEFAULT_TRAIN_PATH)
    holdout_path: str = Field(default=DEFAULT_HOLDOUT_PATH)
    ledger_path: str = Field(default=DEFAULT_LEDGER_PATH)
    epochs: int = Field(default=90, ge=10, le=500)
    learning_rate: float = Field(default=0.04, gt=0.0, le=1.0)
    l2_reg: float = Field(default=0.002, ge=0.0, le=1.0)
    beta_sweep: list[float] = Field(default_factory=lambda: [0.05, 0.1, 0.25, 0.5])
    seed: int = Field(default=42)
    record_to_ledger: bool = True


class AuditOverridesRequest(BaseModel):
    """Request payload for governed semantic override synthesis & poison auditing."""

    export_payload: dict[str, Any] | None = None
    pairs: list[dict[str, Any]] | None = None
    proposals: list[dict[str, Any]] | None = None
    holdout_records: list[dict[str, Any]] | None = None
    signing_secret: str = "trustplane-override-secret"


def _resolve_records(
    inline_records: list[dict[str, Any]] | None,
    file_path: str,
    label: str,
) -> list[dict[str, Any]]:
    if inline_records is not None:
        return inline_records
    path = Path(file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{label} file not found: {file_path}")
    return load_jsonl(path)


def create_app(
    default_ledger_path: str = DEFAULT_LEDGER_PATH,
    trust_middleware: Any = None,
) -> FastAPI:
    """Create and configure the DataForge Align FastAPI application."""
    application = FastAPI(
        title="DataForge Align Workbench",
        version=__version__,
        description=(
            "Post-training data hygiene (MinHash/LSH dedup), train/eval n-gram leakage "
            "auditing, preference bias checks, CPU DPO beta sweep, and hash-chained ablation ledger."
        ),
    )
    application.state.default_ledger_path = default_ledger_path
    mount_guide(application)
    application.state.trust_middleware = None

    if trust_middleware is not None:
        if hasattr(trust_middleware, "create_fastapi_middleware"):
            application.add_middleware(trust_middleware.create_fastapi_middleware())
        elif isinstance(trust_middleware, type):
            application.add_middleware(trust_middleware)
        application.state.trust_middleware = trust_middleware
    elif (
        os.getenv("DATAFORGE_TRUST_MIDDLEWARE", "").lower() in {"1", "true", "yes"}
        or os.getenv("SEMANTIC_TRUST_PLANE_REPO")
        or os.getenv("SEMANTIC_TRUST_PLANE_URL")
    ):
        res = resolve_semantic_trust_plane()
        if res.get("resolved"):
            from semantic_trust_plane.middleware import (
                SemanticMiddlewareConfig,
                TrustPlaneMiddleware,
            )

            mw = TrustPlaneMiddleware(
                SemanticMiddlewareConfig(
                    repo_root=res.get("repo_root"),
                    remote_url=res.get("remote_url"),
                )
            )
            application.add_middleware(mw.create_fastapi_middleware())
            application.state.trust_middleware = mw

    @application.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "dataforge-align",
            "version": __version__,
        }

    @application.post("/v1/semantic/audit-overrides")
    def audit_overrides_endpoint(req: AuditOverridesRequest) -> dict[str, Any]:
        payload: dict[str, Any] = dict(req.export_payload or {})
        if req.pairs is not None and "pairs" not in payload:
            payload["pairs"] = req.pairs
        if req.proposals is not None and "proposals" not in payload:
            payload["proposals"] = req.proposals
        return synthesize_governed_healing_batch(
            payload,
            holdout_records=req.holdout_records,
            signing_secret=req.signing_secret,
        )

    @application.post("/v1/audit/dataset")
    def audit_dataset_endpoint(req: AuditDatasetRequest) -> dict[str, Any]:
        train_recs = _resolve_records(req.train_records, req.train_path, "Training dataset")
        holdout_recs = _resolve_records(req.holdout_records, req.holdout_path, "Holdout dataset")
        if req.num_perm % req.lsh_bands != 0:
            raise HTTPException(
                status_code=422,
                detail="num_perm must be evenly divisible by lsh_bands.",
            )

        cfg = HygieneConfig(
            dedup=DedupConfig(
                shingle_size=req.shingle_size,
                num_perm=req.num_perm,
                lsh_bands=req.lsh_bands,
                jaccard_threshold=req.dedup_jaccard_threshold,
            ),
            leakage=LeakageConfig(
                ngram_sizes=tuple(req.leakage_ngram_sizes),
                jaccard_threshold=req.leakage_jaccard_threshold,
            ),
            drop_suspected_label_flips=req.drop_label_flips,
        )
        report = run_hygiene_audit(train_recs, holdout_recs, cfg)
        return report.to_summary_dict()

    @application.post("/v1/train/smoke")
    def train_smoke_endpoint(req: TrainSmokeRequest) -> dict[str, Any]:
        train_recs = _resolve_records(req.train_records, req.train_path, "Training dataset")
        holdout_recs = _resolve_records(req.holdout_records, req.holdout_path, "Holdout dataset")

        audit = run_hygiene_audit(train_recs, holdout_recs, HygieneConfig())
        if not audit.cleaned_records:
            raise HTTPException(
                status_code=422,
                detail="Zero clean preference records remain after hygiene filtering.",
            )

        train_cfg = DPOTrainConfig(
            epochs=req.epochs,
            learning_rate=req.learning_rate,
            l2_reg=req.l2_reg,
            beta_sweep=tuple(req.beta_sweep),
            seed=req.seed,
        )
        smoke = run_cpu_dpo_ablation(train_recs, audit.cleaned_records, holdout_recs, train_cfg)

        ledger_entry_dict: dict[str, Any] | None = None
        if req.record_to_ledger:
            ledger_target = req.ledger_path or application.state.default_ledger_path
            ledger = AblationLedger(ledger_target)
            entry = ledger.append_entry(
                run_mode=smoke.run_mode,
                dataset_sha256=audit.raw_dataset_sha256,
                cleaned_dataset_sha256=audit.cleaned_dataset_sha256,
                holdout_sha256=audit.holdout_dataset_sha256,
                hyperparameters={
                    "epochs": train_cfg.epochs,
                    "learning_rate": train_cfg.learning_rate,
                    "l2_reg": train_cfg.l2_reg,
                    "beta_sweep": list(train_cfg.beta_sweep),
                    "seed": train_cfg.seed,
                },
                duplicate_rate=audit.dedup.duplicate_rate,
                leakage_rate=audit.leakage.leakage_rate,
                uncleaned_holdout_win_rate=smoke.uncleaned_best_win_rate,
                cleaned_holdout_win_rate=smoke.cleaned_best_win_rate,
                win_rate_delta=smoke.win_rate_delta,
                kl_divergence=smoke.cleaned_best_kl,
                best_beta=smoke.best_beta,
            )
            ledger_entry_dict = asdict(entry)

        return {
            "audit": audit.to_summary_dict(),
            "training": smoke.to_dict(),
            "ledger_entry": ledger_entry_dict,
        }

    @application.get("/v1/ledger")
    def get_ledger(ledger_path: str | None = None) -> dict[str, Any]:
        target = ledger_path or application.state.default_ledger_path
        ledger = AblationLedger(target)
        entries = ledger.load_entries()
        is_valid, errors = ledger.verify()
        return {
            "ledger_path": str(ledger.path),
            "entry_count": len(entries),
            "chain_valid": is_valid,
            "verification_errors": errors,
            "entries": entries,
        }

    @application.get("/", response_class=HTMLResponse)
    def signal_desk_ui() -> str:
        return _SIGNAL_DESK_HTML

    return application


_SIGNAL_DESK_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DataForge Align · Signal Desk</title>
<style>
  :root {
    --bg: #0c0f14;
    --panel: #131922;
    --panel-2: #192230;
    --border: #253245;
    --text: #e6edf6;
    --muted: #8ea0b8;
    --accent: #f59e0b;
    --teal: #14b8a6;
    --red: #ef4444;
    --green: #22c55e;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.45;
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 16px 24px;
    border-bottom: 1px solid var(--border);
    background: #0f141c;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: var(--teal); box-shadow: 0 0 10px var(--teal);
  }
  h1 { margin: 0; font-size: 16px; letter-spacing: 0.04em; text-transform: uppercase; }
  .sub { color: var(--muted); font-size: 12px; font-family: var(--mono); }
  .actions { display: flex; gap: 10px; flex-wrap: wrap; }
  button {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 8px 14px;
    border-radius: 6px;
    font-family: var(--mono);
    font-size: 12px;
    cursor: pointer;
  }
  button.primary { background: var(--accent); color: #0c0f14; border-color: var(--accent); font-weight: 700; }
  button:hover { opacity: 0.9; }
  button:disabled { opacity: 0.5; cursor: wait; }
  main { padding: 20px 24px; max-width: 1320px; margin: 0 auto; }
  .grid-kpi {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px;
  }
  .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  .kpi-val { font-size: 24px; font-family: var(--mono); font-weight: 700; margin-top: 6px; }
  .kpi-val.good { color: var(--green); }
  .kpi-val.warn { color: var(--accent); }
  .kpi-val.bad { color: var(--red); }
  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 16px;
  }
  @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
  }
  .card h2 {
    margin: 0 0 12px 0;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--accent);
    font-family: var(--mono);
  }
  table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12px; }
  th, td { padding: 7px 8px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  .pill {
    display: inline-block; padding: 2px 7px; border-radius: 999px;
    font-size: 11px; font-family: var(--mono); border: 1px solid var(--border);
  }
  .pill.ok { color: var(--green); border-color: #1e4d33; background: #10261b; }
  .pill.warn { color: var(--accent); border-color: #5c3d0e; background: #261b0a; }
  .pill.bad { color: var(--red); border-color: #5c1c1c; background: #281010; }
  #statusBar {
    font-family: var(--mono); font-size: 12px; color: var(--muted);
    margin-bottom: 14px;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="dot"></div>
    <div>
      <h1>DataForge Align · Signal Desk</h1>
      <div class="sub">Post-Training Hygiene · MinHash/LSH · N-Gram Leakage · CPU DPO Beta Sweep · Hash-Chained Ledger</div>
    </div>
  </div>
  <div class="actions">
    <button id="btnAudit" onclick="runAudit()">Run Hygiene Audit</button>
    <button id="btnTrain" class="primary" onclick="runSmoke()">Run CPU DPO Smoke</button>
    <button id="btnLedger" onclick="loadLedger()">Refresh Ledger</button>
  </div>
</header>

<main>
  <div id="statusBar">Ready. Target dataset: datasets/preferences_raw.jsonl vs. datasets/holdout_eval.jsonl</div>

  <div class="grid-kpi">
    <div class="kpi"><div class="kpi-label">Raw → Cleaned Rows</div><div class="kpi-val" id="kpiRows">—</div></div>
    <div class="kpi"><div class="kpi-label">Duplicate Rate</div><div class="kpi-val warn" id="kpiDup">—</div></div>
    <div class="kpi"><div class="kpi-label">Leakage Quarantined</div><div class="kpi-val bad" id="kpiLeak">—</div></div>
    <div class="kpi"><div class="kpi-label">Uncleaned → Cleaned Win-Rate</div><div class="kpi-val good" id="kpiWin">—</div></div>
    <div class="kpi"><div class="kpi-label">Holdout KL Divergence</div><div class="kpi-val" id="kpiKl">—</div></div>
    <div class="kpi"><div class="kpi-label">Ledger Chain Integrity</div><div class="kpi-val good" id="kpiChain">—</div></div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Contamination Quarantine & Preference Audit</h2>
      <table id="tblFindings">
        <thead><tr><th>Record ID</th><th>Stage</th><th>Category</th><th>Evidence</th></tr></thead>
        <tbody><tr><td colspan="4" style="color:var(--muted)">Click "Run Hygiene Audit" to inspect findings.</td></tr></tbody>
      </table>
    </div>

    <div class="card">
      <h2>DPO KL-Penalty Beta Sweep (cpu_preference_smoke)</h2>
      <table id="tblSweep">
        <thead><tr><th>Beta</th><th>Uncleaned Win%</th><th>Cleaned Win%</th><th>Delta</th><th>Cleaned KL</th></tr></thead>
        <tbody><tr><td colspan="5" style="color:var(--muted)">Click "Run CPU DPO Smoke" to execute gradient-descent sweep.</td></tr></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>Cryptographically Hash-Chained Ablation Ledger</h2>
    <table id="tblLedger">
      <thead><tr><th>Entry</th><th>Mode</th><th>Dataset SHA-256</th><th>Leakage</th><th>Win-Rate Δ</th><th>KL</th><th>Entry Hash</th></tr></thead>
      <tbody><tr><td colspan="7" style="color:var(--muted)">Loading ledger...</td></tr></tbody>
    </table>
  </div>
</main>

<script>
const statusBar = document.getElementById("statusBar");

function setBusy(busy, msg) {
  ["btnAudit", "btnTrain", "btnLedger"].forEach(id => document.getElementById(id).disabled = busy);
  statusBar.textContent = msg;
}

function renderAudit(a) {
  document.getElementById("kpiRows").textContent = `${a.raw_count} → ${a.cleaned_count}`;
  document.getElementById("kpiDup").textContent = `${(a.dedup.duplicate_rate * 100).toFixed(1)}%`;
  document.getElementById("kpiLeak").textContent = `${a.leakage.contaminated_count} (${(a.leakage.leakage_rate * 100).toFixed(1)}%)`;

  const tbody = document.querySelector("#tblFindings tbody");
  tbody.innerHTML = "";
  const rows = [];
  a.dedup.matches.forEach(m => rows.push([m.duplicate_id, "dedup", m.match_type, `kept=${m.kept_id} J=${m.jaccard}`]));
  a.leakage.findings.forEach(f => rows.push([f.train_id, "leakage", f.match_type, `${f.holdout_id}: ${f.evidence}`]));
  a.preference.issues.forEach(i => rows.push([i.record_id, "pref", i.issue_type, i.detail]));

  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="4" style="color:var(--muted)">No defects found.</td></tr>';
    return;
  }
  rows.slice(0, 25).forEach(r => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${r[0]}</td><td><span class="pill warn">${r[1]}</span></td><td>${r[2]}</td><td>${r[3]}</td>`;
    tbody.appendChild(tr);
  });
}

function renderTraining(t) {
  const rawPct = (t.uncleaned_best_win_rate * 100).toFixed(1);
  const clnPct = (t.cleaned_best_win_rate * 100).toFixed(1);
  const deltaPct = (t.win_rate_delta * 100).toFixed(1);
  document.getElementById("kpiWin").textContent = `${rawPct}% → ${clnPct}% (${deltaPct >= 0 ? "+" : ""}${deltaPct}pp)`;
  document.getElementById("kpiKl").textContent = `${t.cleaned_best_kl.toFixed(4)} (β=${t.best_beta})`;

  const tbody = document.querySelector("#tblSweep tbody");
  tbody.innerHTML = "";
  t.cleaned_sweep.forEach((c, idx) => {
    const u = t.uncleaned_sweep[idx];
    const d = ((c.holdout_win_rate - u.holdout_win_rate) * 100).toFixed(1);
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${c.beta}</td><td>${(u.holdout_win_rate * 100).toFixed(1)}%</td><td>${(c.holdout_win_rate * 100).toFixed(1)}%</td><td>${d >= 0 ? "+" : ""}${d}pp</td><td>${c.kl_divergence.toFixed(4)}</td>`;
    tbody.appendChild(tr);
  });
}

async function runAudit() {
  setBusy(true, "Running exact SHA-256 + MinHash/LSH dedup, n-gram leakage & preference audit...");
  try {
    const res = await fetch("/v1/audit/dataset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({})
    });
    const data = await res.json();
    renderAudit(data);
    setBusy(false, `Audit complete. Raw SHA-256: ${data.raw_dataset_sha256.slice(0, 12)}...`);
  } catch (err) {
    setBusy(false, "Audit failed: " + err);
  }
}

async function runSmoke() {
  setBusy(true, "Running CPU DPO gradient-descent beta sweep on uncleaned vs. cleaned datasets...");
  try {
    const res = await fetch("/v1/train/smoke", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({})
    });
    const data = await res.json();
    renderAudit(data.audit);
    renderTraining(data.training);
    await loadLedger();
    setBusy(false, `CPU DPO smoke complete. Appended ${data.ledger_entry.entry_id} to hash-chained ledger.`);
  } catch (err) {
    setBusy(false, "Training smoke failed: " + err);
  }
}

async function loadLedger() {
  const res = await fetch("/v1/ledger");
  const data = await res.json();
  const kpi = document.getElementById("kpiChain");
  kpi.textContent = data.chain_valid ? `VALID (${data.entry_count})` : "TAMPERED";
  kpi.className = "kpi-val " + (data.chain_valid ? "good" : "bad");

  const tbody = document.querySelector("#tblLedger tbody");
  tbody.innerHTML = "";
  if (!data.entries.length) {
    tbody.innerHTML = '<tr><td colspan="7" style="color:var(--muted)">No ledger entries yet. Run CPU DPO Smoke.</td></tr>';
    return;
  }
  data.entries.slice().reverse().forEach(e => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${e.entry_id}</td><td><span class="pill ok">${e.run_mode}</span></td><td>${e.dataset_sha256.slice(0,12)}…</td><td>${(e.leakage_rate*100).toFixed(1)}%</td><td>${(e.win_rate_delta*100 >= 0 ? "+" : "")}${(e.win_rate_delta*100).toFixed(1)}pp</td><td>${e.kl_divergence.toFixed(4)}</td><td>${e.entry_hash.slice(0,14)}…</td>`;
    tbody.appendChild(tr);
  });
}

loadLedger();
</script>
</body>
</html>
"""

app = create_app()
