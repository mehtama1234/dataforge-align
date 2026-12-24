"""Drawing Set (Guide) pages served under /guide/ by the same workbench app.

Pages are static HTML that fetch the workbench's real endpoints. The evidence API reads
the repository's own files at request time and reports exact file:line citations; when
the source tree is not present (e.g. an installed wheel) it answers 404 and the page
shows a "not wired" ghost instead of inventing anything.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

GUIDE_DIR = Path(__file__).resolve().parent / "guide"
REPO_ROOT = Path(__file__).resolve().parents[2]
PAGES = {"": "index.html", "audit": "audit.html", "evidence": "evidence.html"}


def _find(rel: str, needle: str, cut: str | None = None) -> dict[str, Any] | None:
    path = REPO_ROOT / rel
    if not path.is_file():
        return None
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if needle in line:
            text = line.strip()
            if cut and cut in text:
                text = text[: text.index(cut)].rstrip() + " …"
            at = text.find(needle)
            if len(text) > 240:
                lo = max(0, at - 100)
                text = ("…" if lo else "") + text[lo : lo + 240] + "…"
            return {"file": rel, "line": i, "text": text}
    return None


def _ledger_modes(app: FastAPI) -> list[str]:
    path = Path(app.state.default_ledger_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [str(e.get("run_mode", "")) for e in entries if isinstance(e, dict)]


def build_evidence(app: FastAPI) -> list[dict[str, Any]]:
    modes = _ledger_modes(app)
    gpu_runs = sum(1 for m in modes if m == "gpu_trl_lora")
    gpu_files = sorted(
        str(p.relative_to(REPO_ROOT))
        for pat in ("experiments/**/*gpu*", "outputs/**/adapter_config.json")
        for p in REPO_ROOT.glob(pat)
    )
    trl_here = importlib.util.find_spec("trl") is not None
    catches = [
        {
            "id": "gpu-run",
            "title": "The GPU LoRA run is a launcher, not a recorded run",
            "claim": [
                _find(
                    "README.md",
                    "`gpu_trl_lora` (`--backend trl-gpu`): Production",
                    cut=" with ready-to-run",
                ),
                _find("README.md", "### Production GPU Launch"),
            ],
            "code": [
                _find("src/dataforge_align/trainer.py", "def launch_trl_gpu_training("),
                _find("src/dataforge_align/trainer.py", "from trl import DPOConfig, DPOTrainer"),
            ],
            "fact": (
                f"The GPU path only lazy-imports its stack inside the function. The ledger holds "
                f"{len(modes)} run(s), {gpu_runs} of them gpu_trl_lora; {len(gpu_files)} GPU "
                f"artefact file(s) in the repo; trl importable on this host: "
                f"{'yes' if trl_here else 'no'}. Every measured number is cpu_preference_smoke."
            ),
            "live": {
                "ledger_run_modes": modes,
                "gpu_runs": gpu_runs,
                "gpu_files": gpu_files,
                "trl_importable": trl_here,
            },
        },
    ]
    for c in catches:
        c["claim"] = [x for x in c["claim"] if x]
        c["code"] = [x for x in c["code"] if x]
    if gpu_runs:
        catches = [c for c in catches if c["id"] != "gpu-run"]
    return [c for c in catches if c["claim"] and c["code"]]


def mount_guide(app: FastAPI) -> None:
    app.mount("/guide/static", StaticFiles(directory=GUIDE_DIR / "static"), name="guide-static")

    @app.get("/guide", include_in_schema=False)
    def guide_root() -> RedirectResponse:
        return RedirectResponse("/guide/", status_code=307)

    @app.get("/guide/api/evidence", include_in_schema=False)
    def guide_evidence() -> dict[str, Any]:
        if not (REPO_ROOT / "README.md").is_file():
            raise HTTPException(status_code=404, detail="source tree not present")
        return {"catches": build_evidence(app)}

    @app.get("/guide/{page}", include_in_schema=False)
    @app.get("/guide/", include_in_schema=False)
    def guide_page(page: str = "") -> FileResponse:
        name = PAGES.get(page)
        if name is None:
            raise HTTPException(status_code=404, detail="no such page")
        return FileResponse(GUIDE_DIR / name, media_type="text/html")
