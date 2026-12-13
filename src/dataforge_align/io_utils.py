"""Canonical JSONL I/O, text normalization, and SHA-256 dataset hashing utilities."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for deterministic comparisons."""
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric/underscore word tokens."""
    return _TOKEN_RE.findall(text.lower())


def record_text(record: dict[str, Any]) -> str:
    """Build a canonical text representation for SFT or preference records."""
    prompt = str(record.get("prompt", "")).strip()
    if "chosen" in record or "rejected" in record:
        chosen = str(record.get("chosen", "")).strip()
        rejected = str(record.get("rejected", "")).strip()
        return f"{prompt}\n{chosen}\n{rejected}".strip()
    completion = str(record.get("completion", record.get("response", ""))).strip()
    return f"{prompt}\n{completion}".strip()


def record_prompt_and_target(record: dict[str, Any]) -> str:
    """Return prompt + primary target (chosen for DPO, completion for SFT)."""
    prompt = str(record.get("prompt", "")).strip()
    target = str(
        record.get("chosen", record.get("completion", record.get("response", "")))
    ).strip()
    return f"{prompt}\n{target}".strip()


def sha256_text(text: str) -> str:
    """Compute hex SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_records(records: Iterable[dict[str, Any]]) -> str:
    """Compute deterministic SHA-256 over a sequence of JSON-serializable records."""
    hasher = hashlib.sha256()
    for rec in records:
        canonical = json.dumps(rec, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        hasher.update(canonical.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a UTF-8 JSONL file into a list of dicts, assigning fallback IDs if missing."""
    file_path = Path(path)
    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for idx, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise TypeError(f"Line {idx} in {file_path} is not a JSON object.")
            if "id" not in item:
                item["id"] = f"row_{idx:04d}"
            records.append(item)
    return records


def save_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> Path:
    """Write records to a UTF-8 JSONL file, creating parent directories if needed."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return file_path
