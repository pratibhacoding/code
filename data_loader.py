"""
data_loader.py — Reads claims CSV, evidence requirements, and user history,
and resolves local image paths.

No model calls happen here — this is pure I/O / data plumbing.
"""

import csv
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ClaimRow:
    user_id: str
    image_paths: List[str]
    user_claim: str
    claim_object: str
    # Optional ground-truth fields, present only in labeled (train/sample) files
    expected: Dict[str, str] = field(default_factory=dict)


def _split_image_paths(raw: str) -> List[str]:
    return [p.strip() for p in raw.split(";") if p.strip()]


def load_claims(csv_path: str) -> List[ClaimRow]:
    """Load a claims CSV. Works for both unlabeled (test) and labeled (train/sample) files —
    any extra columns beyond the base 4 are captured as `expected` ground truth for evaluation
    only, and are NEVER read by the prediction pipeline itself."""
    base_cols = {"user_id", "image_paths", "user_claim", "claim_object"}
    rows: List[ClaimRow] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            expected = {k: v for k, v in raw.items() if k not in base_cols and v is not None}
            rows.append(
                ClaimRow(
                    user_id=raw["user_id"],
                    image_paths=_split_image_paths(raw["image_paths"]),
                    user_claim=raw["user_claim"],
                    claim_object=raw["claim_object"],
                    expected=expected,
                )
            )
    return rows


def load_user_history(csv_path: str) -> Dict[str, dict]:
    history: Dict[str, dict] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            history[row["user_id"]] = row
    return history


def load_evidence_requirements(csv_path: str) -> List[dict]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def resolve_image_path(relative_path: str, images_root: str) -> Optional[str]:
    """Resolve a CSV-listed image path against the local images root directory.
    Returns None if the file does not exist on disk (caller must handle as
    a missing/invalid image rather than crash)."""
    candidate = os.path.join(images_root, relative_path) if not os.path.isabs(relative_path) else relative_path
    # Some datasets list paths already rooted with 'images/...': try both as-is and joined.
    candidates = [candidate, relative_path, os.path.join(images_root, os.path.basename(relative_path))]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None
