"""
severity.py — Step 6: estimate severity from image-grounded findings.

Rule-based on top of the VLM's own severity_hint per image, rather than
re-asking an LLM, to keep this step cheap, deterministic, and auditable.
"""

from typing import List

_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3, "unknown": -1}


def estimate_severity(claim_status: str, image_findings: List[dict], supporting_ids: List[str]) -> str:
    if claim_status == "not_enough_information":
        return "unknown"

    relevant = [f for f in image_findings if f.get("image_id") in supporting_ids]
    if not relevant:
        return "unknown"

    hints = [f.get("severity_hint", "unknown") for f in relevant]
    ranked = [(_RANK.get(h, -1), h) for h in hints if _RANK.get(h, -1) >= 0]
    if not ranked:
        return "unknown"

    # Use the maximum observed severity across supporting images.
    best = max(ranked, key=lambda x: x[0])
    severity = best[1]

    if claim_status == "contradicted" and severity in ("medium", "high"):
        # If contradicted, severity describes what's actually visible (if anything),
        # but a contradicted claim with no real visible damage should read as none/low.
        pass  # keep the visually-grounded severity; do not invent zero severity

    return severity
