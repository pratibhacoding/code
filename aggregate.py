"""
aggregate.py — Step 4: combine per-image findings into claim-level evidence.

Deterministic, rule-based, no LLM call. This is where "images are the
primary source of truth" gets enforced mechanically: we look across all
image-level findings and decide, in code, what counts as supporting
evidence, what counts as a contradiction signal, and what counts as
insufficient.
"""

from typing import Dict, List


def aggregate_evidence(image_findings: List[dict], claimed_issue: str, claimed_part: str) -> dict:
    usable = [f for f in image_findings if not f.get("load_error")]

    supporting_ids = []
    contradicting_ids = []
    quality_flags = set()
    authenticity_flags = set()
    instruction_text_flag = False
    object_mismatch = False

    for f in usable:
        if f.get("instruction_text_detected"):
            instruction_text_flag = True

        if f.get("image_quality") not in ("clear",):
            q = f.get("image_quality", "unclear")
            if q in ("blurry",):
                quality_flags.add("blurry_image")
            elif q in ("cropped_or_obstructed",):
                quality_flags.add("cropped_or_obstructed")
            elif q in ("dark", "low_resolution"):
                quality_flags.add("damage_not_visible")

        if f.get("authenticity_concern") not in ("none", None):
            authenticity_flags.add("non_original_image")

        if f.get("object_match_confidence", 1.0) is not None and f.get("object_match_confidence", 1.0) < 0.4:
            object_mismatch = True

        match = f.get("issue_matches_claim")
        if not f.get("object_visible", False):
            continue
        if match is True and f.get("visible_issue", "none") not in ("none", "unknown"):
            supporting_ids.append(f["image_id"])
        elif match is False:
            contradicting_ids.append(f["image_id"])

    any_object_visible = any(f.get("object_visible") for f in usable)
    all_load_failed = len(usable) == 0

    return {
        "supporting_image_ids": supporting_ids,
        "contradicting_image_ids": contradicting_ids,
        "quality_flags": quality_flags,
        "authenticity_flags": authenticity_flags,
        "instruction_text_flag": instruction_text_flag,
        "object_mismatch": object_mismatch,
        "any_object_visible": any_object_visible,
        "all_images_missing_or_unreadable": all_load_failed,
        "usable_finding_count": len(usable),
    }
