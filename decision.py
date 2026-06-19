"""
decision.py — Step 5: turn aggregated evidence + user history into the
final claim_status, evidence_standard_met, risk_flags, valid_image, and
issue_type/object_part outputs.

Precedence rule (enforced in code, not by prompting an LLM to "be careful"):
  1. Image evidence decides claim_status FIRST.
  2. User history can ONLY ever add a 'user_history_risk' / 'manual_review_required'
     flag — it can never change supported -> contradicted or vice versa, and it
     can never turn 'not_enough_information' into 'supported'.
"""

from typing import Dict, List

HISTORY_RISK_REJECT_RATE_THRESHOLD = 0.3  # rejected_claim / past_claim_count


def _history_is_risky(history_row: dict) -> bool:
    if not history_row:
        return False
    flags = history_row.get("history_flags", "") or ""
    if "user_history_risk" in flags or "manual_review_required" in flags:
        return True
    try:
        past = int(history_row.get("past_claim_count", 0))
        rejected = int(history_row.get("rejected_claim", 0))
        if past > 0 and (rejected / past) >= HISTORY_RISK_REJECT_RATE_THRESHOLD:
            return True
    except (ValueError, TypeError):
        pass
    return False


def decide_claim(
    evidence: dict,
    claim_summary: dict,
    history_row: dict,
    image_findings: List[dict],
) -> dict:
    supporting = evidence["supporting_image_ids"]
    contradicting = evidence["contradicting_image_ids"]

    risk_flags = set()

    # --- quality / authenticity / mismatch flags always pass through ---
    risk_flags |= evidence["quality_flags"]
    risk_flags |= evidence["authenticity_flags"]
    if evidence["object_mismatch"]:
        risk_flags.add("wrong_object")
    if evidence["instruction_text_flag"] or claim_summary.get("injection_attempt_detected"):
        risk_flags.add("text_instruction_present")

    # --- evidence_standard_met: did we get usable, on-target imagery at all? ---
    evidence_standard_met = (
        evidence["usable_finding_count"] > 0
        and evidence["any_object_visible"]
        and not evidence["all_images_missing_or_unreadable"]
    )
    if not evidence_standard_met:
        if evidence["all_images_missing_or_unreadable"]:
            reason = "No usable images could be loaded or the relevant object/part was not visible in any submitted image."
        else:
            reason = "The submitted images do not clearly show the claimed object or part well enough to evaluate the claim."
    else:
        reason = "At least one submitted image clearly shows the claimed object/part well enough to evaluate the claim."

    # --- claim_status: IMAGES DECIDE FIRST ---
    if not evidence_standard_met:
        claim_status = "not_enough_information"
    elif evidence["object_mismatch"] and not supporting:
        claim_status = "not_enough_information"
        risk_flags.add("claim_mismatch")
    elif supporting and not contradicting:
        claim_status = "supported"
    elif contradicting and not supporting:
        claim_status = "contradicted"
        risk_flags.add("claim_mismatch")
    elif supporting and contradicting:
        # Mixed signal across multiple images/parts -> flag for manual review,
        # but evidence exists, so lean supported (partial evidence beats none).
        claim_status = "supported"
        risk_flags.add("manual_review_required")
    else:
        claim_status = "not_enough_information"

    # --- user history: risk flag ONLY, never overrides claim_status above ---
    if _history_is_risky(history_row):
        risk_flags.add("user_history_risk")
        risk_flags.add("manual_review_required")

    if claim_status in ("contradicted", "not_enough_information"):
        risk_flags.add("manual_review_required")

    # --- issue_type / object_part: prefer image-grounded observation over the claim text ---
    chosen_finding = None
    for f in image_findings:
        if f.get("image_id") in supporting:
            chosen_finding = f
            break
    if chosen_finding is None and contradicting:
        for f in image_findings:
            if f.get("image_id") in contradicting:
                chosen_finding = f
                break

    if chosen_finding:
        issue_type = chosen_finding.get("visible_issue", "unknown")
        object_part = chosen_finding.get("part_visible", claim_summary.get("claimed_part", "unknown"))
    else:
        issue_type = "unknown" if claim_status != "supported" else "unknown"
        object_part = claim_summary.get("claimed_part", "unknown")

    valid_image = evidence["usable_finding_count"] > 0 and not evidence["all_images_missing_or_unreadable"]
    if "non_original_image" in risk_flags:
        valid_image = False

    if not risk_flags:
        risk_flags.add("none")

    return {
        "evidence_standard_met": evidence_standard_met,
        "evidence_standard_met_reason": reason,
        "risk_flags": sorted(risk_flags),
        "issue_type": issue_type,
        "object_part": object_part,
        "claim_status": claim_status,
        "supporting_image_ids": supporting if supporting else (contradicting if claim_status == "contradicted" else []),
        "valid_image": valid_image,
    }
