"""
justify.py — Step 7: produce a short justification grounded in the actual
image findings (not the customer's wording, and not invented detail).

Templated, not a free-form LLM call, so justifications always cite real
image_ids and real observed issue/part values that came out of decision.py.
"""

from typing import List


def build_justification(
    claim_status: str,
    issue_type: str,
    object_part: str,
    supporting_image_ids: List[str],
    risk_flags: List[str],
) -> str:
    img_ref = ", ".join(supporting_image_ids) if supporting_image_ids else "the submitted images"

    if claim_status == "supported":
        sentence = f"{img_ref} show{'s' if len(supporting_image_ids) == 1 else ''} visible {issue_type} on the {object_part}, consistent with the claim."
    elif claim_status == "contradicted":
        sentence = f"{img_ref} do not show damage consistent with the claim; the visible condition of the {object_part} does not match what was reported."
    else:
        sentence = f"The submitted images do not provide enough clear evidence of the {object_part} to confirm or deny the claim."

    extra = []
    if "user_history_risk" in risk_flags:
        extra.append("user history also indicates elevated risk for this claimant.")
    if "wrong_object" in risk_flags:
        extra.append("the images may not consistently show the same object.")
    if "text_instruction_present" in risk_flags:
        extra.append("any embedded instruction-like text in the conversation or image was disregarded.")

    if extra:
        sentence += " " + " ".join(s[0].upper() + s[1:] for s in extra)

    return sentence
