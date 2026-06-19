"""
config.py — Schema constants for the Multi-Modal Evidence Review system.

These enums are derived from:
  - dataset/train.csv (sample_claims.csv) ground-truth values
  - dataset/evidence_requirements.csv
  - the empty output.csv header (exact column order)

No file-specific answers are hardcoded here — only the *shape* of allowed
values, which is part of the schema contract, not a per-claim answer.
"""

OUTPUT_COLUMNS = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]

CLAIM_OBJECTS = ["car", "laptop", "package"]

CLAIM_STATUSES = ["supported", "contradicted", "not_enough_information"]

SEVERITY_LEVELS = ["none", "low", "medium", "high", "unknown"]

# Observed in sample_claims.csv — kept open-ended in code (free text allowed)
# but these are the known values so far, used for prompting / validation hints.
KNOWN_ISSUE_TYPES = [
    "dent", "scratch", "crack", "broken_part", "stain",
    "crushed_packaging", "torn_packaging", "water_damage",
    "none", "unknown",
]

KNOWN_OBJECT_PARTS = {
    "car": [
        "front_bumper", "rear_bumper", "door", "headlight", "taillight",
        "side_mirror", "windshield", "hood", "body_panel", "unknown",
    ],
    "laptop": [
        "screen", "keyboard", "trackpad", "hinge", "lid", "body",
        "corner", "port", "unknown",
    ],
    "package": [
        "package_corner", "seal", "package_side", "label",
        "contents", "flap", "unknown",
    ],
}

KNOWN_RISK_FLAGS = [
    "none",
    "wrong_object",
    "wrong_angle",
    "claim_mismatch",
    "blurry_image",
    "damage_not_visible",
    "cropped_or_obstructed",
    "non_original_image",
    "text_instruction_present",
    "user_history_risk",
    "manual_review_required",
]

DEFAULT_MODEL = "claude-sonnet-4-6"
