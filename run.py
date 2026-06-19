"""
run.py — Pipeline orchestration. Reads a claims CSV + user history +
local images, runs every claim through extraction -> image analysis ->
aggregation -> decision -> severity -> justification, and writes
output.csv in the exact required schema.

Usage:
    python run.py --claims ../dataset/test.csv \\
                   --history ../dataset/user_history.csv \\
                   --images-root ../dataset/images \\
                   --out ../dataset/output.csv
"""

import argparse
import csv
import os
import sys
import traceback

from config import OUTPUT_COLUMNS
from data_loader import load_claims, load_user_history, resolve_image_path
from claim_extractor import extract_claim
from image_analyzer import analyze_images
from aggregate import aggregate_evidence
from decision import decide_claim
from severity import estimate_severity
from justify import build_justification


def process_claim(claim, history, images_root):
    image_ids = [f"img_{i+1}" for i in range(len(claim.image_paths))]
    resolved_paths = [resolve_image_path(p, images_root) for p in claim.image_paths]

    claim_summary = extract_claim(claim.user_claim, claim.claim_object)

    image_findings = analyze_images(
        resolved_paths,
        image_ids,
        claim.claim_object,
        claim_summary["claimed_issue"],
        claim_summary["claimed_part"],
    )

    evidence = aggregate_evidence(
        image_findings, claim_summary["claimed_issue"], claim_summary["claimed_part"]
    )

    history_row = history.get(claim.user_id, {})
    decision = decide_claim(evidence, claim_summary, history_row, image_findings)

    severity = estimate_severity(
        decision["claim_status"], image_findings, decision["supporting_image_ids"]
    )

    justification = build_justification(
        decision["claim_status"],
        decision["issue_type"],
        decision["object_part"],
        decision["supporting_image_ids"],
        decision["risk_flags"],
    )

    supporting_ids_str = ";".join(decision["supporting_image_ids"]) if decision["supporting_image_ids"] else "none"
    risk_flags_str = ";".join(decision["risk_flags"])

    return {
        "user_id": claim.user_id,
        "image_paths": ";".join(claim.image_paths),
        "user_claim": claim.user_claim,
        "claim_object": claim.claim_object,
        "evidence_standard_met": str(decision["evidence_standard_met"]).lower(),
        "evidence_standard_met_reason": decision["evidence_standard_met_reason"],
        "risk_flags": risk_flags_str,
        "issue_type": decision["issue_type"],
        "object_part": decision["object_part"],
        "claim_status": decision["claim_status"],
        "claim_status_justification": justification,
        "supporting_image_ids": supporting_ids_str,
        "valid_image": str(decision["valid_image"]).lower(),
        "severity": severity,
    }


def fallback_row(claim, error_msg):
    """If anything throws (e.g. missing API key, no images yet), still emit a
    valid schema row marked as insufficient evidence rather than crashing the
    whole batch — keeps run.py robust for partial datasets / dry runs."""
    return {
        "user_id": claim.user_id,
        "image_paths": ";".join(claim.image_paths),
        "user_claim": claim.user_claim,
        "claim_object": claim.claim_object,
        "evidence_standard_met": "false",
        "evidence_standard_met_reason": f"Processing error: {error_msg}",
        "risk_flags": "manual_review_required",
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": "This claim could not be automatically evaluated due to a processing error.",
        "supporting_image_ids": "none",
        "valid_image": "false",
        "severity": "unknown",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--claims", required=True)
    parser.add_argument("--history", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    claims = load_claims(args.claims)
    history = load_user_history(args.history)

    rows = []
    for claim in claims:
        try:
            rows.append(process_claim(claim, history, args.images_root))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] failed on user_id={claim.user_id}: {e}", file=sys.stderr)
            traceback.print_exc()
            rows.append(fallback_row(claim, str(e)))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
