"""
evaluate.py — Required evaluation workflow.

Compares a predictions CSV (output of run.py) against a labeled CSV
(e.g. dataset/train.csv / sample_claims.csv, which includes expected_*
ground truth columns) and reports per-field accuracy, a confusion matrix
for claim_status, and a list of mismatches for debugging/prompt iteration.

Usage:
    python evaluate.py --pred ../dataset/train_predictions.csv --truth ../dataset/train.csv
"""

import argparse
import csv
from collections import Counter, defaultdict


FIELDS_TO_SCORE = [
    "evidence_standard_met",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "supporting_image_ids",
    "valid_image",
    "severity",
]


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def normalize(value: str) -> str:
    if value is None:
        return ""
    parts = [p.strip().lower() for p in value.split(";") if p.strip()]
    return ";".join(sorted(parts)) if ";" in value else value.strip().lower()


def evaluate(pred_rows, truth_rows):
    truth_by_id = {}
    for row in truth_rows:
        key = (row["user_id"], row["image_paths"])
        truth_by_id[key] = row

    field_correct = Counter()
    field_total = Counter()
    confusion = defaultdict(Counter)
    mismatches = []

    for pred in pred_rows:
        key = (pred["user_id"], pred["image_paths"])
        truth = truth_by_id.get(key)
        if truth is None:
            continue

        for field in FIELDS_TO_SCORE:
            if field not in truth or truth[field] in (None, ""):
                continue
            field_total[field] += 1
            p_val = normalize(pred.get(field, ""))
            t_val = normalize(truth.get(field, ""))
            if p_val == t_val:
                field_correct[field] += 1
            else:
                mismatches.append(
                    {
                        "user_id": pred["user_id"],
                        "field": field,
                        "predicted": pred.get(field, ""),
                        "expected": truth.get(field, ""),
                    }
                )

            if field == "claim_status":
                confusion[t_val][p_val] += 1

    print("=== Per-field accuracy ===")
    for field in FIELDS_TO_SCORE:
        total = field_total[field]
        correct = field_correct[field]
        acc = (correct / total * 100) if total else float("nan")
        print(f"{field:30s} {correct:3d}/{total:3d}  ({acc:5.1f}%)" if total else f"{field:30s} no labeled data")

    print("\n=== claim_status confusion matrix (rows=expected, cols=predicted) ===")
    labels = sorted(set(confusion.keys()) | {k for row in confusion.values() for k in row})
    header = "expected\\predicted".ljust(28) + "".join(l.ljust(20) for l in labels)
    print(header)
    for t in labels:
        line = t.ljust(28)
        for p in labels:
            line += str(confusion[t].get(p, 0)).ljust(20)
        print(line)

    print(f"\n=== Mismatches ({len(mismatches)}) ===")
    for m in mismatches[:50]:
        print(f"[{m['user_id']}] {m['field']}: predicted={m['predicted']!r} expected={m['expected']!r}")
    if len(mismatches) > 50:
        print(f"... and {len(mismatches) - 50} more")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    parser.add_argument("--truth", required=True)
    args = parser.parse_args()

    pred_rows = load_csv(args.pred)
    truth_rows = load_csv(args.truth)
    evaluate(pred_rows, truth_rows)


if __name__ == "__main__":
    main()
