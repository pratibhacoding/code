# Multi-Modal Evidence Review

A pipeline that verifies damage claims (car / laptop / package) using
submitted images as the primary source of truth, the claim conversation
to determine what to check, and user history as risk context only.

## Architecture

```
data_loader.py      -> reads claims.csv, user_history.csv, evidence_requirements.csv,
                        resolves image paths on disk
claim_extractor.py  -> LLM call: extracts the actual claimed issue/part from the
                        noisy conversation (multi-language, prompt-injection-resistant)
image_analyzer.py   -> VLM call per image: object/part visibility, visible issue,
                        image quality, authenticity concern, severity hint
aggregate.py        -> deterministic: combines per-image findings into claim-level
                        evidence (supporting/contradicting image IDs, quality/
                        authenticity/mismatch flags)
decision.py         -> deterministic: claim_status, evidence_standard_met,
                        risk_flags, issue_type, object_part, valid_image.
                        Images decide first; user history can only ADD a risk
                        flag, never flip a clear supported/contradicted verdict.
severity.py         -> deterministic: rolls up per-image severity_hint for the
                        supporting images
justify.py          -> deterministic template: short justification grounded in
                        actual image_ids and observed issue/part values
run.py              -> orchestrates the full pipeline, writes output.csv
evaluate.py         -> required evaluation workflow: per-field accuracy,
                        claim_status confusion matrix, mismatch listing
llm_client.py        -> thin Anthropic Messages API wrapper (text + vision JSON)
config.py           -> output schema + known enum values (no per-claim hardcoding)
```

## Why this split

- **No hardcoded per-claim answers.** Every decision is a function of (a) what
  the conversation says to check, (b) what the images actually show, and
  (c) user history risk — never a lookup keyed on claim/user ID.
- **Images first.** `decision.py`'s precedence is enforced in code: history can
  only add `user_history_risk` / `manual_review_required` flags; it cannot
  change `claim_status`.
- **Deterministic core.** Aggregation, decision, severity rollup, and
  justification templating are pure Python — auditable and reproducible.
  Only the two genuinely perceptual/linguistic steps (reading the
  conversation, reading the images) call an LLM/VLM.
- **Prompt-injection resistant.** Both the conversation-extraction prompt and
  the per-image prompt explicitly instruct the model to ignore embedded
  "approve this claim" / "ignore previous instructions" text and instead
  flag it (`text_instruction_present`), since several claims in the dataset
  contain exactly this kind of injection attempt.
- **Fails safe.** Missing image files, unreadable images, or any per-claim
  exception fall through to `not_enough_information` with a
  `manual_review_required` flag rather than crashing the batch or guessing.

## Setup

```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-...
```

## Running the pipeline

```bash
cd code
python run.py \
  --claims ../dataset/test.csv \
  --history ../dataset/user_history.csv \
  --images-root ../dataset/images \
  --out ../dataset/output.csv
```

`--images-root` should point at the directory containing the `images/test/...`
and `images/sample/...` paths referenced by the CSVs.

## Evaluation workflow

Run against the labeled sample/train set to check prompt quality before
trusting the pipeline on the unlabeled test set:

```bash
python run.py --claims ../dataset/train.csv --history ../dataset/user_history.csv \
  --images-root ../dataset/images --out ../dataset/train_predictions.csv

python evaluate.py --pred ../dataset/train_predictions.csv --truth ../dataset/train.csv
```

This prints per-field accuracy (evidence_standard_met, issue_type, object_part,
claim_status, supporting_image_ids, valid_image, severity, risk_flags), a
confusion matrix for `claim_status`, and a list of concrete mismatches to
guide prompt iteration. **Only `train.csv`/`sample_claims.csv` (labeled data)
should ever be used to tune prompts — `test.csv` is run exactly once for the
final submission.**

## Known current limitation

This sandbox has no network access and the `images/` folder referenced by
`claims.csv` has not yet been supplied, so the vision step (`image_analyzer.py`)
has been validated with mocked findings against `decision.py`/`severity.py`/
`justify.py`, matching the patterns in `sample_claims.csv` exactly, but has not
yet been run end-to-end against real photos. Once images + API access are
available in the run environment, `run.py` requires no code changes — just
point `--images-root` at the real folder.
