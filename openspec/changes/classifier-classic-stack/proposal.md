# Proposal

## Why

Candidate generation is complete and its recall is measured (train 0.972, val 0.964); that recall is the ceiling of the candidate → classifier → threshold architecture. What is missing is the discrimination step: which generated candidates are the buyer's acceptable price, and which dialogs contain no acceptable price at all. EDA showed why a rules-based pick cannot do this: 41.7% of NONE dialogs contain buyer digits, and the regex "max normalized price" baseline collapses to macro-F1 0.383 overall and 0.085 on Services, where quantity traps and third-party price retellings dominate. A trained per-candidate scorer is the piece between candidate recall and the final answer.

## What Changes

- Add `classifier.py` at the repo root implementing the full classic-stack loop:
  - position-aware candidate records (message index + span offsets) sourced from `candidate_recall.py`;
  - feature engineering derived from this project's own EDA error taxonomy (offer/quantity/exclusion/interrogative frames, numeric semantics with unit multipliers and a phone guard, vertical price prior, seller-echo and seller-reaction features, within-dialog value rank and scale context);
  - a per-candidate scorer trained with `sklearn HistGradientBoostingClassifier` (LightGBM is not installed and no new dependencies may be added); label = candidate span equals the dialog target verbatim;
  - one global NONE threshold tuned on out-of-fold scores (GroupKFold by dialog on train);
  - a report of val macro-F1 plus per-vertical F1, evaluated once under the fixed protocol.
- Extend `candidate_recall.py` with a position-aware candidate export function. The existing string API and the measured recall numbers are unchanged (additive extension).
- Explicitly out of scope for this change: TF-IDF context models, stage-2 dialog-relative features, and any BERT scorer. Those are later increments; the feature-record interface is designed so a model score column (e.g. a BERT scorer trained on Colab) can be added without restructuring.

## Capabilities

### New Capabilities
- `candidate-classification`: score verbatim price candidates as "is this the buyer's acceptable price", aggregate scores to one answer per dialog (a candidate span or NONE), and measure the result as per-vertical and macro F1 on the validation split.

### Modified Capabilities

None. The `candidate-generation` capability's behavior (candidate enumeration and recall measurement) is unchanged; the position-aware export is additive and serves the new capability.

## Impact

- New file `classifier.py` at the repo root (single-file convention); `candidate_recall.py` gains one additive function.
- Reads `data/train.csv` and `data/val.csv`; labels are used for fitting and threshold tuning only. `data/test.csv` is not touched in this change.
- No new dependencies (pandas, numpy, scikit-learn are installed); CPU-only, expected runtime of minutes.
- The validation split is evaluated once with the fixed protocol, keeping it comparable across later increments (regex baseline 0.383; public reference without BERT 0.817).