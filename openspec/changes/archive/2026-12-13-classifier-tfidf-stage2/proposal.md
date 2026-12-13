# Proposal

## Why

The classic stack reached val macro-F1 **0.764** (baseline 0.383; public non-BERT reference 0.817). An error autopsy over the 770 validation misses shows the gap is concentrated in two places that hand-crafted keyword features cannot close:

- **605 errors are NONE dialogs wrongly given a price** — a 56% false-positive rate over the 1084 NONE dialogs that have candidates. The scorer has no signal for "is this dialog about a price at all", so trap numbers in non-price dialogs clear the threshold.
- **135 errors are wrong-span picks**, of which 81 are different-value mis-rankings that need local lexical context to separate a real offer from a near-miss number.

`design.md` explicitly deferred a TF-IDF context model and a stage-2 dialog-relative block as the next increment, pending the val delta. The delta now justifies it.

## What Changes

- Add a **TF-IDF context scorer**: `TfidfVectorizer` + `LogisticRegression` over each candidate's local message context, contributing one out-of-fold-safe `context_score` feature to the existing GBM.
- Add a **stage-2 dialog price prior**: a dialog-level `TfidfVectorizer` + `LogisticRegression` model predicting `P(target != NONE)`, broadcast to every candidate as an out-of-fold-safe feature. This is the direct lever on the 605 false-price errors.
- Both helpers are fitted on train labels only and produced out-of-fold via the same `GroupKFold(chat_id)` folds, so no validation or same-dialog information leaks into the GBM features.
- **Unchanged:** per-candidate scoring semantics, dialog-level answer selection, the single global threshold protocol, the evaluation report, and the no-new-dependencies constraint (`TfidfVectorizer`/`LogisticRegression` are scikit-learn). No breaking changes.

## Capabilities

### New Capabilities

(none)

### Modified Capabilities

- `candidate-classification`: adds two requirements — context-aware candidate scoring and a stage-2 dialog price prior. All existing requirements (position-aware export, per-candidate scoring, answer selection, threshold protocol, evaluation report, no new dependencies) are preserved verbatim.

## Impact

- `classifier.py`: feature assembly gains two columns; two helper models are added and wired in an out-of-fold-safe way.
- `candidate_recall.py`: untouched (candidate export already provides message index + offsets).
- No new dependencies (scikit-learn `TfidfVectorizer`, `LogisticRegression` only); CPU only; `data/` remains read-only.
- Validation is still evaluated exactly once with a frozen global threshold.