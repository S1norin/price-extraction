# Proposal

## Why

The current 34-column classifier is reproducible at threshold `0.260626`, OOF official macro-F1 `0.8236`, and val `0.8169`, but the low-cost feature-column path has reached diminishing returns: ownership features scored `-0.0015` at the fixed threshold, listwise NONE reranking failed, and the remaining OOF errors are concentrated in Services (`168` false prices and `120` missed priced dialogs), wrong price values, and `71` same-value surface mismatches. We should test the remaining structural directions as one controlled experiment portfolio, keep only the arms that clear a common fixed-threshold gate, and stop at the baseline if none do rather than copy an external solution.

## What Changes

- Build a train-only experiment scaffold that caches the dialog/candidate split and evaluates every arm against the same baseline, folds, fixed threshold `0.260626`, official macro-F1, per-vertical F1s, paired bootstrap, and fold seeds `20261213`, `20261214`, `20261215`, without touching validation.
- **Track A: surface-preserving candidates and style reconciliation.** Preserve and select exact trailing punctuation, currency suffixes, multiword units, and related surface variants such as `5 т.`, `300тыс.`, `7000₽`, and `40 тыс рублей`; keep the existing candidate spans and recall floors intact.
- **Track B: vertical-aware scoring.** Test explicit vertical identity features and macro-balanced sample weighting in the existing single-threshold model so Services precision and recall can improve without per-vertical thresholds.
- **Track C: LightGBM binary and ensemble models.** Test LightGBM binary scoring on the baseline feature contract, seed averaging, and a calibrated sklearn-plus-LightGBM ensemble; adopt LightGBM only if the fixed-threshold gate clears.
- **Track D: improved dialog and context text providers.** Test stronger label-free text features behind the existing `context_score` and `dialog_prior` columns, including character n-grams and better regularization, keeping the column count and single-threshold rule unchanged.
- **Track E: encoder upgrade.** Measure the existing ModernBERT OOF train score table for the span scorer; if it does not clear the gate, test a dialog-level priced-versus-NONE auxiliary training objective for the encoder and regenerate only new OOF tables, leaving existing score tables untouched.
- Record every arm's fixed-threshold macro, per-vertical F1, noise/control comparison where applicable, bootstrap direction, and fold-seed stability in `measurements.md`. Combine only the gates that pass and re-run the same gate on the combination; if none passes, revert the experiment code and keep the 34-column baseline and `artifacts/tiny2-34`.
- **BREAKING (local artifact format, conditional)** If an accepted combination changes the feature or model contract, add the new prediction bundle schema or accepted runtime path and rebuild into a new artifact directory while keeping `artifacts/tiny2-34` for rollback.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `candidate-classification`: add surface-preserving candidate variants, vertical-aware/scored variants, model-family/ensemble experiment support with conditional dependency rules, improved text-provider variants, and the shared OOF gate and conditional adoption contract.
- `price-prediction`: update the bundle manifest, live encoder scoring, and batch prediction contract for whichever accepted experiment combination changes the feature or model runtime, while rejecting mismatched bundles.
- `transformer-span-scorer`: add the accepted encoder evaluation and optional dialog-level auxiliary objective path, and keep the existing OOF score-table and no-validation-target boundaries.

## Impact

- `candidate_recall.py`: surface-preserving boundary/currency/trailing-punctuation candidates and recall fixtures.
- `features.py`: vertical identity features, text-provider experiment variants, and feature-contract validation.
- `classifier.py`: experiment runner, fixed-threshold gate, fold-seed/bootstrap reporting, vertical weighting, LightGBM binary/ensemble path, and conditional bundle persistence.
- `bert_span_scorer.py`: ModernBERT OOF measurement and the optional dialog-level auxiliary encoder objective; new score tables are written to new paths, never overwriting existing tables.
- `predict.py`: accepted bundle schema/model-family validation and inference support.
- `HANDOFF.md`, this change's `measurements.md`, and conditional new artifact output directory; no changes to `data/`, existing score tables, encoder checkpoint, validation protocol, or answer format.

## Non-Goals

- No validation evaluation; validation remains spent at `0.8169` unless a separate protocol decision budgets a final run.
- No copying or importing an external reference solution, no target leakage, and no per-vertical thresholds.
- No changes to the official exact-string metric or to the single global threshold protocol.
