# Proposal

## Why

The feature matrix is built by one large `dialog_features` function, while `classifier.py` and `predict.py` duplicate the candidate and stage-2 assembly loops and hardcode feature widths and order in several places. That duplication makes every feature experiment risky and prevents listwise features, which depend on supervised score columns computed later, from fitting the current single-pass design. Refactoring the feature pipeline into an explicit staged contract makes future hypotheses testable one block at a time without changing current outputs.

## What Changes

- Add a root-level `features.py` module that owns feature vocabularies, numeric normalization, vertical priors, named text views, fitted feature providers, the block registry, and staged feature assembly. It imports only pandas, numpy, scikit-learn, the standard library, and `candidate_recall`.
- Introduce a staged block contract: label-free candidate and dialog blocks, train-fitted providers with OOF and full-fit lifecycles, external encoder score alignment, and derived listwise blocks that consume named Stage 3 columns.
- Replace the duplicated candidate, context, stage-2, and encoder-join loops with one shared `prepare_dialogs` and assembly path used by training, validation, and prediction.
- Derive feature names, expected widths, and classic-mode membership from the block registry instead of repeating literals across `classifier.py`, `predict.py`, and selfchecks.
- Move external encoder score location alignment and missing-row validation into `features.py`; keep score-table loading and encoder flags in `classifier.py`, and live scoring in `predict.py`.
- **BREAKING**: bump the prediction bundle schema to `price-prediction-bundle-v2`, recording the active block manifest and block-keyed provider state. Older `price-prediction-bundle-v1` bundles are rejected with an explicit rebuild message.
- Resolve classic mode through the same registry with the encoder provider unavailable, so encoder-dependent blocks are excluded by dependency resolution and the current 33-column classic matrix is preserved.
- Split feature-owned selfchecks into `features.py`, while `classifier.py` keeps CLI, fold, metric, reconciliation, MLflow, and bundle checks and `predict.py` keeps manifest, CSV, and shared-builder parity checks.
- Preserve behavior exactly: no new feature blocks, no model, threshold, selection, candidate, or decoder change. The shipped configuration must still produce the 34 ordered columns, threshold `0.260626`, OOF official macro-F1 `0.8236`, and identical prediction output.
- Leave new feature hypotheses from the error-taxonomy exploration for separate changes after the pure refactor reproduction passes.

## Capabilities

### New Capabilities

None. This is a pure refactor with no spec-level behavior change.

### Modified Capabilities

None.

## Impact

- New file: `features.py`.
- Modified code: `classifier.py`, `predict.py`, and their selfcheck fixtures and imports.
- Unchanged: `candidate_recall.py`, `bert_span_scorer.py`, `data/`, model math, feature values, threshold protocol, answer selection, and official metric.
- Artifact bundle contract moves to schema v2; `artifacts/` is regenerated with `classifier.py --train-only --save-artifacts`, and no new dependency is introduced.
- Documentation and a future spec/change note record that feature logic now lives in a root-level module rather than the single classifier file convention.
