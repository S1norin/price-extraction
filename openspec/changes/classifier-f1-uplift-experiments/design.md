# Design

## Context

See `proposal.md - Why`. The shipped classifier is the committed 34-column sklearn stack (31 hand-crafted label-free columns, `context_score`, `dialog_prior`, and the tiny2 `encoder_score`), threshold `0.260626`, OOF official macro-F1 `0.8236`, and spent val `0.8169`. Feature-column experiments (`classifier-ownership-features`) and a listwise NONE reranker (`classifier-dialog-none-reranker`) failed their fixed-threshold gates and were rolled back.

A read-only OOF error audit on the current baseline found:

- `567` false-price answers on NONE dialogs (`Goods 133`, `Transport 146`, `Realty 120`, `Services 168`).
- `381` wrong-value answers on priced dialogs (`78/170/90/43`).
- `71` same-normalized-value wrong-surface answers (`20/29/16/6`), often trailing punctuation or currency.
- `406` priced targets answered NONE (`91/93/102/120`); Services has only `560` priced dialogs against `3,796` NONE dialogs.

`candidate_recall.py` already has digit-run, tail, and composite candidate families, but style preference in `classifier.py` only counts a limited set of surface patterns and keeps the higher score when two candidates both carry counted styles. `lightgbm 4.7.0` is installed but currently unused. `transformer-span-scorer` supports both `tiny2` and `modernbert`, while the ModernBERT OOF table and any dialog-level auxiliary encoder objective remain unmeasured. Validation remains spent and must not be evaluated by this change.

## Goals / Non-Goals

**Goals:**

- Implement all remaining experiment tracks behind an explicit train-only scaffold:
  - Track A: surface-preserving candidate and reconciliation variants.
  - Track B: vertical-aware scoring variants.
  - Track C: LightGBM binary, seed-averaged, and ensemble model variants.
  - Track D: stronger dialog and context text-provider variants.
  - Track E: ModernBERT OOF score-table measurement and an optional dialog-level auxiliary encoder objective.
- Evaluate every arm with the same fixed-threshold gate, record every result in `measurements.md`, combine only passing arms, and re-gate the combination.
- Keep the baseline 34-column classifier, its threshold, and `artifacts/tiny2-34` reproducible and untouched unless an arm clears the gate.

**Non-Goals:**

- No validation evaluation, no threshold tuning outside OOF train, and no per-vertical thresholds.
- No copying or importing an external reference solution, no target leakage, and no changes to `data/` or existing score tables.
- No encoder retraining unless the shared gate selects the encoder arm; no new GPU service or local daemon.
- No new answer output format or change to the exact-string metric.

## Decisions

### 1. Shared train-only scaffold and gate

Add a root-level experiment runner (not imported by the shipped classifier) that loads only `data/train.csv` and `scores/tiny2_oof_train.csv`, builds the dialog/candidate batch once, and reuses the existing `features.py` registry, folds, official metric, `threshold_search`, `pick_answers`, and style-preference helpers. Each arm records:

- fixed-threshold official macro-F1 and per-vertical F1s at `0.260626`;
- own selected threshold and official macro as a secondary diagnostic;
- paired bootstrap over dialogs (10,000 resamples, seed `20261215`);
- dialog/fold seed reassignment for `20261213`, `20261214`, `20261215` (dialog-level `StratifiedGroupKFold(shuffle=True)` with re-derived OOF features where the arm changes fitted features);
- noise control for capacity-adding arms (three Gaussian noise columns or noise labels through the same mechanism).

An arm passes only with at least `+0.005` macro at fixed threshold `0.260626`, no vertical drop over `0.003`, a positive bootstrap direction, and positive fold-seed direction. Arms are evaluated independently. All passing arms are combined and the combination must re-pass the same gate; otherwise the single best passing arm is kept; if none pass, all experiment code is reverted and the baseline is retained.

Alternative considered: tune thresholds per arm. The fixed threshold prevents threshold movement from masquerading as a feature or model gain, as happened in both recent failed changes.

### 2. Track A: surface-preserving candidates and reconciliation

Extend `candidate_recall.py` so boundary candidates include exact forms currently lost or split: trailing punctuation after units or currency (`5 т.`, `300тыс.`, `7000 руб.`), attached currency symbols (`7000₽`), and multiword unit phrases (`40 тыс рублей`). Existing candidate spans and both APIs stay present. Extend `classifier.py` surface-style patterns to count trailing unit/currency punctuation, attached currency symbols, and multiword units from train targets only.

Because both the dotted and undotted variant can carry counted styles, update the reconciliation rule for same-normalized-value candidates above the threshold: choose the candidate with the higher train-mined surface-style compatibility (with ties keeping the higher score), without changing the single global threshold, numeric normalization, or verbatim output. This is a deliberate modification of the "two counted styles" branch and must be recorded in the delta spec. Measure recall floors and the `71` same-value surface errors before and after; no new threshold.

Alternative considered: keep the current two-counted-style branch and add only new patterns. The `7000₽`/`7000` and `5 т.`/`5 т` cases both carry counted patterns, so that would not resolve the diagnostic tail.

### 3. Track B: vertical-aware scoring

Experiment with two label-free/label-honest vertical mechanisms in the existing single-threshold GBM:

- **B1 vertical identity features:** four deterministic one-hot columns from the dialog vertical (`Goods`, `Transport`, `Realty`, `Services`) added through the existing block registry; they are available at train, validation, and test and read no target.
- **B2 macro-balanced sample weights:** per-fold sample weights computed only from the training fold's vertical/label distribution so verticals contribute more evenly to the macro objective. Held-out folds and prediction use no new threshold.

Measure B1, B2, and their combination independently. No per-vertical threshold is introduced; the single global threshold and answer selection remain unchanged. If a mechanism passes, the accepted variant's feature contract or weight recipe is recorded for bundle persistence.

Alternative considered: train four separate vertical models. That creates score-scale calibration risk and complicates the single-threshold contract; one model with vertical features or weights is the lower-risk first test.

### 4. Track C: LightGBM binary and ensemble models

Use installed LightGBM `4.7.0` behind an explicit experiment variant:

- **C1 LightGBM binary:** `LGBMClassifier(n_estimators=300, learning_rate=0.06, random_state=42)` on the baseline 34-column matrix, same folds and fixed threshold.
- **C2 seed-averaged LightGBM:** average binary probabilities from pre-registered seeds `42`, `20261213`, `20261214` without changing feature order.
- **C3 calibrated ensemble:** simple fixed average of baseline sklearn `HistGradientBoostingClassifier` probabilities and C1/C2 probabilities; evaluate both fixed `0.260626` and own selected threshold as secondary. Keep the averaging weights fixed before measurement to avoid OOF tuning.

All scores stay in `[0, 1]` and use the same single threshold. If C passes, update the classifier dependency rule to allow LightGBM on the accepted default path, keep the classic fallback sklearn-only, and add model-family metadata to the prediction bundle; if none passes, remove LightGBM from the experiment path and keep the current no-LightGBM contract.

Alternative considered: using a listwise ranker again. The prior listwise experiment failed Services severely; binary LightGBM already came within `0.0003` of the gate, so binary and ensemble variants are the more direct follow-up.

### 5. Track D: stronger text providers

Add experiment variants for the existing `context_score` and `dialog_prior` providers, keeping each as exactly one feature column and keeping the 34-column contract:

- word + character n-gram TF-IDF feature union for candidate context;
- tuned regularization/feature limits on the dialog prior;
- horizontal, character-only, and combined provider variants.

Each variant fits out of fold with dialog-grouped folds, has the same provider-state validation and persistence behavior, and never reads validation targets. Measure provider variants individually and combined under the shared gate; a pure-noise comparison uses the same provider capacity budget where useful. Accepted provider state must serialize through `classifier.joblib` and `predict.py` without changing feature names.

Alternative considered: add new provider columns. Replacing the existing two provider columns avoids paying another column-variance tax measured by earlier feature changes.

### 6. Track E: ModernBERT and dialog-level auxiliary encoder objective

**E1 ModernBERT OOF measurement:** run the existing `bert_span_scorer.py --oof modernbert --out scores/modernbert_oof_train.csv` path on the available GPU workflow (Colab per project guidance when local GPU is occupied) with the same dialog-grouped folds as the classifier. Verify the fold map, row count, location keys, and score range; do not overwrite `scores/tiny2_oof_train.csv` or `scores/tiny2_val.csv`. Evaluate the classifier with `--bert-scores scores/modernbert_oof_train.csv` at fixed threshold `0.260626` and record macro, per-vertical, bootstrap, and seeds.

**E2 dialog-level auxiliary objective:** add an experimental training flag to `bert_span_scorer.py` that computes a dialog-level priced-versus-NONE label from train targets only and adds a fixed-weight (`lambda=0.3`) binary head loss on the dialog representation from the same single encoding pass, alongside the existing candidate binary cross-entropy. Keep the candidate span score extraction, table schema, location keys, fold map, and score range unchanged. Emit new OOF tables named for the variant (`scores/tiny2_dialogaux_oof_train.csv`, and ModernBERT equivalent if E1 is used), never overwriting existing tables. Evaluate through the same classifier fixed-threshold gate. No new validation run; the existing encoder checkpoint remains untouched unless an encoder variant is accepted.

Alternative considered: use a stronger encoder first without touching the scorer architecture. ModernBERT is already implemented and has a longer ceiling; the auxiliary objective is the structural follow-up if the plain encoder does not clear the gate.

### 7. Conditional adoption, bundle contract, and rollback

If no arm passes, record the measured negatives in `measurements.md`, revert the experiment scaffold and all arm code, restore the no-LightGBM runtime assertion, and verify the baseline reproduces 34 columns, threshold `0.260626`, OOF `0.8236`, `artifacts/tiny2-34` untouched, and prediction byte-identical to `answer.csv`.

If one or more arms pass, keep only the accepted arm(s) in the default path and re-run the gate on the combination. Persist the accepted runtime metadata (feature names, vertical/text flags, model family or ensemble members, encoder identity, frozen threshold) in the prediction bundle; if the contract changes from the shipped 34-column v2 bundle, introduce the next bundle schema version and reject mismatched legacy bundles with a rebuild message, rebuilding into a new artifact directory while retaining `artifacts/tiny2-34` for rollback. Update `HANDOFF.md` and the change measurements note, and verify protected paths (`candidate_recall.py` except accepted Track A surface changes, `bert_span_scorer.py` except accepted encoder changes, `data/`, existing score tables, encoder checkpoint) remain unchanged otherwise.

## Risks / Trade-offs

- [Multiple OOF arms overfit the evaluation set] -> Require pre-registered fixed-threshold gates, bootstrap, fold seeds, noise controls, and one combination re-gate; keep validation untouched until a separate budget decision.
- [Surface variant expansion changes recall or candidate ordering] -> Keep all existing spans and APIs, check recall floors, add exact fixtures, and gate exact-match macro at fixed threshold.
- [Vertical weights distort probability calibration across verticals] -> Keep one global threshold, compute weights fold-locally, report per-vertical F1, and reject any vertical drop over `0.003`.
- [LightGBM or ensemble scores need calibration] -> Keep all scores in `[0, 1]`, use fixed averaging weights and pre-registered seeds, and measure both fixed and selected thresholds.
- [Provider experiment changes feature serialization] -> Keep the same two feature names and one-column contract, validate provider state round-trip, and gate before replacing providers.
- [Encoder GPU cost or unavailable hardware] -> Use the existing guarded GPU/Colab path, write new tables only, record the blocked/negative result honestly if a run cannot complete, and never use validation to choose.
- [Accepted combination breaks prediction compatibility] -> Persist full runtime metadata in the bundle, reject mismatched legacy bundles with a rebuild message, keep `artifacts/tiny2-34` for rollback, and run prediction selfchecks against the rebuilt bundle.

## Migration Plan

1. Implement the shared experiment scaffold and baseline reproduction; record diagnostics and error-audit fixtures.
2. Implement and measure Track A surface preservation, then Tracks B, C, D, and E in order; each arm gets its own fixed-threshold gate record and selfcheck fixtures.
3. Combine passing arms and re-run the gate. On failure, revert experiment code and verify baseline reproduction and byte-identical prediction. On success, update the accepted runtime contract, bundle schema, prediction selfchecks, docs, and rebuild into a new artifact directory.
4. Rollback on a shipped regression is removing accepted variant flags/features/model changes, restoring the baseline 34-column configuration and `artifacts/tiny2-34`, and leaving existing score tables and data untouched.
