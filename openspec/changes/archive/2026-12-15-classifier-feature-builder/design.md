# Design

## Context

See `proposal.md - Why` for motivation. The current state that shapes this design:

- `classifier.py` builds the 31-column base matrix inside `dialog_features`, appends two TF-IDF stage-2 columns in `main`, joins the encoder score via `join_scores`, and fits the GBM. `predict.py` reimplements the candidate, context, stage-2, and encoder alignment loops in `build_candidate_rows`, `add_stage2_features`, and `attach_encoder_scores`.
- Feature column names and widths are repeated in `classifier.FEATURES`, `classifier.save_artifact_bundle`, `classifier.selfcheck`, `predict._expected_features`, and `predict.selfcheck`.
- The builder must stay sklearn-only, CPU-only, and torch-free on the classifier path. `bert_span_scorer.py` keeps its lazy torch imports and is not changed by this refactor.
- The documented classifier convention is one root-level file per stage. Adding `features.py` changes that convention to a root-level module set with one-way imports.
- Current outputs are pinned: 34 ordered columns, threshold `0.260626`, OOF official macro-F1 `0.8236`, and prediction parity with the regenerated tiny2 bundle.
- Listwise features from the error-taxonomy exploration cannot be added cleanly today because they depend on Stage 3 score columns that do not exist inside `dialog_features`.

## Goals / Non-Goals

**Goals:**

- Give train, validation, and prediction one shared staged feature path with one row order and one alignment check.
- Make each feature block declare its stage, provenance, dependencies, produced columns, and provider lifecycle.
- Derive feature order, expected widths, and classic-mode membership from the registry.
- Make label leakage structural by keeping targets out of `DialogBatch` and passing labels only to fit methods.
- Support a future listwise stage that consumes named supervised score columns without changing the builder contract.
- Preserve the current feature values, columns, threshold, OOF numbers, and prediction output exactly.

**Non-Goals:**

- No new feature blocks or hypothesis experiments from the exploration. Ownership evidence, listwise score shape, and multi-view text providers are separate future changes.
- No change to model math, GBM hyperparameters, threshold search, metric, answer selection, reconciliation, candidate grammar, or encoder scoring.
- No new dependencies, no GPU use on the classifier path, and no validation evaluation.
- No package structure and no further module split of MLflow, bundle IO, or selection in this change.
- No unification of the existing provider split policies. Even if one policy is cleaner, changing it would change scores and break the reproduction gate.

## Decisions

### 1. Root-level `features.py` with one-way imports

`features.py` owns feature vocabularies, numeric normalization, vertical priors, named text views, fitted providers, the block registry, and staged assembly. It imports pandas, numpy, scikit-learn, the standard library, and `candidate_recall` only.

```
candidate_recall.py
   ^                   ^
   |                   |
features.py        bert_span_scorer.py
   ^                   ^
   |                   |
classifier.py          |
   ^                   |
   |                   |
predict.py ------------+
```

`classifier.py` imports `features`, while `features.py` never imports `classifier.py`. This keeps the import graph acyclic and lets `classifier.py` stay importable without torch or transformers. `predict.py` is the runtime boundary that imports `features` and `bert_span_scorer`.

Alternative considered: extracting to a package (`features/` with multiple files). It adds import depth and more convention change than this refactor needs. Alternative considered: keeping the code inside `classifier.py`. It preserves the old convention but leaves the file large and couples feature work to training and CLI code.

### 2. `DialogBatch`, labels, and resources are separate

`prepare_dialogs(df, vocabulary)` runs candidate generation once per dialog and returns a `DialogBatch` with chat ids, verticals, messages, texts, candidate records in existing row order, dialog row offsets, and candidate counts. It contains no target or label-derived field.

Labels are built only in the classifier training path from the train target column and candidate spans, then passed explicitly to provider fit methods and GBM fitting. The batch can therefore be used unchanged for train, val, and test, and a label-free block has no target to read.

`FeatureResources` holds the train-mined `vocab` and `priors` used by candidate generation and feature blocks. `style_pref` stays with `classifier.py` because it drives answer selection, not feature extraction. Prediction receives `FeatureResources` from the artifact bundle.

Alternative considered: keep target in `DialogBatch` and rely on block discipline. That keeps the existing leak risk at the type boundary and makes target-stripped parity tests harder.

### 3. Named text views are inputs, not feature columns

A view has an id, scope (`candidate` or `dialog`), and a label-free producer over `DialogBatch`. Current views are `candidate_context` and `dialog_text`. Future views such as `buyer_dialog_text`, `clause_context`, and `neighbor_turn_context` plug in without being stored as feature columns.

Fitted providers declare which views they consume. Val and prediction rebuild views through the same definitions, so a new text window cannot drift between training and prediction.

Alternative considered: treat every text window as a boolean or score column. That prevents providers from sharing raw views and makes model features look like inputs.

### 4. Five block kinds and staged ordering

The builder processes five stages in order:

1. Stage 1, label-free candidate blocks: one value per candidate row, including the existing value, frame, deal-closure, and cross-candidate columns.
2. Stage 2, label-free dialog blocks: computed once per dialog and broadcast to its contiguous candidate rows by the builder. Existing dialog-level signals such as deal structure can move here without changing values.
3. Stage 3, fitted providers and external scores: OOF columns on train, full-fit columns on val and test, plus the aligned encoder score.
4. Stage 4, derived listwise blocks: consume named Stage 3 columns and dialog offsets, return per-candidate columns, never read labels.

A block declares: `id`, `version`, `stage`, `provenance`, `scope`, `requires` (views, resources, named columns), `produces` (ordered columns), `split_policy` and `label_scope` for fitted providers, and `artifact_key` when it has saved state.

The builder validates duplicate column names, missing dependencies, cycles, and stage ordering. Column order is deterministic: stage order, block registration order, then declared column order. `expected_features()` and the manifest feature list both come from that resolution.

Alternative considered: one flat feature function with an optional post-pass for listwise columns. It works for one experiment but keeps dependencies implicit and does not give the registry enough information to resolve classic mode or artifact providers.

### 5. Provider lifecycle and split policies

Fitted providers have two lifecycles:

- On train, `fit_oof` receives views, appropriate labels, the available split structure, and resources, and returns OOF columns without saving state.
- `fit_full` fits on all train rows and returns a serializable state. `apply` consumes that state and a target-free batch on val or test.

A provider declares `label_scope` (`candidate` or `dialog`) and a supported `split_policy`. The existing policies are preserved exactly: `context_score` uses the shared candidate GroupKFold splits passed by the classifier, and `dialog_prior` uses its dialog-level KFold. New providers must pick a supported policy rather than implement a private fold loop.

Provider state must be joblib-serializable and torch-free. It is stored under its block id in the bundle. A selfcheck round-trips each provider state and asserts train/full-fit parity on a fixture.

Alternative considered: unify all providers on the GBM folds. It changes the dialog-prior numbers and the frozen threshold, so it is rejected for this pure refactor.

### 6. External encoder score alignment lives in `features.py`

The location lookup, duplicate handling, missing-row refusal, score range check, and first-row-per-location rule move into one `align_external_scores(batch, rows, column)` helper in `features.py`.

`classifier.py` still owns reading the score CSV, resolving encoder flags, and verifying encoder identity. `predict.py` still owns live encoder scoring and device selection. Both pass score rows to the same aligner, eliminating the duplicated join implementations and their drift risk.

Alternative considered: keep the two joins because one reads a table and one reads live rows. They differ only in how rows are produced; the alignment contract is identical.

### 7. Registry-derived columns and classic dependency resolution

`FEATURES`, `STAGE2_FEATURES`, `SCORE_COLUMN`, expected widths, and selfcheck column expectations become derived metadata in `features.py`. `classifier.py` and `predict.py` ask the registry for the active column list.

Classic mode resolves the same registry with the external encoder provider unavailable. Blocks declaring a dependency on `encoder_score` are excluded automatically, directly or transitively. Blocks that use only label-free or sklearn-fitted columns remain. The current 33-column classic matrix is preserved because all current non-encoder blocks resolve normally.

Alternative considered: a `classic: true/false` flag on every block. That duplicates the dependency graph and can disagree with a block's actual requirements. Dependencies are the single source of truth.

### 8. Bundle schema v2

The manifest moves to `price-prediction-bundle-v2` and records the ordered active blocks as `{id, version, stage, columns}` in addition to `feature_names`, `threshold`, `encoder`, `vocabulary`, and `library_versions`.

The `classifier.joblib` payload is partitioned into `gbm`, `feature_names`, `threshold`, `feature_state`, and `style_pref`. `feature_state` holds `vocab`, `priors`, and `providers` keyed by block id. The manifest vocabulary and bundle vocabulary must agree, and each fitted block must have exactly its expected provider state.

Load validation checks schema version, block ids and versions against the current registry, joined block columns against `feature_names`, provider key completeness, vocabulary and threshold agreement, and GBM input width. Unknown or changed block versions fail naming the block and the rebuild command.

`price-prediction-bundle-v1` bundles are rejected with an explicit message to rebuild using `python classifier.py --train-only --save-artifacts <dir>`. Supporting both layouts would leave dead compatibility code and ambiguity about which provider state belongs to which feature. `artifacts/` is gitignored and regenerated when models or score tables change.

Alternative considered: add optional `blocks` fields while keeping v1. That makes old bundles load under the new builder with implicit default blocks, which is exactly the ambiguity schema versioning should prevent.

### 9. Selfcheck ownership

`features.py` gains its own `selfcheck()` for numeric parsing, block fixtures, registry ordering, dependency and duplicate-column refusal, label-free parity with a target-stripped batch, provider state round trip, and external score alignment. `classifier.py` calls it and keeps CLI, fold, metric, reconciliation, MLflow, and bundle guards. `predict.py` keeps manifest/CSV checks and adds a shared-builder parity check.

Existing feature-owned fixtures move rather than being copied. No fixture checks the same rule in two files.

### 10. Behavior preservation is the acceptance gate

The refactor is split into two pure steps:

1. Move current feature code into `features.py` with unchanged functions, imports, and values.
2. Add the registry, staged assembly, and bundle v2 using only the current blocks and providers.

Each step must reproduce threshold `0.260626`, OOF official macro-F1 `0.8236`, the same 34 ordered column names, and identical prediction output on the 3-row fixture and full test CSV. Validation is not run. New feature blocks start only after both steps pass.

## Risks / Trade-offs

- [Feature values or row order drift during extraction] -> Keep the existing helpers unchanged, assert row counts and dialog offsets at every stage, and compare the reproduced threshold, OOF number, column list, and prediction output before accepting the refactor.
- [Training and prediction drift remains possible if views or provider apply paths differ] -> Use one shared builder and add target-stripped parity selfchecks in `features.py` and `predict.py`.
- [Bundle v2 breaks existing local artifacts] -> Reject v1 with a clear rebuild command, rebuild `artifacts/tiny2-34` during the migration, and verify the 3-row predict smoke output matches the pre-refactor answer.
- [Leakage enters through a fitted provider or a train-mined resource] -> Keep labels out of `DialogBatch`, pass labels only to fit methods, record provenance, and require declared split policies.
- [Provider split policies change accidentally] -> Pin the existing `context_score` and `dialog_prior` policies in the design and verify the exact threshold and OOF score.
- [Splitting selfchecks weakens coverage] -> Move feature fixtures into one `features.selfcheck`, call it from `classifier.py`, and keep predict parity checks using the same builder.
- [The new module grows into another monolith] -> Keep the block contract narrow and postpone extraction of MLflow, bundle IO, or selection. A later change can split further if file size still hurts.
- [The file convention change is undocumented] -> Update `HANDOFF.md` and the future change notes to state that the classifier pipeline uses root-level modules with one-way imports; do not silently contradict the archived single-file design notes.

## Migration Plan

1. Extract current feature vocabularies, parsing, priors, views, fitted helpers, `dialog_features`, and dataset assembly into `features.py` without changing math or column definitions. Update imports in `classifier.py` and `predict.py`; remove the duplicate prediction feature loops. Move feature-owned selfcheck fixtures into `features.py`.
2. Verify reproduction with `classifier.py --train-only`, the feature and classifier selfchecks, `predict.py --selfcheck`, and the 3-row prediction smoke test. Threshold must be `0.260626`, OOF must be `0.8236`, and the 34 columns must match in order.
3. Add the registry and staged builder inside `features.py` using only the existing blocks, views, and providers. Resolve classic mode through dependency availability. Verify reproduction again.
4. Bump the bundle schema to v2, record block metadata and block-keyed provider state, rebuild `artifacts/tiny2-34`, and verify end-to-end prediction output equals the pre-refactor output.
5. Rollback is the pre-refactor commit plus the saved v1 bundle. Since no model, candidate, or feature math changes, rollback is a code revert and artifact restore, not a data or model rebuild.
6. New feature hypotheses are separate changes after this one ships. They add blocks behind the registry and follow the fixed-threshold OOF experiment protocol.

## Open Questions

None that affect this change. The module name is fixed as `features.py`, v1 bundles are rejected, classic membership follows dependency resolution, and the existing provider split policies stay unchanged.
