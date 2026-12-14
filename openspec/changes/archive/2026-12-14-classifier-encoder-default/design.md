# Design

## Context

See proposal.md for motivation. Current state that shapes the approach:

- `classifier.py` parses CLI flags directly from `sys.argv` with module constants `SCORES_FLAG = "--scores"`, `VAL_SCORES_FLAG = "--val-scores"`, `ENCODER_MODEL_FLAG = "--encoder-model"`, and `SAVE_ARTIFACTS_FLAG = "--save-artifacts"`.
- Without `--scores`, `main()` builds the 33-column classic matrix (`31 hand-crafted + context_score + dialog_prior`) and logs `encoder_score="none"`. With `--scores`, it loads the table, checks a single encoder name, validates fold alignment and candidate coverage, appends `encoder_score`, and reaches the 34-column matrix.
- Validation-side encoder scores are derived from the train table path when `--val-scores` is absent: `<dirname(train table)>/<encoder>_val.csv`.
- `--save-artifacts` already requires `--scores`, reads the encoder name from the table, and requires a checkpoint defaulting to `models/<encoder>_fulltrain.pt`. `predict.py` and `classifier-batch-prediction` already require the encoder bundle and 34 feature columns.
- The active `classifier-bert-span-scorer` delta rewrites `Per-candidate scoring` to require exactly one encoder score column and to refuse a missing candidate row. The current `classifier.py` optional branch is behind that requirement.
- `scores/tiny2_oof_train.csv` (2.2 MB) and `scores/tiny2_val.csv` (367 KB) are local generated files; `scores/`, `models/`, and `artifacts/` are gitignored. The default branch will therefore fail with instructions on a fresh checkout, by design.
- The constraint set is unchanged: `classifier.py` stays sklearn/pandas/numpy-only, CPU-only, torch-free; no validation evaluation is spent by this change; the model, feature list, threshold, and answer selection stay unchanged.

## Goals / Non-Goals

**Goals:**

- Make the shipped 34-column encoder path the default behavior of `classifier.py` without introducing a torch dependency or auto-training BERT inside it.
- Make the classic 33-column stack an explicit, clearly logged fallback controlled by `--classic`.
- Replace ambiguous score flags with encoder-named flags and remove the old names cleanly.
- Fail early and clearly when required encoder inputs or conflicting flags are present.
- Cover the CLI matrix with selfcheck fixtures without requiring a checkpoint or spending validation.

**Non-Goals:**

- No change to candidate generation, feature definitions or order, GBM hyperparameters, threshold search, reconciliation, answer selection, or the official metric.
- No change to `predict.py` behavior or its 34-column artifact bundle; no classic prediction bundle.
- No committing `scores/`, `models/`, or `artifacts/`; no auto-downloading or auto-training the encoder.
- No ModernBERT OOF run, no validation run, and no MLflow experiment migration.

## Decisions

### 1. Fixed default encoder inputs with explicit overrides

The default train table is `scores/tiny2_oof_train.csv`, the shipped `tiny2` table. There is no directory scan and no model auto-selection: scanning would make the chosen encoder depend on whichever stale CSV happens to exist. `--bert-scores <path>` overrides the train table, the encoder name is read from the table's `encoder` column as today, and the validation table remains derived as `<dirname(train table)>/<encoder>_val.csv` unless `--bert-val-scores <path>` overrides it. The checkpoint for `--save-artifacts` defaults to `models/<encoder>_fulltrain.pt` unless `--bert-model <path>` overrides it.

Alternatives considered: requiring `--bert-scores` every time (defeats the default), scanning `scores/` for any known encoder (nondeterministic and prone to stale files), and adding an `--encoder` selector to `classifier.py` (the table already carries encoder identity, so a second source of truth is unnecessary).

### 2. Rename to encoder-named flags and remove old names

`--scores`, `--val-scores`, and `--encoder-model` become `--bert-scores`, `--bert-val-scores`, and `--bert-model`. The old names are removed without aliases. The word "scores" alone is ambiguous now that the matrix has TF-IDF scores, prior scores, GBM OOF scores, and an encoder score; the new flags say which input they override. Archived changes and completed measurement records keep the old commands as historical evidence and are not rewritten.

### 3. One explicit classic fallback, checked before any work

`--classic` selects the 33-column path. It is mutually exclusive with `--bert-scores`, `--bert-val-scores`, `--bert-model`, and `--save-artifacts`. If no encoder flag is passed and no classic flag is passed, the classifier resolves the default table and requires it; it never silently degrades to classic. If the default train table is missing, the error names the expected path, the generation command (`python bert_span_scorer.py --oof tiny2 --out scores/tiny2_oof_train.csv`), and the `--classic` alternative. The equivalent missing val-table error names the val path and its regeneration command.

Missing-input and conflict checks run before dataset loading and before selfcheck so a misconfigured invocation fails immediately without doing expensive work. If `--bert-model` is supplied without `--save-artifacts`, or `--bert-val-scores` on a train-only run, reject the inert flag rather than ignoring it. The default encoder path still uses the existing candidate coverage, fold-map, single-encoder, and score-range checks; no new tolerance or imputation is added.

### 4. Artifact saving keeps the 34-column contract

`--save-artifacts` uses the resolved train table and checkpoint, validates them before creating the bundle, and rejects `--classic`. The bundle schema, manifest feature list (34 columns), and `predict.py` loading path stay unchanged. Existing `artifacts/tiny2-34/` remains valid.

### 5. Logging and selfcheck contract

MLflow continues to record `encoder_score` as the resolved encoder name on the default path and `none` on `--classic`; `n_features` continues to reflect the actual matrix width. Selfcheck keeps the existing 33/34 width assertions, adds CLI-resolution fixtures using temporary paths (default resolution, `--classic`, each conflict, inert-flag rejection, missing-table message), and does not require an actual encoder checkpoint. No validation scoreboard is run by this change; the default-path reproduction check is `--train-only` with the existing table, threshold `0.300221`, and official OOF macro `0.8218`.

### 6. Change integration and ordering

This change modifies the `Per-candidate scoring` requirement in `candidate-classification`. The active `classifier-bert-span-scorer` change also modifies that requirement and must be synced/archived before this change archives, so the final merged requirement contains both the encoder column requirement and the explicit classic exception. `classifier-batch-prediction` adds a separate `price-prediction` capability and does not change this capability; archiving it first is recommended to keep active change state small, but it is not a hard dependency. No code is written from design capture itself.

## Risks / Trade-offs

- **A fresh checkout cannot run the default path until the score table is generated.** → Intended trade-off of keeping generated tables out of git; the error message names the exact regeneration command and `--classic` keeps development unblocked.
- **Renaming flags breaks saved commands and active notes using `--scores`.** → Document the breaking rename in proposal and tasks; update current docs and HANDOFF; leave archived/measurement records as historical.
- **`classifier.py` could accidentally import torch while resolving encoder inputs.** → Read only CSV metadata with pandas and filesystem checks; never import `bert_span_scorer`; keep the existing torch-free verification.
- **The classic fallback could drift or be mistaken for the shipped model.** → Log `encoder_score="none"`, require `--classic` explicitly, reject it with artifact saving, and keep the width assertion visible in selfcheck.
- **Two active changes touch `Per-candidate scoring`.** → Archive `classifier-bert-span-scorer` first; the new change's spec delta carries the merged final wording.
- **A stale default table could be silently joined.** → Existing fold-map alignment, single-encoder, missing-row refusal, and score-range checks stay in force; the default path prints the table path and encoder name it used.

## Migration Plan

1. Archive/sync `classifier-bert-span-scorer` first so its `Per-candidate scoring` requirement is in the main spec; optionally archive `classifier-batch-prediction` first as well.
2. Implement the flag constants/parser, default resolution, `--classic`, and early conflict/missing-input checks in `classifier.py`.
3. Update selfchecks and run train-only default reproduction plus classic width checks without evaluating validation.
4. Update current command documentation (`HANDOFF.md`, `architecture.md`, `architecture.html`); leave historical change records untouched.
5. Rollback is restoring the old flag constants and default branch; no data, model, feature, or metric artifact changes are required.

## Open Questions

None. The fallback scope, flag names, and gitignore policy are settled.
