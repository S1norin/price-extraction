# Design

## Context

See proposal.md for motivation. The current pipeline ends at training and validation:

- `classifier.py` fits the 31-feature matrix, the two OOF stage-2 TF-IDF/logistic columns, and the OOF GBM threshold, but stores every fitted object in local variables inside `main()`. `--train-only` returns before fitting the final GBM, and the train+val branch fits the final GBM only for the val report and then discards it. The stage-2 helpers refit their vectorizers inside `context_score_fullfit` and `dialog_prior_fullfit` on every call.
- `build_dataset` requires a `target` column, so it cannot run on `data/test.csv`. `pick_answers` already contains the frozen-threshold and surface-reconciliation selection logic needed for prediction.
- `bert_span_scorer.py` already owns whole-dialog assembly, the overlap-pooling `SpanScorer`, `encode_dialogs`, `score_examples`, `save_model`/`load_model`, and `score_split`. `--score-split <split>` can score an arbitrary named split and write a table, but its scoring is tied to the file-writing path. The existing full-train checkpoint is `models/tiny2_fulltrain.pt` (112 MB) and the validation table is `scores/tiny2_val.csv`.
- Constraints from the existing contract: `classifier.py` stays sklearn/pandas/numpy-only, CPU-only, torch-free; `data/` is read-only; validation is evaluated once per final configuration; the threshold is one global value; answers are verbatim candidate spans or `NONE`; `scores/` and `models/` are gitignored.
- Data facts: `train.csv` has 19,876 dialogs, `val.csv` 3,621, and `test.csv` 3,349 dialogs with no `target`; the task requires `answer.csv` with header `chat_id,target_price`.
- Installed runtime has scikit-learn 1.9.0, joblib 1.5.3, torch 2.13.0+cu130 and transformers 5.22.1. The local GPU is shared with the inference server, so prediction needs an explicit device override in addition to auto-selection.

## Goals / Non-Goals

**Goals:**

- Save one self-contained artifact bundle from the train-only flow without touching validation.
- Add one reusable label-free prediction path that runs candidates, the 31 hand-crafted features, saved stage-2 helpers, live encoder scoring, the final GBM, and frozen-threshold selection.
- Produce `answer.csv` for `test.csv` and any other unlabeled CSV with one row per dialog and exact verbatim price strings.
- Prove live encoder parity against the existing offline validation score table without spending a new validation configuration.
- Keep training and evaluation behavior identical when the prediction feature is not used.

**Non-Goals:**

- No HTTP server, request concurrency, latency SLO, or deployment orchestration; a service can wrap the prediction function later.
- No classic 33-column fallback artifact and no silent fallback when the encoder checkpoint is missing.
- No change to the candidate grammar, feature list or order, threshold search, metric definition, validation protocol, or model hyperparameters.
- No retraining, no threshold re-selection, and no test-label or validation-target access during prediction.
- No committing the 112 MB encoder checkpoint to git.

## Decisions

### 1. A new root-level `predict.py` owns runtime prediction

`predict.py` imports the pure candidate/feature/answer functions from `classifier.py`, the live encoder helpers from `bert_span_scorer.py`, and writes `answer.csv`. `classifier.py` remains the sklearn-only training/eval entry point with no torch import; `bert_span_scorer.py` keeps torch and transformers lazy. This preserves the active change's constraint that the classifier path runs without torch and gives a future online service one function to call.

Alternatives considered: adding a lazy torch import inside `classifier.py` (weakens the dependency contract and its selfcheck) or requiring a two-step `score_split` CSV before `classifier.py` can predict (adds a stale intermediate file and delays the live path).

### 2. Self-contained `artifacts/<name>/` bundle

A bundle directory contains exactly:

- `manifest.json`: schema version, created timestamp, feature names in exact order, frozen threshold, encoder name and checkpoint filename, candidate word vocabulary, and runtime library versions.
- `classifier.joblib`: the fitted final `HistGradientBoostingClassifier`, both fitted TF-IDF vectorizer/logistic-regression pairs (`context_score` and `dialog_prior`), the vertical priors, and the train-mined style-preference table.
- `encoder.pt`: the fine-tuned `SpanScorer` checkpoint.

`predict.py` takes only `--artifacts <dir>` plus input, output, and optional device. This makes the bundle portable across machines without relying on the repo's `models/` or `scores/` paths. The directory is added to `.gitignore` and regenerated with a documented command. Alternatives considered: keeping a manifest reference to `models/tiny2_fulltrain.pt` (breaks when the repo path differs) or tracking the binary checkpoint in git (too large).

### 3. Artifact saving hangs off `--train-only --save-artifacts <dir>`

The save path reuses the train-only run's OOF threshold selection, then fits the final 34-column GBM on all train rows and fits the two stage-2 helpers on full train, and copies the encoder checkpoint into the bundle. It never reads `val.csv`. Because the shipped bundle is 34-column and the encoder is essential, `--save-artifacts` requires an encoder score table and a checkpoint (defaulting to `models/<encoder>_fulltrain.pt`); saving a 33-column classic bundle is not supported by this change. When the flag is absent, `classifier.py` behaves exactly as today.

The existing stage-2 full-fit functions must be split into fit and transform pieces or exposed as fitted pairs so the same objects saved in the bundle are the ones that would have scored validation. The final GBM training block is shared between the artifact path and the existing train+val path to avoid a second implementation.

### 4. Manifest validation refuses drift

Before scoring anything, `predict.py` verifies that the bundle has all required members, the manifest schema is known, the feature names and width match what the feature builder generates (34 columns in order: 31 hand-crafted, `context_score`, `dialog_prior`, `encoder_score`), the checkpoint's encoder name matches the manifest, and the threshold is present. Candidate word/tail patterns are rebuilt deterministically from the saved vocabulary. Any mismatch names the offending field and stops; no column is imputed and no fallback model is tried.

### 5. Label-free feature building reuses the exact feature code

The prediction path calls the same `dialog_features`, candidate generation, context-window builder, and dialog-text builder used in training, but without reading a `target` column. It applies the saved stage-2 vectorizer/logistic objects to produce `context_score` and `dialog_prior`, then attaches `encoder_score` as the last column. The label-dependent `build_dataset` path is left unchanged for training. This ensures train, val, test, and future online dialogs share one feature definition.

### 6. Factor in-memory encoder scoring out of `score_split`

`bert_span_scorer.py` gets a reusable scoring function that takes a DataFrame (or prepared dialog records), loads the checkpoint once, selects CUDA when available or CPU otherwise, forces eval mode, and returns per-candidate score rows keyed by `chat_id, msg_index, span_start, span_end` without writing a CSV. `score_split` becomes a thin wrapper that calls it and writes the table. Prediction joins live score rows to candidates by location, failing on any missing or extra candidate, so duplicate or reordered dialogs cannot silently mis-align. The existing whole-dialog pass, overlap pooling, and head/tail truncation stay unchanged.

Alternatives considered: duplicating the model-loading and scoring code inside `predict.py` (risk of drift) or requiring precomputed test scores (does not satisfy live encoder use).

### 7. Batch CLI and output contract

Command shape:

```
python predict.py --input data/test.csv --output answer.csv \
    --artifacts artifacts/tiny2-34 [--device auto|cpu|cuda]
```

Input is read with `chat_id` preserved as a string and `payload` parsed as JSON; `vertical` is required and a present `target` column is ignored. Per dialog, candidates come from buyer messages only. A dialog with no candidates gets `NONE`. For dialogs with candidates, the path produces candidate probabilities with the saved GBM, passes them to `pick_answers` with the manifest threshold and saved style preference, and writes the resulting verbatim span or `NONE`. Output uses `csv.writer` with UTF-8, comma delimiter, `newline=""`, and minimal quoting, so a price like `12,5к` is quoted and round-trips exactly. Rows follow input dialog order with one row per input row.

### 8. Parity and selfcheck strategy

A parity check scores a small fixed sample of validation dialogs live with `models/tiny2_fulltrain.pt` and compares each candidate score against the matching row in `scores/tiny2_val.csv` within a recorded numerical tolerance. It does not read validation targets, select a threshold, or re-run the metric. Synthetic selfchecks cover manifest mismatch, missing encoder checkpoint, candidate-less `NONE`, comma quoting, and the exact answer header. An end-to-end smoke run on `data/test.csv` asserts the output has one row per input dialog and the task format.

## Risks / Trade-offs

- [CPU inference for 3,349 test dialogs may be slow, and the local CUDA device is shared with the inference server] -> Keep `--device auto` with explicit `--device cpu|cuda` override; benchmark before the batch submission run; tiny2 is only 12M parameters.
- [Live and offline encoder scores could differ across devices or modes] -> Force eval mode in the loader/scorer, use the same overlap-pooling code, run the parity check, and record a numeric tolerance.
- [Artifact and feature drift after later grammar or feature changes] -> Manifest records feature names, schema version, vocabulary, encoder name, and library versions; prediction fails loudly on mismatch rather than imputing.
- [The 112 MB checkpoint does not belong in git] -> Self-contained bundle is gitignored; document the rebuild command and keep the checkpoint hash/name in the manifest.
- [An artifact could be built without the encoder or from a stale score table] -> Require an encoder score table and checkpoint for `--save-artifacts`, assert row counts and fold map as training already does, and fail if the score column is absent.
- [Validation protocol could be re-spent by a parity or smoke check] -> Prediction never fits or selects a threshold; the parity sample uses existing scores only and runs no metric evaluation.

## Migration Plan

1. Refactor the stage-2 full-fit helpers into saveable fitted objects and add `--save-artifacts` to the train-only path; produce `artifacts/tiny2-34/` from the existing train score table and `models/tiny2_fulltrain.pt` without reading validation.
2. Factor in-memory encoder scoring out of `score_split` and expose the reusable function.
3. Add `predict.py` with bundle loading, validation, label-free feature building, live encoder join, threshold/reconciliation selection, and `answer.csv` writing.
4. Add selfchecks and the live-versus-table parity check; run the batch prediction on `data/test.csv` and verify 3,349 rows and the CSV format.
5. Rollback: remove `predict.py` and the `--save-artifacts` flag path; training, validation, score tables, and default behavior remain unchanged when the flag is absent.

## Open Questions

- What CPU latency a full `test.csv` run takes on this machine while the CUDA device is busy is unknown until measured during implementation; the design keeps device override and does not change the acceptance contract based on that measurement.
