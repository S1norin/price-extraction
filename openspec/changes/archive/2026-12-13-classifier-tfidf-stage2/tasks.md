# Tasks

## 1. Context and dialog text extraction

- [x] 1.1 Add `candidate_context(text, s, e)` and `build_contexts(df, wp, tp)` to `classifier.py`: a ±120-char window around each candidate span inside its buyer message, plus one concatenated text per dialog and the per-dialog candidate count. Verify: a spot check slices a known window correctly, and `build_contexts` returns `len(contexts) == ` the row count `build_dataset` produces with `sum(dialog_sizes) == len(contexts)`, in the same dialog/candidate order.

## 2. TF-IDF helper models (leakage-free)

- [x] 2.1 Add a context scorer: `TfidfVectorizer` (word 1–2-grams, `sublinear_tf`, `min_df=3`, `max_features=30000`) + `LogisticRegression(lbfgs)`, producing out-of-fold `context_score` on train via GroupKFold(5) on `chat_id` and full-train-fit scores on val. Verify: OOF scores lie in [0,1], no `chat_id` straddles a fold boundary, and val scores come only from a train-fitted vectorizer/classifier.
- [x] 2.2 Add a dialog price prior: `TfidfVectorizer` + `LogisticRegression(class_weight="balanced")` predicting `P(target != NONE)` per dialog, producing out-of-fold priors on train via KFold(5) over dialogs and full-train-fit values on val. Verify: priors lie in [0,1], exactly one value per dialog, and no val label enters any fit.

## 3. Integration into the feature matrix

- [x] 3.1 Append `context_score` and `dialog_prior` as two extra columns to the feature matrix consumed by the GBM: OOF values on train, full-fit values on val, with the dialog prior broadcast across each dialog's contiguous candidate block. Verify: `X_train.shape[1] == len(FEATURES) + 2`, columns stay row-aligned with `y`, `chats`, and `spans`, and the previous 22 columns are unchanged.
- [x] 3.2 Extend `selfcheck` to cover the two new columns (window slicing, prior broadcast length) and confirm the GBM trains on the augmented matrix. Verify: `selfcheck` passes end-to-end and the GBM fit raises no shape/alignment error.

## 4. Protocol and evaluation

- [x] 4.1 Keep the single-global-threshold and evaluate-once protocol unchanged; run the pipeline and confirm OOF train macro-F1 improves over the previous 0.7209. Verify: the run prints the selected threshold and the OOF train macro-F1, and it exceeds 0.7209.
- [x] 4.2 Evaluate val exactly once with the frozen threshold and report per-vertical F1, macro-F1, and the threshold. Verify: the scoreboard prints and is compared against the previous 0.7638 and the public non-BERT reference 0.817.

## 5. Constraint compliance

- [x] 5.1 Confirm no new dependencies and CPU-only: `lightgbm`/`xgboost`/`catboost` are never imported and the run needs no GPU. Verify: the existing import-assertion in `main` still passes and the run completes on CPU.