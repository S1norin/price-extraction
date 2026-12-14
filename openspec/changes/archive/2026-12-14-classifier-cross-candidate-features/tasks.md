# Tasks

## 1. Baseline capture

- [x] 1.1 Record the 32-column baseline before adding any feature code: run `--train-only` on the current matrix and save the official per-vertical OOF F1s and macro at the fixed reference threshold 0.2985, plus the label-average macro, in `openspec/changes/classifier-cross-candidate-features/measurements.md`. If `classifier-official-metric` has not landed, record the same numbers under the current shipped threshold and label both metrics. Verify: the file exists and the baseline official macro is near 0.813.
- [x] 1.2 Record the eight-column group result and the noise-column control in the same file, so the two-column decision is auditable. Verify: the file states the +8 group delta, the +2 delta, and the noise-column tax with their thresholds.

## 2. Features

- [x] 2.1 Add `is_last_price_turn` to `dialog_features`: 1 when no later candidate in the dialog carries a parseable numeric value after `normalize_value`, 0 otherwise. Verify: a fixture dialog with an early price and a later number sets the early flag to 0 and the later flag to 1, and the final numeric candidate keeps 1.
- [x] 2.2 Add `surface_len` as the character length of the verbatim candidate span. Verify: the span `12,5к` produces 5, and appending one character to a fixture span increases the value by one.
- [x] 2.3 Append both names to `FEATURES`, keep the first 29 names in their existing order, and update the selfcheck assertion to 31 hand-crafted columns, 33 matrix columns without the encoder and 34 with it. Verify: `--train-only` prints the new width and the first 29 names are unchanged.
- [x] 2.4 Add the label-freedom fixture: compute both features for a synthetic dialog once with its gold target set to a price and once with the target set to NONE, and assert the feature dicts are identical. Verify: the selfcheck prints the fixture and passes.

## 3. Measurement

- [x] 3.1 Run the official-metric threshold sweep on the 34-column model and compare against the 32-column baseline at the fixed reference threshold 0.2985. Verify: the official delta is at least +0.5 and no vertical drops more than 0.3; record the per-vertical deltas.
- [x] 3.2 Run the noise-column control in the same experiment: add eight random Gaussian columns to the 34-column matrix, refit the same folds, and record the official-optimum drop. Verify: the recorded noise tax is reported next to the feature delta, so the delta is measured against the same variance budget.
- [x] 3.3 Run a paired bootstrap over dialogs at the fixed threshold (2,000 resamples) and record the 95% interval of the +2-column delta. Verify: the interval is reported, and the ship decision states whether it excludes 0.
- [x] 3.4 Repeat the fold assignment with three different seeds using `StratifiedGroupKFold(shuffle=True)` and record the delta for each seed. Verify: all three deltas are reported, and at least two are positive before the change is accepted.
- [x] 3.5 Run the ablation: `is_last_price_turn` alone, `surface_len` alone, and both together. Verify: the file records which column carries most of the gain and whether both are needed.

## 4. Decision and validation

- [x] 4.1 Apply the pre-registered ship bar: +0.5 official macro at the fixed threshold, no vertical down more than 0.3, two of three fold seeds positive, and a paired-bootstrap interval that excludes 0. Verify: `measurements.md` states ship or drop with the four conditions checked individually.
- [x] 4.2 If the bar clears, run the validation path exactly once with the frozen threshold and log the MLflow run. If it fails, do not spend validation and record the measured negative. Verify: either the scoreboard and MLflow run exist for this configuration, or the file states that val was not spent.
- [x] 4.3 Update `measurements.md` with the final matrix width, the feature definitions, the decision, and the numbers for every condition. Verify: the file is self-contained and matches the run output.

## 5. Constraints and rollback

- [x] 5.1 Verify the runtime stays sklearn-only and the lightgbm/xgboost/catboost assertion in `main` passes, with no new dependency. Verify: `python classifier.py --train-only` completes and the assertion line is unchanged.
- [x] 5.2 Verify `data/`, `candidate_recall.py`, the score-table join, and the threshold protocol are unchanged, and the recall floors still print train 0.9810 and val 0.9763. Verify: `git diff --stat` shows only `classifier.py`, the change directory and the spec, and the recall printout matches both numbers.
- [x] 5.3 Record the rollback state: removing the two names from `FEATURES` returns the matrix to 32 columns and reproduces the baseline numbers exactly. Verify: the rollback section in `measurements.md` names the two names, the old width and the baseline official macro.
