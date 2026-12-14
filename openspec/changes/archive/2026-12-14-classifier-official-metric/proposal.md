# Proposal

## Why

The classifier tunes and reports a per-label F1 average, not the official Stepik metric. The two disagree about where the threshold should sit. On the shipped out-of-fold train predictions, the current threshold of 0.045506 scores 0.7850 under the official formula, while the official-optimal threshold of 0.298521 scores 0.8134. All four verticals improve at the higher threshold, not only Services.

The official formula is already implemented in the EDA notebook's `score(df, pred_fn)` and is the one the task text defines: per vertical, `P` is the number of dialogs answered with a price, `T` the number with a gold price, `C` the exact matches, and `F1 = 2*C/(P+T)`. The classifier instead averages F1 over each distinct price string plus NONE. That proxy barely punishes a false price on a NONE dialog, because the NONE label is one label among thousands. The official metric counts every false price in `P`.

This is the largest measured lever in the classifier and it requires no model change. It should land before any further feature work so the next change is measured against the right objective.

## What Changes

- Add one official scorer that computes the Stepik metric exactly: per-vertical `P`, `T`, `C`, `F1 = 2*C/(P+T)`, macro-F1 as the equal-weight mean over Goods, Transport, Realty and Services, and NONE-vs-NONE pairs that change no counter.
- Replace the threshold objective. The single global threshold is still one value chosen on out-of-fold train predictions over dialog-grouped folds, but it now maximizes the official macro-F1 instead of the per-label average. The candidate thresholds and the unreconciled-selection rule stay as they are.
- Keep the per-label average as a secondary diagnostic and report it next to the official number, so a difference in shape between the two is visible and historical runs remain comparable.
- Keep the answer-selection rule, the surface-style reconciliation, the candidate grammar, the verbatim span output, and the no-new-dependency constraint unchanged.
- Re-run the out-of-fold train evaluation and then spend exactly one validation run for the new threshold configuration. Report the official per-vertical F1s and macro-F1 first, with the old proxy alongside.
- Add the worked example from `task.txt` to the selfcheck: Goods `P=3`, `T=3`, `C=1` must produce `F1 = 1/3`, and the NONE-NONE row must change no counter.
- Name the metric in MLflow. The official numbers keep the existing metric names (`oof_train_macro_f1`, `val_macro_f1`), and the label-average numbers gain explicit `*_label_macro_f1` names plus a run tag identifying the metric version.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `candidate-classification`: the threshold tuning protocol now maximizes the official per-vertical macro-F1 on out-of-fold train predictions, and the evaluation report now prints the official per-vertical F1 and macro-F1.

## Impact

- **Code**: `classifier.py` only. The affected functions are `macro_f1_by_vertical`, `threshold_search`, `_oof_per_vertical`, `_eval_rows`, `_run_log_text` and `selfcheck`. `candidate_recall.py`, `data/`, and the feature matrix are untouched.
- **Dependencies**: none added. The runtime stays scikit-learn, pandas, numpy and the standard library, and the lightgbm/xgboost/catboost import assertion in `main` stays intact.
- **Measurement**: out-of-fold train runs for threshold selection, then one validation run for the new configuration. The previously shipped validation number 0.7710 was produced by the proxy and is the comparison point, not the official score; the new report prints both.
- **Tracking**: MLflow experiment `avito-price-classifier`. The official metric becomes the headline, the proxy stays visible under explicit names, and the run carries a tag that says which formula produced the headline.
- **Risk**: the official-optimal threshold is selected on out-of-fold train data, so the +2.9 points are a train-side upper bound, not a promise for validation. The threshold is a single global value and no per-vertical branch is introduced, so the change cannot overfit the boundary per vertical.
- **Out of scope**: any feature change, a listwise or reranked selection rule, per-vertical thresholds, the candidate grammar, and producing `answer.csv` for the test split.
