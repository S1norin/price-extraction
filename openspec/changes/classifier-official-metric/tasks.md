# Tasks

## 1. Official scorer

- [ ] 1.1 Implement the official per-vertical scorer in `classifier.py`: count `P` (dialogs answered with a price), `T` (dialogs with a gold price), `C` (exact string matches), compute `F1 = 2*C/(P+T)` per vertical, and return the equal-weight macro plus the `P/T/C` table. Verify: a new selfcheck fixture reproduces the task's worked example, Goods `P=3`, `T=3`, `C=1` gives `F1 = 1/3`.
- [ ] 1.2 Keep the per-label average as a separate diagnostic helper with its current label set and output, so the old number remains visible under an explicit name. Verify: on the current tiny2 configuration `--train-only` still prints the label-average macro 0.8002 at threshold 0.045506.
- [ ] 1.3 Add the three boundary fixtures to `selfcheck`: a wrong surface increments `P` and `T` but not `C`; a false price on a NONE dialog increments `P` only; a NONE-NONE pair changes no counter. Verify: `python classifier.py --train-only` prints the fixtures and ends with `selfcheck OK`, and `--skip-selfcheck` still bypasses them.
- [ ] 1.4 Document the metric contract in the module docstring: official `2*C/(P+T)` is the headline, the per-label average is diagnostic only, and the two are never mixed in one comparison. Verify: the docstring names both metrics and the read of the module shows no other metric definition.

## 2. Threshold selection

- [ ] 2.1 Replace the threshold sweep objective with the official macro-F1 while keeping the existing sorted-events incremental structure, the midpoint candidate thresholds, and the strict `>` pass rule. Verify: the sweep returns one global threshold and the official macro, and the state it maintains is four counters per vertical rather than the per-label maps.
- [ ] 2.2 Keep the sweep on unreconciled best spans and apply the reconciliation rule only when the report is produced, exactly as today. Verify: the selected threshold on the current tiny2 configuration lands near 0.30 and the reported official OOF macro lands in [0.812, 0.815].
- [ ] 2.3 Keep the per-vertical OOF table and the label-average macro in the `--train-only` output, with the official number printed first. Verify: the run prints the four official per-vertical F1s, the official macro, the threshold, and the label-average macro on a separate line.

## 3. Reporting and tracking

- [ ] 3.1 Update `_oof_per_vertical` and `_eval_rows` so both the train-only and the validation paths produce the official numbers and the label-average numbers from the same answer dictionaries. Verify: both paths print the official headline first and the label-average secondary line, and the two sets of numbers are not swapped.
- [ ] 3.2 Update `_run_log_text` and `_log_mlflow_run`: official numbers keep the existing `oof_train_macro_f1`, `val_macro_f1` and per-vertical names; the label-average numbers get explicit `*_label_macro_f1` names; every new run carries the tag `metric_schema=official-stepik-v1`. Verify: an `--mlflow` run shows both metric families and the tag, and the `run_summary.txt` artifact contains the official headline.
- [ ] 3.3 Update the scoreboard comparison line so the val report names the metric it used and compares against 0.7710 (proxy era) and 0.817 (public official reference). Verify: the printed line says which number is the official Stepik metric and which is the historical proxy.

## 4. Measurement

- [ ] 4.1 Run `python classifier.py --train-only --scores scores/tiny2_oof_train.csv` and record the official threshold, the official per-vertical OOF F1s, and the label-average macro in `openspec/changes/classifier-official-metric/measurements.md`. Verify: the file exists, the threshold is near 0.30, the official macro is near 0.813, and the label-average 0.8002 is recorded as the secondary number.
- [ ] 4.2 Run the validation path exactly once with the frozen official threshold and log the MLflow run. Verify: the scoreboard prints the official per-vertical F1s, the official macro, the threshold, the label-average macro, and the comparison against 0.7710 and 0.817, and exactly one new val run exists for this configuration.
- [ ] 4.3 Append the val result to `measurements.md`, state whether the official-optimal threshold transferred, and record the rollback decision. Verify: the file names the val numbers, the proxy-era baseline, and the public reference in one table.

## 5. Constraints and rollback

- [ ] 5.1 Verify the runtime stays sklearn-only: the lightgbm/xgboost/catboost assertion in `main` passes, and no new dependency appears in the diff. Verify: `python classifier.py --train-only` completes on the current environment and the assertion line is unchanged.
- [ ] 5.2 Verify the change is confined to `classifier.py` and the change directory: `data/` is unmodified and `candidate_recall.py` is byte-identical. Verify: `git status --short` and `git diff --stat` show no `data/` path and no `candidate_recall.py` change.
- [ ] 5.3 Verify the candidate-generation floors are unchanged: train recall 0.9810 and val recall 0.9763. Verify: the recall printout in the `--train-only` run matches both numbers.
- [ ] 5.4 Record the rollback state: the previous threshold and the previous headline metric, with the exact `--train-only` numbers that reproduce them. Verify: `measurements.md` contains a rollback section with the old threshold 0.045506 and the old proxy 0.8002.
