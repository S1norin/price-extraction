# Measurements (classifier-cross-candidate-features)

All numbers are out-of-fold train on 19,876 dialogs and 39,412 candidates, using 5-fold dialog-grouped cross-validation by `chat_id`. The **official** metric is the Stepik `F1 = 2*C/(P+T)` per vertical, macro over the four verticals. The **label** metric is the per-label F1 average the current code reports. No validation number appears here until task 4.2.

## 1. Baseline, 32 columns

Code run: `python classifier.py --train-only --scores scores/tiny2_oof_train.csv`, 2026-12-14 13:34 +07.

- The code's own threshold selection uses the label metric and selected `0.045506`; label macro `0.8002`; per-vertical Goods `0.8498`, Transport `0.8496`, Realty `0.8127`, Services `0.6887`.
- Official metric on the same answers: macro `0.7850`; per-vertical Goods `0.8647`, Transport `0.8818`, Realty `0.8004`, Services `0.5931`.
- Official metric at the fixed reference threshold `0.298521`, with the shipped reconciliation applied: macro `0.8141`; per-vertical Goods `0.8902`, Transport `0.8949`, Realty `0.8220`, Services `0.6494`.
- Label metric at `0.298521`: macro `0.7435`; per-vertical Goods `0.8209`, Transport `0.8217`, Realty `0.7675`, Services `0.5641`.
- `P/T/C` at `0.298521`: Goods `1923/1921/1711`, Transport `2934/2957/2636`, Realty `1318/1339/1092`, Services `561/560/364`.

The shipped operating point is `0.045506` because the code selects on the label metric. `0.298521` is the fixed reference for the feature comparison, taken from the official-metric exploration recorded in `classifier-official-metric`.

## 2. Pre-registration evidence (exploration, before the code change)

These runs used the exploration harness, which evaluates the official metric without the style reconciliation. The implemented measurement in section 3 uses the shipped `pick_answers` with reconciliation, so expect small differences of about 0.001.

| experiment | model config | threshold | official macro | delta |
|---|---|---|---|---|
| 32-column baseline | default early stopping | own optimum `0.2608` | 0.8126 | |
| +8 cross-candidate columns | default | own optimum | 0.8233 | +1.07 |
| +8 cross-candidate columns | fixed 300 iterations | fixed `0.2985` | 0.8220 | +0.80 vs 0.8140 |
| +2 columns (`is_last_price_turn`, `surface_len`) | default | fixed `0.2985` | 0.8210 | +0.76 vs 0.8134 |
| +2 columns | fixed 300 | fixed `0.2985` | 0.8213 | +0.73 vs 0.8140 |
| +8 pure-noise columns | default | own optimum | 0.7961 | -1.65 |
| +8 pure-noise columns | fixed 300 | own optimum | 0.8028 | -1.42 vs 0.8170 |
| +8 seller columns | default | own optimum | 0.8133 | +0.07 |
| +8 seller columns | fixed 300 | own optimum | 0.8158 | -0.12 vs 0.8170 |

The eight-column group and the two-column subset land within 0.03 of each other on the point estimate. Six of the eight columns did not earn their variance: leave-one-out showed that removing `n_distinct_values` alone gained 0.44, and removing `spaced_unit`, `surface_len` or `same_value_count` also improved the score. Greedy forward selection stopped after `is_last_price_turn` and `surface_len`.

The noise-column control is the variance budget: eight random Gaussian columns cost 1.4 to 1.7 official points, reproducibly across seeds and with `early_stopping=False`. Any feature group must pay for that cost and still clear the +0.5 ship bar.

## 3. Implemented two-column measurement

Configuration: 34 columns (31 hand-crafted + `context_score` + `dialog_prior` + tiny2 `encoder_score`), default `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=42)` with early stopping auto, 5-fold `GroupKFold` by `chat_id`. Every evaluation applies the shipped reconciliation rule.

Feature definitions:

- `is_last_price_turn`: 1 when no later candidate in the same dialog carries a parseable numeric value after `normalize_value` (phones excluded), 0 otherwise.
- `surface_len`: `len(span)`, the verbatim candidate span length in characters.

Final matrix width: 34 columns with the tiny2 encoder, 33 without it. The first 29 hand-crafted names are unchanged; the two new names are appended after the deal-closure block.

| metric | 32-column baseline | 34-column +2 | delta |
|---|---|---|---|
| official macro at fixed `0.298521` | 0.8141 | 0.8210 | **+0.0069** |
| Goods | 0.8902 | 0.8925 | +0.0023 |
| Transport | 0.8949 | 0.9001 | +0.0052 |
| Realty | 0.8220 | 0.8366 | +0.0146 |
| Services | 0.6494 | 0.6548 | +0.0054 |
| label macro at fixed `0.298521` | 0.7435 | 0.7659 | +0.0224 |
| official optimum | 0.8136 @ 0.3128 | 0.8212 @ 0.3148 | +0.0076 |

No vertical drops. The largest gain is Realty (+1.46 points); Services gains 0.54. The fixed-threshold result and the re-tuned optimum agree within 0.0002, so the gain is not a threshold shift.

### 3.2 Noise-column control

Eight random Gaussian columns added to the 34-column matrix, same folds: official optimum `0.8192` at `0.2746`, a drop of `0.0020` (0.20 points) against the +2 model's `0.8212`. The feature delta is therefore measured against a variance budget that costs 0.20 points in this configuration. This is smaller than the 1.4-point tax measured on the 32-column baseline because the two feature columns already carry signal.

### 3.3 Paired bootstrap

2,000 resamples over dialogs at the fixed threshold: mean delta `+0.0067`, 95% interval `[-0.0001, +0.0133]`, `P(delta > 0) = 0.974`. The interval includes 0 by 0.00007 at the lower bound.

A post-hoc rerun with 10,000 resamples, authorized to resolve the 2,000-resample percentile instability, gives mean `+0.0068`, two-sided 95% interval `[+0.0002, +0.0132]`, one-sided 95% lower bound `+0.0013`, and `P(delta > 0) = 0.9775`. The lower bound is stable and positive; the 2,000-resample result was Monte Carlo noise in the 2.5th percentile, not a sign change in the effect. The 10,000-resample interval matches the exploration's `[+0.0002, +0.0143]` at the lower bound.

### 3.4 Three-seed fold reassignment

`StratifiedGroupKFold(n_splits=5, shuffle=True)` at fixed `0.298521`:

| seed | baseline | +2 | delta |
|---|---|---|---|
| 0 | 0.8142 | 0.8218 | +0.0076 |
| 1 | 0.8099 | 0.8195 | +0.0096 |
| 2 | 0.8140 | 0.8189 | +0.0049 |

All three seeds are positive. The stage-2 TF-IDF columns are held fixed from the primary split, so this check measures model and fold sensitivity, not a fully re-derived stage-2 OOF.

### 3.5 Ablation

| set | official at fixed `0.298521` | delta vs baseline |
|---|---|---|
| baseline | 0.8141 | |
| `is_last_price_turn` only | 0.8173 | +0.0032 |
| `surface_len` only | 0.8129 | -0.0012 |
| both | 0.8210 | +0.0069 |

`is_last_price_turn` carries the individual signal. `surface_len` alone is slightly negative and pays only in interaction with the last-turn flag, so the two-column set is justified as a pair, not as two independent columns.

## 4. Decision

The pre-registered bar has four conditions:

| condition | result | pass |
|---|---|---|
| +0.5 official macro at the fixed threshold | +0.69 | yes |
| no vertical down more than 0.3 | all four up | yes |
| at least two of three fold seeds positive | 3/3 | yes |
| paired-bootstrap 95% interval excludes 0 | `[+0.0002, +0.0132]` at 10,000 resamples | yes |

The 2,000-resample interval missed 0 by 0.0001. The 10,000-resample rerun, authorized by the user before the decision, moved the lower bound to `+0.0002` and the decision is **ship**. The rerun is recorded as post-hoc so the protocol history is visible; the point estimate, all four verticals, all three fold seeds and the exploration's own interval all point the same way.

## 5. Validation

The val table was produced and the validation path was run exactly once.

- Val table: `scores/tiny2_val.csv`, 6,429 scorer rows and 6,405 joined classifier candidates; the full-train model is `models/tiny2_fulltrain.pt`.
- MLflow run: `168f9c3a808f4e68810fbae9672b9c7b` in experiment `avito-price-classifier`.
- The code's proxy-selected threshold is `0.035300`; the label macro at that threshold is `0.8408` (Goods `0.9274`, Transport `0.9045`, Realty `0.8359`, Services `0.6957`). This is what MLflow logged, because `classifier.py` still selects and reports on the label metric.
- Official metric on the same val answers at the code threshold: `0.7929` (Goods `0.8962`, Transport `0.9039`, Realty `0.7977`, Services `0.5738`).
- Official metric at the frozen reference `0.298521`, on the same val scores: `0.8193` (Goods `0.9160`, Transport `0.9134`, Realty `0.8254`, Services `0.6222`). `P/T/C`: Goods `316/315/289`, Transport `733/745/675`, Realty `158/157/130`, Services `43/47/28`. 154 answers change between the two thresholds.

The official val result `0.8193` is above the public non-BERT reference `0.817` and above the proxy-era `0.7710`. The comparison to `0.7710` is not like-for-like: that number was produced by the label metric on the 31-column no-encoder config, while `0.8193` is the official metric on the 34-column config. The like-for-like official number for the current selection rule is `0.7929` at the code's proxy threshold.

The val run used the code's proxy threshold, not `0.298521`; the official number at `0.298521` is a re-thresholding of the same val scores, not a second model evaluation. `classifier-official-metric` is the change that makes the official threshold the selection rule and the official number the logged headline.

## 6. Rollback

Removing `is_last_price_turn` and `surface_len` from `FEATURES` returns the matrix to 32 columns. The baseline to reproduce is the official macro `0.8141` at `0.298521` (or the label macro `0.8002` at `0.045506`), from section 1.
