# Measurements (classifier-dialog-none-reranker)

All numbers are out-of-fold train on 19,876 dialogs and 39,412 candidates,
5-fold dialog-grouped cross-validation by `chat_id`, using the official Stepik
macro metric (`F1 = 2*C/(P+T)` per vertical, macro over `Goods`, `Transport`,
`Realty`, `Services`) with the shipped surface-style reconciliation. No
validation evaluation was run.

## 1. Pre-change baseline (task 1.1)

Command:

```
python3 classifier.py --train-only
```

Result: 34 ordered columns, selected threshold **0.260626**, official OOF
macro-F1 **0.8236**, label-average diagnostic 0.7725.

| vertical | F1 | P/T/C |
|---|---:|---|
| Goods | 0.8919 | 1963/1921/1732 |
| Transport | 0.8934 | 3009/2957/2665 |
| Realty | 0.8390 | 1357/1339/1131 |
| Services | 0.6701 | 607/560/391 |

## 2. LightGBM binary library control (task 2.1)

Same dialog-grouped folds, fixed threshold `0.260626`.

| matrix / model | macro | Goods | Transport | Realty | Services | delta vs baseline |
|---|---:|---:|---:|---:|---:|---:|
| 34-col sklearn baseline | 0.8236 | 0.8919 | 0.8934 | 0.8390 | 0.6701 | |
| 39-col + dialog-relative, sklearn | 0.8246 | 0.8917 | 0.8985 | 0.8473 | 0.6611 | +0.0011 |
| 39-col + dialog-relative, LightGBM binary | 0.8283 | 0.8930 | 0.9011 | 0.8473 | 0.6718 | +0.0047 |

The LightGBM binary library delta over the 39-column sklearn variant at the
fixed threshold is `+0.0036`. Neither the 39-column sklearn variant nor the
LightGBM binary control clears the `+0.005` primary gate by itself.

## 3. Listwise NONE-option reranker (task 2.2)

Option table: 39 candidate columns plus `is_none_option` = 40 model features,
52,687 option rows, 126 priced dialogs excluded as zero-positive training
groups. Model: `LGBMRanker(objective="lambdarank", n_estimators=300,
learning_rate=0.06, random_state=42)`, same dialog-grouped folds.

| rule | threshold | macro | Goods | Transport | Realty | Services | delta vs baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.260626 | 0.8236 | 0.8919 | 0.8934 | 0.8390 | 0.6701 | |
| listwise, fixed margin | 0.0 | **0.8223** | 0.8990 | 0.9023 | 0.8453 | 0.6425 | **-0.0013** |
| listwise, own selected margin | -0.286227 | 0.8249 | 0.8993 | 0.9037 | 0.8486 | 0.6483 | +0.0014 |

At fixed margin `0`, Goods, Transport, and Realty improve by `+0.0072`,
`+0.0089`, and `+0.0063`, but Services drops `-0.0276` absolute, far over the
`0.003` vertical-drop limit. The own selected margin is below the `+0.005`
bar and still drops Services by `0.0218`.

## 4. Pure-noise option control (task 2.3)

Three Gaussian pure-noise option features (seed `20261215`) were appended to
the same option table (43 option features) and fitted with the same folds and
settings.

| option matrix | fixed margin 0 macro | delta vs baseline |
|---|---:|---:|
| listwise 40 features | 0.8223 | -0.0013 |
| listwise + 3 pure-noise features | 0.8202 | -0.0034 |

The real listwise reranker beats the noise control by `+0.0021`, but both are
below the 34-column baseline.

## 5. Paired bootstrap and fold seeds (task 2.4)

Paired bootstrap over all 19,866 dialogs at fixed decision rules (baseline
threshold `0.260626` versus listwise margin `0`), 10,000 resamples, seed
`20261215`:

| quantity | value |
|---|---:|
| point delta | -0.001296 |
| bootstrap mean delta | -0.001303 |
| 95% interval | `[-0.008736, +0.006102]` |
| one-sided 95% lower bound | -0.007547 |
| P(delta > 0) | 0.3662 |

The direction is negative.

Dialog-level `StratifiedGroupKFold(n_splits=5, shuffle=True)` fold
reassignment with re-derived OOF features, fixed margin `0`:

| seed | baseline | listwise | delta |
|---|---:|---:|---:|
| 20261213 | 0.821506 | 0.819091 | -0.002416 |
| 20261214 | 0.824947 | 0.822332 | -0.002614 |
| 20261215 | 0.819652 | 0.820681 | +0.001029 |

Only one of three seeds is positive, so the fold-seed direction does not stay
positive.

## 6. Gate decision and rollback (task 2.5)

| condition | result | pass |
|---|---|---|
| fixed margin 0 macro gain >= `+0.005` | -0.0013 | no |
| no vertical drop over `0.003` | Services -0.0276 | no |
| selected margin at least baseline | 0.8249 vs 0.8236 | yes |
| paired-bootstrap direction positive | point -0.0013, P(>0)=0.366 | no |
| three fold seeds keep positive direction | 1/3 positive | no |

**Decision: fail, roll back.** The dialog-relative block, option-table
assembly, and listwise experiment runner were reverted from `features.py`,
`classifier.py`, `predict.py`, and `listwise_experiment.py`. The change stays
unshipped and unarchived; specs were not synced.

Post-revert verification:

- `python3 classifier.py --train-only` reproduces 34 ordered columns,
  threshold `0.260626`, OOF official macro-F1 `0.8236`, and the baseline
  per-vertical F1s above.
- `artifacts/tiny2-34` was not modified; its manifest still lists 34 ordered
  columns and the 11 baseline blocks. Manifest hash:
  `224e94aa29acc5ff4ced1777af9e37ac8e1b3af2e24a0a050ba70df6935f5dc5`.
- `python3 predict.py --selfcheck` passes. A full `data/test.csv` prediction
  against `artifacts/tiny2-34` on CUDA produced 3,349 rows and is
  byte-identical to the baseline `answer.csv` (`cmp` exit 0).

## 7. Validation protocol (task 2.6)

Every experiment command used `--train-only` or the train-only measurement
runner, which reads `data/train.csv` and `scores/tiny2_oof_train.csv` only. The
train-only classifier branch returns before the validation evaluation path;
the existing selfcheck val-recall fixture was unchanged by this change and no
validation score table or validation target entered any feature, fit, margin
threshold, or metric. Validation remains spent for the corrected tiny2
configuration at `0.8169`; no validation run was made for this experiment.
