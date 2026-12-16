# Measurements (classifier-ownership-features)

All numbers are out-of-fold train on 19,866 dialogs and 39,412 candidates,
5-fold dialog-grouped cross-validation by `chat_id`, using the official Stepik
macro metric (`F1 = 2*C/(P+T)` per vertical, macro over `Goods`, `Transport`,
`Realty`, `Services`) with the shipped surface-style reconciliation. No
validation evaluation was run.

## 1. Baseline (task 1.1)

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

## 2. 37-column ownership run (task 2.1)

Command:

```
python3 classifier.py --train-only --mlflow
```

MLflow run `d11a370303704ad1961389c11b068cfe` in `avito-price-classifier`.
The feature matrix was 37 columns; the selected threshold moved to
**0.343209**, official OOF macro-F1 **0.8248**, label-average diagnostic
0.7629.

| vertical | F1 | P/T/C |
|---|---:|---|
| Goods | 0.8945 | 1907/1921/1712 |
| Transport | 0.8965 | 2955/2957/2650 |
| Realty | 0.8403 | 1310/1339/1113 |
| Services | 0.6679 | 554/560/372 |

At its own threshold the macro gain over the baseline is `+0.0012`; that is
below the `+0.005` gate and does not override the fixed-threshold check below.

## 3. Fixed-threshold and own-threshold comparison (task 2.2)

| metric | baseline (34) | ownership (37) | delta |
|---|---:|---:|---:|
| official macro at fixed `0.260626` | 0.8236 | **0.8220** | **-0.0015** |
| Goods | 0.8919 | 0.8924 | +0.0005 |
| Transport | 0.8934 | 0.8948 | +0.0014 |
| Realty | 0.8390 | 0.8400 | +0.0010 |
| Services | 0.6701 | 0.6610 | **-0.0091** |
| label macro at fixed `0.260626` | 0.7725 | 0.7729 | +0.0003 |
| official macro at own threshold | 0.8236 @ 0.260626 | 0.8248 @ 0.343209 | +0.0012 |

Fixed-threshold `P/T/C` for the ownership run: Goods `1972/1921/1737`,
Transport `3015/2957/2672`, Realty `1361/1339/1134`, Services
`611/560/387`.

The fixed-threshold macro is negative (`-0.0015`), and Services drops
`0.0091` absolute, exceeding the no-vertical-drop limit of `0.003`.

## 4. Noise-column control (task 2.3)

Three pure-noise Gaussian candidate columns (`noise_1`, `noise_2`, `noise_3`,
seed `20261215`) were appended through the same Stage 2 `BlockSpec` mechanism
to the 34-column baseline, producing a 37-column matrix. Same folds, same GBM
settings.

| matrix (37 cols) | fixed `0.260626` macro | delta vs baseline | own threshold | own macro |
|---|---:|---:|---:|---:|
| 34-column baseline | 0.8236 | | 0.260626 | 0.8236 |
| +3 ownership columns | 0.8220 | -0.0015 | 0.343209 | 0.8248 |
| +3 pure-noise columns | 0.8203 | -0.0032 | 0.321432 | 0.8218 |

The real block sits `+0.0017` above the noise matrix at the fixed threshold,
but both 37-column matrices are below the 34-column baseline: the block does
not clear the gate against the baseline or the noise floor.

## 5. Paired bootstrap and three fold seeds (task 2.4)

Paired bootstrap over all 19,866 dialogs at fixed threshold `0.260626`,
10,000 resamples, seed `20261215`:

| quantity | value |
|---|---:|
| point delta | -0.001547 |
| bootstrap mean delta | -0.001542 |
| 95% interval | `[-0.004845, +0.001730]` |
| one-sided 95% lower bound | -0.004333 |
| P(delta > 0) | 0.1757 |

The fixed-threshold delta is negative and does not stay positive; the
bootstrap interval spans zero with a negative point estimate.

Three-seed fold reassignment with `StratifiedGroupKFold(n_splits=5,
shuffle=True, random_state=seed)`, OOF matrices re-derived for each seed, same
GBM settings, fixed threshold `0.260626`:

| seed | baseline | ownership (37) | delta |
|---|---:|---:|---:|
| 20261213 | 0.821557 | 0.821697 | +0.000140 |
| 20261214 | 0.821988 | 0.822772 | +0.000784 |
| 20261215 | 0.822103 | 0.819483 | -0.002620 |

Only two of three seeds are positive and the third is negative; none clears
the `+0.005` bar, so the fixed-threshold delta does not keep a positive sign.

## 6. Gate decision and rollback (task 2.5)

| condition | result | pass |
|---|---|---|
| fixed-threshold macro gain >= `+0.005` | -0.0015 | no |
| no vertical drop over `0.003` | Services -0.0091 | no |
| real block beats noise floor | +0.0017 over noise, but -0.0015 vs baseline | no |
| paired-bootstrap direction positive | point -0.0015, P(>0)=0.176 | no |
| three fold seeds keep positive delta | 2/3 positive, one negative | no |

**Decision: fail, roll back.** The full three-column block did not pass the
gate, so leave-one-out was not run. The ownership block code
(`OWNERSHIP_FEATURES`, the two Stage 2 blocks, their builders and selfcheck
updates) was reverted from `features.py`, `classifier.py`, and `predict.py`.
The change stays unshipped and unarchived; specs were not synced.

Post-revert verification:

- `python3 classifier.py --train-only` reproduces 34 ordered columns,
  threshold `0.260626`, and OOF official macro-F1 `0.8236` with the baseline
  per-vertical F1s above.
- `artifacts/tiny2-34` was not modified: manifest still lists 34 ordered
  columns and the 11 baseline blocks (no ownership blocks). Its manifest hash
  is `224e94aa29acc5ff4ced1777af9e37ac8e1b3af2e24a0a050ba70df6935f5dc5`.
- `python3 predict.py --selfcheck` passes. A full `data/test.csv` prediction
  against `artifacts/tiny2-34` on CUDA produced 3,349 rows and is
  byte-identical to the baseline `answer.csv` (`cmp` exit 0).

## 7. Validation protocol (task 2.6)

Every experiment command used `--train-only` or the train-only measurement
script that reads `data/train.csv` and `scores/tiny2_oof_train.csv` only. The
train-only classifier branch returns before the validation evaluation path;
no validation score table was joined and no validation target entered any
feature, fit, threshold, or metric. The existing selfcheck val-recall fixture
was not modified by this change and does not evaluate val targets.
Validation remains spent for the corrected tiny2 configuration at `0.8169`;
no validation run was made for this experiment.
