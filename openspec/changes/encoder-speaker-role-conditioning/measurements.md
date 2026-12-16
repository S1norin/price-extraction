# Measurements (encoder-speaker-role-conditioning)

All numbers are out-of-fold train only, on 19,876 train dialogs (19,866 unique
`chat_id`) and 39,412 candidates, using the existing dialog-grouped 5-fold
split and the official Stepik macro-F1 metric (`F1 = 2*C/(P+T)` per vertical,
macro over `Goods`, `Transport`, `Realty`, `Services`). Validation targets
were not read or evaluated.

## 1. Role-conditioned tiny2 OOF table (task 2.1)

The role-conditioned table was produced on a Colab T4 with the role-marker
path (now exposed as `--role-markers`; runner: torch `2.14.1+cu130`,
transformers `5.22.1`, scikit-learn `1.9.0`, pandas `3.0.3`, numpy `2.4.6`):

```
python bert_span_scorer.py --oof tiny2 --role-markers \
  --out scores/tiny2_role_oof_train.csv
```

Role markers are the literal Russian prefixes `Покупатель: ` for buyer messages
and `Продавец: ` for seller messages, applied by `assemble_dialog` when the
role-marker option is enabled. The default encoder path stays unprefixed.

| property | baseline `scores/tiny2_oof_train.csv` | role `scores/tiny2_role_oof_train.csv` |
|---|---:|---:|
| rows | 39,294 | 39,294 |
| unique location keys | 39,294 | 39,294 |
| fold-map mismatches | 0 | 0 |
| score range | `[7.2e-7, 0.99990]` | `[6.1e-7, 0.99985]` |
| sha256 | `a9259691...ae65b4` | `980ce8ce...72268e83` |

The role table has the same 39,294 location keys as the baseline table, so it
is one row per classifier candidate location with the unchanged score-table
schema. `scores/tiny2_oof_train.csv` and `scores/tiny2_val.csv`
(sha256 `04e56216...e8474837`) kept their pre-experiment hashes.

Truncation counts from the two OOF logs:

| table | truncated dialogs | `cls_fallback` candidates |
|---|---:|---:|
| baseline tiny2 | 3 | 8 |
| role-conditioned tiny2 | 6 | 13 |

The role prefixes push three more dialogs past the 2,048-token tiny2 ceiling
into the existing head-plus-tail truncation rule.

## 2. Fixed-threshold OOF result at `0.250790` (task 2.2)

Evaluated with the 29-column tiny2-29 classifier matrix (same folds, same GBM
settings `max_iter=300`, `learning_rate=0.06`, `random_state=42`):

| metric | baseline tiny2-29 | role-conditioned | delta |
|---|---:|---:|---:|
| official macro-F1 | 0.8257 | 0.8236 | **-0.0021** |
| Goods | 0.8931 | 0.8948 | +0.0016 |
| Transport | 0.8968 | 0.8991 | +0.0023 |
| Realty | 0.8421 | 0.8394 | -0.0027 |
| Services | 0.6706 | 0.6610 | **-0.0096** |

Baseline P/T/C: Goods `1962/1921/1734`, Transport `3011/2957/2676`, Realty
`1371/1339/1141`, Services `612/560/393`. Role-conditioned P/T/C: Goods
`1984/1921/1747`, Transport `3029/2957/2691`, Realty `1382/1339/1142`,
Services `620/560/390`. Label-average macro (diagnostic): baseline 0.7781,
role 0.7833.

### Paired bootstrap over dialogs

10,000 resamples over all 19,866 train dialogs, seed `20261215`, fixed
threshold `0.250790`:

| quantity | value |
|---|---:|
| point delta | -0.002090 |
| bootstrap mean delta | -0.002102 |
| 95% interval | `[-0.008891, +0.004582]` |
| P(delta > 0) | 0.2744 |

The bootstrap direction is negative.

### Three fold-seed runs

Dialog-level `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)`
with re-derived OOF features, same GBM settings, fixed threshold `0.250790`:

| seed | baseline | role | delta |
|---:|---:|---:|---:|
| 20261213 | 0.820804 | 0.824681 | +0.003877 |
| 20261214 | 0.824583 | 0.824278 | -0.000305 |
| 20261215 | 0.819947 | 0.824580 | +0.004632 |

Only two of three seeds are positive, and no seed reaches the `+0.005` bar.

## 3. Gate decision and rollback (task 2.3)

| condition | result | pass |
|---|---|---|
| macro gain >= `+0.005` at fixed threshold | -0.0021 | no |
| no vertical drop over `0.003` | Services -0.0096 (Realty -0.0027) | no |
| paired-bootstrap direction positive | point -0.0021, P(>0)=0.274 | no |
| three fold seeds keep positive direction | 2/3 positive, one negative | no |

**Decision: fail, roll back.** The role-conditioned encoder is not adopted.
Task 3.1 does not fire. The shipped tiny2-29 configuration remains the default:
the role-marker option is off by default in `bert_span_scorer.py`, and
`scores/tiny2_oof_train.csv`, `scores/tiny2_val.csv`,
`models/tiny2_fulltrain.pt`, `artifacts/tiny2-29`, and `answer.csv` are
unchanged. The role-conditioned table stays as an ignored measurement artifact
at `scores/tiny2_role_oof_train.csv`.

Rollback verification:

- `python3 classifier.py --train-only --skip-selfcheck` reproduces 29 columns,
  threshold `0.250790`, OOF official macro-F1 `0.8257` (`Goods 0.8931`,
  `Transport 0.8968`, `Realty 0.8421`, `Services 0.6706`).
- `python3 predict.py --selfcheck` passes.
- `python3 bert_span_scorer.py --parity-check --device cpu --sample 10`
  reproduces `scores/tiny2_val.csv` with `max_abs_diff=0.00000018`.
- `answer.csv` sha256 is unchanged (`b325227f...27cf97a`), and validation was
  not evaluated for the role-conditioned configuration.

## 4. Post-hoc own-threshold diagnostic (not part of the gate)

After the gate failed, the role-conditioned table's own OOF-selected threshold
was checked as a secondary diagnostic only; the pre-registered gate remains
the fixed `0.250790` comparison. `threshold_search` selects `0.311380` for the
role-conditioned table (`0.250790` for the baseline):

| metric at own threshold | baseline @ `0.250790` | role @ `0.311380` | delta |
|---|---:|---:|---:|
| official macro-F1 | 0.8257 | 0.8269 | +0.0012 |
| Goods | 0.8931 | 0.8957 | +0.0026 |
| Transport | 0.8968 | 0.9010 | +0.0042 |
| Realty | 0.8421 | 0.8430 | +0.0010 |
| Services | 0.6706 | 0.6679 | -0.0028 |

Paired bootstrap over 19,866 dialogs at those own thresholds (10,000
resamples, seed `20261215`): point delta `+0.00124`, 95% CI
`[-0.00572, +0.00824]`, `P(delta > 0)=0.6522`. The gain is below the `+0.005`
gate bar and the interval spans zero, so the fixed-threshold decision stands:
role conditioning fails, and the shipped tiny2-29 path stays unchanged.
