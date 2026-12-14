# Measurements (classifier-official-metric)

All numbers are out-of-fold train on 19,876 dialogs and 39,412 candidates,
5-fold dialog-grouped cross-validation by `chat_id`, in the shipped 34-column
configuration (31 hand-crafted + 2 TF-IDF + tiny2 encoder column).

The official Stepik metric is per-vertical `F1 = 2*C/(P+T)` on exact string
match (`P` = dialogs answered with a price, `T` = dialogs whose gold target is
a price, `C` = identical answer and gold strings), macro-averaged over the
four verticals. The per-label F1 average is reported as a diagnostic only.

## 1. Train-side run (task 4.1)

Command:

```
python classifier.py --train-only --scores scores/tiny2_oof_train.csv
```

Result, 2026-12-14 15:52 +07:

| quantity | value |
|---|---|
| selected global threshold (official objective) | **0.300221** |
| official OOF macro-F1 | **0.8218** |
| unreconciled sweep macro at that threshold | 0.8218 |
| Goods F1 / P/T/C | 0.8929 / 1945/1921/1726 |
| Transport F1 / P/T/C | 0.9001 / 2987/2957/2675 |
| Realty F1 / P/T/C | 0.8369 / 1352/1339/1126 |
| Services F1 / P/T/C | 0.6572 / 563/560/369 |
| label-average macro-F1 (diagnostic) at 0.300221 | 0.7660 |

The threshold moved from the label-average optimum `0.035300` (which scored
`0.7929` official on val) to `0.300221`, as the change predicted. The
reconciled and unreconciled sweeps agree to four decimals, so the post-hoc
reconciliation rule is neutral here.

Two figures in the task text are from before `classifier-cross-candidate-features`
shipped, and this run differs from them for that reason, not because of the
metric change:

- Task 1.2 quotes the pre-change `--train-only` line as label macro `0.8002` at
  threshold `0.045506`; those are the 32-column numbers. On the current
  34-column matrix the same helper now prints `0.8047` at `0.035300`.
- Task 2.2 expects the official OOF macro in `[0.812, 0.815]`; that is the
  32-column official value `0.8134`. The 34-column matrix measures `0.8218`
  here, which agrees with the cross-candidate change's own record (`0.8210` at
  the fixed `0.298521` and `0.8212` at its exploration optimum `0.3148`).

Selfcheck prints the four metric fixtures and `selfcheck OK`:

```
official worked example: Goods P/T/C = 3/3/1 -> F1 = 0.333333, macro over 4 verticals = 0.083333  OK
official boundaries: wrong surface, false price, NONE-NONE  OK
label-average diagnostic on the same rows: macro = 0.093750 (official 0.083333)  OK
```

### A sweep bug found and fixed while measuring

The first run of the new sweep selected `-1.000000` with an unreconciled macro
of `0.9315`, which is impossible: at the all-pass extreme every dialog answers
a price. The cause was the old sweep's habit of staging candidate-less dialogs
as `(-1.0, NONE)` events. The per-label sweep ignored them because `NONE` was
just another label, but under the official counters they passed at the last
candidate threshold and incremented `C` as exact NONE-NONE matches, inflating
both `P` and `C`. The fix drops those phantom events and skips any `NONE` span
before the counters. A synthetic set with candidate-less dialogs then confirmed
that `threshold_search` returns the same threshold and macro as a brute-force
scan over the same candidate thresholds (`0.412939` at `0.040974` for both).

## 2. Validation (task 4.2)

Command, run once on 2026-12-14 15:55 +07:

```
python classifier.py --scores scores/tiny2_oof_train.csv --mlflow
```

The val path reused the tiny2 val table `scores/tiny2_val.csv` (6,405 joined
candidates) and refit the GBM on all train rows. The threshold was the frozen
`0.300221` selected on out-of-fold train above. MLflow run
`f546a735fe2e49c3807a582f54118909` in experiment `avito-price-classifier`,
tagged `metric_schema=official-stepik-v1`.

| quantity | val |
|---|---|
| threshold (frozen, official) | 0.300221 |
| official Stepik macro-F1 | **0.8210** |
| Goods F1 / P/T/C | 0.9160 / 316/315/289 |
| Transport F1 / P/T/C | 0.9134 / 733/745/675 |
| Realty F1 / P/T/C | 0.8254 / 158/157/130 |
| Services F1 / P/T/C | 0.6292 / 42/47/28 |
| label-average macro-F1 (diagnostic) | 0.7898 |

### Comparison the scoreboard prints

| number | metric | val |
|---|---|---|
| this configuration | official `2*C/(P+T)` at 0.300221 | **0.8210** |
| public non-BERT reference | official `2*C/(P+T)` | 0.817 |
| shipped 2026-12-13 config | label average at 0.045506 (proxy era) | 0.7710 |
| same val scores, proxy-era threshold 0.035300 | official `2*C/(P+T)` | 0.7929 |
| same val scores, fixed reference 0.298521 | official `2*C/(P+T)` | 0.8193 |

The official-optimal threshold transferred: the train-side estimate `0.8218`
lands at `0.8210` on val, a drop of 0.0008, against a +0.034 gap over the
proxy threshold's `0.7929` on the same answers. The label average at the same
answers is `0.7898`, below the official `0.8210`, so the two metrics disagree
about the ranking of the threshold but not about the winner here.

**Decision: ship, no rollback.** The official val macro `0.8210` is above both
the proxy-era `0.7710` and the public official reference `0.817`, so the
design's revert condition (official val below 0.7710) does not fire.

## 3. Rollback (task 5.4)

Restoring the per-label sweep and the old report helper confines the revert to
`classifier.py`: no data, feature or model artifact changed. The last
pre-change `--train-only --scores scores/tiny2_oof_train.csv` line on this
matrix is threshold `0.035300`, label macro `0.8047` (Goods `0.8506`,
Transport `0.8495`, Realty `0.8295`, Services `0.6894`). The task text's
`0.045506` / `0.8002` pair is the older 32-column state from before the
cross-candidate change.
