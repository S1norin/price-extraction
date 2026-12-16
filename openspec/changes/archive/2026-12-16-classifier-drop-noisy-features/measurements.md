# Measurements (classifier-drop-noisy-features)

All numbers are train-only out-of-fold on the 19,876 train dialogs and 39,412
candidates, using the existing dialog-grouped 5-fold splits, tiny2 encoder
score table `scores/tiny2_oof_train.csv`, and the official Stepik macro-F1
metric. Validation was not read; `classifier.py --train-only` reported
`val evaluation skipped (protocol: once, final run)`.

## Pre-change baseline (34 columns, 11 blocks)

From `python3 classifier.py --train-only --skip-selfcheck`:

| metric | value |
|---|---:|
| selected global threshold | 0.260626 |
| fixed-threshold macro-F1 | 0.8236 |
| own-threshold macro-F1 | 0.8236 |
| Goods | 0.8919 |
| Transport | 0.8934 |
| Realty | 0.8390 |
| Services | 0.6701 |

Four-seed fixed-threshold macro-F1: seed `42` `0.8236`, `20261213`
`0.8229`, `20261214` `0.8206`, `20261215` `0.8226`.

## Pruned 29-column variant

From `python3 classifier.py --train-only --skip-selfcheck`:

| metric | value |
|---|---:|
| selected global threshold | 0.250790 |
| own-threshold macro-F1 | 0.8257 |
| Goods (own threshold) | 0.8931 |
| Transport (own threshold) | 0.8968 |
| Realty (own threshold) | 0.8421 |
| Services (own threshold) | 0.6706 |

At the fixed baseline threshold `0.260626` (seed `42`):

| metric | baseline | pruned | delta |
|---|---:|---:|---:|
| macro-F1 | 0.8236 | 0.8240 | +0.00039 |
| Goods | 0.8919 | 0.8936 | +0.0017 |
| Transport | 0.8934 | 0.8970 | +0.0036 |
| Realty | 0.8390 | 0.8404 | +0.0014 |
| Services | 0.6701 | 0.6650 | -0.0051 |

Four-seed fixed-threshold comparison:

| seed | baseline | pruned | delta |
|---:|---:|---:|---:|
| 42 | 0.8236 | 0.8240 | +0.00039 |
| 20261213 | 0.8229 | 0.8262 | +0.00332 |
| 20261214 | 0.8206 | 0.8235 | +0.00285 |
| 20261215 | 0.8226 | 0.8224 | -0.00022 |

Paired bootstrap over dialogs at fixed threshold `0.260626` (2,000 resamples,
seed `20261215`): point delta `+0.00039`, bootstrap mean `+0.00042`, 95% CI
`[-0.00311, +0.00387]`, `P(delta > 0) = 0.586`.

## Non-inferiority gate decision

- Macro non-inferiority `>= -0.003`: **passed** (`+0.00039`).
- No vertical drop `> 0.005`: **FAILED** because Services dropped by `0.0051`
  at the fixed threshold (`0.6701 -> 0.6650`).

The gate initially failed on the Services vertical-drop condition, and the
pruned code changes were reverted. After reviewing these measurements, the
user explicitly accepted the `0.0051` Services drop as a documented waiver
(0.0001 above the original `0.005` bar) and authorized continuing with the
29-column configuration. The other gate conditions pass: fixed-threshold
macro delta `+0.00039`, four-seed mean delta positive (`+0.0016`), and the
bootstrap interval includes zero but the point estimate is positive.
