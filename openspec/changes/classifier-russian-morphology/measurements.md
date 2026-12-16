# Measurements — classifier-russian-morphology

Train-only measurement record for the Russian morphology candidate/parser change.
Validation targets are used only for the candidate-recall floor check in task
2.5; no validation metric evaluation is run during development.

## 1. Candidate recall (task 2.5)

Measured with `python3 candidate_recall.py` after the parser and candidate
matching changes, using the train-mined vocabulary only.

| split | old recall | new recall | floor |
|---|---:|---:|---:|
| train | 6649/6778 = 0.9810 | 6664/6778 = 0.9832 | 0.9810 |
| val | 1234/1264 = 0.9763 | 1243/1264 = 0.9834 | 0.9763 |

Per-vertical new recall:

| vertical | train | val |
|---|---:|---:|
| Goods | 1904/1921 = 0.9912 | 312/315 = 0.9905 |
| Transport | 2919/2958 = 0.9868 | 733/745 = 0.9839 |
| Realty | 1294/1339 = 0.9664 | 153/157 = 0.9745 |
| Services | 547/560 = 0.9768 | 45/47 = 0.9574 |

Candidate counts (deduplicated per dialog by span text):

| split | old candidates | new candidates | old word-only | new word-only |
|---|---:|---:|---:|---:|
| train | 39412 | 34836 | 7164 | 2064 |
| val | 6429 | 5663 | 1184 | 310 |

Both floors pass. The median candidates per priced train dialog is 2.

## 2. Classic CPU OOF diagnostic (task 3.1)

`python3 classifier.py --classic --train-only --skip-selfcheck`, train only:

- candidates: `34836` (new candidate set), positives `6664`, dialogs `19866`
- selected global NONE threshold: `0.184080`
- official OOF macro-F1: `0.7843` (unreconciled sweep `0.7832`)
- per-vertical OOF F1: Goods `0.8680` (P/T/C `2026/1921/1713`), Transport
  `0.8807` (`3063/2957/2651`), Realty `0.8007` (`1421/1339/1105`), Services
  `0.5878` (`682/560/365`)
- label-average diagnostic macro-F1: `0.7492`

Previous classic baseline on the old candidate set (same path, no encoder):
threshold `0.276316`, macro `0.7918` (`Goods 0.8683`, `Transport 0.8806`,
`Realty 0.8189`, `Services 0.5997`). Validation was not read in this run.

## 3. Encoder OOF tables (task 3.2)

Both tables were generated on a Colab T4 with the current morphology code,
which produces `34836` candidate rows and `34719` unique candidate locations on
train. Both tables have one row per unique candidate location, folds `0..4`,
zero fold-map mismatches, encoder `tiny2`, and scores in `[0, 1]`. Validation
metrics were not evaluated.

| table | path | rows / unique keys | score range | truncation | sha256 |
|---|---|---:|---|---|---|
| morphology reference | `scores/tiny2_morph_oof_train.csv` | 34719 / 34719 | `[1.98e-06, 0.99988]` | 3 truncated, 16 cls_fallback | `01d23758...2dff385` |
| role arm | `scores/tiny2_morph_role_oof_train.csv` | 34719 / 34719 | `[1.05e-06, 0.99985]` | 6 truncated, 20 cls_fallback | `5a21d3d3...670f53f` |

The existing `scores/tiny2_oof_train.csv`, `scores/tiny2_val.csv`,
`models/tiny2_fulltrain.pt`, and `artifacts/tiny2-29` were not overwritten.

## 4. Fixed-threshold evaluation (task 3.3)

Paired evaluation at fixed threshold `0.250790` on OOF train only:

| metric | shipped baseline | morphology reference | morphology + role markers |
|---|---:|---:|---:|
| official macro-F1 | 0.8257 | 0.8149 | 0.8233 |
| Goods | 0.8931 | 0.8848 | 0.8927 |
| Transport | 0.8968 | 0.8951 | 0.8950 |
| Realty | 0.8421 | 0.8287 | 0.8441 |
| Services | 0.6706 | 0.6510 | 0.6615 |
| label-average macro | 0.7781 | 0.7651 | 0.7793 |

Deltas: morphology versus baseline `-0.0108` macro (`Goods -0.0084`,
`Transport -0.0017`, `Realty -0.0134`, `Services -0.0196`); role arm versus
morphology `+0.0084` macro (`Goods +0.0079`, `Transport -0.0001`,
`Realty +0.0154`, `Services +0.0105`); combined versus baseline `-0.0023`.
Old versus new candidate counts: `39412` rows / `39294` unique locations
versus `34836` rows / `34719` unique locations.

Paired bootstrap over 19,866 dialogs (10,000 resamples, seed `20261215`):

| comparison | point delta | mean delta | 95% CI | P(delta > 0) |
|---|---:|---:|---|---:|
| morphology vs baseline | -0.01077 | -0.01079 | `[-0.01833, -0.00324]` | 0.0022 |
| role arm vs morphology | +0.00844 | +0.00839 | `[+0.00110, +0.01561]` | 0.9888 |

Three fold-seed runs (`StratifiedGroupKFold`, re-derived OOF features, fixed
threshold `0.250790`):

| seed | baseline | morphology | role arm | morph vs baseline | role vs morph |
|---:|---:|---:|---:|---:|---:|
| 20261213 | 0.820804 | 0.808017 | 0.819673 | -0.012787 | +0.011657 |
| 20261214 | 0.824583 | 0.811863 | 0.821419 | -0.012720 | +0.009556 |
| 20261215 | 0.819947 | 0.809743 | 0.822424 | -0.010205 | +0.012681 |

## 5. Gate decisions (task 3.4)

| condition | morphology vs baseline | pass | role arm vs morphology | pass |
|---|---|---|---|---|
| macro gain >= `+0.005` at fixed threshold | -0.0108 | no | +0.0084 | yes |
| no vertical drop over `0.003` | Goods -0.0084, Realty -0.0134, Services -0.0196 | no | Transport -0.0001 | yes |
| paired-bootstrap direction positive | point -0.0108, P(>0)=0.0022 | no | point +0.0084, P(>0)=0.9888 | yes |
| three fold seeds positive | 0/3 | no | 3/3 | yes |

**Decision: morphology gate fails, roll back.** The role-marker arm passes its
pre-registered comparison against the unprefixed morphology reference, but the
sequential rule requires morphology to pass first. Task 3.5 does not fire;
validation, checkpoint, and bundle rebuild are not run.

## 6. Post-hoc threshold diagnostic (not part of the gate)

After the gate failed, each table's own OOF-selected threshold was checked as
a secondary diagnostic only; the pre-registered gate stays at fixed `0.250790`.

| configuration | own threshold | own macro | delta vs baseline |
|---|---:|---:|---:|
| baseline | 0.250790 | 0.8257 | 0 |
| morphology reference | 0.275722 | 0.8157 | -0.0100 |
| morphology + role markers | 0.270892 | 0.8236 | -0.0021 |

At own thresholds, paired bootstrap: morphology vs baseline point `-0.00997`,
95% CI `[-0.01768, -0.00261]`, `P(>0)=0.0055`; combined role arm vs baseline
point `-0.00207`, 95% CI `[-0.00964, +0.00552]`, `P(>0)=0.2967`; role arm vs
morphology point `+0.00790`, 95% CI `[+0.00060, +0.01500]`, `P(>0)=0.9836`.
Threshold tuning does not lift either morphology configuration above the
shipped baseline.

## 7. Rollback verification (task 3.6)

Because the morphology gate failed, the candidate-generation and feature
normalization changes were rolled back to the shipped behavior. The dependency
policy, runtime guard, and manifest metadata changes (`model_family =
sklearn_histgb`, recorded `pymorphy3 == 2.0.6`) remain in place; the shipped
candidate generator does not use the morphology parser.

- `candidate_recall.py` restored to the pre-change hash
  `51a19b8dc886fee098186fb44e6ad16f2dbc20dcc1deef8ac375c6d216271859`.
- Shipped recall restored: train `6649/6778 = 0.9810`, val `1234/1264 = 0.9763`.
- `python3 classifier.py --train-only --skip-selfcheck` reproduces `29`
  columns, threshold `0.250790`, OOF official macro-F1 `0.8257` (`Goods 0.8931`,
  `Transport 0.8968`, `Realty 0.8421`, `Services 0.6706`).
- `python3 predict.py --selfcheck` passes.
- Existing shipped artifacts kept their hashes: `scores/tiny2_oof_train.csv`
  `a9259691...ae65b4`, `scores/tiny2_val.csv` `04e56216...e8474837`,
  `models/tiny2_fulltrain.pt` `4fe02989...3cea0`, `answer.csv`
  `b325227f...27cf97a`, `artifacts/tiny2-29/manifest.json` `f115a0e8...`.
- The two new OOF tables remain as ignored measurement artifacts:
  `scores/tiny2_morph_oof_train.csv` and
  `scores/tiny2_morph_role_oof_train.csv`. Validation was not evaluated for
  either morphology configuration.
