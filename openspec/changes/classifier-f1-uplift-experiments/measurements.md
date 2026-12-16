# Measurements (classifier-f1-uplift-experiments)

All experiment numbers are out-of-fold train on 19,876 dialogs and 39,412
candidates, 5-fold dialog-grouped cross-validation by `chat_id`, using the
official Stepik macro metric (`F1 = 2*C/(P+T)` per vertical, macro over
`Goods`, `Transport`, `Realty`, `Services`) with the shipped surface-style
reconciliation unless an arm explicitly changes it. Validation was not
evaluated; it remains spent at `0.8169`.

## 1. Baseline (tasks 1.1-1.4)

Commands:

```
python3 classifier.py --train-only
python3 uplift_experiments.py --arm baseline
```

Both reproduce 34 ordered columns, threshold `0.260626`, OOF official
macro-F1 `0.8236` (`Goods 0.8919`, `Transport 0.8934`, `Realty 0.8390`,
`Services 0.6701`), label-average diagnostic `0.7725`.

### Baseline OOF error audit

| outcome | Goods | Transport | Realty | Services | Total |
|---|---:|---:|---:|---:|---:|
| exact match | 1732 | 2666 | 1131 | 391 | 5920 |
| false price on NONE dialog | 133 | 146 | 120 | 168 | 567 |
| wrong price value on priced dialog | 78 | 170 | 90 | 43 | 381 |
| same value, wrong surface text | 20 | 29 | 16 | 6 | 71 |
| priced target answered NONE | 91 | 93 | 102 | 120 | 406 |
| NONE answered NONE | 2920 | 2886 | 3097 | 3628 | 12531 |
| **total dialogs** | **4974** | **5990** | **4556** | **4356** | **19876** |

## 2. Track A: surface-preserving candidates and reconciliation

Surface variant fixtures in `candidate_recall.py` cover `5 т.`, `300тыс.`,
`7000₽`, `2500 руб.`, and `40 тыс рублей`; existing candidate spans remain
available and train candidate recall does not decrease (`0.9810 -> 0.9811`).
Extended surface-style mining/count fixtures pass for the same forms.

Primary fixed-threshold result for the extended reconciliation arm (baseline
candidate set): macro `0.8214` (`-0.0022`), per vertical Goods `0.8919`,
Transport `0.8917`, Realty `0.8353`, Services `0.6667`; bootstrap point
delta `-0.0022` (`P(>0)=0.003`); 25 answers changed, 5 recovered, 17 lost.
Fold-seed deltas: `20261213 -0.00169`, `20261214 -0.00172`,
`20261215 -0.00120`. Gate fails.

## 3. Track B: vertical-aware scoring

| arm | fixed macro | delta | Goods | Transport | Realty | Services | own macro | bootstrap | noise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.8236 | | 0.8919 | 0.8934 | 0.8390 | 0.6701 | 0.8236 | | |
| B1 vertical one-hot | 0.8230 | -0.0006 | 0.8908 | 0.8950 | 0.8413 | 0.6650 | 0.8246 | -0.0006 | 0.8252 |
| B2 fold-local weights | 0.8239 | +0.0003 | 0.8924 | 0.8965 | 0.8407 | 0.6661 | 0.8254 | +0.0003 | n/a |
| B3 combined | 0.8213 | -0.0023 | 0.8923 | 0.8975 | 0.8354 | 0.6598 | 0.8224 | -0.0023 | 0.8228 |

Fold-seed deltas: B1 `+0.00020, -0.00535, +0.00119`; B2
`+0.00223, -0.00201, +0.00116`; B3 `+0.00142, -0.00319, +0.00139` for
seeds `20261213, 20261214, 20261215`. All variants fail the gate.

## 4. Track C: LightGBM binary and ensemble models

| arm | fixed macro | delta | Goods | Transport | Realty | Services | own macro | bootstrap | noise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.8236 | | 0.8919 | 0.8934 | 0.8390 | 0.6701 | 0.8236 | | |
| C1 LightGBM binary | 0.8230 | -0.0006 | 0.8940 | 0.8963 | 0.8386 | 0.6632 | 0.8243 | -0.0006 | 0.8213 |
| C2 seed-averaged LightGBM | 0.8230 | -0.0006 | 0.8940 | 0.8963 | 0.8386 | 0.6632 | 0.8243 | -0.0006 | 0.8213 |
| C3 sklearn+LightGBM ensemble | 0.8241 | +0.0005 | 0.8946 | 0.8954 | 0.8398 | 0.6667 | 0.8251 | +0.0005 | 0.8218 |

C1 and C2 are identical because the default LightGBM configuration has no
random sampling; seed averaging does not create diversity. Fold-seed deltas:
C1/C2 `+0.00146, -0.00215, -0.00186`; C3 `+0.00147, -0.00084, +0.00215`.
All variants fail the gate.

## 5. Track D: stronger text providers

| arm | profile (context, dialog) | fixed macro | delta | Goods | Transport | Realty | Services | own macro | bootstrap | noise |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | word, word | 0.8236 | | 0.8919 | 0.8934 | 0.8390 | 0.6701 | 0.8236 | | |
| D1 | word_char, word | 0.8228 | -0.0008 | 0.8946 | 0.8991 | 0.8364 | 0.6609 | 0.8237 | -0.0008 | 0.8203 |
| D2 | word, word_char_reg | 0.8256 | +0.0020 | 0.8935 | 0.8957 | 0.8412 | 0.6718 | 0.8260 | +0.0020 | 0.8203 |
| D3 | word_char, word_char_reg | 0.8258 | +0.0022 | 0.8935 | 0.8968 | 0.8380 | 0.6747 | 0.8270 | +0.0022 | 0.8203 |

Fold-seed deltas for seeds `20261213, 20261214, 20261215`:

| arm | seed deltas |
|---|---|
| D1 | `+0.00047, -0.00069, +0.00360` |
| D2 | `+0.00280, -0.00106, +0.00352` |
| D3 | `+0.00135, -0.00265, +0.00637` |

No D variant clears the `+0.005` fixed-threshold gate, and none keeps a
positive fold-seed direction across all three seeds.

## 6. Track E: encoder upgrade

### E1 ModernBERT OOF table

Initially blocked when the Colab workflow returned `Service Unavailable`
(`HTTP 503`) and the local GPU was occupied. A later run with the local GPU
free completed the existing 3-epoch OOF scorer successfully and wrote
`scores/modernbert_oof_train.csv` (hash
`70d3db5d0224bcad0bd664a484a65fe06520271e0f86582a67600f9c4fd3adab`). The
table has 39,294 unique location keys matching the tiny2 table, zero fold-map
mismatches, scores in `[6.9e-9, 0.999906]`, and leaves
`scores/tiny2_oof_train.csv` and `scores/tiny2_val.csv` untouched.

| metric | baseline tiny2 | ModernBERT | delta |
|---|---:|---:|---:|
| fixed `0.260626` macro | 0.8236 | **0.8419** | **+0.0183** |
| Goods | 0.8919 | 0.9100 | +0.0182 |
| Transport | 0.8934 | 0.9132 | +0.0198 |
| Realty | 0.8390 | 0.8526 | +0.0136 |
| Services | 0.6701 | 0.6917 | +0.0216 |
| own threshold | 0.260626 | 0.293604 | |
| own macro | 0.8236 | 0.8432 | +0.0196 |

Bootstrap over dialogs: point delta `+0.01828`, mean `+0.01830`, 95%
interval `[+0.01024, +0.02661]`, `P(delta > 0)=1.0`. Fold-seed deltas:
`20261213 +0.02320` (`0.8215 -> 0.8447`), `20261214 +0.01555`
(`0.8249 -> 0.8405`), `20261215 +0.02413` (`0.8197 -> 0.8438`), all positive.
E1 clears every primary gate condition.

### E2 dialog-level auxiliary objective

Implemented `--aux-weight 0.3` with train-only dialog labels from the same
encoding pass and generated `scores/tiny2_dialogaux_oof_train.csv` locally.
The new table has 39,294 unique candidate keys, zero fold mismatches against
the classifier fold map, scores in `[1.4e-6, 0.99985]`, and leaves
`scores/tiny2_oof_train.csv` and `scores/tiny2_val.csv` untouched.

Primary fixed-threshold result: macro `0.8256` (`+0.0020`), Goods `0.8980`,
Transport `0.8984`, Realty `0.8411`, Services `0.6649` (Services drops
`0.0051`, over the `0.003` limit); own threshold `0.311641` gives `0.8276`
(`+0.0040`); bootstrap point delta `+0.0020` (`P(>0)=0.740`); fold-seed
deltas `+0.00188, +0.00048, +0.00184` (all three positive). E2 fails the
primary gate on macro gain and on the Services vertical drop.

## 7. Combined gate and final decision

Shared gate summary (primary fixed-threshold `0.260626`):

| arm | macro delta | max vertical drop | bootstrap | fold seeds | noise check | pass |
|---|---:|---:|---|---|---|---|
| A extended surface | -0.00220 | 0.00371 | negative | 0/3 positive | n/a | no |
| B1 vertical one-hot | -0.00057 | 0.00513 | negative | 2/3 positive | does not beat noise | no |
| B2 fold-local weights | +0.00034 | 0.00399 | positive | 2/3 positive | n/a | no |
| B3 combined | -0.00231 | 0.01025 | negative | 2/3 positive | does not beat noise | no |
| C1 LightGBM binary | -0.00058 | 0.00689 | negative | 1/3 positive | beats noise | no |
| C2 seed-averaged LightGBM | -0.00058 | 0.00689 | negative | 1/3 positive | beats noise | no |
| C3 sklearn+LightGBM ensemble | +0.00051 | 0.00343 | positive | 2/3 positive | beats noise | no |
| D1 context word+char | -0.00084 | 0.00915 | negative | 2/3 positive | beats noise | no |
| D2 dialog word+char_reg | +0.00198 | 0.00000 | positive | 2/3 positive | beats noise | no |
| D3 combined providers | +0.00217 | 0.00100 | positive | 2/3 positive | beats noise | no |
| E1 ModernBERT | +0.01828 | 0.00000 | positive (CI excludes 0) | 3/3 positive | n/a | **yes** |
| E2 dialog auxiliary | +0.00200 | 0.00515 | positive | 3/3 positive | n/a | no |

At the earlier measurement point no arm passed, so the experiment code was
reverted and the baseline was restored. The later GPU rerun of E1 ModernBERT
then cleared the full gate with a `+0.01828` fixed-threshold macro gain, all
four verticals improving, a bootstrap interval excluding zero, and all three
fold seeds positive. E1 is the sole passing arm; no combination with failed
arms is justified. The shipped default has not yet been switched or the
prediction bundle rebuilt, because adoption requires a full-train ModernBERT
checkpoint and a separate validation-budget decision; the current shipped
34-column tiny2 baseline and `artifacts/tiny2-34` remain intact. Both new
experiment tables (`scores/tiny2_dialogaux_oof_train.csv` and
`scores/modernbert_oof_train.csv`) are retained as ignored measurement
artifacts; existing score tables and the encoder checkpoint were not modified.

Post-revert verification:

- `python3 classifier.py --train-only` reproduces 34 ordered columns, threshold
  `0.260626`, OOF official macro-F1 `0.8236`, and the baseline per-vertical
  F1s above.
- `artifacts/tiny2-34` is untouched: manifest hash
  `224e94aa29acc5ff4ced1777af9e37ac8e1b3af2e24a0a050ba70df6935f5dc5`,
  34 ordered feature names and the 11 baseline blocks.
- `scores/tiny2_oof_train.csv` and `scores/tiny2_val.csv` retain their
  pre-experiment hashes, `models/tiny2_fulltrain.pt` is unchanged, and no
  protected path has a tracked diff.
- `python3 predict.py --selfcheck` passes. A full `data/test.csv` prediction
  against `artifacts/tiny2-34` on CUDA produced 3,349 rows and is
  byte-identical to the baseline `answer.csv` (`cmp` exit 0).
- Validation was never evaluated during the experiments and remains spent at
  `0.8169`.
