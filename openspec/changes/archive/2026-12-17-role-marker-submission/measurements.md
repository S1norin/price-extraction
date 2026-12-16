# Measurements (role-marker-submission)

All validation numbers below come from the single frozen-threshold evaluation
required by this change. No threshold or configuration tuning followed the
validation result.

## 1. Role-marker submission evidence (task 4.1)

### OOF train comparison (29-column matrix, same folds)

| metric | baseline tiny2-29 @ `0.250790` | role tiny2-29 @ fixed `0.250790` | role tiny2-29 @ own `0.311380` |
|---|---:|---:|---:|
| official macro-F1 | 0.8257 | 0.8236 | **0.8269** |
| Goods | 0.8931 | 0.8948 | 0.8957 |
| Transport | 0.8968 | 0.8991 | 0.9010 |
| Realty | 0.8421 | 0.8394 | 0.8430 |
| Services | 0.6706 | 0.6610 | 0.6679 |

Own-threshold OOF counts: Goods `1942/1921/1730`, Transport
`2983/2957/2676`, Realty `1337/1339/1128`, Services `566/560/376`
(P/T/C). Label-average macro diagnostic `0.7727`; official macro `0.8269`.

The pre-registered fixed-threshold gate in
`encoder-speaker-role-conditioning/measurements.md` failed: macro delta
`-0.0021` (bar `+0.005`), Services delta `-0.0096` (limit `0.003`), paired
bootstrap over 19,866 dialogs (10,000 resamples, seed `20261215`) point delta
`-0.002090`, 95% interval `[-0.008891, +0.004582]`, `P(delta > 0) = 0.2744`,
and only 2/3 fold seeds positive.

Role prefixes increase truncation from 3 dialogs / 8 `cls_fallback` candidates
(baseline tiny2) to 6 dialogs / 13 `cls_fallback` candidates; the validation
role pass also reports `truncated=6 cls_fallback=13` versus baseline val
`truncated=3 cls_fallback=8`. The role scoring semantics and truncation rule
are unchanged.

### Explicit gate waiver

The user explicitly chose to adopt role-conditioned `tiny2-29` at its
OOF-selected threshold `0.311380` as the main submission configuration and to
waive the pre-registered fixed-threshold gate. This is a post-hoc threshold
selection relative to the historical fixed `0.250790` gate. The historical
negative record in
`openspec/changes/encoder-speaker-role-conditioning/measurements.md` is kept
unchanged; both OOF points (`0.8236` at fixed `0.250790`, `0.8269` at own
`0.311380`), the bootstrap CI spanning zero, the Services movement, and the
truncation counts are reported alongside the submission decision.

### Single validation evaluation (frozen threshold `0.311380`)

Command run once:

```
python classifier.py \
  --bert-scores scores/tiny2_role_oof_train.csv \
  --bert-val-scores scores/tiny2_role_val.csv
```

The run re-selected the OOF threshold `0.311380`, reproduced OOF official
macro-F1 `0.8269` (`Goods 0.8957`, `Transport 0.9010`, `Realty 0.8430`,
`Services 0.6679`), joined 6,405 validation encoder scores, and reported one
official validation result at the frozen threshold:

| split / vertical | official F1 | P/T/C |
|---|---:|---:|
| val macro | **0.8263** | |
| Goods | 0.9079 | 315/315/286 |
| Transport | 0.9085 | 730/745/670 |
| Realty | 0.8220 | 152/157/127 |
| Services | 0.6667 | 40/47/29 |

Val label-average macro diagnostic `0.7875`. These values are reported as-is
and were not used to retune the threshold or configuration. No validation
evaluation was run for the unprefixed `artifacts/tiny2-29` configuration in
this change; its reproducibility remains an OOF/train-only check.

## 2. Artifact provenance and rollback evidence (task 4.2)

### New role artifacts

| artifact | rows / keys | sha256 |
|---|---:|---|
| `scores/tiny2_role_val.csv` | 6,405 rows / 6,405 unique candidate-location keys (same keys as `scores/tiny2_val.csv`), encoder `tiny2`, fold `-1`, score range `[1.1431e-05, 0.999532]` | `23fd2ff2f40b69678d67cc4d8dc2aee80e9fa40ea8f27f14efec79d62b30dda9` |
| `models/tiny2_role_fulltrain.pt` | saved before val scoring in `scores/tiny2_role_val.log` | `fc942118daa698bd9404d8c51e847ad32d11b718594626a3d00a21d54f6c3fcb` |
| `artifacts/tiny2-role-29/manifest.json` | 29 features, 10 blocks, encoder `tiny2` with `role_markers: true`, threshold `0.311380` | `3eb908974939f59b9e8d3d63c11421eeb25d79a55b6c5af4a88897240ffb12d3` |
| `artifacts/tiny2-role-29/classifier.joblib` | fitted final GBM, providers, style preference | `1b97a8cf314f9ce9cce9912110018a8d185f4e14b9a7fafaced85231c1f5fda6` |
| `artifacts/tiny2-role-29/encoder.pt` | copied role full-train checkpoint | `fc942118daa698bd9404d8c51e847ad32d11b718594626a3d00a21d54f6c3fcb` |
| `answer.csv` | 3,349 rows, 3,349 unique `chat_id`, exact `chat_id,target_price` header, 2,153 `NONE`, 100 answers changed vs old answer | `ec70cbe91f56c3f5629ef8c4a38c68a584044f0f8169bcc3a8fd938abd4dc34b` |

Training log for task 2.1 shows `[val] saved the full-train encoder to
models/tiny2_role_fulltrain.pt` before `[val] wrote 6429 rows to
scores/tiny2_role_val.csv` (6,405 unique candidate locations after the
writer's duplicate-location deduplication).

### Pre-change / rollback hashes (unchanged after this change)

| artifact | sha256 |
|---|---|
| `scores/tiny2_oof_train.csv` | `a9259691610d6b9e19e9e5663d2bcc3f0a304aaa3dcf9c759a512ef890ae65b4` |
| `scores/tiny2_val.csv` | `04e562162d3d718d952a3ab6796d3cd86699025caad11b502d0819b6e8474837` |
| `models/tiny2_fulltrain.pt` | `4fe02989ce77315435f93b75afe5d5757bcbd846c67ff7789c89bdc9bcd3cea0` |
| `artifacts/tiny2-29/manifest.json` | `f115a0e8f2126684ff6317ced36f03b0eed91f4ec21211d6d3bbaad26737317a` |
| `artifacts/tiny2-29/classifier.joblib` | `5a68c2dcb05b682a790f0702e943454da4d30049a17e59a43e540acbc9c4239b` |
| `artifacts/tiny2-29/encoder.pt` | `4fe02989ce77315435f93b75afe5d5757bcbd846c67ff7789c89bdc9bcd3cea0` |
| old `answer.csv` (before replacement) | `b325227fcb994a8bc3da37964e34e33d70025386e16871c89bf3aa41627cf97a` |

The old `answer.csv` was reproduced byte-identically from
`artifacts/tiny2-29` before replacement:

```
python predict.py --input data/test.csv --output /tmp/old_answer_check.csv \
  --artifacts artifacts/tiny2-29 --device auto
sha256sum answer.csv /tmp/old_answer_check.csv  # both b325227f...27cf97a
```

### Parity verification results

| check | command | result |
|---|---|---|
| role parity | `python bert_span_scorer.py --parity-check --role-markers --model models/tiny2_role_fulltrain.pt --parity-table scores/tiny2_role_val.csv --device cpu --sample 10` | 10 dialogs, 16 rows, `max_abs_diff=0.00000002` (`<= 0.0001`) OK |
| unprefixed parity | `python bert_span_scorer.py --parity-check --device cpu --sample 10` | 10 dialogs, 16 rows vs `scores/tiny2_val.csv` with `models/tiny2_fulltrain.pt`, `max_abs_diff=0.00000018` (`<= 0.0001`) OK |
| live test-slice parity | `predict.run_batch` on `common.SHOWCASE["test_slice"]` with `artifacts/tiny2-role-29` role bundle (`role_markers=True`) vs full `answer.csv` | 5 dialogs, 10 candidates, all answers matched |
