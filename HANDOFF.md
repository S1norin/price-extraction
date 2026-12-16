# HANDOFF — staged feature builder in features.py (bundle v2)

## Current state (2026-12-17, change role-marker-submission: role-conditioned tiny2-29 submission)
The current submission is role-conditioned `tiny2-29` at threshold `0.311380`
(bundle `artifacts/tiny2-role-29`; old `artifacts/tiny2-29` stays untouched for
rollback). The bundle
manifest records `encoder.role_markers: true`, and `predict.py` validates that
optional boolean (missing means false) and applies the buyer `Покупатель: ` and
seller `Продавец: ` prefixes during live scoring. Old bundles without the field
remain loadable with unprefixed scoring. `classifier.py --role-markers` is
accepted only for encoder artifact saving (`--save-artifacts`) and is rejected
with `--classic` or without artifact saving.

Role artifacts are `scores/tiny2_role_val.csv` (6,405 unique val candidate
locations, same keys as the baseline val table; sha256 `23fd2ff2...b30dda9`),
`models/tiny2_role_fulltrain.pt` (saved before val scoring; sha256
`fc942118...f6c3fcb`), `artifacts/tiny2-role-29` (29 features, 10 blocks,
encoder `tiny2`, `role_markers: true`, threshold `0.311380`), and the regenerated
root `answer.csv` (3,349 rows, 2,153 NONE, 100 answers changed vs the previous
answer; sha256 `ec70cbe9...4dc34b`). The old `answer.csv` sha256 is
`b325227f...27cf97a` and remains reproducible byte-identically from
`artifacts/tiny2-29`.

OOF train at the own-selected threshold `0.311380` reaches official macro-F1
`0.8269` (`Goods 0.8957`, `Transport 0.9010`, `Realty 0.8430`, `Services
0.6679`). The pre-registered fixed-threshold gate still failed on this
configuration at `0.250790`: OOF `0.8236` (`-0.0021`), Services `0.6610`
(`-0.0096`), paired-bootstrap 95% CI `[-0.008891, +0.004582]` with
`P(delta > 0)=0.2744`, and 2/3 fold seeds positive. The user explicitly waived
that gate and adopted the post-hoc OOF-selected threshold; the historical
negative record in `openspec/changes/encoder-speaker-role-conditioning/` is
unchanged. Role prefixes increase truncation to 6 dialogs / 13 `cls_fallback`
candidates (baseline 3 / 8).

The single frozen-threshold validation evaluation for this configuration was
run once and reported official macro-F1 `0.8263` (`Goods 0.9079`, `Transport
0.9085`, `Realty 0.8220`, `Services 0.6667`; label-average diagnostic
`0.7875`). It is recorded as-is in
`openspec/changes/role-marker-submission/measurements.md` and was not used to
retune anything. Role parity against `scores/tiny2_role_val.csv` with
`models/tiny2_role_fulltrain.pt` matched at `max_abs_diff=0.00000002`; the
unprefixed parity check against `scores/tiny2_val.csv` still matches at
`0.00000018`. Rollback artifacts `artifacts/tiny2-29`,
`scores/tiny2_oof_train.csv`, `scores/tiny2_val.csv`, and
`models/tiny2_fulltrain.pt` are untouched and keep their pre-change hashes.

## Previous state (2026-12-16, change classifier-russian-morphology: measured negative, rolled back)
The Russian numeral parser and morphology candidate experiment was implemented,
measured on OOF train, failed its pre-registered gate, and was rolled back.
The shipped candidate generator and feature normalization are the
pre-morphology behavior again (`candidate_recall.py` restored to pre-change
sha256 `51a19b8d...`): train recall `6649/6778 = 0.9810`, val recall
`1234/1264 = 0.9763`. The classic CPU diagnostic with the new candidates reached
threshold `0.184080` and macro `0.7843` (`Goods 0.8680`, `Transport 0.8807`,
`Realty 0.8007`, `Services 0.5878`).

The two new ignored encoder OOF tables are `scores/tiny2_morph_oof_train.csv`
(sha256 `01d23758...2dff385`; 34,719 unique locations; truncation 3,
cls_fallback 16) and `scores/tiny2_morph_role_oof_train.csv`
(sha256 `5a21d3d3...670f53f`; 34,719 locations; truncation 6, cls_fallback 20).
At fixed threshold `0.250790`: morphology reference `0.8149` (`Goods 0.8848`,
`Transport 0.8951`, `Realty 0.8287`, `Services 0.6510`) versus shipped baseline
`0.8257` (`-0.0108`; bootstrap 95% CI `[-0.01833, -0.00324]`; 0/3 fold seeds
positive). Morphology plus `--role-markers` reached `0.8233`, which is `+0.0084`
over the morphology reference and passes that comparison (all three fold seeds
positive, bootstrap CI `[+0.00110, +0.01561]`), but is still `-0.0023` below the
shipped baseline. Own-threshold diagnostics also stayed below baseline:
morphology 0.8157 at `0.275722` (`-0.0100`), combined 0.8236 at `0.270892`
(`-0.0021`; bootstrap CI `[-0.00964, +0.00552]`). The morphology gate failed
on every condition, so task 3.5 did not fire and validation was not evaluated.

Dependency infrastructure from the change remains in place: `pymorphy3 ==
2.0.6` is installed and recorded in bundle manifests, `model_family =
sklearn_histgb` is recorded, the runtime guard enforces CPU-only/torch-free
paths while permitting optional boosting libraries, and the default model
family is still scikit-learn `HistGradientBoostingClassifier`. Rollback
verification: `python3 classifier.py --train-only --skip-selfcheck` reproduces
29 columns, threshold `0.250790`, and OOF official macro-F1 `0.8257`;
`python3 predict.py --selfcheck` passes; old score tables, checkpoint,
`artifacts/tiny2-29`, and `answer.csv` kept their pre-change hashes. Full
numbers are in `openspec/changes/classifier-russian-morphology/measurements.md`.

## Previous state (2026-12-16, change encoder-speaker-role-conditioning: measured negative, rolled back)
The encoder gained an opt-in `--role-markers` dialog-assembly path that prefixes
buyer messages with `Покупатель: ` and seller messages with `Продавец: `.
Message spans point to the original message text after the prefix, so
`msg_index`, `local_start`, and `local_end` join keys are unchanged. The
default encoder path remains unprefixed; the change's encoder selfcheck and
`--smoke tiny2` cover both modes, prefixed truncation, and local-offset
preservation.

The role-conditioned tiny2 OOF table is `scores/tiny2_role_oof_train.csv`
(sha256 `980ce8ce...72268e83`), 39,294 rows and unique location keys matching
the baseline table, zero fold mismatches, scores in `[6.1e-7, 0.99985]`.
Truncation counts moved from 3 dialogs / 8 `cls_fallback` candidates (shipped
tiny2) to 6 / 13 (role-conditioned). `scores/tiny2_oof_train.csv` and
`scores/tiny2_val.csv` kept their hashes. Full numbers are in
`openspec/changes/encoder-speaker-role-conditioning/measurements.md`.

At fixed threshold `0.250790` the role-conditioned table scored OOF official
macro-F1 `0.8236` versus baseline `0.8257` (`-0.0021`): Goods `0.8948`,
Transport `0.8991`, Realty `0.8394`, Services `0.6610` (`-0.0096` Services
drop). Paired bootstrap over 19,866 dialogs (10,000 resamples, seed
`20261215`) gave point delta `-0.0021`, 95% CI `[-0.0089, +0.0046]`,
`P(delta > 0)=0.274`. Fold seeds `20261213`, `20261214`, `20261215` gave
deltas `+0.00388`, `-0.00031`, `+0.00463`. The gate failed on macro gain,
vertical drop, bootstrap direction, and fold-seed direction.

Rollback state at the time: the shipped path stayed on 29-column tiny2-29 with
`scores/tiny2_oof_train.csv`, `models/tiny2_fulltrain.pt`, `artifacts/tiny2-29`,
and unchanged `answer.csv` (sha256 `b325227f...27cf97a`).
`python3 classifier.py --train-only --skip-selfcheck` reproduces threshold
`0.250790` and OOF official macro-F1 `0.8257`; `predict.py --selfcheck` passes;
`bert_span_scorer.py --parity-check --device cpu --sample 10` matches
`scores/tiny2_val.csv` at `max_abs_diff=0.00000018`. Validation was not
evaluated for the role-conditioned configuration at that time; it was later
evaluated once under `role-marker-submission` (see current state). No
dependency or model-family change was introduced.

## Previous state (2026-12-16, change classifier-drop-noisy-features: 29-column tiny2 bundle)
The classifier feature matrix was pruned from 34 columns / 11 blocks to 29
columns / 10 blocks by removing five dead or noisy columns:
`is_phone`, `excl_delivery`, `seller_counter`, `ends_in_hesitation`, and
`third_party_quote` (the whole `deal_candidate_flags` block). The obsolete
phone guard was removed from numeric normalization, so long prices such as
`7500000` stay numeric. Seller acceptance and rejection now match with word
boundaries, so `Пока нет` / `быстрый интернет` no longer fire embedded
substrings. The matrix has 26 hand-crafted columns, 2 stage-2 probability
columns, and 1 encoder score: 29 default / 28 classic columns.

The train-only OOF non-inferiority audit measured fixed-threshold `0.260626`
macro `0.8240` (`+0.00039` vs the old 34-column baseline `0.8236`), with
Goods `0.8936`, Transport `0.8970`, Realty `0.8404`, Services `0.6650`.
At its own OOF threshold `0.250790` the selected macro is `0.8257` with
Goods `0.8931`, Transport `0.8968`, Realty `0.8421`, Services `0.6706`.
Services dropped `0.0051` at the fixed threshold, `0.0001` over the design
limit; this was explicitly accepted by the user as a documented waiver in
`openspec/changes/classifier-drop-noisy-features/measurements.md`.
Four-seed fixed deltas were `+0.00039`, `+0.00332`, `+0.00285`, `-0.00022`;
paired bootstrap 95% CI `[-0.00311, +0.00387]`.

The new bundle is `artifacts/tiny2-29` (29 features, 10 blocks, threshold
`0.250790`). `answer.csv` was regenerated with it (3,349 rows, 2,104 NONE,
21 answers changed versus `artifacts/tiny2-34`). Validation was **not** run
for this configuration; the historical `0.8169` belongs to the previous
34-column configuration and is not a validation score for `tiny2-29`.
`artifacts/tiny2-34`, score tables, and encoder checkpoints remain untouched
for rollback. `features.py` and `predict.py` selfchecks pass; affected report
notebooks were executed without errors.

## Previous state (2026-12-15, change classifier-f1-uplift-experiments: ModernBERT E1 clears gate)
Five experiment tracks were implemented behind a train-only OOF scaffold and
measured at fixed threshold `0.260626` against the `0.8236` baseline. Tracks
A-D and E2 failed the pre-registered gate; ModernBERT E1 later ran on the
free GPU and cleared every gate condition. Experiment code was reverted from
`candidate_recall.py`, `classifier.py`, `features.py`, and
`bert_span_scorer.py`; `uplift_experiments.py` was removed. The change stays
open in `openspec/changes/classifier-f1-uplift-experiments/` with the full
record in its `measurements.md`, and was not synced or archived.

- Track A extended surface reconciliation: `0.8214` (`-0.0022`), recovered 5
  but lost 17 answers; all three fold seeds negative.
- Track B vertical-aware: best B2 weights `0.8239` (`+0.0003`); B1 one-hot
  `0.8230`, B3 combined `0.8213`; Services/vertical-drop and seed checks failed.
- Track C LightGBM: C1/C2 `0.8230`, C3 sklearn+LightGBM ensemble `0.8241`
  (`+0.0005`); default LightGBM was deterministic across C2 seeds; gate failed.
- Track D text providers: D1 `0.8228`, D2 `0.8256` (`+0.0020`), D3 `0.8258`
  (`+0.0022`); D2/D3 beat noise and had positive bootstrap, but missed `+0.005`
  and fold-seed direction (2/3 positive).
- Track E encoder: E1 ModernBERT ran successfully once the local GPU was free
  and wrote `scores/modernbert_oof_train.csv` (39,294 keys, zero fold
  mismatches). At fixed threshold `0.260626` it reached **0.8419** macro
  (`+0.01828`): Goods `0.9100`, Transport `0.9132`, Realty `0.8526`, Services
  `0.6917`; own threshold `0.293604` gives `0.8432`; bootstrap delta `+0.01828`
  with 95% interval `[+0.01024, +0.02661]`; fold-seed deltas `+0.02320`,
  `+0.01555`, `+0.02413`, all positive. E2 tiny2 dialog auxiliary produced
  `scores/tiny2_dialogaux_oof_train.csv` and `0.8256` (`+0.0020`) but failed
  the gate on Services drop `0.0051` and fixed gain.

Rollback verification: `python3 classifier.py --train-only` reproduces 34
columns, threshold `0.260626`, and OOF `0.8236`. `artifacts/tiny2-34`,
`scores/tiny2_oof_train.csv`, `scores/tiny2_val.csv`, and
`models/tiny2_fulltrain.pt` are unchanged; `predict.py --selfcheck` passes and
a full CUDA `data/test.csv` prediction is byte-identical to `answer.csv`
(3,349 rows). Both experiment-only ignored tables
(`scores/tiny2_dialogaux_oof_train.csv` and
`scores/modernbert_oof_train.csv`) are retained as measurement artifacts.
Validation was never evaluated and remains spent at `0.8169`. ModernBERT
adoption still requires a separate full-train checkpoint/rebuild and
validation-budget decision.

## Previous state (2026-12-15, change classifier-dialog-none-reranker: measured negative, rolled back)
The dialog-relative Stage 4 features (5 columns, 39-column default / 33-column
classic), the synthetic `NONE` option table, and the LightGBM `4.7.0` listwise
reranker experiment were implemented, measured on OOF train only, and rejected
by the pre-registered gate. The experiment code was reverted from `features.py`,
`classifier.py`, and `predict.py`, and `listwise_experiment.py` was removed.
The change stays open in `openspec/changes/classifier-dialog-none-reranker/`
with the full record in its `measurements.md`, and was not synced or archived.

- LightGBM binary control: 39-column fixed-threshold `0.260626` macro `0.8283`
  vs baseline `0.8236` (`+0.0047`), with a `+0.0036` library delta over the
  39-column sklearn variant (`0.8246`, `+0.0011`). Neither cleared `+0.005`.
- Listwise reranker at fixed margin `0`: macro `0.8223` (`-0.0013`), Services
  `0.6425` (`-0.0276`, over the `0.003` vertical-drop limit). Own margin
  `-0.286227` gave `0.8249` (`+0.0014`) but still dropped Services by `0.0218`.
- Three pure-noise option features scored `0.8202` (`-0.0034`); the real
  listwise model beat noise by `+0.0021` but stayed below baseline.
- Paired bootstrap over 19,866 dialogs (10,000 resamples, seed `20261215`):
  delta `-0.0013`, 95% interval `[-0.0087, +0.0061]`, `P(delta > 0)=0.366`.
- Fold seeds `20261213`, `20261214`, `20261215`: deltas `-0.00242`,
  `-0.00261`, `+0.00103`; only one of three is positive.

Baseline rollback verification: `python3 classifier.py --train-only`
reproduces 34 columns, threshold `0.260626`, and OOF official macro-F1
`0.8236`. `artifacts/tiny2-34` was left untouched (34-column manifest, 11
baseline blocks), `predict.py --selfcheck` passes, and a full `data/test.csv`
prediction on CUDA is byte-identical to `answer.csv` (3,349 rows). LightGBM
remains installed as an unused experimental package; the shipped path does
not import it. Validation was not evaluated and remains spent at `0.8169`.

## Previous state (2026-12-15, change classifier-ownership-features: measured negative, rolled back)
The three ownership columns (`retold_price_dialog`, `role_inverted_buyer`,
`matches_seller_quote`) were implemented as two Stage 2 blocks, measured on
OOF train only, and rejected by the pre-registered gate. The block changes
were reverted from `features.py`, `classifier.py`, and `predict.py`; the
change stays open in `openspec/changes/classifier-ownership-features/` with
the full record in its `measurements.md`, and was not synced or archived.

- Fixed threshold `0.260626`: 37-column official macro `0.8220` vs baseline
  `0.8236` (delta `-0.0015`); Services fell `0.6701 -> 0.6610` (`-0.0091`),
  over the `0.003` vertical-drop limit.
- Own selected threshold `0.343209`: `0.8248` (`+0.0012` vs baseline), below
  the `+0.005` gate and secondary to the fixed-threshold result.
- Three pure-noise columns cost `-0.0032` at the fixed threshold; the real
  block beat the noise floor by `+0.0017` but still lost to the baseline.
- Paired bootstrap over 19,866 dialogs (10,000 resamples, seed `20261215`):
  delta `-0.0015`, 95% interval `[-0.0048, +0.0017]`, `P(delta > 0)=0.176`.
- Fold seeds `20261213`, `20261214`, `20261215`: deltas `+0.00014`,
  `+0.00078`, `-0.00262`; the sign did not stay positive.

Baseline rollback verification: `python3 classifier.py --train-only`
reproduces 34 columns, threshold `0.260626`, and OOF official macro-F1
`0.8236`. `artifacts/tiny2-34` was left untouched (34-column manifest, 11
baseline blocks), `predict.py --selfcheck` passes, and a full `data/test.csv`
prediction on CUDA is byte-identical to `answer.csv` (3,349 rows). Validation
was not evaluated and remains spent at `0.8169` for the corrected tiny2
configuration. The rebuild command for the unchanged baseline bundle remains
`python classifier.py --train-only --save-artifacts artifacts/tiny2-34`.

## Previous state (2026-12-15, change classifier-feature-builder)
The feature pipeline is now a root-level `features.py` module with one-way imports:
`features.py` imports only `candidate_recall.py`, pandas, numpy, scikit-learn, and the
standard library; `classifier.py` imports `features`; `predict.py` imports both and
`bert_span_scorer.py`. `features.py` owns the label-free candidate and dialog blocks,
named text views, fitted providers, the block registry, provider-state validation, and
`align_external_scores`; `classifier.py` owns training, threshold search, selection,
MLflow, and bundle persistence.

The builder stages are: Stage 1 candidate blocks (`numeric_shape`, `lexical_frames`,
`seller_reaction`, `dialog_rank`, `deal_span`), Stage 2 dialog/candidate context blocks
(`dialog_deal_state`, `deal_candidate_flags`, `cross_candidate_flags`), Stage 3 fitted
providers and external scores (`context_score`, `dialog_prior`, `encoder_score`), and a
Stage 4 derived listwise block contract. Classic mode resolves the same registry with the
encoder provider unavailable by dependency, keeping the 33-column matrix.

Prediction bundles are now `price-prediction-bundle-v2`: the manifest records ordered
`blocks` and `feature_names`, while `classifier.joblib` carries `feature_state` with
`vocab`, `priors`, and block-keyed `providers`. v1 bundles are rejected with an explicit
rebuild message. Rebuild with:

```bash
python classifier.py --train-only --save-artifacts artifacts/tiny2-34
```

The rebuilt bundle matched the pre-refactor run exactly: threshold `0.260626`, OOF
official macro-F1 `0.8236`, 34 ordered columns, and the full `data/test.csv` prediction
is byte-identical to the saved baseline `answer.csv` (3,349 rows). The classic path
emitted 33 columns and skipped encoder-dependent blocks. No validation evaluation was
run for this refactor; val remains spent for the corrected tiny2 configuration (`0.8169`).
Score tables and `models/tiny2_fulltrain.pt` were not modified.

## Previous state (2026-12-14 22:00, commit 877e441)
The BERT truncation bug is fixed and both tiny2 score tables were regenerated
with the corrected code. `bert_span_scorer.encode_dialogs` had an inverted
`intact` flag: kept head/tail spans lost their token indices (all fell back to
`[CLS]`) and dropped-middle spans got bogus overlap indices. The hard-trim
branch also crashed on tuple records. Both bugs are fixed, with a selfcheck
fixture at `[selfcheck 1.3b]`. The val join now rejects a score table whose
encoder differs from the train table (`check_val_table_encoder`).

| quantity | OOF train | val |
|---|---|---|
| selected threshold (frozen) | 0.300221 -> 0.260626 | 0.260626 |
| official macro-F1 | **0.8236** | **0.8169** |
| Goods | 0.8919 | 0.9151 |
| Transport | 0.8934 | 0.9091 |
| Realty | 0.8390 | 0.8328 |
| Services | 0.6701 | 0.6105 |
| label-average macro (diagnostic) | 0.7725 | 0.8032 |

MLflow run `aff24882762a43998314eea6f38e62a5` is the single val run for this
corrected configuration, evaluated once at clean commit `877e441`. Val is now
spent for this configuration: do not run it again. Val dropped 0.8210 ->
0.8169 compared with the buggy tables; OOF rose 0.8218 -> 0.8236. The corrected
val is 0.0001 below the public non-BERT reference 0.817.

Regenerated artifacts: `scores/tiny2_oof_train.csv` (39,294 rows, 8
`n_span_tokens=0`), `scores/tiny2_val.csv` (6,405 rows, 16 zero-token rows,
including 16 of 27 for chat `98657370683`), `models/tiny2_fulltrain.pt`, and
`artifacts/tiny2-34` (threshold `0.260626`). Parity check passed with
`max_abs_diff=0.00000012`. `answer.csv` was refreshed (3,349 rows, 105 answers
changed versus the old bundle).

The record below is the superseded pre-fix state; its 0.8210 val number came
from the buggy score tables.

## Superseded record: official Stepik metric (2026-12-14 16:05)
The OpenSpec change `classifier-official-metric` is implemented, measured,
confirmed by its one validation run, synced into
`openspec/specs/candidate-classification/spec.md`, and archived under
`openspec/changes/archive/2026-12-14-classifier-official-metric/`. All 17 tasks
are checked.

`classifier.py` now tunes and reports the task's own metric: per vertical
`F1 = 2*C/(P+T)` on exact string match (`P` = dialogs answered with a price,
`T` = priced gold dialogs, `C` = exact matches), macro-averaged over the four
verticals. The threshold sweep keeps its sorted-event structure but carries
four counters per vertical instead of one counter per distinct price string.
The per-label F1 average stays as a diagnostic under explicit `*_label_*`
names and no longer decides anything. MLflow runs carry the tag
`metric_schema=official-stepik-v1`.

| quantity | OOF train | val |
|---|---|---|
| selected threshold (frozen) | 0.300221 | 0.300221 |
| official macro-F1 | **0.8218** | **0.8210** |
| Goods | 0.8929 | 0.9160 |
| Transport | 0.9001 | 0.9134 |
| Realty | 0.8369 | 0.8254 |
| Services | 0.6572 | 0.6292 |
| label-average macro (diagnostic) | 0.7660 | 0.7898 |

The threshold moved from the label-average optimum `0.035300` to `0.300221`.
The official-optimal threshold transferred (0.8218 train -> 0.8210 val), and
the val official number is above the public non-BERT reference `0.817` and the
proxy-era `0.7710`. MLflow run `f546a735fe2e49c3807a582f54118909` is the single
val run for this configuration. Full record, including the comparison table:
`openspec/changes/classifier-official-metric/measurements.md`.

## Batch prediction artifacts (`classifier-batch-prediction`)

`classifier.py --train-only --save-artifacts <dir>` builds a self-contained
prediction bundle without reading validation. Rebuild the shipped tiny2 bundle
from the existing train score table and checkpoint with:

```bash
python classifier.py --train-only \
  --save-artifacts artifacts/tiny2-34

# Encoder overrides when the table/checkpoint live elsewhere:
#   --bert-scores <train-table> --bert-model <checkpoint>
```

The bundle holds `manifest.json` (34 ordered feature names, threshold
`0.260626` after the truncation fix, encoder `tiny2`, candidate vocabulary, library versions),
`classifier.joblib` (final GBM, both full-fit TF-IDF/LR helpers, priors,
style table), and `encoder.pt` (112 MB checkpoint). `artifacts/` is gitignored
and regenerated when a grammar, score table, or model changes.

## Encoder default path (`classifier-encoder-default`)

`classifier.py` now defaults to the 34-column encoder path using
`scores/tiny2_oof_train.csv`; the validation table is derived as
`scores/tiny2_val.csv` and the artifact checkpoint defaults to
`models/tiny2_fulltrain.pt`. `--classic` is the explicit 33-column fallback.
The encoder flags are `--bert-scores`, `--bert-val-scores`, and `--bert-model`;
the former `--scores`, `--val-scores`, and `--encoder-model` names are removed.
If the default table is missing, the run stops with the expected path, the
`bert_span_scorer.py` generation command, and the `--classic` alternative.
`scores/`, `models/`, and `artifacts/` stay gitignored.

Batch prediction uses the live encoder and writes the task CSV:

```bash
python predict.py --input data/test.csv --output answer.csv \
  --artifacts artifacts/tiny2-34 --device auto
```

## What was fixed on the way, so it is not re-discovered
- The first version of the official sweep selected `-1.000000` with an
  unreconciled macro of `0.9315`. Cause: candidate-less dialogs were staged as
  `(-1.0, NONE)` events by the old per-label sweep, and under the official
  counters they passed at the last candidate threshold and counted as exact
  NONE-NONE matches, inflating `P` and `C` together. Fixed by dropping those
  phantom events and skipping any `NONE` span before the counters. A synthetic
  check now asserts the sweep equals a brute-force scan over the same
  candidate thresholds.
- Two numbers in the change's task text predate the cross-candidate change and
  do not match the current matrix: the label-average `--train-only` line is
  `0.8047` at `0.035300` (not `0.8002` at `0.045506`, which were the 32-column
  figures), and the official OOF macro is `0.8218` (not the `[0.812, 0.815]`
  band written for the 32-column matrix). Recorded in `measurements.md`.

## What is next

1. Val is spent for the corrected tiny2 configuration. Do not evaluate val
   again to chase the 0.8169 result; any new configuration needs a fresh
   protocol decision.
2. `classifier-bert-span-scorer` task `4.2` (modernbert OOF table) is still
   unmeasured. Any encoder comparison should now be reported under the
   official metric with the corrected truncation code. Colab was unavailable
   on 2026-12-14 (0.00 compute units, HTTP 503 on assign); the local GPU had
   about 5.4 GB free beside llama-server, enough for tiny2.
3. Optional refactor: extract one base-row builder shared by
   `classifier.py` and `predict.py`, and centralize the expected feature list
   and encoder registry. It must reproduce threshold `0.260626` and OOF
   `0.8236` before being kept.
4. `source_change` in the MLflow params and tags still says
   `classifier-deal-closure` in every run; it has been stale since the
   cross-candidate change. It is unrelated to the metric work and was left
   untouched.

## The score column and the two encoders
| | `cointegrated/rubert-tiny2` | `deepvk/RuModernBERT-base` |
|---|---|---|
| parameters | 12M | 150M |
| ceiling | 2,048 | 8,192 |
| train dialogs truncated | 3 | 0 |
| OOF official macro-F1 | **0.8218** (34 cols, this run) | not measured |
| val official macro-F1 | **0.8210** | not measured |

`DeepPavlov/rubert-base-cased-conversational` was dropped: it ships no
`tokenizer.json`, so `AutoTokenizer.from_pretrained` fails on transformers 5.22
and a fast tokenizer built from its `vocab.txt` returned `[UNK]` throughout.

## What was fixed on the way in the score column
- The join key is the **message-local** offset from `dialog_candidates_pos`
  (`local_start`/`local_end`), never `start - msg_start`. Head-and-tail
  truncation shifts the dialog-global offsets but not the message-local ones,
  and the earlier version wrote 12 negative keys for tail spans.
- A span whose characters fall in the dropped middle of a truncated dialog
  still emits a table row, scoring from `[CLS]` pooling, so the table row count
  always equals the classifier's candidate count (16 rows on tiny2).
- `SpanScorer` must be in **eval mode** when scoring. A freshly loaded model
  defaults to train mode, so dropout stayed active and the same weights gave
  different tables; `load_model` and `score_examples` both force `eval()`.
- A single wide dialog OOMs eager attention no matter how batches are split,
  which is what `--max-width` is for. `expandable_segments` caused a
  `c10::Error` core dump and is not used.

## Verified constraints
- `classifier.py` runs with the joined column and with `torch` and
  `transformers` genuinely unimportable; the lightgbm/xgboost/catboost
  assertion still holds. No import line changed in this change.
- `data/` is untouched and `candidate_recall.py` is byte-identical; the
  pipeline stays three root-level modules; the NONE threshold is still one
  global value with no per-vertical branch.
- Recall floors intact: train 0.9810, val 0.9763.
- `--skip-selfcheck` still bypasses the selfcheck fixtures.

---

# Earlier history (kept as the record)

## The residual cleanup was reverted (2026-12-13)
- Measured variants sat between 0.7430 and 0.7527 OOF macro-F1, and the final
  one (threshold 0.009476, 34 matrix columns) put all four verticals below
  their floors: Goods 0.8098, Transport 0.8011, Realty 0.7602, Services 0.6007.
  Adding columns and tightening the candidate grammar did not buy F1.
- Revert state: `candidate_recall.py` and `misses.csv` are back at HEAD, and
  `classifier.py` is back to the 29-name feature list (29 hand-crafted plus 2
  TF-IDF = 31 matrix columns). The accept-precision layer, the two refusal
  columns, `junk_span`, `REFUSE_WORDS` and the task 1.1/2.1/2.2/3.x selfcheck
  fixtures are gone.
- The revert is verified by exact reproduction, not by tuning:
  `python classifier.py --train-only` prints threshold 0.016413, OOF train
  macro-F1 0.7529 (unreconciled 0.7460), Goods 0.8142, Transport 0.8108,
  Realty 0.7681, Services 0.6186, OOF range [0.0002, 0.9900] — matching MLflow
  run `7d761fb2bf5648b89408e97f7884ae76` and `/tmp/full_run2.log` line for
  line, selfcheck output included. Val was not evaluated during the revert.
- Correction to the residual design doc: the deal-structure accept scan is
  word-aware (`ACCEPT_PATTERNS` through `_has_accept`), not bare `ACCEPT_WORDS`
  substring. The shipped selfcheck fixture for dialog 27319964664 proves it:
  the buyer writes "Покупала за 3800", and a bare "ок" substring test clears
  `no_buyer_ack` where the fixture asserts `no_buyer_ack = 1`.
- The variant run `540dd608b06343f4a34e87c751f9173c` (val macro 0.7683,
  threshold 0.009476, logged 2026-12-13 19:24) is a discarded config, not the
  shipped one. It is the only val evaluation spent on a non-shipped config.

## Shipped numbers (config B, the narrow reconciliation rule)
- OOF train macro-F1 0.7529 (the 0.7460 the sweep printed before the
  2026-12-13 fix excluded the ~6598 no-candidate dialogs from its denominator;
  the honest reconciled number is 0.7529 and the printed/logged number now
  comes from the same row-level macro the val path uses; threshold selection
  itself stays on unreconciled scores, per design decision 3).
- val macro-F1 0.7710 (evaluated exactly once for this config, 2026-12-13,
  /tmp/full_run2.log): Goods 0.8430, Transport 0.8423, Realty 0.7676,
  Services 0.6312. Threshold frozen at 0.016413.
- The superseded wide rule (0.7460 OOF / 0.7578 val) was backfilled as a
  tagged historical run, marked superseded.

## MLflow integration (what changed in classifier.py)
- `--mlflow` on the command line logs one run per `python classifier.py`
  execution (train-only or train+val) in experiment `avito-price-classifier`
  (id 37 on https://mlflow.sinorin.ru). Params: stage, n_features=31, folds,
  GBM hyperparams, reconciliation mode, train/eval split, source change.
  Metrics: OOF train macro-F1 + 4 per-vertical OOF F1s, the frozen NONE
  threshold, and on the val path val macro-F1 + 4 per-vertical F1s. Artifact:
  run_summary.txt with the same numbers the prints carry. mlflow is imported
  lazily and only when the flag is passed, so no-flag runs keep the
  sklearn-only runtime and the task-4.1 assertion passes on machines without
  mlflow. Credentials: env vars first, then the mlflow block in
  ~/.config/mcp/mcp.json (pi's own config; nothing lands in the repo).
- The threshold sweep now counts no-candidate dialogs (they answer NONE at
  every threshold and belong in the denominator, exactly like val rows).
- `_oof_per_vertical` reports the reconciled OOF macro so the printed/logged
  number matches the val metric; the sweep still selects on unreconciled
  scores. The old assert(equality) was wrong-by-design once reconciliation
  exists and is gone.
- `mlflow_backfill_runs.py` at repo root is a one-shot admin script
  (outside classifier.py; the single-file convention covers the classifier
  pipeline, not this data-admin tool). It logged the two 2026-12-13 configs
  as runs 6deb9be6 (wide, superseded) and 04dc908f (narrow, shipped) plus
  today's dev train-only run 7d761fb was logged natively by the flag.

## Remaining / next steps
- Commit if desired: classifier.py, the synced main spec, HANDOFF.md, the
  archive dir, mlflow_backfill_runs.py, and the two open change dirs
  (`classifier-false-price-residual`, kept as the measured-negative record).
- Realty val F1 is still below the previous change (0.7676 vs 0.7883) even
  though OOF Realty improved (0.7638 now 0.7681). Diagnose on OOF only -
  val is spent.
- Any next attempt at the 2,162 false-price answers needs a lever other than
  more feature columns or grammar suppression: those two were measured and did
  not move F1. The val set is spent for every config tried so far.

## Constraints still binding
scikit-learn/pandas/numpy/scipy only (the lightgbm/xgboost/catboost import
assertion in `main` passes); CPU only; single root-level file; `data/` read-only;
every mined statistic from train targets only; no code copied from the public
