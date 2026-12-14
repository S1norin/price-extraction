# HANDOFF — staged feature builder in features.py (bundle v2)

## Current state (2026-12-15, change classifier-feature-builder)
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
