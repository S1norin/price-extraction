# HANDOFF — BERT span-score column measured at +4.7 OOF points, awaiting the GPU

## Where this stands (2026-12-14)
The OpenSpec change `classifier-bert-span-scorer` is implemented and measured
for one of its two encoders. A fine-tuned `cointegrated/rubert-tiny2` scores
every candidate and its score joins into `classifier.py` as one extra column,
lifting OOF train macro-F1 from **0.7529 to 0.8002** and Services from
**0.6186 to 0.6887**. Sixteen of nineteen tasks are complete.

Three tasks are open and **all three need the GPU**, which was held by another
job on this machine on 2026-12-14:

1. `4.2` modernbert OOF table. `deepvk/RuModernBERT-base` at its
   `patched-tokenizer` revision, 8,192-token ceiling. Run:
   ```
   HF_HUB_OFFLINE=1 python bert_span_scorer.py --oof modernbert --epochs 3 \
       --device cuda --max-width 8192 --batch-tokens 8192 \
       --out scores/modernbert_oof_train.csv
   ```
   It completed once at 07:40 and OOM'd twice afterwards only because the card
   was shared. It needs roughly 20 GB free.
2. `4.3` the single validation evaluation, spent once and only once. Run the
   `--val` step for the winning encoder, which also saves the full-train model
   the test path needs:
   ```
   HF_HUB_OFFLINE=1 python bert_span_scorer.py --val <winner> --epochs 3 \
       --device cuda --max-width <ceiling> --save-model models/<winner>_fulltrain.pt
   python classifier.py --scores scores/<winner>_oof_train.csv
   ```
   Compare against shipped val 0.7710 and the public non-BERT reference 0.817.
3. `4.5` is conditional and does not fire: 0.8002 already beats 0.7529.

## The two encoders
| | `cointegrated/rubert-tiny2` | `deepvk/RuModernBERT-base` |
|---|---|---|
| parameters | 12M | 150M |
| ceiling | 2,048 | 8,192 |
| train dialogs truncated | 3 | 0 |
| OOF macro-F1 | **0.8002** | not yet measured |

`DeepPavlov/rubert-base-cased-conversational` was dropped: it ships no
`tokenizer.json`, so `AutoTokenizer.from_pretrained` fails on transformers 5.22
and a fast tokenizer built from its `vocab.txt` returned `[UNK]` throughout.

## What was fixed on the way, so it is not re-discovered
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
- Measured figures live in
  `openspec/changes/classifier-bert-span-scorer/measurements.md`.

## Numbers for the current table (tiny2, 2,048 ceiling)
OOF train macro-F1 0.8002 at threshold 0.045506, Goods 0.8498,
Transport 0.8496, Realty 0.8127, Services 0.6887. Table:
`scores/tiny2_oof_train.csv`, 39,294 rows over 13,268 dialogs, 5 dialog-grouped
folds, no duplicate location, scores in [0, 1]. Val was **not** evaluated.

## Verified constraints
- `classifier.py` runs with the joined column and with `torch` and
  `transformers` genuinely unimportable; the lightgbm/xgboost/catboost
  assertion still holds.
- `data/` is untouched; the pipeline stays three root-level modules;
  the NONE threshold is still one global value with no per-vertical branch.
- Recall floors intact: train 0.9810, val 0.9763.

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
reference solutions.