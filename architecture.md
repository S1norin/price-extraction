# Avito Buyer-Price Extraction Pipeline — Onboarding

This project extracts the maximum price a buyer is willing to pay from Russian Avito chat dialogs. For each dialog the pipeline outputs the buyer's price **verbatim as written** (for example `13 тысяч` or `12,5к`), or `NONE` when the buyer never named an acceptable price. Quality is scored with the official Stepik metric: per vertical `F1 = 2*C/(P+T)` on exact string match, macro-averaged equally over Goods, Transport, Realty and Services.

The interactive version of this document is `architecture.html` (open it in a browser; it has a clickable flow diagram with payloads, step controls and dark/light themes).

## Components

| Component | File | Role |
|---|---|---|
| Data splits | `data/train.csv`, `data/val.csv`, `data/test.csv` | 19,876 train (6,778 priced), 3,621 val (1,264 priced), 3,349 test dialogs. Columns: `chat_id`, `vertical`, `payload` (JSON messages with `side: false` = buyer, `true` = seller); train/val add `target`. Read-only. |
| Candidate generator | `candidate_recall.py` | Stage 1. Enumerates buyer-side verbatim price spans from four grammar families and measures exact-match recall. Also exports position-aware records `(span, msg_index, span_start, span_end)` used by both later stages. Writes `misses.csv`. The shipped generator is unchanged: a Russian numeral parser/morphology experiment improved recall but failed the OOF gate and was rolled back. |
| Price classifier | `classifier.py` | Stage 2. Builds one row per candidate (26 hand-crafted features + 2 out-of-fold TF-IDF columns + 1 encoder score = 29 columns by default), fits a scikit-learn `HistGradientBoostingClassifier` on dialog-grouped 5-fold out-of-fold splits, selects one global NONE threshold on the official metric, and answers the highest-scoring candidate above it or NONE. `--classic` is the explicit 28-column fallback. For encoder artifact saving, `--role-markers` records `encoder.role_markers: true` in the bundle manifest and is rejected with `--classic` or without `--save-artifacts`. Logs to MLflow behind `--mlflow`. Selfchecks run by default (`--selfcheck` runs them alone). |
| BERT span scorer | `bert_span_scorer.py` | Encoder score stage used by the default path. Fine-tunes a Russian encoder (`cointegrated/rubert-tiny2` or `deepvk/RuModernBERT-base`) on whole dialogs and writes one score per candidate as a CSV keyed by message-local offsets. The current role-conditioned submission uses `--role-markers`, prefixing `Покупатель: ` and `Продавец: `; the unscoped default remains unprefixed for rollback. GPU work runs on Colab (or a free local GPU when Colab is unavailable); the classifier never imports torch. |
| Score table | `scores/*.csv` | Integration boundary between encoder and classifier. One row per candidate with `chat_id, msg_index, span_start, span_end, span, score, fold, encoder`. Gitignored and regenerable. Current role tables: `scores/tiny2_role_oof_train.csv`, `scores/tiny2_role_val.csv`. |
| Official metric | Stepik `2*C/(P+T)` | Per vertical: `P` dialogs answered with a price, `T` dialogs with a priced gold target, `C` exact string matches. `NONE` vs `NONE` changes no counter. Macro is the equal-weight mean of the four verticals. |
| MLflow tracking | experiment `avito-price-classifier` (id 37 on `mlflow.sinorin.ru`) | One run per `python classifier.py` execution when `--mlflow` is passed. Official metrics under `oof_train_macro_f1` / `val_macro_f1`; per-label diagnostic under `*_label_macro_f1`; runs tag `metric_schema=official-stepik-v1`. |

## Modes in the diagram

- **Encoder column (29 columns)** — default shipped configuration is role-conditioned `tiny2` (manifest `encoder.role_markers: true`). The role-aware encoder score is joined as the final feature column; rollback uses the unprefixed `artifacts/tiny2-29` with `scores/tiny2_oof_train.csv`. BERT scorer and score table nodes are active.
- **Classic stack (28 columns)** — explicit `--classic` fallback: the same pipeline without an encoder column (26 hand-crafted features plus the two TF-IDF columns). The BERT scorer and score table nodes are hidden.

## Diagram flows (step by step)

### 1. Pipeline overview

1. **Data splits → Candidate generator** — load train/val/test; mine the word-number vocabulary from train targets only.
2. **Candidate generator → Price classifier** — emit position-aware verbatim candidate records for buyer turns only (recall floors: train 0.9810, val 0.9763).
3. **Price classifier → Official metric** — score candidates, apply one global threshold (0.311380 current role submission; 0.250790 rollback), return the highest-scoring span or NONE, evaluate per-vertical F1.
4. **Price classifier → MLflow tracking** — log one run per execution with params, official and diagnostic metrics, threshold, and `run_summary.txt`.

### 2. Stage 1 · candidate generation and recall

1. **Data → Candidate generator** — read buyer messages only (`side == false`); seller turns are excluded by design.
2. **Candidate generator → itself** — four grammar families emit spans without normalizing them:
   - digit runs and capped subsequence splits (`400000 или 500000` → both numbers),
   - word numbers from the train-mined vocabulary plus a fixed fallback (`полтинник`, `лям`, …),
   - right-boundary unit/currency tails with and without trailing dot (`1000 руб.` → `1000 руб.` and `1000 руб`),
   - mixed-scale composites (`2м 400`, `1 млн 200`).
3. **Candidate generator → Price classifier** — hand off `(span, msg_index, span_start, span_end)` records: 39,412 train candidates over 19,876 dialogs and 6,429 val candidates over 3,621 dialogs. Misses are written to `misses.csv`.

### 3. Stage 2 · features, threshold, answer selection

1. **Price classifier → itself (build features)** — 26 hand-crafted columns: numeric semantics, offer/quantity/exclusion frames, seller reaction, deal-closure signals, and two cross-candidate flags (`is_last_price_turn`, `surface_len`). Two out-of-fold TF-IDF columns add `context_score` and `dialog_prior`. Encoder mode appends `encoder_score`. Classic = 28 columns, encoder = 29.
2. **Price classifier → itself (fit OOF + threshold)** — `GroupKFold(5)` by `chat_id` shared by every fitted helper and the GBM (`max_iter=300`, `learning_rate=0.06`, `random_state=42`). Threshold sweeps maximize the official macro-F1 on unreconciled out-of-fold train scores; current role submission threshold is `0.311380` (rollback `0.250790`).
3. **Price classifier → Official metric** — answer selection and metric counters: highest score strictly above the global threshold wins; otherwise NONE. Wrong surface increments P and T; a false price on NONE increments P only; NONE-NONE is neutral. Same-value surface variants reconcile to the train-mined style without changing the number.
4. **Price classifier → MLflow tracking** — log the run and `run_summary.txt` without re-scoring validation.

### 4. Stage 3 · BERT span-score column (encoder mode only)

1. **BERT span scorer → itself** — fine-tune on Colab (or a free local GPU): one pass per whole dialog, span readout pools final-layer tokens overlapping the candidate character range plus `[CLS]`, small MLP + sigmoid, binary cross-entropy, 10% dialog-disjoint early-stopping slice inside each fold. Current role-conditioned dialog assembly uses `--role-markers` to add `Покупатель: ` / `Продавец: ` prefixes while keeping message-local join keys; the unscoped default joins message texts with newlines for rollback. `tiny2` ceiling 2,048 (baseline 3 train dialogs truncated; role-marker path 6; role val path 6 dialogs / 13 `cls_fallback` candidates); `modernbert` ceiling 8,192 (0 truncated).
2. **BERT span scorer → Score table** — write one score per candidate with provenance (`score`, `fold`, `encoder`); OOF train table from fold models, val table from full-train weights (`models/tiny2_fulltrain.pt`, role `models/tiny2_role_fulltrain.pt`). Current role tables are `scores/tiny2_role_oof_train.csv` and `scores/tiny2_role_val.csv`; rollback tables `scores/tiny2_oof_train.csv` and `scores/tiny2_val.csv` are untouched.
3. **Score table → Price classifier** — joined by default from `scores/tiny2_oof_train.csv`; the current role bundle is built from `scores/tiny2_role_oof_train.csv` and `scores/tiny2_role_val.csv` via `--bert-scores` / `--bert-val-scores`, or use `--classic` to omit the encoder column. Join key is the **message-local** offset, never a global one; a missing row fails loudly naming `chat_id`, message index and offsets; fold maps are asserted equal in both processes. Bundle manifests carry an optional boolean `encoder.role_markers` (missing means false); `predict.py` applies the same role-marker mode during live scoring.
4. **Price classifier → Official metric** — measure on OOF train signal only. The current role-conditioned tiny2-29 configuration reached official OOF macro-F1 0.8269 at its own threshold 0.311380 (`Goods 0.8957`, `Transport 0.9010`, `Realty 0.8430`, `Services 0.6679`). At the historical fixed threshold 0.250790 it scored 0.8236 (`-0.0021`; Services `-0.0096`), failed the pre-registered gate (bootstrap 95% CI `[-0.008891, +0.004582]`, `P(delta > 0)=0.2744`, 2/3 fold seeds positive), and was explicitly adopted by user waiver; the historical negative record remains in `encoder-speaker-role-conditioning/measurements.md`. Rollback tiny2-29 reached OOF 0.8257 at threshold 0.250790. RuModernBERT measured OOF macro-F1 0.8419 at fixed threshold 0.260626; its adoption is still undecided. The Russian morphology experiment improved candidate recall to train 0.9832 and val 0.9834 and cut train candidates to 34,836 rows / 34,719 unique locations, but its unprefixed tiny2 table scored 0.8149 at the fixed threshold (`-0.0108` vs baseline) and failed the gate. Its role-marker arm scored 0.8233 (`+0.0084` vs the unprefixed morphology table, passing that comparison), and its own OOF threshold `0.270892` scored 0.8236, still below the baseline `0.8257`; validation was not evaluated and the morphology code was rolled back.

### 5. Metric and validation protocol

1. **Data → Price classifier** — all vocabularies, priors, style tables, TF-IDF helpers and the GBM use train only; validation stays unread during development.
2. **Price classifier → itself (threshold sweep)** — walk candidate thresholds over sorted scores carrying P/T/C per vertical. Candidate-less dialogs are not staged as events and any NONE span is skipped before counters. Worked example: Goods `P=3, T=3, C=1` gives `1/3`; NONE-NONE changes nothing.
3. **Price classifier → Official metric** — validation is scored exactly once with the frozen threshold when a new configuration is evaluated. The current role-conditioned tiny2-29 configuration was evaluated once at frozen threshold `0.311380`: official val macro-F1 `0.8263` (`Goods 0.9079`, `Transport 0.9085`, `Realty 0.8220`, `Services 0.6667`; label-average diagnostic `0.7875`), recorded as-is with no retuning. Validation was not run for the rollback unprefixed `tiny2-29` configuration; the historical `0.8169` belongs to the previous 34-column configuration.

## Shipped numbers (2026-12-17)

| quantity | OOF train (own threshold 0.311380) | OOF train (fixed 0.250790) | val (one-shot) |
|---|---:|---:|---:|
| selected threshold | 0.311380 | 0.250790 | 0.311380 |
| official macro-F1 | **0.8269** | 0.8236 | **0.8263** |
| Goods | 0.8957 | 0.8948 | 0.9079 |
| Transport | 0.9010 | 0.8991 | 0.9085 |
| Realty | 0.8430 | 0.8394 | 0.8220 |
| Services | 0.6679 | 0.6610 | 0.6667 |
| label-average macro (diagnostic) | 0.7727 | — | 0.7875 |

Configuration: 29 columns in 10 blocks (26 hand-crafted + 2 TF-IDF + 1 role-conditioned `cointegrated/rubert-tiny2` encoder score), bundle `artifacts/tiny2-29` is superseded by `artifacts/tiny2-role-29` with manifest `encoder.role_markers: true`; role artifacts are `scores/tiny2_role_oof_train.csv`, `scores/tiny2_role_val.csv`, `models/tiny2_role_fulltrain.pt`, and regenerated `answer.csv`. The role configuration failed the pre-registered fixed-threshold gate (macro `-0.0021`, Services `-0.0096`, bootstrap CI spanning zero, 2/3 fold seeds positive) and was adopted by explicit user waiver with its post-hoc OOF-selected threshold; both figures and the single validation result are reported in full in `openspec/changes/role-marker-submission/measurements.md`. Rollback state: `artifacts/tiny2-29` at threshold `0.250790`, OOF `0.8257` (`Goods 0.8931`, `Transport 0.8968`, `Realty 0.8421`, `Services 0.6706`), unprefixed input, untouched checkpoint `models/tiny2_fulltrain.pt`, score tables, and old answer reproducibility. The shipped candidate generator keeps its pre-morphology grammar; no Russian numeral parser is active on the default path.

## Safe commands

```bash
# Stage 1: recall table + misses.csv (floors: train 0.9810, val 0.9763)
python candidate_recall.py

# Stage 2 out-of-fold only: default 29-column path, never reads val.target
python classifier.py --train-only
python classifier.py --train-only --mlflow

# Explicit 28-column fallback when the encoder table is unavailable
python classifier.py --train-only --classic

# Encoder overrides (table, validation table, artifact checkpoint)
python classifier.py --train-only \
  --bert-scores <train-table> --bert-val-scores <val-table> \
  --bert-model <checkpoint>

# Full train + val: spends the single validation evaluation for a config
python classifier.py --mlflow

# Current role-conditioned bundle and validation evaluation
python classifier.py --train-only --role-markers \
  --bert-scores scores/tiny2_role_oof_train.csv \
  --bert-model models/tiny2_role_fulltrain.pt \
  --save-artifacts artifacts/tiny2-role-29
python classifier.py \
  --bert-scores scores/tiny2_role_oof_train.csv \
  --bert-val-scores scores/tiny2_role_val.csv

# Encoder smoke check is CPU-only; real training runs on Colab
python bert_span_scorer.py --smoke tiny2
python bert_span_scorer.py --oof tiny2 --out scores/tiny2_oof_train.csv
```

`--skip-selfcheck` bypasses the built-in fixtures. Do not use the validation path as a development loop: one validation run per declared final configuration. For GPU work, prefer Colab via the `colab` CLI; the local GPU is occupied by the inference server.

## Repository map and workflow rules

- Pipeline code is three root-level modules: `candidate_recall.py`, `classifier.py`, `bert_span_scorer.py`. `mlflow_backfill_runs.py` is a one-shot admin script. `classifier.py` defaults to the 29-column encoder path; `--classic` is the explicit 28-column fallback; encoder flags are `--bert-scores`, `--bert-val-scores`, `--bert-model`, and artifact-saving `--role-markers`. Bundle manifests may carry `encoder.role_markers` (missing means false), which `predict.py` validates and applies during live scoring.
- The binding contract is `openspec/specs/candidate-classification/spec.md`. Proposals, designs, tasks and measurements live under `openspec/changes/`; measured negatives are archived (for example `openspec/changes/archive/` history and `openspec/changes/classifier-false-price-residual/`).
- `HANDOFF.md` holds the current shipped state and next steps. `task.txt` is the original Stepik task. `eda.ipynb` holds data profiling and the metric-faithful score harness.
- One global NONE threshold only; no per-vertical thresholds. The official Stepik metric decides the threshold; the per-label F1 average is a diagnostic and never influences selection.
- Every mined statistic comes from train targets only. Validation is evaluated exactly once per final configuration.
- Output is the exact candidate span or `NONE`; numeric rewriting is forbidden. Surface reconciliation picks among same-value candidates only and never introduces a threshold.
- `classifier.py` stays CPU-only and torch-free, imports only pinned CPU libraries by default (pandas, numpy, scikit-learn, joblib, plus `candidate_recall`/`features`; `pymorphy3` is permitted and recorded), and keeps the default model family `sklearn_histgb` (`HistGradientBoostingClassifier`). Optional LightGBM, XGBoost, and CatBoost are permitted on CPU but are not imported by the default or classic paths; the runtime guard forbids torch/transformers. Saved manifests record `model_family` and `library_versions` including `pymorphy3`; `mlflow` is imported lazily only with `--mlflow`.
- `data/` is read-only; `scores/` and `models/` are gitignored and regenerable.

## Open threads

- RuModernBERT measured OOF macro-F1 0.8419 at fixed threshold 0.260626; adoption still requires a full-train checkpoint rebuild and a validation-budget decision.
- Role-conditioned tiny2-29 is the current submission at threshold `0.311380` by explicit gate waiver (OOF 0.8269 own threshold; fixed-threshold 0.8236 negative preserved in `encoder-speaker-role-conditioning/measurements.md`; single validation result 0.8263). Unprefixed `artifacts/tiny2-29` remains the untouched rollback bundle.
- The Russian morphology experiment measured two new ignored score tables: `scores/tiny2_morph_oof_train.csv` (34719 locations; truncation 3, cls_fallback 16) and `scores/tiny2_morph_role_oof_train.csv` (34719 locations; truncation 6, cls_fallback 20). The morphology gate failed at fixed threshold 0.250790 (0.8149 vs baseline 0.8257), so the candidate generator and feature normalization were rolled back to the shipped behavior (old recall train 0.9810 / val 0.9763, baseline 0.8257 reproduced). The combined morphology + role-marker table passed its comparison against morphology (+0.0084) but stayed below the shipped baseline (-0.0023 fixed; 0.8236 at its own threshold 0.270892, -0.0021); validation was not evaluated for either arm.
- Validation was run once for the current role-conditioned 29-column bundle (0.8263); it was not run for the rollback unprefixed `artifacts/tiny2-29`, and the historical `0.8169` belongs to the previous 34-column configuration.
- MLflow `source_change` param/tag still says `classifier-deal-closure`; it has been stale since the cross-candidate change.
