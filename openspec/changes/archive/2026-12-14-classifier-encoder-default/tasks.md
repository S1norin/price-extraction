# Tasks

## 1. Prerequisites and flag parsing

- [x] 1.1 Confirm `classifier-bert-span-scorer` is synced/archived before this change's spec delta is applied, so `Per-candidate scoring` already contains the encoder-column requirement; optionally archive `classifier-batch-prediction` first. Verify `openspec list --specs --json` shows the expected synced capabilities and this change still validates with `openspec validate "classifier-encoder-default" --strict`.
- [x] 1.2 Replace the encoder flag constants in `classifier.py` with `--bert-scores`, `--bert-val-scores`, and `--bert-model`, add `--classic`, and remove `--scores`, `--val-scores`, and `--encoder-model`. Parse the command line with an explicit known-flag allowlist so removed and unknown flags exit with a clear error instead of being ignored. Verify `--scores x`, `--val-scores x`, `--encoder-model x`, and an arbitrary unknown flag each stop before loading data, while the three new flags are accepted.
- [x] 1.3 Implement one early resolution/validation step before selfcheck and data loading: default mode resolves `scores/tiny2_oof_train.csv`, derived val table `<dir>/<encoder>_val.csv`, and default checkpoint `models/<encoder>_fulltrain.pt`; `--classic` selects the 33-column path; `--classic` conflicts with any `--bert-*` flag and with `--save-artifacts`; `--bert-model` is rejected without `--save-artifacts`; `--bert-val-scores` is rejected on train-only. Verify each combination exits with a message naming the conflicting or inert flag and writes no partial artifact.

## 2. Default and classic execution paths

- [x] 2.1 Make the default path load and validate the resolved encoder table exactly as the current encoder branch does, append `encoder_score`, and run the 34-column matrix; a missing default train table stops with the expected path, the `bert_span_scorer.py --oof tiny2 --out scores/tiny2_oof_train.csv` command, and the `--classic` alternative; a missing derived val table stops naming its path and generation command. Verify `python classifier.py --train-only` with the local table prints threshold `0.300221` and official OOF macro `0.8218`, and running from a directory without the table fails with that message rather than the classic matrix.
- [x] 2.2 Make `--classic` run the existing 33-column path and record `encoder_score="none"`; ensure the default path records the resolved encoder name in prints and MLflow params. Verify `python classifier.py --train-only --classic` reports 33 columns and encoder `none`, while the default run reports 34 columns and `tiny2`; exercise the MLflow param construction without spending validation.
- [x] 2.3 Route `--save-artifacts` through the resolved encoder table and default/overridden checkpoint, reject `--classic` and missing checkpoints before writing, and keep the bundle manifest/schema at 34 ordered features. Verify a temporary bundle or existing `--save-artifacts` path produces the same three files and manifest feature order, and `python predict.py --selfcheck` plus loading `artifacts/tiny2-34` still succeeds.

## 3. Selfchecks and constraint verification

- [x] 3.1 Extend `classifier.py` selfcheck with resolution fixtures covering: default path, `--classic`, every flag conflict, inert-flag rejection, unknown/removed flags, and missing-table error text. Verify the selfcheck passes without requiring an encoder checkpoint, network access, or a validation evaluation.
- [x] 3.2 Verify `classifier.py` remains sklearn/pandas/numpy-only, CPU-only, and torch-free on both default and classic paths, with torch/transformers unimportable and the lightgbm/xgboost/catboost import assertion intact. Verify `candidate_recall.py` prints train `0.9810` / val `0.9763`, `data/` is untouched, and no validation run was spent.
- [x] 3.3 Update current command documentation in `HANDOFF.md`, `architecture.md`, and `architecture.html` to the new flags and default/fallback behavior; leave archived and completed historical measurement records untouched. Verify a grep of current docs and code shows no active `--scores`, `--val-scores`, or `--encoder-model` examples, and `git status --short data/` is clean.

## 4. Validation

- [x] 4.1 Run `openspec validate "classifier-encoder-default" --strict` and confirm all spec scenarios are covered by selfcheck or verification runs; record any deliberate deviation before archive.
