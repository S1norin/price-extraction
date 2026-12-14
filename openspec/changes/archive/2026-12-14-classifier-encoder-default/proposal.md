# Proposal

## Why

The shipped configuration is the 34-column matrix with the `rubert-tiny2` encoder score column (official OOF macro-F1 0.8218, val 0.8210), and the batch prediction bundle already treats the fine-tuned encoder as mandatory. But `classifier.py` still defaults to the 33-column classic stack whenever `--scores` is omitted, and the vague flag name hides what is being joined. A missing encoder table should not silently drop the encoder column. The encoder path should be the default, with the classic stack available only as an explicit fallback.

## What Changes

- Make the encoder score table the default scoring input in `classifier.py`: when no encoder flag is passed, resolve `scores/tiny2_oof_train.csv` and run the 34-column matrix. A missing default table stops with an error naming the expected path, the `bert_span_scorer.py` command to generate it, and the `--classic` fallback.
- Add `--classic` as the explicit 33-column fallback. It conflicts with any encoder flag and with `--save-artifacts`; the MLflow run records `encoder_score="none"` on this path and the resolved encoder name on the default path.
- **BREAKING**: rename the encoder flags to `--bert-scores`, `--bert-val-scores`, and `--bert-model`. Remove the old `--scores`, `--val-scores`, and `--encoder-model` names without aliases, and update current docs and active change command examples. Archived changes stay historical.
- Keep `scores/`, `models/`, and `artifacts/` gitignored. A fresh checkout fails the default encoder run with regeneration instructions instead of silently falling back; `--classic` remains available while the table is generated.
- Keep `--save-artifacts` encoder-only: it resolves the default table and `models/<encoder>_fulltrain.pt` checkpoint unless overridden, and never produces a classic prediction bundle. `predict.py` stays encoder-only with CUDA/CPU device auto-selection.
- Keep the candidate grammar, 31 hand-crafted features, stage-2 TF-IDF columns, single global threshold, answer selection, model hyperparameters, and validation protocol unchanged. Do not launch BERT training inside `classifier.py`, and do not import torch or transformers there.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `candidate-classification`: per-candidate scoring defaults to the 34-column matrix with the encoder score column, requires a missing-score refusal instead of silent omission, and defines an explicit classic 33-column fallback mode.

## Impact

- **Code**: `classifier.py` flag parsing, default table/checkpoint resolution, conflict checks, error messages, and MLflow encoder logging; selfchecks for the default, classic, conflict, and missing-table paths. No change to `predict.py`, `candidate_recall.py`, `data/`, the model, the feature list, or the frozen threshold.
- **CLI**: breaking rename to `--bert-scores`, `--bert-val-scores`, and `--bert-model`; new `--classic` flag; `--scores`, `--val-scores`, and `--encoder-model` removed.
- **Docs**: `HANDOFF.md`, `architecture.md`, and `architecture.html` command examples and flag descriptions; active OpenSpec change references where they describe current commands.
- **Dependencies**: none. `classifier.py` remains scikit-learn/pandas/numpy-only, CPU-only, and torch-free; the encoder table is still produced by `bert_span_scorer.py` on GPU/Colab.
- **Artifacts and data**: `scores/` and `models/` remain gitignored; the default run on a fresh checkout requires generating `scores/tiny2_oof_train.csv` first or using `--classic`. No validation run is spent by this change.
