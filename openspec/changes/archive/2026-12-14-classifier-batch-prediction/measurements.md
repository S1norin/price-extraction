# Measurements (classifier-batch-prediction)

All numbers here come from the implemented code in this repository. No validation
target was read by the prediction or parity paths.

## Prediction artifact bundle

Built from train only with:

```bash
python classifier.py --train-only \
  --scores scores/tiny2_oof_train.csv \
  --save-artifacts artifacts/tiny2-34
```

- At the time of the build, `--save-artifacts` defaulted the checkpoint to
  `models/tiny2_fulltrain.pt`; the documented rebuild command makes the path
  explicit.
- Manifest: 34 ordered features, threshold `0.3002209314531572` (printed as
  `0.300221`), encoder `tiny2`, 81-entry candidate vocabulary, library versions.
- Bundle contents: `manifest.json` 3,162 B, `classifier.joblib` 3,728,956 B,
  `encoder.pt` 117,435,962 B.
- Official OOF macro-F1 printed during the build: `0.8218`; train-only selfcheck
  skipped the val recall check so validation stayed unread.

## Live-encoder parity (task 2.2)

Command: `python bert_span_scorer.py --parity-check --device cpu --sample 10`

- Encoder: `tiny2`, checkpoint `models/tiny2_fulltrain.pt`, sample: first 10 val
  dialogs, 16 candidates.
- Max absolute score difference against `scores/tiny2_val.csv`: `0.00000012`.
- Recorded tolerance: `0.0001`. Passed.
- No validation target, threshold search, or metric evaluation was used.

## Batch prediction on data/test.csv (task 3.4)

Command: `python predict.py --input data/test.csv --output answer.csv --artifacts artifacts/tiny2-34 --device auto`

- Observed device: `cuda` (auto-selected).
- Batch runtime inside `predict.py`: `9.5s` for 3,349 dialogs and 6,274
  candidates (11.3s wall including process start and selfcheck).
- Output: `answer.csv`, 3,349 data rows plus header, 3,349 unique input
  `chat_id`s, 2,151 `NONE` answers, 32 answers containing commas left quoted by
  the CSV writer, no empty `target_price` fields.
- `data/` remained clean according to `git status`.

## Small-bundle smoke

- Two-row test fixture with `--device cpu` and the same bundle: 2 dialogs,
  2 candidates, 4.0s, output rows preserved chat ids as strings.
- Failure guards: missing `--scores`, missing checkpoint, unknown encoder,
  missing bundle member, wrong encoder checkpoint, mismatched feature order, and
  manifest/joblib threshold disagreement all exit non-zero with the offending
  path or field named, and create no partial bundle directory.
