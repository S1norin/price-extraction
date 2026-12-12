# Proposal

## Why

The EDA established that the task is a span-selection problem and that all three public solutions converge on "candidate spans → per-candidate classifier → max/none threshold". Candidate recall is the hard ceiling of that architecture: a classifier cannot recover a span that was never generated. We need to measure that ceiling on our own data before investing in any model, and the miss list doubles as the error taxonomy the classifier design will need.

## What Changes

- Add a candidate-generation module: from buyer-side messages only, enumerate verbatim span candidates covering the writing styles observed in EDA (bare digit runs with subsequence splits, separator variants, word-numbers, right-boundary unit tokens with and without trailing dot).
- Add a recall measurement: join candidates against the `target` column of train and val (exact string match) and report per-vertical recall plus an inspectable miss list.
- Add a documented comparison against the ~99% ceiling figure measured by a public solution on the same data.

## Capabilities

### New Capabilities
- `candidate-generation`: enumerate verbatim price-span candidates from buyer dialog messages and measure their exact-match recall against labeled targets, per split and vertical.

### Modified Capabilities

None.

## Impact

- New code under the repo root (single-file convention: a script or notebook section; no package structure).
- Reads `data/train.csv` and `data/val.csv` only; labels are used for measurement, never for fitting.
- No new dependencies (pandas and `re` only), no GPU, runs on CPU in minutes.