# Measured figures (classifier-bert-span-scorer)

Every number here was produced by running the code in this repository on the
train split. Nothing is estimated. Task 4.4 asks for the truncation and
segmentation figures per encoder; this file is that record.

## Truncation, at each encoder's own ceiling (design decision 2)

| encoder | ceiling | train dialogs truncated | CLS-fallback candidates | longest train dialog |
|---|---|---|---|---|
| `cointegrated/rubert-tiny2` | 2048 | 3 / 19,876 | 16 / 39,412 | 3,725 tokens |
| `deepvk/RuModernBERT-base` (patched-tokenizer) | 8192 | 0 / 19,876 | 0 / 39,412 | 4,100 tokens |

The 384-token limit the original plan assumed would have truncated 460 dialogs
and left 848 candidates unscoreable under tiny2. Dropping it in favour of the
per-encoder ceiling is what removed that failure mode.

Val split, same measurement: 1 dialog exceeds tiny2's ceiling and 0 exceed
RuModernBERT's.

## Tokenizer segmentation of candidate spans

Share of the 39,412 train candidates whose characters are not fully covered by
any single token. This is the figure that forces overlap-based span pooling
instead of containment-based pooling (design decision 3).

| encoder | no fully-contained token |
|---|---|
| `cointegrated/rubert-tiny2` | 9.96% |
| `deepvk/RuModernBERT-base` (patched-tokenizer) | 47.71% |

A containment rule would drop nearly half the candidates from the score under
RuModernBERT. Overlap covers 100% of candidates under both tokenizers.

## Out-of-fold train score, tiny2 at its 2048 ceiling

Joined into `classifier.py` as one extra column, 39,294 table rows for 39,412
candidate rows (16 candidates score from `[CLS]` pooling rather than their own
tokens because they fell in a dropped middle).

| metric | shipped config | + tiny2 encoder column |
|---|---|---|
| OOF train macro-F1 | 0.7529 | **0.8002** |
| selected NONE threshold | 0.016413 | 0.045506 |
| Goods | 0.8142 | 0.8498 |
| Transport | 0.8108 | 0.8496 |
| Realty | 0.7681 | 0.8127 |
| Services | 0.6186 | 0.6887 |

Services, the vertical carrying 811 of the 2,162 false-price dialogs and only
560 priced train dialogs, gains 7.0 points. Every other vertical gains too, so
the encoder column is not trading one vertical for another.

## Not yet measured

`deepvk/RuModernBERT-base` OOF: the run needs the full GPU and the machine's
card was held by another job. The code path is identical and was verified end
to end (see `scores/smoke_modernbert.csv`), so only the run is outstanding.
Consequently the single validation evaluation (task 4.3) has not been spent.
