# Proposal

## Outcome: measured negative on OOF, reverted on 2026-12-13

Workstreams 1-3 (accept-word precision, the two buyer/seller refusal columns,
and the candidate-grammar junk suppression) were implemented and measured on
the OOF train loop. Every variant missed the gate: none reached the shipped
OOF train macro-F1 of 0.7529, and each one dropped at least two of the four
per-vertical floors (Goods 0.8142, Transport 0.8108, Realty 0.7681,
Services 0.6186). The measured variants landed between 0.7430 and 0.7527
macro with Goods, Transport, Realty and Services all below their floors in the
final configuration (0.8098 / 0.8011 / 0.7602 / 0.6007 at threshold
0.009476). The shipped config was therefore kept and all residual-cleanup code
was reverted: `candidate_recall.py` and `misses.csv` back to HEAD, and
`classifier.py` back to the 29-feature deal-closure tree (29 hand-crafted
names plus the 2 TF-IDF columns, 31 in the matrix).

The revert was verified by reproducing the shipped run exactly, not by
re-tuning: `python classifier.py --train-only` prints threshold 0.016413,
OOF train macro-F1 0.7529 (unreconciled 0.7460), Goods 0.8142, Transport
0.8108, Realty 0.7681, Services 0.6186, and OOF score range [0.0002, 0.9900]
- identical to MLflow run `7d761fb2bf5648b89408e97f7884ae76` and to
`/tmp/full_run2.log`. Validation was not evaluated again for this revert.

Two facts worth keeping for any future attempt:

1. The diagnosis of the false-price residual was right about the shape and
   wrong about the lever. Adding columns and tightening the grammar did not
   buy F1; the deal-closure group is already near its usefulness on this
   feature set.
2. The design note below claiming the deal-structure accept scan used bare
   `ACCEPT_WORDS` substring matching is incorrect. The shipped scan is
   word-aware (`ACCEPT_PATTERNS` through `_has_accept`), which the shipped
   selfcheck fixture for dialog 27319964664 pins down: its buyer writes
   "Покупала за 3800", and a bare "ок" substring test would clear
   `no_buyer_ack` there while the fixture asserts `no_buyer_ack = 1`.

The one config that reached validation during this investigation
(`540dd608b06343f4a34e87c751f9173c`, val macro 0.7683, threshold 0.009476, 34
matrix columns) is a discarded variant, not the shipped config.

## Why

The shipped classifier config scores 0.7710 val macro-F1 (0.7529 OOF train) and the residual error is one dominant class: 2,162 "false price" answers on the train OOF set — the pipeline answers a price when the gold answer is NONE — and 811 of those (38%) are Services, the worst vertical (0.6312 val F1). The deal-closure feature group from the previous change fires on 668 of the 811 winning candidates but does not weigh enough, and its vocabulary has two precision leaks plus one coverage gap measured on the OOF autopsy: bare acknowledgment words ("ок", "да", "хорошо") confirming a time slot or a brush-off count as price acceptance and silently switch the flags off in both the seller and buyer directions (the buyer-refusal shape — buyer's own price offered, seller refused or never replied — is invisible to the seller-centric columns for ~220 dialogs, and that number is a floor); a real fifth event exists (seller confirms the price, buyer then refuses: "Всё верно, записать вас на замер?" → "Пока для меня это дорого") with no column that describes it; and on 94 of the 811 the winning span is junk the candidate grammar should never have emitted (dates "25 февраля", lengths "100 метров", depths "70 под землёй", car models "газ 3110", part numbers "2838790310", word-only "Пол"), and on those dialogs the seller's real quote is often not even a candidate (candidates come from buyer messages only), so no feature can refuse — the fix belongs to the grammar and the threshold, not to the scorer. Nothing here is a transformer, a per-vertical threshold, or a second val evaluation: every lever is a hand-written vocabulary/feature-column change measured on the OOF train loop, with the frozen single global threshold and the once-per-config val protocol intact.

## What Changes

- **Accept-word precision (one fix, two faces).** `ACCEPT_WORDS`/`ACCEPT_PATTERNS` gain time/date-slot disambiguation: an acknowledgment word counts as price acceptance only when the same clause carries a numeric value or the message carries no clock/date token; "ок, в 17:30 подъеду" and "да" answering "к сожалению нет, временно не работаю" stop flipping `no_buyer_ack` / `ends_in_hesitation` off and stop reading as buyer acknowledgment of a price. The seller-reaction scan in `dialog_deal_structure` moves from substring `ACCEPT_WORDS` matching to the word-boundary `ACCEPT_PATTERNS` (the frame features already use the boundary version; the deal-structure path kept the substring one).
- **Buyer-offer-refused column.** New deal-closure feature: the buyer's own message carries a price-like candidate span, no acceptance word follows it anywhere, and the seller refused afterward (refuse vocabulary) or simply never replied after it (dialog dies on the buyer's price). Fires as a feature only — never a gate.
- **Seller-confirms-then-buyer-refuses column.** New deal-closure feature: after a seller quote the seller's message confirms ("верно", "записываю", "подходит", "сделаем", "можно") and a later buyer message refuses/hesitates ("дорого", "пока это дорого", "подумаю", "позже", "не сейчас") with no buyer acceptance after the confirmation — a deal that was live and then died, which "quote never acknowledged" does not describe. Feature only.
- **Candidate-grammar junk suppression.** `candidate_recall.py` gains: day/month/minute units ("день", "дня", "дней", "месяц", "месяца", "минут", "минута") in the quantity-trap context; a digit-run immediately followed by a month-name genitive or preceded by a weekday is not a candidate (date spans); a Cyrillic model/name prefix glued to or immediately preceding the span is marked not price-like the way the Latin `model_number` path already does ("газ 3110", "ваз 2107"); 8+ digit runs without separators, currency or unit context are part-number-shaped and suppressed unless inside a phone pattern; word-only candidates without a price-unit/currency context are not emitted. Measured first: no priced train target is a date span / bare word-only span without context, so recall does not move (verified on train targets before the rule ships).
- **Realty OOF gate, before shipping.** Feature-impact slices per vertical on the OOF train loop before and after each workstream; Realty OOF F1 must not fall below the shipped config's 0.7681 and Services must rise; val stays unmeasured for this config (protocol: once).
- **MLflow runs.** Each config measurement logs one `--mlflow` run (flag built in the previous session): params, OOF + per-vertical F1s, the frozen threshold, the run summary artifact. The two 2026-12-13 historical configs stay as the backfilled tagged runs.

No new dependencies (scikit-learn/pandas/numpy/scipy only, CPU only, the lightgbm/xgboost/catboost import assertion intact). No change to the candidate-recall public contract beyond the junk-span suppression (same verbatim-span output, fewer non-price spans). No numeric rewriting of spans. No BERT/transformer stage (still deferred).

## Capabilities

### New Capabilities
<!-- none: every behavior change extends the existing candidate-classification contract -->

### Modified Capabilities
- `candidate-classification`: the "Deal-closure negotiation features" requirement gains accept-word precision (time/date-slot acknowledgments are not price acceptance), the buyer-offer-refused signal, and the seller-confirms-then-buyer-refuses signal; the "Position-aware candidate export" requirement gains the junk-span suppression (date spans, day/month/minute quantity units, Cyrillic model prefixes, bare part-number digit runs, word-only spans without price context are not candidates); the answer-selection and threshold requirements are unchanged (verbatim spans, one global threshold, no second threshold); the OOF/val measurement requirements gain the per-vertical OOF gate (Realty floor, Services rise) with val evaluated exactly once per config.

## Impact

- `classifier.py`: `ACCEPT_WORDS`/`ACCEPT_PATTERNS` and the time/date co-occurrence rule; `dialog_deal_structure` seller-reaction scan (substring → word-boundary match); new columns appended to `FEATURES` (matrix grows by 2, same one-row-per-candidate alignment); `pick_answers` and `threshold_search` untouched (selection still unreconciled-score-based at threshold decision time). Run cost: two more numeric columns in the same GBM fits.
- `candidate_recall.py`: candidate emission rules (date/part-number/word-only suppression, Cyrillic model prefix, day/month/minute quantity units); train-target recall is measured first (recall must not move on priced gold).
- `mlflow` logging (existing `--mlflow` flag) carries each config's per-vertical F1s; no new infra.
- `data/` read-only throughout; every mined statistic (accept/refuse/hesitation/retelling vocabularies, style table, priors) comes from train targets/labels only; val labels never enter a fitted artifact or a vocabulary.
- Specs: `openspec/specs/candidate-classification/spec.md` delta (modified requirements) — the same capability path the archived classifier-deal-closure change synced into.