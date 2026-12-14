# Tasks

> REVERTED, 2026-12-13. Every task below stays unticked: the code was written,
> measured on the OOF train loop, failed gate 4.1 on every variant, and was
> then removed from the tree. The shipped config is the tree again and
> reproduces exactly (threshold 0.016413, OOF macro 0.7529, Goods 0.8142 /
> Transport 0.8108 / Realty 0.7681 / Services 0.6186). See the outcome note at
> the top of proposal.md for the measured numbers and for the correction to the
> design note about substring accept matching.

## 1. Accept-word precision (one fix, two faces)

- [ ] 1.1 Move the seller-reaction accept scan in `dialog_deal_structure` from substring `ACCEPT_WORDS` to the existing word-boundary `ACCEPT_PATTERNS`; add `_clause_accept(text, s, e)` (clause from `_clause`, accept word counts only when the clause carries a numeric value or carries no clock/date/weekday token). Hand-written refuse vocabulary addition ("не заберём", "не работаю", "не смогу", "не возьмусь", "пас", "не записываем", "всё, не могу", "не торг", "нет") and weekday/month-name lists from the OOF autopsy texts (train side only). Verify: selfcheck fixtures — buyer "Ок, в 17:30 подъеду" does NOT flip `accept_after` (clock token in clause), "да" answering "к сожалению нет, временно не работаю" does NOT count, "давай, ок" with price in clause DOES count, seller "покажу"/"заберём" inside longer words never substring-match; alignment of all rows and the existing feature/selfcheck counts unchanged.

## 2. New deal-closure columns

- [ ] 2.1 `buyer_offer_refused` column: a buyer message carries a price-like candidate span, no clause-aware accept follows it anywhere, and a later seller message matches the refuse vocabulary or no seller message follows the buyer's price at all. Verify: selfcheck fires on autopsy fixtures chat 17858899038 ("500 минут возьмёте?" → "не работаю", buyer "Ок" must not suppress), 9091409946 ("Пол" junk case excluded — no buyer price) and a dialog where the seller accepts for real (stays 0); macro stays feature-only (no gate): a dialog where it fires and the GBM scores above threshold still answers the span.
- [ ] 2.2 `seller_confirm_then_refuse` column: after the last seller numeric quote a seller message matches confirm words ("верно", "записываю", "запишу", "подходит", "сделаем", "можно") and a later buyer message matches refuse/hesitate words ("дорого", "пока это дорого", "подумаю", "позже", "не сейчас") with no clause-aware accept after the confirm. Verify: selfcheck fires on fixture 35191332239 ("178 т.+ стеклопакеты 80т. / Верно?" → "Превентивно Всё верно, могу записать вас на замер?" → "Пока для меня это дорого") and does NOT fire when the buyer accepts after the confirm; `no_buyer_ack` and this column differ on that fixture (discriminating case recorded in design open question 3).
- [ ] 2.3 Append both columns to `FEATURES` (31 → 33) and to `dialog_features` emission; matrix stays one row per candidate aligned with y/chats/spans; the 20-dialog alignment selfcheck re-runs; two columns added to existing per-candidate dicts. Verify: `build_dataset` width == len(FEATURES), selfcheck passes end-to-end, OOF train run prints per-vertical F1s.

## 3. Candidate-grammar junk suppression (candidate_recall.py)

- [ ] 3.1 Measure first: over priced train targets, count how many gold target strings are date spans, day/month/minute quantity spans, Cyrillic-model-prefix spans, bare 8+ digit runs, or word-only spans without price context. Verify: the script prints the count and it must be 0 (recall floor 1.000) before any rule ships; if nonzero, the rule for that class falls back to a feature-only `junk_span` column instead (design open question 1).
- [ ] 3.2 Emission rules in `candidate_recall.py`: date suppression (digit span immediately followed by month-name genitive "января".."декабря" or preceded by weekday "пн"/"вт"/"среда"/"четверг"/"пятница"/"суббота"/"воскресенье" tokens), day/month/minute units ("день","дня","дней","месяц","месяца","минут","минута","минутах") in the quantity context the way "метр"/"кг" already trap; Cyrillic model prefix (word-glued or immediately preceding: "газ","ваз","тойота","уаз","мерседес","хендай","киа" whitelist from train-text frequency) marks the span not-price-like like the Latin path; bare 8+ digit runs without separators/currency/unit stay candidates but are additionally tagged with `is_part_number`-style drop IN the emission (phone pattern `8`/`7`/`+` 7+ runs are kept via the existing phone guard); word-only spans without currency/unit context are not emitted. Verify: selfcheck — "25 февраля", "100 метров", "3 в день", "газ 3110", "2838790310" (not phone) are not candidates; "8000", "12000", "за 1500 руб", "500 тыс" (real price shapes from the same fixtures) still ARE candidates and every priced train target still appears verbatim (3.1 re-run).

## 4. OOF gate and protocol

- [ ] 4.1 After workstreams 1–3: `python classifier.py --train-only --mlflow` — OOF Services F1 > 0.6186, OOF Realty F1 >= 0.7681, Goods/Transport not below the shipped config's numbers (Goods 0.8142, Transport 0.8108); the per-vertical OOF F1s print and the run logs to MLflow experiment avito-price-classifier with params (reconciliation mode, accept-precision on/off, junk-suppression on/off, source change) and the per-vertical metrics.
- [ ] 4.2 One final `python classifier.py --mlflow` (val evaluated exactly once for the final config, protocol from the spec "evaluated exactly once with the frozen threshold" applies to each config; the new config gets its own single run): report per-vertical F1, macro-F1, threshold against 0.7710 and the public non-BERT reference 0.817.
- [ ] 4.3 Constraint compliance: no new dependencies, CPU-only, the lightgbm/xgboost/catboost import assertion passes, `candidate_recall.py` change keeps `selfcheck` recall tables on train (recall floor from 3.1), `data/` read-only, val measured once.

## 5. Spec sync

- [ ] 5.1 If validation flags `candidate_recall.py` as belonging to the archived candidate-generation-recall change's artifacts rather than `candidate-classification`, split the grammar workstream into its own change (same four workstreams, spec delta attached to the recall capability path) and keep this change's `candidate-classification` delta to classifier.py behavior only.