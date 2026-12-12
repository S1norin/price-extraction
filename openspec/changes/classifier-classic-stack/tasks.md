# Tasks

## 1. Position-aware candidate export

- [ ] 1.1 Add a position-aware export function to `candidate_recall.py` returning candidate records `(chat_id, vertical, split, msg_index, span, span_start, span_end)` for buyer messages, leaving the existing string API untouched; verify on a 20-dialog sample that every record's span text equals the corresponding string-only candidate and that re-measured recall is unchanged (train 0.9720, val 0.9636)

## 2. Feature engineering

- [ ] 2.1 Implement numeric features: normalized value with unit multipliers (к/тыс/тыщ/тр = 1e3, млн/млрд = 1e6), decimal-comma handling, phone guard (7+ digit runs starting with 8/7/+), and trailing-zero roundness; verify with spot checks: "2 700" → 2700, "12,5" → 12.5, "1000 руб." → 1000, "89261234567" → phone guard set
- [ ] 2.2 Implement local lexical-frame features: offer-frame, quantity-trap, exclusion-frame (discount/delivery/trade-in), and interrogative flags computed over left/right windows around the span; verify with spot checks on representative spans from `misses.csv` and priced targets
- [ ] 2.3 Implement the vertical price prior mined from train targets only (typical price magnitude per vertical); verify the mined medians match EDA expectations (Realty in the millions, Goods in the hundreds) and that no val target enters the mining step
- [ ] 2.4 Implement dialog-structure features: seller echo (verbatim or normalized value in an earlier seller message), seller reaction in the next turn (rejection/acceptance/counter-number), within-dialog value rank, and dialog scale context; verify seller echo fires on a synthetic dialog where the seller states the number before the buyer

## 3. Scorer and tuning protocol

- [ ] 3.1 Assemble the rectangular per-candidate feature matrix with labels (candidate text equals target verbatim; all candidates of NONE dialogs negative) and fit `HistGradientBoostingClassifier` under GroupKFold(5) grouped by chat_id; verify every OOF score is in [0, 1] and that no chat_id appears in both a training fold and its held-out fold
- [ ] 3.2 Select one global NONE threshold on the out-of-fold train scores maximizing train macro-F1; verify the result is a single scalar applied to all verticals and that it is logged in the run output

## 4. Validation report

- [ ] 4.1 Evaluate the validation split exactly once with the frozen threshold and print per-vertical F1 (Goods, Transport, Realty, Services), macro-F1, and the threshold used; verify the end-to-end run completes on CPU without importing lightgbm/xgboost/catboost, and that no validation label influenced fitting or threshold selection