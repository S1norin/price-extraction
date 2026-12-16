# Spec Delta

## ADDED Requirements

### Requirement: Russian numeral candidate extraction and normalization
The candidate generator SHALL recognize verbatim Russian numeral phrases in buyer messages, including standard number words in inflected forms, scale words, mixed word/digit phrases, and tested slang. It SHALL keep full mined target phrases verbatim, SHALL use word-boundary matching so a numeral word is not matched inside a longer word, and SHALL NOT emit non-numeral fragments of multiword phrases as standalone candidates. Numeric normalization SHALL assign values to word-only and mixed word/digit spans, including scales, currency tails, and range upper bounds, SHALL leave ambiguous slang unvalued when no reliable magnitude is known, and SHALL NOT rewrite, shorten, or alter the emitted surface span.

#### Scenario: Inflected word numeral is emitted and valued
- **WHEN** a buyer message contains a standard Russian numeral phrase such as `две тысячи рублей` or `пятьсот тысяч`
- **THEN** the candidate generator emits the verbatim phrase as one candidate and numeric normalization assigns the corresponding numeric value

#### Scenario: Numeral fragments are suppressed
- **WHEN** a buyer message contains `пол цены` or `полтора миллиона`
- **THEN** the full valid phrase remains a candidate when present, while `пол`, `цены`, `руб` and other non-numeral fragments are not emitted as standalone candidates, and `пол` is not matched inside a longer word

#### Scenario: Mixed Russian numeral is valued
- **WHEN** a buyer message contains a mixed phrase such as `миллион двести` or `1 млн 200`
- **THEN** the verbatim phrase is emitted as one candidate and numeric normalization assigns the same numeric value to both forms

#### Scenario: Range uses the upper bound
- **WHEN** a candidate span expresses a price range such as `60-80 к`
- **THEN** its numeric value uses the upper bound while the emitted candidate span stays the original verbatim text

#### Scenario: Ambiguous slang stays unvalued
- **WHEN** a candidate span is a slang price word whose magnitude depends on context
- **THEN** the span is still emitted verbatim and normalization does not invent a numeric value

#### Scenario: Surface text is never rewritten
- **WHEN** a word numeral candidate is produced and normalized
- **THEN** the candidate text and the final answer use the original characters from the buyer message

## MODIFIED Requirements

### Requirement: Position-aware candidate export
The candidate-generation module SHALL provide an export in which every candidate span is tied to the buyer message index and the span's character offsets within that message, in addition to the existing string-only API. The existing API SHALL remain available, candidate spans SHALL remain verbatim, and the measured recall of priced train and validation dialogs SHALL stay at or above the recorded floors of 0.9810 train and 0.9763 validation after Russian numeral handling is applied.

#### Scenario: Every candidate carries its location
- **WHEN** the position-aware export is run on a labeled dialog
- **THEN** each candidate record identifies the buyer message it came from and the exact verbatim span, and the span text matches the corresponding string-only candidate

#### Scenario: Existing recall behavior is preserved
- **WHEN** recall is re-measured after Russian numeral candidate handling is introduced
- **THEN** train recall is at least 0.9810 and validation recall is at least 0.9763, with the measured values recorded

### Requirement: No new dependencies
The classifier SHALL run on CPU without requiring a GPU and SHALL NOT import torch or transformers on any classifier path. It MAY use pinned CPU Python libraries recorded in the artifact manifest, including `pymorphy3` for Russian numeral handling, and MAY use the optional gradient-boosting libraries LightGBM, XGBoost, or CatBoost. The default model family SHALL remain scikit-learn `HistGradientBoostingClassifier` unless a separate measured configuration clears the fixed-threshold OOF gate. The classic fallback SHALL NOT require a gradient-boosting library beyond scikit-learn.

#### Scenario: Runs without gradient-boosting libraries beyond scikit-learn
- **WHEN** the classifier is executed in an environment without LightGBM, XGBoost, or CatBoost
- **THEN** the default and classic paths complete training, threshold selection, and reporting without importing any of them

#### Scenario: Runtime stays CPU-only and torch-free
- **WHEN** any classifier path runs
- **THEN** it completes without a GPU and without importing torch or transformers

#### Scenario: New CPU dependency is declared and recorded
- **WHEN** the classifier uses `pymorphy3` for Russian numeral handling
- **THEN** its version is pinned and recorded in the saved artifact manifest

#### Scenario: Optional boosting library cannot silently become the default
- **WHEN** LightGBM, XGBoost, or CatBoost is installed
- **THEN** the default model family remains scikit-learn `HistGradientBoostingClassifier` until a separate measured configuration is accepted
