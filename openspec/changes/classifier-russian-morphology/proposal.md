# Proposal

## Why

The candidate generator emits `7,164` word-only candidate spans on train, but only `77` of them match a gold target. Substring matching produces debris such as `1,722` `пол` candidates from words like `полтора`, and `normalize_value` returns `None` for every word-only span, leaving rank, prior-range, seller-echo, and reconciliation features blind to Russian word numerals. The current dependency rule also blocks the morphology library needed to parse Russian inflections correctly.

## What Changes

- Rewrite the classifier dependency requirement to allow pinned CPU Python libraries. `pymorphy3` becomes a required runtime dependency for candidate generation and feature normalization on every path, while the classifier remains torch-free and CPU-only with no GPU requirement.
- Permit LightGBM, XGBoost and CatBoost as optional pinned CPU libraries, but keep scikit-learn `HistGradientBoostingClassifier` as the default model family until a separate measured arm clears the pre-registered OOF gate. Record dependency versions and model family in the prediction bundle manifest.
- Add a Russian numeral parser using `pymorphy3` morphology tags to candidate generation and feature normalization. Keep full mined target phrases such as `пол цены` and `пятьсот тысяч` as verbatim candidates, stop emitting non-numeral fragments such as `цены` and `руб` as standalone candidates, merge contiguous numeral phrases, and cover inflected standard numeral forms.
- Assign numeric values to word-only and mixed word/digit spans through the parser, including scales, currency tails, and range upper bounds. Keep ambiguous slang unvalued until a tested rule exists, and never rewrite the spoken surface text.
- Remove or merge `7,164` high-noise word candidates and activate numeric feature columns for the surviving word numeral spans. Update the recall scenario from "identical numbers" to "not below train 0.9810 and val 0.9763"; measured recall must be recorded after the candidate change.
- Because candidate keys change, existing encoder score tables no longer align with the new candidate set. Measure the morphology change on the classic CPU path first at a fixed threshold, then regenerate encoder OOF tables for both the unprefixed morphology reference and the `--role-markers` arm on the new candidate keys. Build validation tables only for the accepted configuration.

## Capabilities

### New Capabilities
<!-- none: the change modifies candidate generation, normalization, and dependency requirements inside the existing capability -->

### Modified Capabilities
- `candidate-classification`: candidate export gains Russian numeral phrase generation and fragment suppression with recall floors instead of identical recall numbers; a new requirement defines word-numeral normalization; the dependency requirement permits pinned CPU libraries and optional boosting libraries while keeping the classifier CPU-only, torch-free, and scikit-learn default.

## Impact

- `candidate_recall.py`: `pymorphy3` tokenization and numeral analysis, boundary-safe word phrase matching, inflected-form expansion, fragment suppression, and numeric value parsing.
- `features.py`: `normalize_value` delegates word and mixed numeral spans to the shared parser; numeric shape, rank, prior, seller-echo, and reconciliation features change for affected candidates.
- `classifier.py` and `predict.py`: dependency policy and import assertion update, manifest records `pymorphy3` and model family, and candidate vocabulary changes.
- Score tables and artifacts: existing `scores/` tables and `artifacts/tiny2-29` remain rollback references until a new candidate-compatible configuration passes the fixed-threshold OOF gate.
- Dependencies: `pymorphy3` must be installed and pinned by the user before implementation; LightGBM `4.7.0` is already installed, while XGBoost and CatBoost are not.
