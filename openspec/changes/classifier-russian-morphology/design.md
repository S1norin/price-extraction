# Design

## Context

See `proposal.md - Why`. `candidate_recall.py` mines word vocabulary from train targets and matches it as a regex alternation over buyer messages. Only one-character terms get regex word boundaries, so multi-character fragments such as `пол` match inside longer words and non-numeral tokens from multiword targets become standalone candidates. `features.normalize_value` parses digit runs, glued units, currency tails, and grouping separators, but returns `None` for every word-only span.

Train has `7,164` word-only candidates and `77` exact gold matches; `пол` accounts for `1,722` candidates with no positive match. The current shipped classifier is the 29-column tiny2 configuration with OOF official macro-F1 `0.8257` at threshold `0.250790`; validation was not evaluated for it. Candidate locations are the join key between the candidate generator, classifier features, encoder score tables, and prediction bundle, so changing candidate spans requires regenerated score tables and artifacts while old tables remain available for rollback.

The dependency rule in `candidate-classification` currently permits only pandas, numpy, scikit-learn and the standard library and forbids LightGBM, XGBoost, CatBoost and GPU. `pymorphy3` is not installed, LightGBM `4.7.0` is installed, and XGBoost and CatBoost are not.

## Goals / Non-Goals

**Goals:**

- Remove high-noise word fragments and substring matches while preserving every priced train and validation target through direct candidates or higher recall.
- Give word-only and mixed Russian numeral spans normalized numeric values without changing their verbatim surface text.
- Rewrite the dependency contract to permit pinned CPU libraries, including optional boosting libraries, while keeping the classifier CPU-only, torch-free, and scikit-learn by default.
- Record the new dependency and model family in the prediction artifact manifest.

**Non-Goals:**

- No encoder architecture change; the speaker-role `--role-markers` assembly is measured only as a pre-registered comparison arm against the unprefixed morphology reference.
- No model-family switch; LightGBM, XGBoost and CatBoost remain optional until a separate measured configuration passes the fixed-threshold OOF gate.
- No numeric rewriting of candidate or answer spans, no per-vertical threshold, and no validation evaluation during development.
- No new dependency beyond the pinned Russian morphology package required for this change.

## Decisions

### 1. Allow pinned CPU libraries and keep the default model unchanged

The dependency requirement becomes CPU-only and torch-free rather than scikit-learn-only. `pymorphy3` becomes the required Russian morphology dependency on every path, including `--classic`, `features.py`, and prediction. LightGBM, XGBoost and CatBoost become permitted optional CPU libraries, but the default model family stays `HistGradientBoostingClassifier` until a separate arm clears the pre-registered OOF gate. The runtime guard in `classifier.py` stops asserting that boosting libraries are absent and instead checks the torch-free, CPU-only boundary. The bundle manifest records `pymorphy3` version and a model-family identifier.

Alternative considered: keep the ban and hand-write Russian numeral tables. That avoids one dependency but loses lexical inflection coverage and requires maintaining a large morphology table by hand.

### 2. Put the shared Russian numeral parser in `candidate_recall.py`

`features.py` already imports `candidate_recall.py`, and both training and prediction import the pair, so the parser lives there and `features.normalize_value` calls it for word-only and mixed spans. A cached `pymorphy3.MorphAnalyzer` supplies token tags and lexeme forms. Static Russian numeral rules and a small tested slang table are linguistic resources, not fitted target statistics; any target-mined phrase vocabulary stays train-only as before.

Alternative considered: a new root module. That adds a fourth pipeline module and another import edge without improving ownership, because candidate generation and normalization must share the same parse.

### 3. Match tokens with boundaries and separate full phrases from fragments

Mined multiword target phrases remain boundary-protected candidates so unusual gold forms such as `пол цены`, `одну тысячу рублей`, and `тысячи две` keep working. Individual mined tokens are emitted only when `pymorphy3` or the numeral lexicon identifies a numeral, scale, or tested slang term. Buyer messages are scanned with offset-preserving token boundaries to group contiguous numeral, scale, mixed digit/word, and currency-tail tokens into one verbatim candidate such as `пятьсот тысяч` or `миллион двести`. Substring matches inside longer words are rejected.

Alternative considered: keep the regex alternation and only add word boundaries. That removes substring noise but still leaves non-numeral fragment candidates and cannot merge unseen inflected phrases.

### 4. Parse values conservatively and never change the surface

The parser assigns numeric values for standard numeral words and inflected forms, scales, mixed digit/word combinations, currency tails, and range upper bounds. Standard Russian forms are handled through morphology; typo forms already present in the train-mined phrase list stay supported. Ambiguous slang such as `полтинник` or `сотка` stays emitted verbatim and unvalued until a tested magnitude rule exists. The candidate span and final answer remain the exact substring from the buyer message.

Alternative considered: guess slang magnitudes from nearby numbers. That risks injecting wrong magnitudes into rank, prior-gap, seller-echo, and reconciliation features, where a wrong value can outweigh the benefit of any value.

### 5. Measure before regenerating score tables and artifacts

Unit checks cover token boundaries, fragment suppression, phrase merging, inflection coverage, mixed forms, range upper bounds, and surface preservation. Recall is measured on train and validation; train must stay at least `0.9810` and validation at least `0.9763`. The morphology change is measured on the classic CPU OOF path first for candidate and feature behavior. Once the new candidate keys are accepted, two encoder OOF tables are generated on those identical keys and classifier folds: an unprefixed morphology reference (messages joined by newlines, the shipped default assembly) and a role-marker table using `--role-markers`. Both tables write to new paths and leave the existing tables untouched.

The morphology gate compares the unprefixed table with the shipped tiny2-29 baseline at fixed threshold `0.250790`. The role arm compares the `--role-markers` table with the unprefixed morphology table at the same fixed threshold, using its own paired dialog bootstrap over dialogs and three fold-seed runs. Role markers are adopted only if the morphology configuration passes first and the role arm also clears the gate shape: macro gain of at least `+0.005` at the fixed threshold, no vertical drop over `0.003`, positive bootstrap direction, and positive fold-seed direction. A post-hoc own-threshold diagnostic may be reported but does not replace the fixed-threshold gate. Validation is evaluated once only for the finally accepted configuration.

Because candidate spans and locations change, existing score tables cannot be joined to the new candidate set, including the failed `scores/tiny2_role_oof_train.csv` experiment table. Old tables, checkpoint, and `artifacts/tiny2-29` stay untouched for rollback.

## Risks / Trade-offs

- `pymorphy3` dictionary loading and version drift can change token tags or lexemes → cache one analyzer per process, pin the package version, record it in the manifest, and keep deterministic unit fixtures.
- Suppressing fragments or merging phrases may drop a gold target or alter recall → run the recall measurement before accepting the parser and fail the change if train or validation recall falls below its floor.
- Unseen Russian typos such as `пятьсят` or `мильон` may lack a morphology parse → preserve train-mined full phrases verbatim and keep unseen typo handling conservative rather than fuzzy-matching aggressively.
- Range or slang parsing may assign a wrong numeric value and distort ranking features → treat ranges as upper bounds, leave ambiguous slang unvalued, and unit-test every parsed form without changing output spans.
- Allowing optional boosting libraries could leak into the default path → keep the default model-family check in selfchecks and manifest validation, and test that default and classic paths still run when LightGBM, XGBoost and CatBoost are absent.
- Candidate-key changes break all existing score-table joins → regenerate tables only after parser acceptance, write new paths, and keep the old tables and tiny2-29 bundle as the rollback path.

## Migration Plan

1. Pin and install `pymorphy3` in the user environment, rewrite the dependency requirement, update runtime guards and manifest fields, and verify the default path still runs without optional boosting libraries.
2. Add the shared numeral parser, boundary-safe candidate matching, and `normalize_value` delegation with unit fixtures and train/validation recall checks.
3. Run the classic CPU OOF measurement and record candidate-count, recall, macro-F1, and per-vertical results.
4. If the candidate and feature behavior is accepted, regenerate two encoder OOF tables for the new candidate keys (unprefixed morphology reference and `--role-markers` arm), run the fixed-threshold morphology gate and the role-arm comparison, and record both results in `measurements.md`.
5. On gate pass, build the new full-train checkpoint, validation table, and bundle, run prediction selfchecks, and evaluate validation once with the frozen threshold. On failure, keep the existing shipped pipeline, tables, checkpoint, and bundle and record the measured negative.
