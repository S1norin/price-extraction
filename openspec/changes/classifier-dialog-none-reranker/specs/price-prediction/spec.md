# Spec Delta

## MODIFIED Requirements

### Requirement: Self-contained prediction artifact bundle
The system SHALL save a prediction artifact bundle from a train-only run that contains the fitted listwise reranker state, the option-feature contract, the fine-tuned encoder checkpoint, and a manifest describing the candidate feature order, option feature schema, frozen global margin threshold, reranker identity, encoder identity, candidate vocabulary, and schema versions. Saving the bundle SHALL NOT read the validation split or change the frozen threshold protocol.

#### Scenario: Bundle is complete and self-contained
- **WHEN** a train-only run saves prediction artifacts to a target directory
- **THEN** the directory contains the manifest, the fitted listwise reranker state (including the option-scoring contract), both stage-2 TF-IDF and logistic helpers, vertical priors, the style-preference table, and the encoder checkpoint, and prediction can load it using that directory alone

#### Scenario: Bundle records the listwise schema version
- **WHEN** prediction artifacts are written by the accepted listwise path
- **THEN** the manifest records the `price-prediction-bundle-v3` schema version, the ordered 39 candidate feature names plus the option indicator, the reranker identity, and the frozen global margin threshold

#### Scenario: Saving does not read validation
- **WHEN** artifacts are saved from a train-only execution
- **THEN** no validation payload or validation target is read during threshold selection, final model fitting, or artifact writing, and the threshold equals the value selected on out-of-fold train predictions

#### Scenario: Mismatched bundle is rejected
- **WHEN** the manifest's feature order, option schema, schema version, reranker identity, or encoder identity disagrees with the loaded artifacts or the generated option rows
- **THEN** prediction stops with an error naming the mismatch instead of producing answers

#### Scenario: Legacy bundle is rejected with a rebuild message
- **WHEN** prediction is asked to load a pre-listwise bundle such as `price-prediction-bundle-v2`
- **THEN** it stops with an error naming the unsupported schema version and the rebuild command, rather than silently applying the old 34-column contract

### Requirement: Live encoder scoring at prediction time
The system SHALL score candidate spans for prediction with the saved fine-tuned encoder loaded from the artifact bundle. Each dialog SHALL be encoded in one pass at the encoder's own sequence ceiling with the existing overlap-based span readout, and prediction SHALL NOT require an intermediate score-table file. The encoder SHALL be mandatory for the listwise prediction bundle, and its live candidate scores SHALL feed both the dialog-relative features and the dialog's `NONE` option.

#### Scenario: Encoder scores candidates live
- **WHEN** prediction runs on an unlabeled dialog with candidates
- **THEN** every candidate receives an encoder score in [0, 1] from the loaded fine-tuned encoder in one dialog pass, without reading or writing a score-table CSV

#### Scenario: NONE option uses live candidate scores
- **WHEN** prediction builds the option table for a dialog with candidates
- **THEN** the dialog-relative candidate columns and the `NONE` option dialog-level fields are derived from the same live encoder scores without reading a score-table file

#### Scenario: Device selection follows availability
- **WHEN** the prediction device is not explicitly set
- **THEN** the accelerator is used when available and the CPU otherwise, and scoring produces the same candidate semantics on either device

#### Scenario: Missing encoder fails loudly
- **WHEN** the bundle's encoder checkpoint is missing or cannot be loaded
- **THEN** prediction stops with an error naming the missing or invalid checkpoint and does not silently fall back to the classic stack

### Requirement: Batch prediction from an unlabeled CSV
The system SHALL accept an input CSV with the task schema (`chat_id`, `vertical`, `payload`) without requiring a `target` column and SHALL produce exactly one prediction per input dialog. The prediction SHALL run candidate generation, the 39-column candidate feature record including dialog-relative features, `NONE` option assembly, the live encoder score, the saved listwise reranker with the frozen global candidate-versus-`NONE` margin threshold, and the existing surface-style reconciliation.

#### Scenario: Test split produces one answer per dialog
- **WHEN** prediction runs on `data/test.csv`
- **THEN** the output contains one row for every input `chat_id`, including dialogs with no candidate

#### Scenario: Candidate-less dialog answers NONE
- **WHEN** an input dialog produces no candidates
- **THEN** its answer is `NONE` and no reranker option row is built for it

#### Scenario: Prediction uses only train-fitted state
- **WHEN** prediction runs with an input that includes or omits a `target` column
- **THEN** the input target is never used, no model, helper, vocabulary, or threshold is fitted or changed during prediction, and all values come from the loaded artifact bundle

#### Scenario: NONE option is compared at prediction without labels
- **WHEN** prediction scores a dialog with candidates
- **THEN** the best candidate's option score is compared with the dialog's `NONE` option score through the frozen global margin threshold, and the answer is the verbatim candidate span only when the margin is exceeded
