# Spec Delta

## MODIFIED Requirements

### Requirement: Per-candidate scoring
The classifier SHALL assign every generated candidate a score in [0, 1] interpreted as the probability that the candidate span is the dialog's acceptable price, where a candidate is labeled positive if and only if its text equals the dialog's target verbatim. The feature record for a candidate SHALL include exactly one encoder score column carrying the fine-tuned encoder's probability for that candidate's span, joined by candidate location, and that column SHALL NOT replace any existing feature column.

#### Scenario: Training uses train labels only
- **WHEN** the scorer is fitted
- **THEN** labels come exclusively from the train split, and no validation target enters any fitted artifact

#### Scenario: None-dialog candidates are all negative
- **WHEN** a dialog's target is NONE
- **THEN** all of its candidates carry the negative label

#### Scenario: The encoder score arrives as one column
- **WHEN** the feature matrix is assembled
- **THEN** its width equals the previous column count plus one, and every candidate row carries an encoder score in [0, 1]

#### Scenario: A candidate with no encoder score is refused
- **WHEN** a candidate produced by the generator has no matching record in the score table
- **THEN** the run stops with a message naming the missing location, rather than silently imputing a score

## ADDED Requirements

### Requirement: Encoder scores are out-of-fold on the train side
The classifier SHALL join train-side encoder scores produced out-of-fold by dialog-grouped folds, and SHALL join validation-side encoder scores produced by the encoder fitted on all train dialogs. A single encoder model SHALL NOT supply both the train-side and the validation-side scores of one run.

#### Scenario: Train-side scores are out-of-fold
- **WHEN** the augmented train matrix is assembled
- **THEN** each train candidate's encoder score comes from a model that trained on no dialog sharing its `chat_id`

#### Scenario: Validation-side scores come from the full-train encoder
- **WHEN** the validation matrix is assembled
- **THEN** its encoder scores come from the encoder fitted on all train dialogs, with no validation target involved

#### Scenario: Fold grouping matches the gradient-boosting folds
- **WHEN** both fold loops run in one execution
- **THEN** the encoder fold assignment and the gradient-boosting fold assignment use the same dialog grouping, so no dialog straddles a fold boundary in either

### Requirement: Threshold and reconciliation protocol is unchanged by the encoder column
Adding the encoder score column SHALL NOT change the single global threshold protocol, the surface-style reconciliation rule, or the verbatim span output. The threshold SHALL still be selected on out-of-fold train scores under the same protocol, and validation SHALL still be evaluated exactly once per configuration.

#### Scenario: One global threshold still applies
- **WHEN** the threshold is selected with the encoder column present
- **THEN** one global value is chosen on out-of-fold train scores and applied to every vertical, with no per-vertical threshold introduced

#### Scenario: Validation is evaluated once for the new configuration
- **WHEN** validation is run for a configuration that includes the encoder column
- **THEN** validation is scored exactly once with that configuration's frozen threshold, and the report prints the four per-vertical F1s, the macro-F1, and the threshold

#### Scenario: Answers stay verbatim spans
- **WHEN** an answer is produced for a dialog
- **THEN** the answer is the verbatim text of a candidate span produced by the generator, and the encoder contributes no rewriting, normalization, or numeric substitution