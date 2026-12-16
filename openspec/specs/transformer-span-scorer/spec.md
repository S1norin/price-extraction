# transformer-span-scorer Specification

## Purpose
Scores every verbatim price candidate with a fine-tuned Russian encoder over the whole dialog, so the classifier can weigh contextual negotiation signals that hand-written vocabularies cannot express, and exports those scores as a table the sklearn-only classifier can join by candidate location.

## Requirements

### Requirement: One score per candidate, keyed by location
The scorer SHALL emit exactly one score in [0, 1] for every candidate produced by the candidate generator for every dialog of the requested split, and each record SHALL identify the dialog by `chat_id`, the buyer message index the span came from, and that span's start and end offsets within the message.

#### Scenario: Every candidate is scored
- **WHEN** the scorer runs on a labeled split
- **THEN** the number of emitted records equals the number of candidates the generator produces for that split, with no dialog and no candidate missing

#### Scenario: Locations identify the same spans the classifier uses
- **WHEN** a scorer record is joined to the classifier's candidate list by `chat_id`, message index, and offsets
- **THEN** the span text at those offsets equals the candidate text the classifier scores for that record

#### Scenario: Duplicate locations do not appear
- **WHEN** the same dialog yields the same span at the same offsets twice
- **THEN** the emitted table carries one record for that location

### Requirement: Scores come from a dialog-level encoding
The scorer SHALL score all candidates of a dialog in a single encoding pass over that dialog's messages at the selected encoder's own maximum sequence length, and SHALL NOT re-encode one dialog separately per candidate. When speaker-role marker mode is selected, the encoded dialog SHALL make each message's speaker role visible using the buyer marker `Покупатель: ` for buyer messages and the seller marker `Продавец: ` for seller messages, and the assembled text SHALL be derived from the same message order and message text. A dialog longer than that encoder ceiling SHALL be reduced by a truncation rule that is stated and applied consistently to every such dialog.

#### Scenario: One pass covers every candidate of a dialog
- **WHEN** a dialog with several candidates is scored
- **THEN** all of its candidates receive scores from the same encoding pass over the dialog text

#### Scenario: Speaker roles are visible to the encoder
- **WHEN** a dialog is scored with speaker-role marker mode enabled and contains both buyer and seller messages
- **THEN** each message in the assembled dialog carries the marker for its `side`, with buyer messages marked as buyer and seller messages marked as seller

#### Scenario: Role markers preserve candidate locations
- **WHEN** a buyer message candidate is scored with role markers present
- **THEN** its emitted table record keeps the same `chat_id`, message index, and message-local start and end offsets it has without role markers

#### Scenario: Whole dialogs fit inside the encoder ceiling
- **WHEN** the scorer runs on a split whose dialogs all fit the selected encoder's maximum sequence length
- **THEN** no dialog is truncated and every candidate is scored from the full dialog text

#### Scenario: An over-ceiling dialog is truncated by a stated rule
- **WHEN** a dialog exceeds the selected encoder's maximum sequence length
- **THEN** the same truncation rule is applied to every such dialog, and the scorer reports how many dialogs were truncated

### Requirement: Span readout survives tokenizer segmentation
The score for a candidate SHALL be computed from the encoder states of the tokens that overlap that candidate's character range, so that a candidate whose characters are split across several tokens, or share a token with neighbouring characters, is still scored rather than dropped.

#### Scenario: A span sharing tokens with its neighbours is scored
- **WHEN** a candidate's character range is not covered by any single token, because the tokenizer merged its characters with adjacent text
- **THEN** the candidate still receives a score computed from the overlapping tokens

#### Scenario: No candidate is dropped for segmentation
- **WHEN** the train-side table is written
- **THEN** no candidate is recorded as unscoreable for tokenizer-segmentation reasons

### Requirement: Train-side scores are out-of-fold
For the train split, the scorer SHALL produce every candidate score from a model that did not train on any dialog sharing that dialog's `chat_id`, using dialog-grouped folds, and SHALL report the fold assignment so the classifier can reuse the same grouping.

#### Scenario: No dialog is scored by a model that trained on it
- **WHEN** the train-side score table is produced
- **THEN** every record's score comes from a model whose training folds contain no dialog with the same `chat_id`

#### Scenario: Fold assignment is exported
- **WHEN** the train-side score table is written
- **THEN** it carries the fold index per dialog alongside the scores

### Requirement: Fitted artifacts never see the validation targets
No encoder weight, normalization statistic, threshold, or vocabulary used to produce a score for any split SHALL be fitted using validation targets.

#### Scenario: Validation split is scored by a train-fitted encoder
- **WHEN** the validation split is scored
- **THEN** the encoder weights come exclusively from a fit on train dialogs, and no validation target influenced them

### Requirement: Both encoders are measured before one ships
The scorer SHALL be runnable with either of the two candidate encoders selected by a single parameter, and a ship decision SHALL be made only on out-of-fold train macro-F1 and per-vertical out-of-fold F1, with no validation evaluation used to choose between them.

#### Scenario: Encoder is a parameter
- **WHEN** the scorer is run for the second encoder
- **THEN** the same script produces scores without code changes beyond the encoder parameter

#### Scenario: Ship decision uses train signal only
- **WHEN** the two encoders are compared
- **THEN** the comparison reports out-of-fold train macro-F1 and the four per-vertical out-of-fold F1s, and no validation number appears in the decision

### Requirement: Scoring runs off the local GPU
The scorer SHALL be executable in a remote GPU session, and its score table SHALL be a plain file the classifier can read without the encoder, the encoder framework, or GPU access present.

#### Scenario: Classifier reads the table without a GPU
- **WHEN** the classifier joins a score table on a machine with no GPU and no encoder installed
- **THEN** it completes training, threshold selection, and reporting using the table alone

#### Scenario: Table is inspectable
- **WHEN** the score table is opened
- **THEN** its columns include the candidate location, the score, and the encoder and fold identifiers that produced the score

### Requirement: Role-marker mode is explicit and consistent
When speaker-role markers are requested, every encoder scoring pass for that configuration, including out-of-fold train scoring, full-train validation scoring, and prediction-time live scoring, SHALL use the same buyer and seller role markers. When role markers are not requested, messages SHALL be joined without markers. The score-table schema and one-row-per-candidate-location contract SHALL remain unchanged, and the reported truncation counts SHALL reflect the assembled text for the selected mode.

#### Scenario: Role mode is used consistently across scoring stages
- **WHEN** a role-marker configuration is used for out-of-fold train scores, full-train validation scores, and live prediction
- **THEN** all three stages assemble dialogs with the same buyer and seller role markers and preserve the same candidate location keys

#### Scenario: Unprefixed default remains unchanged
- **WHEN** the scorer runs without the role-marker option
- **THEN** dialogs are assembled from message texts without role markers and existing unprefixed score tables remain comparable

#### Scenario: Truncation reflects the selected input mode
- **WHEN** speaker-role markers push additional dialogs past the encoder ceiling
- **THEN** the scorer reports truncation counts for the role-marker input mode and still emits one score per candidate location
