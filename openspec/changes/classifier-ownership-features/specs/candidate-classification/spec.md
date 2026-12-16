# Spec Delta

## ADDED Requirements

### Requirement: Ownership evidence features
The per-candidate feature record SHALL include three label-free ownership-evidence features appended after the existing hand-crafted columns. `retold_price_dialog` SHALL be 1 when buyer dialog wording matches an expanded third-party or retold price lexicon, including gender and aspect variants such as `"нашла"`, `"нашли"`, `"у знакомого"`, `"мне сказали"`, and `"скинул"`. `role_inverted_buyer` SHALL be 1 when buyer dialog wording matches a seller or intermediary role lexicon such as `"продаю"`, `"отдам"`, and `"предложите собственнику"`. `matches_seller_quote` SHALL be 1 when the candidate's normalized numeric value matches any seller numeric quote anywhere in the dialog. All three SHALL be computed without reading targets or validation labels, SHALL be deterministic across train, validation, and test, and SHALL NOT act as a hard gate, a second threshold, a replacement for existing features, or a change to answer selection.

#### Scenario: Retold price wording fires across the buyer dialog
- **WHEN** a buyer message anywhere in the dialog contains a third-party price phrase such as `"Я уже за 2500 нашла"` or `"Мне весь дом обтянули за 80 тысяч"`
- **THEN** `retold_price_dialog` is 1 for every candidate in that dialog

#### Scenario: Ordinary offer wording stays quiet
- **WHEN** the buyer dialog contains only ordinary offer wording such as `"За 5000 заберу"`
- **THEN** `retold_price_dialog` is 0

#### Scenario: Role-inverted buyer wording fires
- **WHEN** a buyer message contains seller or intermediary wording such as `"продаю GTX 970"` or `"предложите собственнику"`
- **THEN** `role_inverted_buyer` is 1 for every candidate in that dialog

#### Scenario: Candidate matches a seller quote
- **WHEN** a candidate's normalized numeric value equals any numeric value stated by the seller anywhere in the dialog
- **THEN** `matches_seller_quote` is 1 for that candidate

#### Scenario: Candidate without a seller match stays quiet
- **WHEN** a candidate has no normalized value or its value appears in no seller message
- **THEN** `matches_seller_quote` is 0 for that candidate

#### Scenario: Ownership features are label-free
- **WHEN** the features are computed for validation or test input
- **THEN** no target or train-mined label statistic is read, and the same dialog produces the same three values as it did on train

#### Scenario: Ownership features are signals, not rules
- **WHEN** an ownership feature fires on a dialog that does contain an acceptable price
- **THEN** the GBM can still score a candidate above the single global threshold, and the answer-selection rule is unchanged

## MODIFIED Requirements

### Requirement: Per-candidate scoring
The classifier SHALL assign every generated candidate a score in [0, 1] interpreted as the probability that the candidate span is the dialog's acceptable price, where a candidate is labeled positive if and only if its text equals the dialog's target verbatim. In its default scoring path the candidate feature record SHALL include exactly one encoder score column carrying the fine-tuned encoder's probability for that candidate's span, joined by candidate location, and that column SHALL NOT replace any existing feature column. The classifier SHALL also expose an explicit classic fallback path whose candidate feature record omits the encoder score column and whose run SHALL record the encoder score as absent.

#### Scenario: Training uses train labels only
- **WHEN** the scorer is fitted
- **THEN** labels come exclusively from the train split, and no validation target enters any fitted artifact

#### Scenario: None-dialog candidates are all negative
- **WHEN** a dialog's target is NONE
- **THEN** all of its candidates carry the negative label

#### Scenario: The encoder score arrives as one column
- **WHEN** the feature matrix is assembled without the classic flag
- **THEN** its width equals the previous column count plus one, and every candidate row carries an encoder score in [0, 1]

#### Scenario: A candidate with no encoder score is refused
- **WHEN** a candidate produced by the generator has no matching record in the score table on the default path
- **THEN** the run stops with a message naming the missing location, rather than silently imputing a score

#### Scenario: Default encoder table is resolved automatically
- **WHEN** the classifier is run without an encoder score flag and without the classic flag
- **THEN** it joins the shipped encoder score table and proceeds with the 37-column matrix

#### Scenario: Missing default encoder table fails loudly
- **WHEN** the default encoder score table is absent
- **THEN** the run stops with an error naming the expected path and the command to generate it, and it does not silently fall back to the classic stack

#### Scenario: Classic fallback is explicit
- **WHEN** the classifier is run with the classic flag
- **THEN** the encoder score column is omitted, the matrix uses the classic width, and the run records the encoder score as absent

#### Scenario: Conflicting scoring flags are rejected
- **WHEN** the classic flag is combined with an encoder score, validation-score, or model flag, or with artifact saving
- **THEN** the run stops with an error instead of choosing a mode silently

#### Scenario: Encoder path flags name the encoder score inputs
- **WHEN** the user overrides the encoder score table, encoder validation-score table, or encoder checkpoint
- **THEN** the command accepts `--bert-scores`, `--bert-val-scores`, and `--bert-model`, and the former `--scores`, `--val-scores`, and `--encoder-model` names are rejected

#### Scenario: Artifact saving stays encoder-only
- **WHEN** artifact saving is requested
- **THEN** the run requires an encoder score table and an encoder checkpoint, resolves their defaults when not overridden, and produces the same 37-column self-contained bundle contract
