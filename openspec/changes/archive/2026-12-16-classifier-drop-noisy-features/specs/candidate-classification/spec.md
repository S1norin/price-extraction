# Spec Delta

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
- **THEN** it joins the shipped encoder score table and proceeds with the 29-column matrix

#### Scenario: Missing default encoder table fails loudly
- **WHEN** the default encoder score table is absent
- **THEN** the run stops with an error naming the expected path and the command to generate it, and it does not silently fall back to the classic stack

#### Scenario: Classic fallback is explicit
- **WHEN** the classifier is run with the classic flag
- **THEN** the encoder score column is omitted, the matrix uses the 28-column classic width, and the run records the encoder score as absent

#### Scenario: Conflicting scoring flags are rejected
- **WHEN** the classic flag is combined with an encoder score, validation-score, or model flag, or with artifact saving
- **THEN** the run stops with an error instead of choosing a mode silently

#### Scenario: Encoder path flags name the encoder score inputs
- **WHEN** the user overrides the encoder score table, encoder validation-score table, or encoder checkpoint
- **THEN** the command accepts `--bert-scores`, `--bert-val-scores`, and `--bert-model`, and the former `--scores`, `--val-scores`, and `--encoder-model` names are rejected

#### Scenario: Artifact saving stays encoder-only
- **WHEN** artifact saving is requested
- **THEN** the run requires an encoder score table and an encoder checkpoint, resolves their defaults when not overridden, and produces the same 29-column self-contained bundle contract

### Requirement: Deal-closure negotiation features
The per-candidate score SHALL incorporate the remaining negotiation-outcome signals that distinguish a dialog where an acceptable price was actually agreed from a price-shopping dialog that never closed: whether the candidate value appears only inside interrogative turns, whether the number sits adjacent to dimension, size, time-slot, or model-number patterns, and whether a seller quote was never acknowledged by the buyer. The end-of-dialog hesitation and third-party retelling columns are excluded from the feature matrix because the audit showed no stable contribution. These signals SHALL enter the scorer as additional per-candidate features and SHALL NOT act as a hard gate, a second threshold, or a replacement for the existing feature set or answer-selection rule.

#### Scenario: Unclosed price-shopping dialogs are down-weighted
- **WHEN** a NONE dialog contains quoted numbers and the last seller quote was never acknowledged by the buyer
- **THEN** its candidates receive lowered scores, reducing the rate at which such dialogs clear the single global threshold

#### Scenario: The features are signals, not rules
- **WHEN** a deal-closure feature fires on a dialog that does contain an acceptable price
- **THEN** the GBM can still score a candidate above the threshold, and the answer-selection rule (highest score above the single global threshold) is unchanged

#### Scenario: Deal-closure features are leakage-free
- **WHEN** the deal-closure signal is fitted or mined
- **THEN** it is fitted on train labels and train targets only, produced out-of-fold by dialog-grouped cross-validation, and no validation information enters any fitted artifact

## ADDED Requirements

### Requirement: Pruned noisy classifier features
The classifier feature matrix SHALL exclude the removed noisy and obsolete columns `is_phone`, `excl_delivery`, `seller_counter`, `ends_in_hesitation`, and `third_party_quote`, and SHALL omit the `deal_candidate_flags` block. The default encoder path SHALL contain 29 columns made of 26 hand-crafted columns, 2 stage-2 probability columns, and 1 encoder score column. The classic path SHALL contain 28 columns without the encoder score column. The registered block set SHALL contain 10 active blocks, and the relative order of all surviving columns SHALL remain unchanged.

#### Scenario: Removed columns are absent
- **WHEN** the feature matrix is assembled on any split
- **THEN** the columns `is_phone`, `excl_delivery`, `seller_counter`, `ends_in_hesitation`, and `third_party_quote` do not exist in the matrix

#### Scenario: Widths and block count match the pruned contract
- **WHEN** the registry is resolved with the encoder available
- **THEN** the feature record has 29 ordered columns and 10 active blocks, and the classic resolution has 28 ordered columns and omits only the encoder score and encoder block

#### Scenario: Legacy bundle manifests are rejected
- **WHEN** prediction receives a bundle whose manifest describes the old 34-column feature order or the removed `deal_candidate_flags` block
- **THEN** prediction stops with a manifest mismatch error instead of scoring with a shifted feature layout

### Requirement: Numeric normalization has no phone heuristic
Numeric normalization SHALL NOT classify a digit run as a phone number based on its digit count and leading digit, because input phone numbers are replaced by `<PHONE-#...>` placeholders. A long numeric price such as `7500000` SHALL yield a normal numeric value and numeric shape features such as `value_log10` SHALL be computed for it.

#### Scenario: Long numeric price remains numeric
- **WHEN** a candidate is `7500000`
- **THEN** numeric normalization returns 7500000 rather than an unparseable phone value, and the numeric shape feature `value_log10` is finite

#### Scenario: Phone placeholders are not candidates or features
- **WHEN** a dialog contains `<PHONE-#0>`
- **THEN** no phone-specific feature column is emitted and the placeholder text is not treated as a numeric price

### Requirement: Word-aware seller reaction matching
Seller acceptance and rejection signals SHALL match whole tokens rather than arbitrary substrings. Short entries of up to three characters SHALL require token boundaries on both sides, and longer entries SHALL require a boundary at the start while still matching inflected continuations of the same stem. A substring such as `ок` inside `пока` SHALL NOT count as acceptance, and `нет` inside a longer word SHALL NOT count as rejection.

#### Scenario: Embedded accept substring is ignored
- **WHEN** the next seller message is `Пока нет` and no whole acceptance word is present
- **THEN** the seller acceptance signal is 0

#### Scenario: Embedded reject substring is ignored
- **WHEN** the next seller message mentions `быстрый интернет` and no standalone rejection word is present
- **THEN** the seller rejection signal is 0

#### Scenario: Whole words and inflected stems still match
- **WHEN** the next seller message contains `Ок` or `согласен` for acceptance, or `дорого` or `не отдам` for rejection
- **THEN** the corresponding seller reaction signal is 1
