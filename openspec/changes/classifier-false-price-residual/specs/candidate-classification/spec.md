# Spec Delta — candidate-classification

## MODIFIED Requirements

### Requirement: Deal-closure negotiation features
The per-candidate score SHALL incorporate negotiation-outcome signals that
distinguish a dialog where an acceptable price was actually agreed from a
price-shopping dialog that never closed. The signal set SHALL include whether
a candidate value appears only inside interrogative turns, whether the number
sits adjacent to dimension, size, time-slot, or model-number patterns, whether
a seller quote was never acknowledged by the buyer, whether the dialog ends in
buyer hesitation, whether the number is a third-party retelling, whether the
buyer's own price offer was refused or left unanswered by the seller, and
whether the seller confirmed a price and the buyer then refused. These signals
SHALL enter the scorer as additional per-candidate features and SHALL NOT act
as a hard gate, a second threshold, or a replacement for the existing feature
set or answer-selection rule.

#### Scenario: Unclosed price-shopping dialogs are down-weighted
- **WHEN** a NONE dialog contains quoted numbers but the buyer never acknowledged any price and the dialog ends in hesitation
- **THEN** its candidates receive lowered scores, reducing the rate at which such dialogs clear the single global threshold

#### Scenario: The features are signals, not rules
- **WHEN** a deal-closure feature fires on a dialog that does contain an acceptable price
- **THEN** the GBM can still score a candidate above the threshold, and the answer-selection rule (highest score above the single global threshold) is unchanged

#### Scenario: Deal-closure features are leakage-free
- **WHEN** the deal-closure signal is fitted or mined
- **THEN** it is fitted on train labels and train targets only, produced out-of-fold by dialog-grouped cross-validation, and no validation information enters any fitted artifact

#### Scenario: Acknowledgment words are price acceptance, not slot confirmation
- **WHEN** a buyer message carries an acknowledgment word ("ок", "да", "хорошо") but the same clause contains a clock, date, or weekday token and no price value
- **THEN** the message does not count as price acceptance, and the deal-closure flags (`no_buyer_ack`, `ends_in_hesitation`) are not switched off by it

#### Scenario: Acknowledgment words do not erase a refused buyer offer
- **WHEN** the buyer's own message carries a price-like span and the seller's later message refuses ("не заберём", "дорого", "пас", "не работаю") or the dialog simply ends on the buyer's price, and the only following buyer message is an acknowledgment to a non-price statement
- **THEN** the buyer-offer-refused signal fires on the dialog's candidates, and an acknowledgment word to the refusal does not suppress it

#### Scenario: Seller confirms and the buyer then refuses
- **WHEN** after a seller quote the seller confirms the price ("верно", "записываю", "подходит", "сделаем", "можно") and a later buyer message refuses or hesitates ("дорого", "пока это дорого", "подумаю", "позже", "не сейчас") with no buyer acceptance after the confirmation
- **THEN** the seller-confirms-then-buyer-refuses signal fires on the dialog's candidates even though the deal was briefly live

#### Scenario: The buyer-offer and seller-confirm signals are features, not gates
- **WHEN** either new signal fires on a dialog that does contain an acceptable price
- **THEN** the GBM can still score a candidate above the single global threshold, and the answer-selection rule is unchanged

### Requirement: Position-aware candidate export
The system SHALL export every verbatim candidate span with its message index and
character offsets, over buyer messages only, deduplicated by span text. Digit
runs that are dates (a digit span immediately followed by a month-name genitive
or preceded by a weekday), day/month/minute quantity spans ("3 в день",
"1,5 месяца", "2-3 дня"), Cyrillic model-name prefixes glued to or immediately
preceding the span ("газ 3110"), bare 8+ digit runs without separators,
currency or unit context (part numbers), and word-only spans without a price
unit or currency context SHALL NOT be exported as candidates. The export SHALL
retain every span a priced train target matches verbatim, so recall on the
train gold targets does not move.

#### Scenario: Every candidate carries its location
- **WHEN** the position-aware export is run on a labeled dialog
- **THEN** each candidate record identifies the buyer message it came from and the exact verbatim span, and the span text matches the corresponding string-only candidate

#### Scenario: Existing recall behavior is preserved
- **WHEN** recall is re-measured after the extension
- **THEN** the per-split recall numbers are identical to the values recorded by the candidate-generation change (train 0.9810, val 0.9763)
- **WHEN** a buyer message contains "25 февраля" or "до вторника 3"
- **THEN** the "25" / "3" span is not exported, and a priced gold target equal to it is not expected (verified against train targets before shipping)

#### Scenario: Day/month/minute quantity spans are not candidates
- **WHEN** a span's clause carries "в день", "в месяц", "3 месяца", "90 минут"
- **THEN** the span is not exported as a price candidate

#### Scenario: Cyrillic model prefixes mark non-price spans
- **WHEN** a Latin-or-Cyrillic model prefix ("газ", "ваз", "тойота") is glued to or immediately precedes the span
- **THEN** the span is marked not price-like (the existing Latin `model_number` path extended to Cyrillic)

#### Scenario: Part-number digit runs are not candidates
- **WHEN** a buyer message contains a bare 8+ digit run without separators, currency or unit context ("2838790310")
- **THEN** it is not exported unless it matches the phone pattern

#### Scenario: Word-only spans without price context are not candidates
- **WHEN** a word-only candidate ("Пол", "одну") has no currency or price-unit in its clause
- **THEN** it is not exported, and no priced train target is a word-only span without such context (verified before shipping)

#### Scenario: Recall on priced targets is unchanged
- **WHEN** the suppression rules are applied to the train split
- **THEN** every priced train target string is still produced verbatim by the candidate export for its dialog (recall floor 1.000 on priced targets, measured before any other change)

### Requirement: Dialog-level answer selection
The system SHALL select one answer per dialog: the candidate with the highest
score if that score exceeds a single global threshold, otherwise NONE. The
selected answer SHALL be the candidate's verbatim span text. Reconciliation of
same-value surface variants (the train-mined style preference, overriding the
score only when the best candidate matches no counted style) is unchanged.
The candidate-grammar suppression may leave a dialog with zero candidates, in
which case the answer is NONE.

#### Scenario: Best candidate passes the threshold
- **WHEN** a dialog has at least one candidate whose score exceeds the threshold
- **THEN** the answer is the verbatim text of the highest-scoring candidate

#### Scenario: No candidate passes the threshold
- **WHEN** every candidate in a dialog scores at or below the threshold
- **THEN** the answer is NONE

#### Scenario: Dialog has no candidates
- **WHEN** the candidate generator produces no candidates for a dialog
- **THEN** the answer is NONE

#### Scenario: Surface variants are reconciled by train-mined style
- **WHEN** the highest-scoring candidate above the threshold matches no style counted in the train-mined distribution, and at least one other above-threshold candidate normalizes to the same value and matches a counted style
- **THEN** the answer is the counted variant, and the numeric value of the answer equals that of the highest-scoring candidate

#### Scenario: Two counted styles keep the higher score
- **WHEN** the highest-scoring candidate above the threshold and another above-threshold candidate normalize to the same numeric value, and both carry styles counted in the train-mined distribution
- **THEN** the answer is the higher-scoring candidate's verbatim span text

#### Scenario: Reconciliation never spans different values
- **WHEN** two above-threshold candidates normalize to different numeric values
- **THEN** reconciliation does not apply and the highest-scoring candidate's verbatim span is answered