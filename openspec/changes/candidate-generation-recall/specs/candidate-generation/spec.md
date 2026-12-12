# Spec Delta

## Purpose

Enumerates verbatim price-span candidates from buyer dialog messages and measures their exact-match recall against labeled targets, establishing the quality ceiling of the candidate-and-classifier extraction architecture before any model is trained.

## ADDED Requirements

### Requirement: Candidates are generated from buyer messages only
The generator SHALL enumerate candidate spans exclusively from messages whose `side` is the buyer (`side == False`), and SHALL NOT emit candidates from seller messages.

#### Scenario: Seller price is not a candidate
- **WHEN** a dialog contains a seller message with a price and a buyer message with a different price
- **THEN** the candidate list contains the buyer's span and does not contain the seller's span

#### Scenario: Buyer-only dialog
- **WHEN** a dialog contains buyer messages but no seller messages
- **THEN** candidates are still enumerated from the buyer messages

### Requirement: Candidate grammar covers the observed writing styles
The generator SHALL emit candidates for: bare digit runs with separator variants, subsequence splits of adjacent digit groups, word-numbers from a vocabulary mined from train targets plus a fixed fallback list, and right-boundary unit tokens (up to 3 following tokens such as к, тыс, т.р., млн, ₽, руб) attached with and without a trailing dot.

#### Scenario: Adjacent number groups yield both numbers
- **WHEN** a buyer message contains "400000 или 500000"
- **THEN** the candidate list contains both "400000" and "500000" as separate spans

#### Scenario: Right-boundary variants are enumerated
- **WHEN** a buyer message contains "1000 руб."
- **THEN** the candidate list contains the digit span together with boundary variants that include or exclude the trailing unit and dot

#### Scenario: Word-number target is covered
- **WHEN** a buyer message contains a word-number such as "миллион" that appears in the mined vocabulary
- **THEN** the word-number is emitted as a candidate span

### Requirement: Recall is measured by exact string match
The measurement SHALL compare each candidate to the dialog's `target` by character-exact equality after stripping only leading and trailing whitespace, with no case folding or punctuation normalization. A priced dialog SHALL count as recalled when at least one candidate equals the target.

#### Scenario: Exact match counts
- **WHEN** the target is "12,5к" and a candidate is exactly "12,5к"
- **THEN** the dialog counts as recalled

#### Scenario: Near match does not count
- **WHEN** the target is "12,5к" and the only candidate is "12.5к"
- **THEN** the dialog does not count as recalled

### Requirement: Recall is reported per split and per vertical
The report SHALL output recall for each split (train, val) overall and per vertical (Goods, Transport, Realty, Services), computed over priced dialogs only.

#### Scenario: Per-vertical report on val
- **WHEN** the measurement runs on the val split
- **THEN** the output shows a recall value for each of the four verticals and for val overall

### Requirement: Misses are written to an inspectable file
The measurement SHALL write every non-recalled priced dialog to `misses.csv` with columns chat_id, vertical, split, target, candidate count, and a dialog excerpt.

#### Scenario: Miss file contents
- **WHEN** a priced dialog's target is not among its candidates
- **THEN** that dialog appears in `misses.csv` with its target string and excerpt

### Requirement: Labels are used for measurement only
The generator and measurement SHALL NOT use target labels to fit, tune, or modify candidate generation; the word-number vocabulary SHALL be mined from train targets only.

#### Scenario: Val word-number outside train vocabulary
- **WHEN** a val target is a word-number absent from the train-mined vocabulary
- **THEN** it is reported as a miss and the generator is not altered to recover it

### Requirement: Pass/fail verdict against a declared threshold
The output SHALL state a verdict: recall of at least 0.98 on train priced dialogs proceeds to the classifier stage; recall below 0.97 marks the generator as the bottleneck; the 0.97-0.98 band requires miss-list inspection.

#### Scenario: High recall verdict
- **WHEN** train priced-dialog recall is 0.99
- **THEN** the verdict line states that the architecture proceeds to the classifier stage