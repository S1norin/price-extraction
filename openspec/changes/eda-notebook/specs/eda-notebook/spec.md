# Spec Delta

## Purpose

Characterize the Avito price-extraction dataset and benchmark baseline predictions against the official Stepik metric, so that modeling decisions are grounded in measured facts rather than assumptions.

## ADDED Requirements

### Requirement: Notebook loads and profiles all three data splits
The notebook SHALL load `data/train.csv`, `data/val.csv`, and `data/test.csv` with `chat_id` preserved as string, parse each `payload` as a JSON message list, and report per-split row counts, per-vertical counts, and the target price rate per vertical.

#### Scenario: Full dataset profile runs top to bottom
- **WHEN** the notebook is executed from a clean kernel
- **THEN** every cell runs without error and the profile section shows row counts (19876 / 3621 / 3349) and the price rate per vertical (Transport ≈ 0.49, Goods ≈ 0.39, Realty ≈ 0.29, Services ≈ 0.13)

### Requirement: Exact-metric scorer is reusable and metric-faithful
The notebook SHALL contain a single `score(df, pred_fn)` function that implements the Stepik metric: per-vertical F1 on character-exact prediction match, NONE-vs-NONE pairs affecting no counter, and a macro-F1 average over the four verticals with equal weight.

#### Scenario: Scorer reproduces the worked example from the task
- **WHEN** `score` is evaluated on a five-row frame matching the example table in `task.txt` (targets: three prices, two NONE; one exact match among predictions)
- **THEN** the Goods F1 for that frame equals 2×1/(3+3) = 1/3 and the NONE-NONE row changes no counter

#### Scenario: Scorer accepts arbitrary prediction functions
- **WHEN** `score` is called with any function mapping a row to a predicted string or `NONE`
- **THEN** it returns per-vertical precision, target count, matches, F1, and the macro-F1

### Requirement: Trap-dialog analysis with interactive sampling
The notebook SHALL quantify the share of NONE dialogs whose buyer messages contain digits, and SHALL provide an interactive helper that renders a sampled NONE dialog with digits in buyer messages for eyeballing, selectable by vertical and seed.

#### Scenario: Trap rate is reported
- **WHEN** the trap-analysis cell runs on train
- **THEN** it reports the share of NONE dialogs with at least one digit in a buyer message (expected ≈ 0.42)

#### Scenario: Trap dialog sampler returns a real dialog
- **WHEN** `sample_trap_dialog` is called with a vertical and a seed
- **THEN** it prints a real dialog from that split whose buyer messages contain digits, with the target NONE

### Requirement: Target writing-style taxonomy is measured
The notebook SHALL classify priced targets into bare number, number-with-unit/currency, word-only, and range styles, report per-style counts, and show verbatim examples of each style including typos.

#### Scenario: Taxonomy counts on train
- **WHEN** the taxonomy cell runs on train priced targets
- **THEN** it reports counts consistent with profiling (bare ≈ 4736, num+unit ≈ 1960, word-only ≈ 77, range ≈ 5)

### Requirement: Max-vs-last selection analysis
The notebook SHALL report the distribution of distinct numeric tokens in buyer messages for priced dialogs and SHALL display annotated example dialogs where the labeled target is not the last number stated by the buyer.

#### Scenario: Selection-relevance numbers are reported
- **WHEN** the analysis cell runs on train priced dialogs
- **THEN** it reports that ≈ 66% have exactly one distinct number and ≈ 17% of priced rows have a different number after the target occurrence

### Requirement: Baseline scoreboard on val
The notebook SHALL evaluate at least two baselines on `val.csv` with the scorer: predict-NONE-always and a regex max-price rule, and SHALL display the per-vertical F1 table and macro-F1 (expected ≈ 0.38 for the regex rule).

#### Scenario: Baselines are scored on val
- **WHEN** the scoreboard cell runs
- **THEN** it prints per-vertical P/T/C and F1 for both baselines plus macro-F1, without touching `test.csv` targets

### Requirement: Noise inventory is documented
The notebook SHALL report placeholder-token frequencies (e.g., `<PERSON_NAME-#0>`, `<IMAGE>`) in message texts and note their prevalence, so preprocessing rules can be derived.

#### Scenario: Placeholder frequencies shown
- **WHEN** the noise cell runs on train
- **THEN** it prints a frequency table of `<...-#n>` placeholder tokens with counts