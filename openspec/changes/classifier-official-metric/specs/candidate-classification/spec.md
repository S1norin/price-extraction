# Spec Delta

## ADDED Requirements

### Requirement: Official Stepik metric
The system SHALL compute the official per-vertical F1 on exact string match as `F1 = 2*C/(P+T)`, where `P` is the number of dialogs answered with a price, `T` the number of dialogs whose gold target is a price, and `C` the number of dialogs where the answer and the gold target are identical strings. A dialog where both the answer and the gold target are NONE SHALL change no counter. A priced gold target answered with a different price string SHALL increment `P` and `T` but not `C`, and a NONE gold target answered with a price SHALL increment `P` only. Macro-F1 SHALL be the equal-weight mean of the four per-vertical F1 values, and a vertical with no priced dialogs SHALL contribute 0.

#### Scenario: The worked example from the task text
- **WHEN** five Goods dialogs carry `P=3`, `T=3`, `C=1`
- **THEN** the Goods F1 is `2*1/(3+3) = 1/3`, and the NONE-NONE dialog changes no counter

#### Scenario: A wrong surface counts in both denominators
- **WHEN** a dialog has a gold price and the answer is a different price string
- **THEN** both `P` and `T` increase by one and `C` does not

#### Scenario: A false price on a NONE dialog pressurizes precision
- **WHEN** a dialog has a gold target of NONE and the answer is a price
- **THEN** `P` increases by one, `T` and `C` do not, and the vertical F1 reflects the added false price

#### Scenario: NONE-NONE is neutral
- **WHEN** both the answer and the gold target are NONE
- **THEN** `P`, `T` and `C` are unchanged

## MODIFIED Requirements

### Requirement: Threshold tuning protocol
The system SHALL use exactly one global threshold, chosen on out-of-fold predictions over the train split using dialog-grouped cross-validation, maximizing the official per-vertical macro-F1 on exact string match. The official metric SHALL follow the `2*C/(P+T)` definition and SHALL be computed per vertical before the equal-weight macro mean. Per-vertical thresholds SHALL NOT be used. The per-label F1 average SHALL NOT influence the choice of threshold. The validation split SHALL be evaluated exactly once after the threshold is fixed.

#### Scenario: Threshold is fixed on out-of-fold scores
- **WHEN** the threshold is selected
- **THEN** it is computed from out-of-fold train scores only, and the same value is applied to every vertical

#### Scenario: Validation is evaluated once
- **WHEN** the validation report is produced
- **THEN** validation predictions are generated exactly once with the frozen threshold, and no validation information influenced fitting or threshold selection

#### Scenario: The sweep maximizes the official metric
- **WHEN** candidate thresholds are scored
- **THEN** each candidate is evaluated with `2*C/(P+T)` per vertical and the equal-weight macro mean, and the threshold with the highest official macro-F1 is selected

#### Scenario: The per-label average cannot move the threshold
- **WHEN** the official macro-F1 and the per-label average disagree about the best threshold
- **THEN** the official macro-F1 decides

### Requirement: Evaluation report
The system SHALL report, for the validation split: the official per-vertical F1 (Goods, Transport, Realty, Services) computed on exact string match with NONE as a class using `F1 = 2*C/(P+T)`, the official macro-F1 across the four verticals, the selected threshold value, and the per-label F1 average as a secondary diagnostic. The official number SHALL be the headline metric in the printed scoreboard and in MLflow. The per-label average SHALL be reported alongside under an explicit name that distinguishes it from the official metric.

#### Scenario: End-to-end run prints the scoreboard
- **WHEN** the classifier entry point is run on train and val
- **THEN** it prints the four official per-vertical F1 values, the official macro-F1, the threshold used, and the per-label macro-F1 as a secondary line

#### Scenario: MLflow keeps both metrics distinguishable
- **WHEN** a run is logged
- **THEN** the official numbers are logged under the existing `oof_train_macro_f1` and `val_macro_f1` names, the label-average numbers under explicit `*_label_macro_f1` names, and the run carries a tag naming the metric version

#### Scenario: The report names the metric it used
- **WHEN** the scoreboard is printed
- **THEN** the official macro-F1 is labelled as the Stepik `2*C/(P+T)` metric, so it cannot be confused with the per-label average
