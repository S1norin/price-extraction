# Design

## Context

See proposal.md for the motivation. The state that shapes this design:

- The official scorer already exists in the EDA notebook's `score(df, pred_fn)` cell. It implements the task formula: per vertical `F1 = 2*C/(P+T)`, with NONE-NONE pairs changing no counter, and a macro mean over the four verticals. The classifier pipeline does not use it.
- `classifier.py` has its own metric in `macro_f1_by_vertical`: it builds a label set of NONE plus every distinct gold price string, computes a binary F1 per label, and averages those F1s. `threshold_search` uses the same per-label logic in its incremental sweep.
- On the shipped out-of-fold train predictions with the tiny2 encoder column, the proxy is 0.8002 at threshold 0.045506. The official formula on the same predictions is 0.7850. The official-optimal threshold is 0.298521, where the official macro is 0.8134. All four verticals improve at the higher threshold: Goods 0.8647 to 0.8902, Transport 0.8818 to 0.8956, Realty 0.8004 to 0.8220, Services 0.5931 to 0.6459.
- The proxy's optimum sits near 0.005 and the official optimum near 0.3, because the proxy dilutes a false price on a NONE dialog into the single NONE label among thousands, while the official metric counts every false price in `P`.
- Constraints stay as they are: one root-level file, sklearn-only, `data/` read-only, one global threshold, no per-vertical thresholds, validation evaluated once per configuration.
- The shipped validation number 0.7710 was produced by the proxy. It stays as the continuity number, not as an official score. The public reference 0.817 is an official number, so this change is the first time the comparison is apples to apples.

## Goals / Non-Goals

**Goals:**

- One official metric implementation, used by both threshold selection and reporting, anchored to the task's worked example.
- Keep the per-label average visible as a secondary diagnostic, so the shape difference stays observable and historical numbers remain comparable.
- Keep the threshold sweep at the same complexity as today, so the change does not turn `--train-only` into a slow recomputation.
- Keep every other behavior byte-identical: the candidate grammar, the selection rule, the reconciliation, the verbatim output, and the dependencies.

**Non-Goals:**

- No per-vertical thresholds, no calibration model, no changes to the feature matrix or the GBM.
- No relaxed matching variant (numeric equivalence, normalized surface, or partial credit). The task's metric is exact string match, and the change implements only that.
- No re-annotation of the train or validation targets.
- No change to how the reconciliation rule is currently applied. It stays post-hoc and out of the threshold sweep, as it is today.

## Decisions

### 1. One official scorer, shared by threshold selection and reporting

A single function computes per-vertical `P`, `T`, `C` and the macro from a list of `(vertical, gold, answer)` rows. Both the threshold sweep and the printed report call it, so the objective and the scoreboard cannot drift apart. The alternative, keeping two implementations and asserting equality at the report, duplicates the counter logic and was rejected.

The scorer returns the per-vertical table as well as the macro, so the report can print `P/T/C` next to each F1. That makes a precision collapse visible instead of hiding it inside a single macro number.

### 2. The threshold sweep stays incremental, now counting official counters

The current sweep sorts dialogs by their best candidate score, walks a pointer down that list, and maintains per-label counters as dialogs cross the threshold. The official metric needs only a different state: for each vertical, `T` is constant, `P` counts passed dialogs, and `C` counts passed dialogs whose best span equals the gold string. The sorted events, the midpoint candidate set, and the strict `>` pass rule stay as they are.

The sweep still selects on the unreconciled best span, exactly as today; reconciliation remains post-hoc and is applied only when the reported OOF and val numbers are produced. That keeps the change scoped to the metric, not to the selection rule.

Recomputing the metric for every candidate threshold was rejected: it is O(dialogs × thresholds) and the sweep has on the order of ten thousand candidate thresholds, which would make `--train-only` measurably slower.

### 3. Official first, per-label average second

`macro_f1_by_vertical` becomes the official scorer, and the per-label average moves to a separate helper. The printed scoreboard shows the official per-vertical F1s and macro first, then a secondary line with the label-average macro. MLflow keeps the existing metric names for the official numbers (`oof_train_macro_f1`, `val_macro_f1`, `oof_train_<vertical>_f1`, `val_<vertical>_f1`) and gains explicit `*_label_macro_f1` names for the proxy. Every new run carries a `metric_schema=official-stepik-v1` tag.

The alternative, renaming the official metric and leaving the old names on the proxy, was rejected because the existing dashboards and the HANDOFF compare the headline number across runs. Keeping the headline name and tagging the schema preserves continuity while making the distinction explicit.

### 4. The selfcheck anchors to the task's worked example

The selfcheck gets the five-row example from `task.txt`: three Goods dialogs with prices, one exact match, one wrong surface and one NONE-NONE. The assertion is `F1 = 2*1/(3+3) = 1/3`. Three more fixtures cover a NONE-NONE pair changing no counter, a wrong surface incrementing `P` and `T` but not `C`, and a false price on a NONE dialog incrementing `P` only. The existing threshold and OOF selfchecks keep their fixtures and only change the expected numbers they assert.

### 5. Validation is a new configuration and spends one run

Changing the threshold changes the shipped configuration, so it is entitled to exactly one validation evaluation under the existing protocol. The run prints the official per-vertical F1s and macro, the selected threshold, the label-average macro, and a comparison line against the proxy 0.7710 and the public official reference 0.817. The run is tagged as the metric-alignment configuration and is the only val run this change spends.

## Risks / Trade-offs

- **The OOF-optimal threshold may not transfer to validation.** The +2.9 points are a train-side upper bound. Mitigation: report the OOF threshold and the val result side by side, keep the change revertible, and do not stack a second config on top of a failed val run.
- **The official metric and the proxy can rank feature sets differently.** A future feature decision made under the proxy could be wrong. Mitigation: all subsequent measurements use the official metric; the proxy is diagnostic only, and its name says so.
- **The higher threshold answers NONE more often on priced dialogs.** The official metric rewards this trade at the measured operating point, but a val regression is possible. Mitigation: the val run is the decision point; if the official val macro is below the proxy-era 0.7710, the change is reverted.
- **Historical MLflow runs used the headline names for the proxy.** Reading an old run as if it were official would be wrong. Mitigation: the new runs carry the schema tag and the explicit label-average names; old runs are not rewritten, and the HANDOFF records the cut-over date.
- **The reconciliation rule is still tuned by the proxy.** At the aligned threshold it changes almost nothing (0.8134 against 0.8135 in the measured sweep), so it cannot change the ship decision. Mitigation: the change leaves reconciliation out of the threshold objective and records the measured effect; a follow-up can decide whether to move it under the official metric.

## Migration Plan

1. Add the official scorer and the worked-example selfcheck fixtures. `--train-only` still prints the proxy under its new explicit name, and the official macro now appears next to it.
2. Switch the threshold sweep to the official macro and run `--train-only`. Record the new threshold, the official per-vertical OOF F1s, and the label-average macro. The expected threshold is near 0.30 and the expected OOF macro near 0.813.
3. Run the val path exactly once and log to MLflow. Compare against 0.7710 (proxy era) and 0.817 (public official reference), and tag the run as the metric-alignment configuration.
4. Rollback is confined to `classifier.py`: restore the per-label sweep and the old report helper. No data, feature or model artifact changes, so a rollback re-runs `--train-only` and reproduces the old numbers exactly.

## Open Questions

- Whether the reconciliation rule should itself be selected on the official metric instead of the train-mined style table. It is deferrable because it changes at most one answer at the aligned threshold, and resolving it would expand this change into the selection rule.
- Whether the threshold should be selected on reconciled rather than unreconciled answers. The measured difference is below the noise floor, and changing it would alter the existing protocol, so it is left as a follow-up.
