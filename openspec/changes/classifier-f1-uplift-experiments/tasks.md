# Tasks

## 1. Experiment scaffold and baseline

- [x] 1.1 Capture the pre-change baseline with `python3 classifier.py --train-only` to a log and verify 34 ordered columns, threshold `0.260626`, OOF official macro-F1 `0.8236`, and the baseline per-vertical F1s.
- [x] 1.2 Create the train-only experiment scaffold that loads only `data/train.csv` and `scores/tiny2_oof_train.csv`, caches the dialog/candidate batch and splits, and exposes an explicit arm selector. Verify its baseline run reproduces threshold `0.260626` and OOF `0.8236` without reading any validation file.
- [x] 1.3 Implement shared gate helpers for fixed-threshold macro/per-vertical comparison, per-vertical `0.003` drop check, paired-bootstrap over dialogs, dialog-level `StratifiedGroupKFold` seeds `20261213`, `20261214`, and `20261215`, and noise controls. Verify synthetic fixtures produce the expected pass/fail table and no validation path is called.
- [x] 1.4 Record the baseline OOF error audit in the change measurements note: false prices on NONE, wrong values, same-value wrong surfaces, and missed priced targets per vertical. Verify the decomposition sums to the baseline dialogs and matches the current classifier reproduction.

## 2. Track A: surface-preserving candidates and reconciliation

- [x] 2.1 Extend `candidate_recall.py` boundary candidates for trailing punctuation, attached currency symbols, and multiword unit phrases (`5 т.`, `300тыс.`, `7000₽`, `2500 руб.`, `40 тыс рублей`). Verify new position-aware fixtures carry exact spans/offsets, existing candidate spans remain available, and the existing recall floors are not lowered.
- [x] 2.2 Extend `classifier.py` train-only surface-style mining and same-value reconciliation to prefer stronger train-mined surface compatibility when both candidates carry counted styles, with ties keeping the higher score. Verify fixtures for `5 т.` vs `5 т`, `300тыс.` vs `300тыс`, `7000₽` vs `7000`, and `2500 руб.` vs `2500`, and verify numeric values and the single global threshold stay unchanged.
- [x] 2.3 Run Track A OOF train-only at fixed threshold `0.260626` and record macro, per-vertical F1s, surface-error recovery, bootstrap, and three fold-seed results against the baseline. Verify the measurement runner read no validation file and that the baseline candidate spans remain reproducible when the arm is disabled.

## 3. Track B: vertical-aware scoring

- [x] 3.1 Implement explicit vertical-identity candidate features (four deterministic one-hot columns) and the fold-local macro-balanced sample-weight experiment variant behind explicit arm flags. Verify vertical fixtures are label-free, fold weights use training-fold labels only, and no per-vertical threshold is introduced.
- [x] 3.2 Run B1 vertical identity, B2 fold-local vertical weights, and B3 combined OOF train-only measurements at fixed threshold `0.260626`. Record macro, per-vertical F1s (especially Services), bootstrap, fold seeds, and noise control for added columns; verify no validation target is read.
- [x] 3.3 Verify that a disabled Track B leaves the baseline 34-column matrix, threshold, and OOF macro unchanged, and record each B variant's gate result in the experiment table.

## 4. Track C: LightGBM binary and ensemble models

- [x] 4.1 Implement explicit train-only experiment variants C1 LightGBM binary, C2 seed-averaged LightGBM (`42`, `20261213`, `20261214`), and C3 fixed-weight sklearn-plus-LightGBM ensemble, keeping all candidate scores in `[0, 1]` and avoiding LightGBM imports in the baseline path. Verify fixtures cover score range, deterministic seed averaging, and baseline classic execution without LightGBM.
- [x] 4.2 Run C1, C2, and C3 OOF train-only at fixed threshold `0.260626` and their own selected thresholds; record macro, per-vertical F1s, library delta, bootstrap, fold seeds, and noise control. Verify no validation file is read.
- [x] 4.3 Verify that a disabled Track C leaves the baseline sklearn path and the current LightGBM prohibition assertion intact, and record each C variant's gate result in the experiment table.

## 5. Track D: stronger text providers

- [x] 5.1 Implement train-only experiment variants for `context_score` and `dialog_prior` (word plus character n-gram TF-IDF, regularization/feature-limit variants, and combined provider variants) while preserving the same feature names, one-column contract, OOF fold discipline, and provider-state validation. Verify fixtures round-trip provider state and produce the same column order.
- [x] 5.2 Run each Track D provider variant and the combined variant OOF train-only at fixed threshold `0.260626`; record macro, per-vertical F1s, bootstrap, fold seeds, and noise comparison. Verify no validation target is read and the baseline provider reproduces when disabled.
- [x] 5.3 Record each D variant's gate result in the experiment table and verify that rejected provider variants can be removed without changing the baseline 34-column contract.

## 6. Track E: encoder upgrade

- [x] 6.1 Run the existing ModernBERT OOF train scorer path through the guarded GPU workflow (Colab when local GPU is occupied) to a new table `scores/modernbert_oof_train.csv`; verify row/location count, score range, dialog-grouped fold assignment, and that `scores/tiny2_oof_train.csv` and `scores/tiny2_val.csv` are untouched. If the GPU run is unavailable, record the honest blocked/negative result without writing a fake table.
- [x] 6.2 Evaluate the classifier on the ModernBERT OOF table at fixed threshold `0.260626`, recording macro, per-vertical F1s, bootstrap, and fold seeds without reading validation; record the E1 gate result.
- [x] 6.3 Implement the optional dialog-level priced-versus-NONE auxiliary encoder objective (`lambda=0.3`) in `bert_span_scorer.py` using train-only dialog labels from the same encoding pass, keeping candidate span score extraction and table schema unchanged. Verify selfcheck fixtures for train-only label derivation, fold honesty, score range, and separate output-table names.
- [x] 6.4 Generate the auxiliary-objective OOF train table(s) into new paths (tiny2 and ModernBERT if E1 is used), verify row/location/fold/score contracts, and confirm existing score tables and the encoder checkpoint are untouched.
- [x] 6.5 Evaluate the auxiliary encoder table(s) through the same fixed-threshold classifier gate and record macro, per-vertical F1s, bootstrap, and fold-seed results; verify no validation target is read and record each E2 gate result.

## 7. Combined gate, conditional adoption, and handoff

- [x] 7.1 Build the experiment summary table with fixed-threshold macro delta, per-vertical deltas, noise/control result, bootstrap direction, fold-seed direction, and pass/fail for every Track A-E variant; verify every variant has a recorded outcome.
- [x] 7.2 Select passing arms and evaluate all passing arms combined under the same fixed-threshold gate. Verify the combined configuration re-passes the gate; if the combination fails, keep the single best passing arm or the baseline as specified by the gate.
- [x] 7.3 Apply the adoption decision: if no arm passes, revert experiment-only code and restore the baseline 34-column default; if an arm passes, keep only the accepted configuration in the default path, update feature/model/encoder metadata and selfchecks, and update the no-new-dependencies rule only if LightGBM is accepted. Verify the accepted path selfchecks pass and rejected arm code is absent.
- [x] 7.4 Apply the conditional prediction-bundle contract: if the accepted combination changes the feature or model runtime, update bundle persistence/validation and prediction for the new manifest metadata or schema version, reject mismatched legacy bundles with a rebuild message, and verify both selfchecks pass; if no arm passes, verify the v2 baseline bundle validation is unchanged.
- [x] 7.5 Apply the conditional artifact rebuild: if an arm passes, rebuild into a new artifact directory and verify the manifest lists the accepted feature/model/encoder contract, threshold, and unchanged existing score tables while `artifacts/tiny2-34` stays untouched; if no arm passes, verify `artifacts/tiny2-34` still has its 34-column manifest and unchanged hash.
- [x] 7.6 Apply the conditional prediction check: if an arm passes, run `python3 predict.py --selfcheck` plus a `data/test.csv` prediction smoke check and verify output contract, verbatim spans, and feature-order validation; if no arm passes, verify the untouched 34-column bundle predicts `answer.csv` byte-for-byte.
- [x] 7.7 Verify the validation protocol: confirm every experiment command used `--train-only` or the train-only scaffold, no validation score table or validation target entered any arm, combination, or threshold, and record that validation remains spent at `0.8169`.
- [x] 7.8 Record all measurements and the final decision in the change's measurements note and update `HANDOFF.md` with the accepted configuration and rebuild command or the measured-negative rollback state. Verify `openspec validate "classifier-f1-uplift-experiments"` passes and that no unintended changes exist in `data/`, existing score tables, the encoder checkpoint, or protected code paths.
