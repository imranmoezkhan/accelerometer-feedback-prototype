# F_NeuralNetwork Tasks

Status: Implementation and automated validation complete; user review and merge pending.

## 1. Confirmed Demo Decision

- [x] For the demo, evaluate the same early-stopped MLP instance; do not recreate or refit it on all nine outer-training participants.

## 2. Configuration And Registry

- [x] Add validated `evaluation.classifier_backends` list; default is `[random_forest]`.
- [x] Keep `estimator.backend` as the backend for normal pipeline inference/export.
- [x] Add validated MLP settings for 50 hidden units, seed 2026, 250 epoch cap, 10% stratified inner validation, tolerance, and patience.
- [x] Register an MLP implementation behind `ActivityEstimator` and verify `fit`, `predict_proba`, `classes_`, and metadata behavior.
- [x] Implement median imputation, standardization, and balanced per-sample weights fitted only on the inner-training 90%.

## 3. LOPO Validation

- [x] Run only configured learned backends; a single backend selection must not implicitly run both RF and MLP.
- [x] Retain majority and ENMO-signal baselines as reference comparisons.
- [x] Run each configured learned backend across the same ten outer LOPO folds.
- [x] Select simulated-gap blocks once per held-out participant and score each configured classifier on the same blocks.
- [x] Add classifier-specific sleep-episode comparisons using the same selected blocks.
- [x] Remove hardcoded `random_forest` validation labels and record actual backend names in every table/metadata field.

## 4. Metrics And Reports

- [x] Add overall accuracy and one-vs-rest specificity per participant and pooled.
- [x] Preserve confusion matrices, sensitivity, precision, F1, balanced accuracy, macro-F1, and equal-participant/pooled summaries.
- [x] Mark undefined class metrics as N/A rather than zero.
- [x] Add classifier identity to simulated-gap and sleep-episode outputs.
- [x] Record class weighting, preprocessing, hidden-layer shape, activation, optimizer, seed, maximum/actual epochs, early-stopping settings, stopping reason, and best validation accuracy in validation/run metadata without adding fields to activity-day JSON.

## 5. Tests And Validation

- [x] Add unit tests for the MLP estimator contract, deterministic seed behavior, preprocessing, class balancing, and early stopping/cap behavior.
- [x] Test config selection for one backend and both backends; verify majority/ENMO baselines remain present.
- [x] Test identical LOPO fold membership across RF and MLP.
- [x] Test shared simulated-gap block selection and model-specific scores.
- [x] Test confusion matrices, overall accuracy, per-class sensitivity/specificity, pooled summaries, and zero-denominator N/A behavior.
- [x] Run the complete test suite (63 passed) and config validation after final implementation updates.
- [x] Run a full paired RF+MLP LOPO comparison; verify RF-only default and MLP-only selection with focused tests. Results are in `outputs/neural_validation_runs/20261108_033053_543881_random_forest_mlp/`.
- [ ] Review the final results and methods wording before merging to `main`.
