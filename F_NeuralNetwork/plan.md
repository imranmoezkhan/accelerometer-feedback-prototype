# F_NeuralNetwork Plan

Status: Implementation and automated validation complete; user review and merge pending.

## Goal

Add a small, single-hidden-layer MLP as an alternative activity estimator while preserving the Random Forest and keeping estimator selection configuration-driven. Compare configured classifiers on identical participant-held-out folds, with a reviewer-readable summary and existing detailed metrics retained.

## Confirmed Decisions

- Use the existing 18 epoch-summary features and four activity classes: sleep, sedentary, light, and moderate-vigorous.
- MLP architecture: one hidden layer with 50 neurons, ReLU activation, Adam optimizer, and one output per activity class.
- Use seed 2026 for reproducibility and class balancing.
- Use a stratified random 10% inner validation subset of epochs from the nine outer-training participants.
- Early-stop on validation accuracy, with a 250-epoch maximum and a 10-epoch no-improvement patience. Record training loss for diagnostics; it is not an additional stopping rule.
- For the demo, evaluate the same MLP instance that early stopping trained; do not recreate/refit it on all nine outer-training participants. The inner 10% is reserved for stopping, and the MLP fits on the remaining 90% of outer-training epochs.
- Keep the existing Random Forest, majority-class, and ENMO-signal baselines.
- Configure learned models with `evaluation.classifier_backends`. Run exactly the configured learned backends; run the two agreed simple baselines as reference results.
- Use the same 10 outer LOPO folds for every configured learned backend. If the list contains only one backend, only that learned classifier is run; listing both enables the comparison.
- Run simulated-gap and sleep-episode comparisons for each configured learned classifier using the same selected held-out blocks.
- Retain current detailed precision, F1, and balanced-accuracy outputs, and add overall accuracy and one-vs-rest specificity. Report confusion matrices and sensitivity/specificity per participant and pooled across participants.
- Leave the separate non-wear sensitivity and MET arithmetic analyses unchanged.

## Proposed Defaults

- Keep `estimator.backend: random_forest` as the operational estimator by default, preserving current app and export behavior.
- Default `evaluation.classifier_backends` to `[random_forest]` to avoid increasing validation runtime unless MLP is explicitly requested.
- Use `SimpleImputer(strategy=median)` and `StandardScaler` for the MLP, fitted only on the 90% inner-training split. Random Forest keeps its current median imputer and does not need scaling.
- Use class-balanced per-sample weights for the MLP, calculated only from the 90% inner-training labels.
- Explicitly record backend, architecture, feature list, seed, preprocessing, class-weighting, early-stopping settings, epochs completed, and validation score in model/run metadata.

## Proposed Sequence

1. [x] Review and approve this spec.
2. [x] Add validated configuration for `evaluation.classifier_backends` and the MLP-specific settings.
3. [x] Register the MLP behind the existing `ActivityEstimator` interface; retain backend selection in `estimator.backend` for production inference.
4. [x] Extend LOPO validation to run the configured learned backends on the same folds while retaining majority and ENMO baselines.
5. [x] Select simulated-gap blocks once per held-out participant, then score each configured learned model on those same blocks; keep sleep-episode comparisons model-specific.
6. [x] Add accuracy and specificity outputs and preserve detailed metrics and current separate pipeline analyses.
7. [x] Add unit, config, validation, and report tests.
8. [x] Complete the full RF/MLP LOPO run, full suite, and config validation.
9. [ ] Review the run outputs/methods wording before merging `feature/F_NeuralNetwork` into `main`.

## Risks And Guardrails

- The outer held-out participant must not contribute to imputation, scaling, class weights, early stopping, or classifier fitting.
- Inner validation accuracy is for stopping only; the reported generalization estimate comes from the untouched outer participant.
- `sample_weight` is the MLP implementation of class balancing; it should use only the applicable training labels.
- Some held-out folds may have no true examples for a class. Mark the corresponding sensitivity as N/A when its denominator is zero; do not report it as zero.
- Simulated-gap errors are classifier-based estimates over hidden labelled blocks, not independent ground truth for real unlabelled epochs.
- Keep non-wear sensitivity and MET arithmetic validation independent of the selected activity classifier.
