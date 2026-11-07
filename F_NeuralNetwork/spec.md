# F_NeuralNetwork Specification

Status: Implementation and automated validation complete; user review pending.

## 1. Purpose

Add a compact MLP activity classifier as an optional alternative to the existing Random Forest. The MLP and Random Forest must implement the same estimator contract so inference code can select a backend through configuration without changing prediction or export code.

## 2. Inputs And Outputs

- Reuse the current 18 numeric features computed for each 10-second epoch; do not change feature extraction or labels in this feature.
- Train only on pure, valid `reference_labeled` epochs meeting the configured label-purity rule.
- Predict only for `estimated_unlabeled` epochs, preserving existing status boundaries.
- Output classes: `sleep`, `sedentary`, `light`, and `moderate_vigorous`.
- Preserve the existing `predict_proba` interface; final labels use the highest class probability.

## 3. MLP Architecture And Fitting

- One hidden layer with `hidden_layer_sizes=(50,)`.
- `activation='relu'`, `solver='adam'`, output layer sized to the four activity classes.
- Fixed `random_state=2026` by default.
- Stratify the outer-training rows into 90% inner training and 10% inner validation first. Fit median imputation, standardization, and balanced per-sample weights on the inner-training 90% only; do not use inner-validation or outer-held-out samples to fit these transforms or weights.
- Training uses a stratified random 10% inner validation subset selected from epochs belonging to the nine outer-training participants.
- Early stopping monitors inner validation accuracy. Stop when validation accuracy fails to improve by at least `tol=1e-4` for 10 consecutive epochs, or at `max_iter=250`, whichever comes first.
- Record training loss history for diagnostics, but do not use training loss as an additional stopping condition.
- Record epochs completed, best validation accuracy, and whether training stopped by patience or the epoch cap.
- Evaluate this same early-stopped instance. Do not initialize a second MLP or refit it on all nine outer-training participants for the demo; therefore the inner validation 10% remains unused for gradient updates.

## 4. Backend Configuration

- `estimator.backend` selects the estimator used for normal pipeline inference/export and defaults to `random_forest` for backwards-compatible behavior.
- `evaluation.classifier_backends` is a non-empty list controlling learned classifiers run by validation; proposed default: `[random_forest]`.
- A one-element list runs only that learned classifier. A list containing both `random_forest` and `mlp` runs both on each outer fold. The majority and ENMO-signal baselines remain included independently as agreed reference comparisons.
- Validation must route each listed backend through the existing registry/factory abstraction rather than hardcoding Random Forest.

## 5. Validation Protocol

- Retain outer leave-one-participant-out validation over all ten participants: each participant is held out once, with the other nine forming that fold's training data.
- Use identical outer train/test participants for every learned backend.
- Inner MLP early stopping uses only data from the nine outer-training participants. No held-out participant data or labels may influence feature preprocessing, class weights, stopping, or fitting.
- Compute the simulated-gap block selection once for each held-out participant from its observed `estimated_unlabeled` intervals; score every configured learned classifier on the same selected labelled blocks.
- Produce model-specific sleep-episode comparisons from each classifier's predictions on those same blocks.
- Keep the separate SD_VM non-wear sensitivity and MET-bound arithmetic checks unchanged.

## 6. Report Outputs

For each learned model and each held-out participant, report:

- A 4-by-4 confusion matrix with actual classes as rows and predicted classes as columns.
- Overall accuracy: correct predictions divided by all scored epochs.
- Per-class precision, sensitivity/recall, specificity, and F1.
- Existing balanced accuracy and macro-F1 fields in detailed outputs.

Also provide pooled confusion matrices and pooled overall/per-class metrics across all ten held-out participants. Retain the existing equal-participant and pooled summary distinction. Use N/A for a metric whose denominator is zero, such as sensitivity when a held-out participant has no actual examples of that class.

Simulated-gap and sleep-episode tables must include a model identifier so outputs for RF and MLP can be compared on the same blocks. Record the `classifier_backends` list and all model/training metadata in run metadata.

## 7. Compatibility

- Default configuration continues to use Random Forest for pipeline inference and validation unless the user changes the backend list.
- Existing estimator registry, feature extraction, schema, app, and activity-day JSON shape remain unchanged.
- Keep activity-day JSON model fields limited to the existing schema; store MLP training diagnostics in validation fold/run metadata instead.
- No separate neural-network package is required if the pinned scikit-learn `MLPClassifier` meets these requirements.

## 8. Demo Tradeoff

For this demo, the MLP evaluated on the outer held-out participant is the same instance trained with inner early stopping. It is not recreated or refitted on all nine outer-training participants. This avoids a second randomized initialization/training flow and reduces runtime, at the cost of fitting on only the 90% inner-training subset. The outer held-out participant remains completely separate from both fitting and early stopping.
