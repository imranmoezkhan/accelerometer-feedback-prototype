# Task 7 Validation and Caveats

## Method

Outer evaluation leaves one participant out. No inner model selection or hyperparameter tuning is performed. Each outer training set fits the same predeclared majority baseline, ENMO-only shallow signal tree, and configured class-weighted Random Forest; imputation and class weights are fitted from that outer training set only. Random Forest is fixed a priori for simulated-gap scoring. Equal-participant summaries are primary; pooled-epoch results are secondary.

Simulated gaps use representative observed unlabeled run durations and local time-of-day bands. A contiguous, pure-reference block of matching duration and time band is selected from the outer held-out participant. That participant is excluded from all training; block labels are used only for scoring. These are validation-set errors, not personal prediction intervals, and do not prove accuracy in truly unlabeled periods.

Sleep episode comparisons use the task's rounded diary-derived reference labels at epoch resolution; no independent continuous sleep measure is supplied. MET boundary checks verify sedentary <1.5, light 1.5 to <3, and moderate-vigorous >=3 METs.

Non-wear outputs refer to the Task 5 SD_VM sensitivity results. They are sensitivity summaries, not detection accuracy, because independent wear-status ground truth is unavailable.

## Coverage

- Outer folds: 10 participants; 30 model-by-fold results.
- Model selection: none; fixed baseline models and configured parameters are used to limit compute.
- Simulated blocks scored: 80; skipped for insufficient matching labeled coverage: 18.
- Epoch duration: 10 seconds; label purity threshold: 0.50.
- Random Forest trees per outer fold: 10; no hyperparameter tuning was performed.
- Per-class metrics are null when that class is absent from a test fold; unsupported training classes are listed in `fold_metrics.csv`.
