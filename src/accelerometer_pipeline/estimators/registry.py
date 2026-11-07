"""Registry-backed activity estimators with status-safe epoch helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol, Self, runtime_checkable

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

from accelerometer_pipeline.config import EstimatorSettings, PipelineConfig

FEATURE_COLUMNS = (
    "x_mean_g",
    "x_sd_g",
    "x_min_g",
    "x_max_g",
    "y_mean_g",
    "y_sd_g",
    "y_min_g",
    "y_max_g",
    "z_mean_g",
    "z_sd_g",
    "z_min_g",
    "z_max_g",
    "vm_mean_g",
    "vm_sd_g",
    "vm_max_g",
    "enmo_mean_mg",
    "enmo_sd_mg",
    "enmo_max_mg",
)
ACTIVITY_CLASSES = ("sleep", "sedentary", "light", "moderate_vigorous")
_LABEL_ALIASES = {"moderate-vigorous": "moderate_vigorous"}


@runtime_checkable
class ActivityEstimator(Protocol):
    """Estimator contract used by validation, metrics, and downstream callers."""

    @property
    def classes_(self) -> np.ndarray: ...

    def fit(self, features: pd.DataFrame, labels: Sequence[str]) -> Self: ...

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray: ...

    @property
    def metadata(self) -> dict[str, object]: ...

    @property
    def training_metadata(self) -> dict[str, object]: ...


class RandomForestActivityEstimator:
    """Imputed, class-weighted Random Forest with fold-local fitted transforms."""

    def __init__(
        self,
        settings: EstimatorSettings,
        label_purity_threshold: float,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        self._settings = settings
        self._label_purity_threshold = label_purity_threshold
        self._progress_callback = progress_callback
        self._pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=settings.n_estimators,
                        class_weight=settings.class_weight,
                        random_state=settings.random_seed,
                        n_jobs=1,
                        warm_start=True,
                    ),
                ),
            ]
        )
        self._is_fitted = False
        self._feature_names: tuple[str, ...] = FEATURE_COLUMNS

    def fit(self, features: pd.DataFrame, labels: Sequence[str]) -> Self:
        if not isinstance(features, pd.DataFrame):
            raise TypeError("features must be a pandas DataFrame with named epoch features")
        if features.empty:
            raise ValueError("cannot fit an estimator with no training epochs")
        if len(features) != len(labels):
            raise ValueError("features and labels must have the same number of rows")
        missing_columns = set(FEATURE_COLUMNS).difference(features.columns)
        if missing_columns:
            raise ValueError("missing estimator features: " + ", ".join(sorted(missing_columns)))

        normalized_labels = np.asarray([_canonical_label(label) for label in labels], dtype=object)
        unknown_labels = set(normalized_labels).difference(ACTIVITY_CLASSES)
        if unknown_labels:
            raise ValueError("unknown activity labels: " + ", ".join(sorted(unknown_labels)))

        self._feature_names = FEATURE_COLUMNS
        training_features = features.loc[:, self._feature_names]
        progress_interval = self._settings.training_progress_interval_trees
        if self._progress_callback is None or progress_interval == 0:
            self._pipeline.fit(training_features, normalized_labels)
        else:
            imputer = self._pipeline.named_steps["imputer"]
            classifier = self._pipeline.named_steps["classifier"]
            imputed_features = imputer.fit_transform(training_features)
            classes = np.unique(normalized_labels)
            class_weights = compute_class_weight(
                class_weight=self._settings.class_weight,
                classes=classes,
                y=normalized_labels,
            )
            classifier.set_params(class_weight=dict(zip(classes, class_weights)))
            total_trees = self._settings.n_estimators
            tree_checkpoints = list(range(progress_interval, total_trees, progress_interval))
            tree_checkpoints.append(total_trees)
            for tree_count in tree_checkpoints:
                classifier.set_params(n_estimators=tree_count)
                classifier.fit(imputed_features, normalized_labels)
                self._progress_callback(
                    f"Random Forest trees {tree_count}/{total_trees} complete "
                    f"({len(normalized_labels):,} training epochs)"
                )
        self._is_fitted = True
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        self._require_fitted()
        if not isinstance(features, pd.DataFrame):
            raise TypeError("features must be a pandas DataFrame with named epoch features")
        missing_columns = set(self._feature_names).difference(features.columns)
        if missing_columns:
            raise ValueError("missing estimator features: " + ", ".join(sorted(missing_columns)))
        return self._pipeline.predict_proba(features.loc[:, self._feature_names])

    @property
    def classes_(self) -> np.ndarray:
        self._require_fitted()
        return self._pipeline.named_steps["classifier"].classes_

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "backend": self._settings.backend,
            "model": "RandomForestClassifier",
            "model_version": sklearn.__version__,
            "features": list(self._feature_names),
            "random_seed": self._settings.random_seed,
            "class_weight": self._settings.class_weight,
            "n_estimators": self._settings.n_estimators,
            "training_progress_interval_trees": self._settings.training_progress_interval_trees,
            "label_purity_rule": (
                "unique_majority_at_or_above_"
                f"{self._label_purity_threshold:.2f}"
            ),
        }

    @property
    def training_metadata(self) -> dict[str, object]:
        return self.metadata

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("estimator must be fitted before prediction")


class MLPActivityEstimator:
    """Scaled, class-balanced, early-stopped single-hidden-layer MLP."""

    def __init__(
        self,
        settings: EstimatorSettings,
        label_purity_threshold: float,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        self._settings = settings
        self._label_purity_threshold = label_purity_threshold
        self._progress_callback = progress_callback
        self._preprocessor = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
            ]
        )
        self._classifier = MLPClassifier(
            hidden_layer_sizes=(settings.mlp_hidden_layer_size,),
            activation="relu",
            solver="adam",
            random_state=settings.random_seed,
            max_iter=1,
            early_stopping=False,
        )
        self._is_fitted = False
        self._feature_names: tuple[str, ...] = FEATURE_COLUMNS
        self._epochs_completed = 0
        self._inner_training_epoch_count = 0
        self._inner_validation_epoch_count = 0
        self._stopping_reason: str | None = None
        self._best_epoch = 0
        self._best_validation_accuracy: float | None = None
        self._best_epoch_training_loss: float | None = None
        self._training_loss_curve: list[float] = []

    def fit(self, features: pd.DataFrame, labels: Sequence[str]) -> Self:
        if not isinstance(features, pd.DataFrame):
            raise TypeError("features must be a pandas DataFrame with named epoch features")
        if features.empty:
            raise ValueError("cannot fit an estimator with no training epochs")
        if len(features) != len(labels):
            raise ValueError("features and labels must have the same number of rows")
        missing_columns = set(FEATURE_COLUMNS).difference(features.columns)
        if missing_columns:
            raise ValueError("missing estimator features: " + ", ".join(sorted(missing_columns)))

        normalized_labels = np.asarray([_canonical_label(label) for label in labels], dtype=object)
        unknown_labels = set(normalized_labels).difference(ACTIVITY_CLASSES)
        if unknown_labels:
            raise ValueError("unknown activity labels: " + ", ".join(sorted(unknown_labels)))

        self._feature_names = FEATURE_COLUMNS
        training_features, validation_features, training_labels, validation_labels = train_test_split(
            features.loc[:, self._feature_names],
            normalized_labels,
            test_size=self._settings.mlp_validation_fraction,
            random_state=self._settings.random_seed,
            stratify=normalized_labels,
        )
        self._inner_training_epoch_count = len(training_labels)
        self._inner_validation_epoch_count = len(validation_labels)
        if self._progress_callback is not None:
            self._progress_callback(
                f"MLP training started ({len(training_labels):,} training epochs, "
                f"{len(validation_labels):,} validation epochs; "
                f"maximum {self._settings.mlp_max_iter} epochs)"
            )
        scaled_features = self._preprocessor.fit_transform(training_features)
        scaled_validation_features = self._preprocessor.transform(validation_features)
        sample_weights = compute_sample_weight(
            class_weight=self._settings.class_weight,
            y=training_labels,
        )
        best_coefficients: list[np.ndarray] | None = None
        best_intercepts: list[np.ndarray] | None = None
        best_epoch_training_loss: float | None = None
        best_validation_accuracy = -np.inf
        epochs_without_improvement = 0
        self._training_loss_curve = []

        for epoch in range(self._settings.mlp_max_iter):
            partial_fit_options: dict[str, object] = {
                "sample_weight": sample_weights,
            }
            if epoch == 0:
                partial_fit_options["classes"] = np.asarray(ACTIVITY_CLASSES, dtype=object)
            self._classifier.partial_fit(
                scaled_features,
                training_labels,
                **partial_fit_options,
            )
            self._training_loss_curve.append(float(self._classifier.loss_))
            validation_accuracy = float(
                np.mean(self._classifier.predict(scaled_validation_features) == validation_labels)
            )
            self._epochs_completed = epoch + 1

            if validation_accuracy > best_validation_accuracy + self._settings.mlp_tol:
                best_validation_accuracy = validation_accuracy
                best_epoch_training_loss = float(self._classifier.loss_)
                best_coefficients = [weights.copy() for weights in self._classifier.coefs_]
                best_intercepts = [bias.copy() for bias in self._classifier.intercepts_]
                self._best_epoch = epoch + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= self._settings.mlp_n_iter_no_change:
                self._stopping_reason = "validation_accuracy_patience"
                break
        else:
            self._stopping_reason = "epoch_cap"

        if best_coefficients is None or best_intercepts is None:
            raise RuntimeError("MLP early stopping did not produce a best validation model")
        self._classifier.coefs_ = best_coefficients
        self._classifier.intercepts_ = best_intercepts
        self._best_validation_accuracy = float(best_validation_accuracy)
        self._best_epoch_training_loss = best_epoch_training_loss
        self._is_fitted = True
        if self._progress_callback is not None:
            self._progress_callback(
                f"MLP training complete ({self._epochs_completed}/"
                f"{self._settings.mlp_max_iter} epochs; {self._stopping_reason}; "
                f"best validation accuracy {self._best_validation_accuracy:.4f})"
            )
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        self._require_fitted()
        if not isinstance(features, pd.DataFrame):
            raise TypeError("features must be a pandas DataFrame with named epoch features")
        missing_columns = set(self._feature_names).difference(features.columns)
        if missing_columns:
            raise ValueError("missing estimator features: " + ", ".join(sorted(missing_columns)))
        scaled_features = self._preprocessor.transform(features.loc[:, self._feature_names])
        return self._classifier.predict_proba(scaled_features)

    @property
    def classes_(self) -> np.ndarray:
        self._require_fitted()
        return self._classifier.classes_

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "backend": "mlp",
            "model": "MLPClassifier",
            "model_version": sklearn.__version__,
            "features": list(self._feature_names),
            "random_seed": self._settings.random_seed,
            "class_weight": self._settings.class_weight,
            "label_purity_rule": (
                "unique_majority_at_or_above_"
                f"{self._label_purity_threshold:.2f}"
            ),
        }

    @property
    def training_metadata(self) -> dict[str, object]:
        metadata: dict[str, object] = {
            **self.metadata,
            "hidden_layer_sizes": list(self._classifier.hidden_layer_sizes),
            "activation": self._classifier.activation,
            "solver": self._classifier.solver,
            "max_iter": self._settings.mlp_max_iter,
            "validation_fraction": self._settings.mlp_validation_fraction,
            "early_stopping": True,
            "early_stopping_metric": "validation_accuracy",
            "tol": self._settings.mlp_tol,
            "n_iter_no_change": self._settings.mlp_n_iter_no_change,
        }
        if self._is_fitted:
            metadata["inner_training_epoch_count"] = self._inner_training_epoch_count
            metadata["inner_validation_epoch_count"] = self._inner_validation_epoch_count
            metadata["epochs_completed"] = self._epochs_completed
            metadata["best_epoch"] = self._best_epoch
            metadata["stopping_reason"] = self._stopping_reason
            metadata["best_validation_accuracy"] = self._best_validation_accuracy
            metadata["best_epoch_training_loss"] = self._best_epoch_training_loss
            metadata["last_training_loss"] = self._training_loss_curve[-1]
            metadata["training_loss_curve"] = list(self._training_loss_curve)
        return metadata

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("estimator must be fitted before prediction")


ProgressCallback = Callable[[str], None]
EstimatorFactory = Callable[[EstimatorSettings, float, ProgressCallback | None], ActivityEstimator]
_ESTIMATOR_REGISTRY: dict[str, EstimatorFactory] = {
    "random_forest": lambda settings, purity, progress: RandomForestActivityEstimator(
        settings, purity, progress
    ),
    "mlp": lambda settings, purity, progress: MLPActivityEstimator(
        settings, purity, progress
    ),
}


def register_estimator(
    name: str,
    factory: EstimatorFactory,
    *,
    replace: bool = False,
) -> None:
    """Register an estimator factory under a configuration-selectable backend key."""
    if not name or not name.strip():
        raise ValueError("estimator registry name must be non-empty")
    if name in _ESTIMATOR_REGISTRY and not replace:
        raise ValueError(f"estimator backend is already registered: {name}")
    _ESTIMATOR_REGISTRY[name] = factory


def create_estimator(
    config: PipelineConfig,
    progress_callback: ProgressCallback | None = None,
    *,
    backend: str | None = None,
) -> ActivityEstimator:
    """Create the configured estimator from the registry."""
    selected_backend = config.estimator.backend if backend is None else backend
    try:
        factory = _ESTIMATOR_REGISTRY[selected_backend]
    except KeyError as error:
        registered = ", ".join(sorted(_ESTIMATOR_REGISTRY))
        raise ValueError(
            f"unknown estimator backend {selected_backend!r}; registered: {registered}"
        ) from error
    return factory(config.estimator, config.labels.min_label_purity, progress_callback)


def fit_eligible_epochs(
    estimator: ActivityEstimator,
    epochs: pd.DataFrame,
) -> ActivityEstimator:
    """Fit only pure, valid reference-labeled epochs."""
    required = {"status", "label_quality", "reference_label"}
    missing_columns = required.difference(epochs.columns)
    if missing_columns:
        raise ValueError("epochs missing training fields: " + ", ".join(sorted(missing_columns)))
    eligible = (
        epochs["status"].eq("reference_labeled")
        & epochs["label_quality"].eq("pure")
        & epochs["reference_label"].notna()
    )
    if not eligible.any():
        raise ValueError("no eligible pure reference-labeled epochs for training")
    features = epochs.loc[eligible, FEATURE_COLUMNS]
    labels = [_canonical_label(label) for label in epochs.loc[eligible, "reference_label"]]
    return estimator.fit(features, labels)


def predict_estimable_unlabeled(
    estimator: ActivityEstimator,
    epochs: pd.DataFrame,
) -> pd.DataFrame:
    """Predict only epochs whose primary status is ``estimated_unlabeled``."""
    if "status" not in epochs.columns:
        raise ValueError("epochs missing primary status")
    missing_features = set(FEATURE_COLUMNS).difference(epochs.columns)
    if missing_features:
        raise ValueError("missing estimator features: " + ", ".join(sorted(missing_features)))

    output = epochs.copy()
    output["estimated_state"] = pd.Series([None] * len(output), index=output.index, dtype="object")
    probability_columns = {label: f"probability_{label}" for label in ACTIVITY_CLASSES}
    for column in probability_columns.values():
        output[column] = np.nan

    eligible = output["status"].eq("estimated_unlabeled")
    if not eligible.any():
        return output

    features = output.loc[eligible, FEATURE_COLUMNS]
    probabilities = np.asarray(estimator.predict_proba(features), dtype=np.float64)
    classes = np.asarray(estimator.classes_, dtype=object)
    if probabilities.shape != (int(eligible.sum()), len(classes)):
        raise ValueError("predict_proba result shape does not match eligible rows and estimator classes")
    if len(classes) == 0:
        raise ValueError("estimator has no fitted classes")
    predictions = classes[np.argmax(probabilities, axis=1)]
    output.loc[eligible, "estimated_state"] = predictions
    for class_index, label in enumerate(classes):
        canonical = _canonical_label(str(label))
        if canonical not in probability_columns:
            raise ValueError(f"estimator returned unsupported class: {canonical}")
        output.loc[eligible, probability_columns[canonical]] = probabilities[:, class_index]
    return output


def _canonical_label(label: str) -> str:
    return _LABEL_ALIASES.get(str(label), str(label))