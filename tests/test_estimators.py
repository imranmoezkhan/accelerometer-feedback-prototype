from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from accelerometer_pipeline.config import load_pipeline_config
from accelerometer_pipeline.estimators import (
    FEATURE_COLUMNS,
    RandomForestActivityEstimator,
    create_estimator,
    fit_eligible_epochs,
    predict_estimable_unlabeled,
    register_estimator,
)
from accelerometer_pipeline.estimators import registry as registry_module

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = load_pipeline_config(PROJECT_ROOT / "configs" / "pipeline.yaml")


def _features(rows: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            column: np.linspace(index, index + rows - 1, rows, dtype=np.float64)
            for index, column in enumerate(FEATURE_COLUMNS)
        }
    )


def _epochs() -> pd.DataFrame:
    features = _features(6)
    return features.assign(
        status=[
            "reference_labeled",
            "reference_labeled",
            "reference_labeled",
            "reference_labeled",
            "estimated_unlabeled",
            "nonwear_candidate",
        ],
        label_quality=["pure", "pure", "pure", "mixed_label", None, None],
        reference_label=["sleep", "moderate-vigorous", "light", "sedentary", None, None],
    )


def test_random_forest_pipeline_metadata_and_probability_shape() -> None:
    settings = BASE_CONFIG.estimator.model_copy(
        update={"n_estimators": 7, "training_progress_interval_trees": 3}
    )
    progress_messages: list[str] = []
    estimator = RandomForestActivityEstimator(
        settings,
        label_purity_threshold=0.5,
        progress_callback=progress_messages.append,
    )
    features = _features(3)
    labels = ["sleep", "light", "moderate-vigorous"]

    estimator.fit(features, labels)
    probabilities = estimator.predict_proba(features)

    assert isinstance(estimator._pipeline, Pipeline)
    assert isinstance(estimator._pipeline.named_steps["classifier"], RandomForestClassifier)
    assert probabilities.shape == (3, 3)
    assert ["3/7" in message for message in progress_messages] == [True, False, False]
    assert any("6/7" in message for message in progress_messages)
    assert any("7/7" in message for message in progress_messages)
    assert estimator.classes_.tolist() == ["light", "moderate_vigorous", "sleep"]
    assert estimator.metadata["backend"] == "random_forest"
    assert estimator.metadata["label_purity_rule"] == "unique_majority_at_or_above_0.50"


def test_epoch_helpers_respect_training_and_prediction_statuses() -> None:
    class RecordingEstimator:
        classes_ = np.array(["sleep", "moderate_vigorous"], dtype=object)

        def __init__(self) -> None:
            self.training_rows = 0
            self.prediction_rows = 0

        def fit(self, features: pd.DataFrame, labels: list[str]) -> "RecordingEstimator":
            self.training_rows = len(features)
            assert labels == ["sleep", "moderate_vigorous", "light"]
            return self

        def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
            self.prediction_rows = len(features)
            return np.tile(np.array([[0.7, 0.3]]), (len(features), 1))

    epochs = _epochs()
    estimator = RecordingEstimator()

    fit_eligible_epochs(estimator, epochs)
    predicted = predict_estimable_unlabeled(estimator, epochs)

    assert estimator.training_rows == 3
    assert estimator.prediction_rows == 1
    assert predicted.loc[4, "estimated_state"] == "sleep"
    assert pd.isna(predicted.loc[5, "estimated_state"])
    assert predicted.loc[0, "status"] == "reference_labeled"


def test_registry_backend_can_be_swapped_from_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    class StubEstimator:
        @property
        def classes_(self) -> np.ndarray:
            return np.array(["sleep"], dtype=object)

        def fit(self, features: pd.DataFrame, labels: list[str]) -> "StubEstimator":
            return self

        def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
            return np.ones((len(features), 1))

        @property
        def metadata(self) -> dict[str, object]:
            return {"backend": "stub"}

    config = BASE_CONFIG.model_copy(
        update={
            "estimator": BASE_CONFIG.estimator.model_copy(update={"backend": "stub"})
        }
    )
    monkeypatch.setitem(registry_module._ESTIMATOR_REGISTRY, "stub", None)
    register_estimator("stub", lambda settings, purity, progress: StubEstimator(), replace=True)

    assert isinstance(create_estimator(config), StubEstimator)


def test_training_rejects_empty_eligible_set_and_unknown_backends() -> None:
    epochs = _epochs().assign(status="nonwear_candidate")
    estimator = RandomForestActivityEstimator(BASE_CONFIG.estimator, 0.5)

    with pytest.raises(ValueError, match="no eligible"):
        fit_eligible_epochs(estimator, epochs)

    unknown_config = BASE_CONFIG.model_copy(
        update={
            "estimator": BASE_CONFIG.estimator.model_copy(update={"backend": "unknown"})
        }
    )
    with pytest.raises(ValueError, match="unknown estimator backend"):
        create_estimator(unknown_config)