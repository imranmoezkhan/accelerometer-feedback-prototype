"""Participant-held-out classification and simulated-gap validation."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from accelerometer_pipeline.config import PipelineConfig
from accelerometer_pipeline.estimators.registry import FEATURE_COLUMNS, ActivityEstimator, create_estimator
from accelerometer_pipeline.features import build_epochs
from accelerometer_pipeline.io.participant import load_participant

BASELINE_MODEL_ORDER = ("majority", "enmo_signal")
CLASS_LABELS = ("sleep", "sedentary", "light", "moderate_vigorous")
GAP_DURATION_BANDS = (
    "short_le_60_seconds",
    "medium_61_seconds_to_30_minutes",
    "long_over_30_minutes",
)
MET_BOUND_CHECKS = (
    (1.49, "sedentary"),
    (1.50, "light"),
    (2.99, "light"),
    (3.00, "moderate_vigorous"),
)
ProgressCallback = Callable[[str], None]


class MajorityBaseline:
    """Constant most-frequent-class baseline."""

    def fit(self, features: pd.DataFrame, labels: Sequence[str]) -> Self:
        normalized = [_canonical_label(label) for label in labels]
        if not normalized:
            raise ValueError("cannot fit majority baseline without labels")
        counts = pd.Series(normalized).value_counts()
        self._classes = np.asarray(CLASS_LABELS, dtype=object)
        self._probabilities = np.asarray(
            [float(counts.get(label, 0) / len(normalized)) for label in self._classes]
        )
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return np.tile(self._probabilities, (len(features), 1))

    @property
    def classes_(self) -> np.ndarray:
        return self._classes

    @property
    def metadata(self) -> dict[str, object]:
        return {"backend": "majority", "model": "most_frequent_class"}

    @property
    def training_metadata(self) -> dict[str, object]:
        return self.metadata


class EnmoSignalBaseline:
    """Shallow, one-feature decision tree using ENMO as a signal baseline."""

    def __init__(self, random_seed: int) -> None:
        self._pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=3,
                        class_weight="balanced",
                        random_state=random_seed,
                    ),
                ),
            ]
        )

    def fit(self, features: pd.DataFrame, labels: Sequence[str]) -> Self:
        if features.empty:
            raise ValueError("cannot fit signal baseline without epochs")
        normalized = [_canonical_label(label) for label in labels]
        self._pipeline.fit(features.loc[:, ["enmo_mean_mg"]], normalized)
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return self._pipeline.predict_proba(features.loc[:, ["enmo_mean_mg"]])

    @property
    def classes_(self) -> np.ndarray:
        return self._pipeline.named_steps["classifier"].classes_

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "backend": "enmo_signal",
            "model": "DecisionTreeClassifier",
            "features": ["enmo_mean_mg"],
            "max_depth": 3,
        }

    @property
    def training_metadata(self) -> dict[str, object]:
        return self.metadata


def _canonical_label(label: object) -> str:
    value = str(label)
    return "moderate_vigorous" if value == "moderate-vigorous" else value


def _eligible_epochs(epochs: pd.DataFrame) -> pd.DataFrame:
    required = {"participant_id", "status", "label_quality", "reference_label", *FEATURE_COLUMNS}
    missing_columns = required.difference(epochs.columns)
    if missing_columns:
        raise ValueError("validation epochs missing columns: " + ", ".join(sorted(missing_columns)))
    eligible = (
        epochs["status"].eq("reference_labeled")
        & epochs["label_quality"].eq("pure")
        & epochs["reference_label"].notna()
    )
    return epochs.loc[eligible].copy()


def _new_model(
    model_name: str,
    config: PipelineConfig,
    progress_callback: ProgressCallback | None = None,
) -> ActivityEstimator:
    if model_name == "majority":
        return MajorityBaseline()
    if model_name == "enmo_signal":
        return EnmoSignalBaseline(config.estimator.random_seed)
    if model_name in config.evaluation.classifier_backends:
        return create_estimator(config, progress_callback=progress_callback, backend=model_name)
    raise ValueError(f"unknown validation model: {model_name}")


def _fit_model(model: ActivityEstimator, training: pd.DataFrame) -> ActivityEstimator:
    eligible = _eligible_epochs(training)
    if eligible.empty:
        raise ValueError("training fold has no eligible pure reference-labeled epochs")
    labels = [_canonical_label(label) for label in eligible["reference_label"]]
    return model.fit(eligible.loc[:, FEATURE_COLUMNS], labels)


def _predict_labels(model: ActivityEstimator, epochs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    raw_probabilities = np.asarray(
        model.predict_proba(epochs.loc[:, FEATURE_COLUMNS]), dtype=np.float64
    )
    model_classes = [_canonical_label(label) for label in model.classes_]
    if raw_probabilities.shape != (len(epochs), len(model_classes)):
        raise ValueError("predict_proba result shape does not match rows and estimator classes")
    probabilities = np.zeros((len(epochs), len(CLASS_LABELS)), dtype=np.float64)
    for column, label in enumerate(model_classes):
        if label not in CLASS_LABELS:
            raise ValueError(f"estimator returned unsupported class: {label}")
        probabilities[:, CLASS_LABELS.index(label)] = raw_probabilities[:, column]
    predictions = np.asarray(CLASS_LABELS, dtype=object)[np.argmax(probabilities, axis=1)]
    return predictions, probabilities


def _classification_metrics(truth: Sequence[str], prediction: Sequence[str]) -> dict[str, object]:
    truth_values = np.asarray([_canonical_label(label) for label in truth], dtype=object)
    prediction_values = np.asarray([_canonical_label(label) for label in prediction], dtype=object)
    confusion = np.zeros((len(CLASS_LABELS), len(CLASS_LABELS)), dtype=np.int64)
    for actual, predicted in zip(truth_values, prediction_values):
        if actual in CLASS_LABELS and predicted in CLASS_LABELS:
            confusion[CLASS_LABELS.index(actual), CLASS_LABELS.index(predicted)] += 1

    class_metrics: list[dict[str, object]] = []
    recalls: list[float] = []
    f1_values: list[float] = []
    all_classes_present = True
    total = int(confusion.sum())
    for index, label in enumerate(CLASS_LABELS):
        support = int(confusion[index, :].sum())
        predicted_support = int(confusion[:, index].sum())
        true_positive = int(confusion[index, index])
        false_positive = predicted_support - true_positive
        false_negative = support - true_positive
        true_negative = total - true_positive - false_positive - false_negative
        precision = (
            true_positive / predicted_support if predicted_support else None
        )
        recall = true_positive / support if support else None
        negative_support = true_negative + false_positive
        specificity = (
            true_negative / negative_support if negative_support else None
        )
        f1_denominator = 2 * true_positive + false_positive + false_negative
        f1 = 2 * true_positive / f1_denominator if f1_denominator else None
        if support == 0:
            all_classes_present = False
        else:
            assert recall is not None
            recalls.append(recall)
        if f1 is not None and support > 0:
            f1_values.append(f1)
        class_metrics.append(
            {
                "activity_class": label,
                "precision": precision,
                "recall_sensitivity": recall,
                "specificity": specificity,
                "f1": f1,
                "support": support,
                "predicted_support": predicted_support,
            }
        )

    confusion_rows: list[dict[str, object]] = []
    for actual_index, actual_label in enumerate(CLASS_LABELS):
        denominator = int(confusion[actual_index, :].sum())
        for predicted_index, predicted_label in enumerate(CLASS_LABELS):
            count = int(confusion[actual_index, predicted_index])
            confusion_rows.append(
                {
                    "actual_class": actual_label,
                    "predicted_class": predicted_label,
                    "count": count,
                    "row_normalized": count / denominator if denominator else None,
                }
            )

    return {
        "accuracy": float(np.trace(confusion) / total) if total else None,
        "balanced_accuracy": float(np.mean(recalls)) if all_classes_present else None,
        "macro_f1": float(np.mean(f1_values)) if all_classes_present else None,
        "macro_f1_supported_classes": float(np.mean(f1_values)) if f1_values else None,
        "balanced_accuracy_supported_classes": float(np.mean(recalls)) if recalls else None,
        "all_classes_supported": all_classes_present,
        "class_metrics": class_metrics,
        "confusion": confusion_rows,
    }


def _time_band(timestamp: pd.Timestamp) -> str:
    hour = timestamp.hour
    if hour >= 22 or hour < 6:
        return "night"
    if hour < 12:
        return "morning"
    if hour < 18:
        return "afternoon"
    return "evening"


def _gap_duration_band(duration_seconds: float) -> str:
    if duration_seconds <= 60:
        return "short_le_60_seconds"
    if duration_seconds <= 1800:
        return "medium_61_seconds_to_30_minutes"
    return "long_over_30_minutes"


def _contiguous_runs(mask: np.ndarray, starts_ns: np.ndarray, ends_ns: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0:
        return []
    continuous = np.zeros(mask.size, dtype=bool)
    if mask.size > 1:
        continuous[1:] = ends_ns[:-1] == starts_ns[1:]
    starts = mask & ~np.r_[False, mask[:-1] & continuous[1:]]
    ends = mask & ~np.r_[mask[1:] & continuous[1:], False]
    return list(zip(np.flatnonzero(starts), np.flatnonzero(ends) + 1))


def _label_availability_band(epochs: pd.DataFrame) -> str:
    missing_fraction = float(epochs["reference_sample_count"].eq(0).mean())
    if missing_fraction >= 0.50:
        return "high_missing_ge_50pct"
    if missing_fraction >= 0.30:
        return "moderate_missing_30_to_50pct"
    return "low_missing_lt_30pct"


def _simulated_gap_blocks(
    heldout: pd.DataFrame,
    selected_predictions: pd.DataFrame,
    participant_id: str,
    epoch_seconds: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    if heldout.empty:
        return [], [], []
    ordered = heldout.sort_values("epoch_start").reset_index(drop=True)
    starts_ns = pd.to_datetime(ordered["epoch_start"]).to_numpy(dtype="datetime64[ns]").view(np.int64)
    ends_ns = pd.to_datetime(ordered["epoch_end"]).to_numpy(dtype="datetime64[ns]").view(np.int64)
    unlabeled = ordered["reference_sample_count"].eq(0).to_numpy()
    unlabeled_runs = _contiguous_runs(unlabeled, starts_ns, ends_ns)
    gap_groups: dict[tuple[str, str], list[tuple[int, int, float]]] = {}
    for start, end in unlabeled_runs:
        duration_seconds = float((ends_ns[end - 1] - starts_ns[start]) / 1_000_000_000)
        duration_band = _gap_duration_band(duration_seconds)
        time_band = _time_band(pd.Timestamp(ordered.loc[start, "epoch_start"]))
        gap_groups.setdefault((duration_band, time_band), []).append((start, end, duration_seconds))

    eligible = (
        ordered["status"].eq("reference_labeled")
        & ordered["label_quality"].eq("pure")
        & ordered["reference_label"].notna()
    ).to_numpy()
    pure_runs = _contiguous_runs(eligible, starts_ns, ends_ns)
    predictions = selected_predictions.set_index("epoch_index")["predicted_label"].to_dict()
    availability_band = _label_availability_band(ordered)
    error_rows: list[dict[str, object]] = []
    episode_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    block_number = 0

    for (duration_band, time_band), observed in sorted(gap_groups.items()):
        target_seconds = float(np.median([item[2] for item in observed]))
        block_epochs = max(1, int(np.ceil(target_seconds / epoch_seconds)))
        target_start = int(np.median([starts_ns[item[0]] for item in observed]))
        possible_starts: list[int] = []
        for run_start, run_end in pure_runs:
            if run_end - run_start < block_epochs:
                continue
            for candidate_start in range(run_start, run_end - block_epochs + 1):
                candidate_time_band = _time_band(
                    pd.Timestamp(ordered.loc[candidate_start, "epoch_start"])
                )
                if candidate_time_band == time_band:
                    possible_starts.append(candidate_start)
        if not possible_starts:
            selection_rows.append(
                {
                    "participant_id": participant_id,
                    "gap_duration_band": duration_band,
                    "time_of_day": time_band,
                    "target_gap_minutes": target_seconds / 60.0,
                    "selection_status": "skipped_no_matching_labeled_block",
                    "observed_gap_count": len(observed),
                }
            )
            continue

        chosen_start = min(possible_starts, key=lambda index: abs(starts_ns[index] - target_start))
        chosen_end = chosen_start + block_epochs
        block = ordered.iloc[chosen_start:chosen_end].copy()
        epoch_ids = block["epoch_index"].tolist()
        if any(epoch_id not in predictions for epoch_id in epoch_ids):
            selection_rows.append(
                {
                    "participant_id": participant_id,
                    "gap_duration_band": duration_band,
                    "time_of_day": time_band,
                    "target_gap_minutes": target_seconds / 60.0,
                    "selection_status": "skipped_missing_outer_prediction",
                    "observed_gap_count": len(observed),
                }
            )
            continue

        block_number += 1
        block_id = f"{participant_id}_gap_{block_number:03d}"
        true_labels = [_canonical_label(label) for label in block["reference_label"]]
        predicted_labels = [predictions[epoch_id] for epoch_id in epoch_ids]
        durations_minutes = block["duration_seconds"].to_numpy(dtype=np.float64) / 60.0
        for activity_class in CLASS_LABELS:
            true_minutes = float(
                sum(duration for label, duration in zip(true_labels, durations_minutes) if label == activity_class)
            )
            predicted_minutes = float(
                sum(duration for label, duration in zip(predicted_labels, durations_minutes) if label == activity_class)
            )
            bias = predicted_minutes - true_minutes
            error_rows.append(
                {
                    "participant_id": participant_id,
                    "block_id": block_id,
                    "activity_class": activity_class,
                    "gap_duration_band": duration_band,
                    "time_of_day": time_band,
                    "label_availability_band": availability_band,
                    "target_gap_minutes": target_seconds / 60.0,
                    "scored_block_minutes": float(durations_minutes.sum()),
                    "true_minutes": true_minutes,
                    "predicted_minutes": predicted_minutes,
                    "bias_minutes": bias,
                    "absolute_error_minutes": abs(bias),
                }
            )
        episode_rows.extend(
            _sleep_episode_comparisons(block, predicted_labels, participant_id, block_id)
        )
        selection_rows.append(
            {
                "participant_id": participant_id,
                "gap_duration_band": duration_band,
                "time_of_day": time_band,
                "target_gap_minutes": target_seconds / 60.0,
                "scored_block_minutes": float(durations_minutes.sum()),
                "observed_gap_count": len(observed),
                "selection_status": "scored",
            }
        )
    return error_rows, episode_rows, selection_rows


def _bool_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0:
        return []
    starts = mask & ~np.r_[False, mask[:-1]]
    ends = mask & ~np.r_[mask[1:], False]
    return list(zip(np.flatnonzero(starts), np.flatnonzero(ends) + 1))


def _sleep_episode_comparisons(
    block: pd.DataFrame,
    predicted_labels: Sequence[str],
    participant_id: str,
    block_id: str,
) -> list[dict[str, object]]:
    true_labels = [_canonical_label(label) for label in block["reference_label"]]
    true_runs = _bool_runs(np.asarray([label == "sleep" for label in true_labels]))
    predicted_runs = _bool_runs(np.asarray([label == "sleep" for label in predicted_labels]))
    durations = block["duration_seconds"].to_numpy(dtype=np.float64)
    starts = pd.to_datetime(block["epoch_start"]).tolist()
    ends = pd.to_datetime(block["epoch_end"]).tolist()
    unmatched_predictions = set(range(len(predicted_runs)))
    rows: list[dict[str, object]] = []

    for episode_number, (true_start, true_end) in enumerate(true_runs, start=1):
        overlap_candidates = []
        for predicted_index in unmatched_predictions:
            predicted_start, predicted_end = predicted_runs[predicted_index]
            overlap = max(0, min(true_end, predicted_end) - max(true_start, predicted_start))
            overlap_candidates.append((overlap, predicted_index))
        best_overlap, matched_index = max(overlap_candidates, default=(0, -1))
        if best_overlap > 0:
            unmatched_predictions.remove(matched_index)
            predicted_start, predicted_end = predicted_runs[matched_index]
            predicted_onset = starts[predicted_start]
            predicted_wake = ends[predicted_end - 1]
            onset_error = (predicted_onset - starts[true_start]).total_seconds() / 60.0
            wake_error = (predicted_wake - ends[true_end - 1]).total_seconds() / 60.0
            predicted_duration = float(durations[predicted_start:predicted_end].sum() / 60.0)
        else:
            predicted_onset = predicted_wake = None
            onset_error = wake_error = None
            predicted_duration = 0.0
        true_duration = float(durations[true_start:true_end].sum() / 60.0)
        rows.append(
            {
                "participant_id": participant_id,
                "block_id": block_id,
                "episode_number": episode_number,
                "reference_sleep_onset_local": starts[true_start].isoformat(),
                "reference_sleep_wake_local": ends[true_end - 1].isoformat(),
                "estimated_sleep_onset_local": predicted_onset.isoformat() if predicted_onset else None,
                "estimated_sleep_wake_local": predicted_wake.isoformat() if predicted_wake else None,
                "reference_sleep_minutes": true_duration,
                "estimated_sleep_minutes": predicted_duration,
                "duration_error_minutes": predicted_duration - true_duration,
                "onset_error_minutes": onset_error,
                "wake_error_minutes": wake_error,
                "match_status": "matched" if predicted_onset is not None else "missed",
            }
        )
    for predicted_index in sorted(unmatched_predictions):
        predicted_start, predicted_end = predicted_runs[predicted_index]
        predicted_duration = float(durations[predicted_start:predicted_end].sum() / 60.0)
        rows.append(
            {
                "participant_id": participant_id,
                "block_id": block_id,
                "episode_number": f"estimated_{predicted_index + 1}",
                "reference_sleep_onset_local": None,
                "reference_sleep_wake_local": None,
                "estimated_sleep_onset_local": starts[predicted_start].isoformat(),
                "estimated_sleep_wake_local": ends[predicted_end - 1].isoformat(),
                "reference_sleep_minutes": 0.0,
                "estimated_sleep_minutes": predicted_duration,
                "duration_error_minutes": predicted_duration,
                "onset_error_minutes": None,
                "wake_error_minutes": None,
                "match_status": "unmatched_estimate",
            }
        )
    return rows


def _summarize_gap_errors(block_errors: pd.DataFrame) -> pd.DataFrame:
    dimensions = {
        "all_blocks": [],
        "participant": ["participant_id"],
        "gap_duration": ["gap_duration_band"],
        "label_availability": ["label_availability_band"],
        "time_of_day": ["time_of_day"],
    }
    rows: list[dict[str, object]] = []
    for dimension, extra_columns in dimensions.items():
        group_columns = ["activity_class", *extra_columns]
        if block_errors.empty:
            continue
        for keys, group in block_errors.groupby(group_columns, dropna=False, sort=True):
            if not isinstance(keys, tuple):
                keys = (keys,)
            errors = group["bias_minutes"].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "grouping": dimension,
                    **dict(zip(group_columns, keys)),
                    "block_count": int(group["block_id"].nunique()),
                    "bias_minutes": float(np.mean(errors)),
                    "mae_minutes": float(np.mean(np.abs(errors))),
                    "median_absolute_error_minutes": float(np.median(np.abs(errors))),
                    "p90_absolute_error_minutes": float(np.percentile(np.abs(errors), 90)),
                }
            )
    return pd.DataFrame(rows)


def met_category(met_value: float) -> str:
    """Map a non-negative MET value to the task's waking intensity category."""
    if not np.isfinite(met_value) or met_value < 0:
        raise ValueError("MET value must be finite and non-negative")
    if met_value < 1.5:
        return "sedentary"
    if met_value < 3.0:
        return "light"
    return "moderate_vigorous"


def validate_met_bounds() -> dict[str, object]:
    checks = [
        {
            "met_value": value,
            "expected_class": expected,
            "actual_class": met_category(value),
            "passed": met_category(value) == expected,
        }
        for value, expected in MET_BOUND_CHECKS
    ]
    return {"status": "valid" if all(check["passed"] for check in checks) else "invalid", "checks": checks}


def _classification_report_rows(
    participant_id: str,
    model_name: str,
    truth: Sequence[str],
    predictions: Sequence[str],
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    metrics = _classification_metrics(truth, predictions)
    fold_row = {
        "participant_id": participant_id,
        "model": model_name,
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "macro_f1_supported_classes": metrics["macro_f1_supported_classes"],
        "balanced_accuracy_supported_classes": metrics["balanced_accuracy_supported_classes"],
        "all_classes_supported": metrics["all_classes_supported"],
    }
    class_rows = [
        {"participant_id": participant_id, "model": model_name, **row}
        for row in metrics["class_metrics"]
    ]
    confusion_rows = [
        {"participant_id": participant_id, "model": model_name, **row}
        for row in metrics["confusion"]
    ]
    return fold_row, class_rows, confusion_rows


def _run_is_contiguous(mask: np.ndarray, starts_ns: np.ndarray, ends_ns: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0:
        return []
    connected = np.zeros(mask.size, dtype=bool)
    if mask.size > 1:
        connected[1:] = ends_ns[:-1] == starts_ns[1:]
    starts = mask & ~np.r_[False, mask[:-1] & connected[1:]]
    ends = mask & ~np.r_[mask[1:] & connected[1:], False]
    return list(zip(np.flatnonzero(starts), np.flatnonzero(ends) + 1))


def _observed_gap_groups(epochs: pd.DataFrame) -> dict[tuple[str, str], list[tuple[int, int, float]]]:
    starts_ns = pd.to_datetime(epochs["epoch_start"]).to_numpy(dtype="datetime64[ns]").view(np.int64)
    ends_ns = pd.to_datetime(epochs["epoch_end"]).to_numpy(dtype="datetime64[ns]").view(np.int64)
    unlabeled = (
        epochs["reference_sample_count"].eq(0)
        & epochs["status"].eq("estimated_unlabeled")
    ).to_numpy()
    groups: dict[tuple[str, str], list[tuple[int, int, float]]] = {}
    for start, end in _run_is_contiguous(unlabeled, starts_ns, ends_ns):
        duration_seconds = float((ends_ns[end - 1] - starts_ns[start]) / 1_000_000_000)
        band = _gap_duration_band(duration_seconds)
        time_band = _time_band(pd.Timestamp(epochs.iloc[start]["epoch_start"]))
        groups.setdefault((band, time_band), []).append((start, end, duration_seconds))
    return groups


def _gap_duration_band(duration_seconds: float) -> str:
    if duration_seconds <= 60.0:
        return GAP_DURATION_BANDS[0]
    if duration_seconds <= 1800.0:
        return GAP_DURATION_BANDS[1]
    return GAP_DURATION_BANDS[2]


def _time_band(timestamp: pd.Timestamp) -> str:
    hour = timestamp.hour
    if hour >= 22 or hour < 6:
        return "night"
    if hour < 12:
        return "morning"
    if hour < 18:
        return "afternoon"
    return "evening"


def _availability_band(epochs: pd.DataFrame) -> str:
    missing_share = float(epochs["reference_sample_count"].eq(0).mean())
    if missing_share >= 0.50:
        return "high_missing_ge_50pct"
    if missing_share >= 0.30:
        return "moderate_missing_30_to_50pct"
    return "low_missing_lt_30pct"


def _sleep_episode_comparisons(
    block: pd.DataFrame,
    predictions: Sequence[str],
    participant_id: str,
    block_id: str,
) -> list[dict[str, object]]:
    truth = [_canonical_label(label) for label in block["reference_label"]]
    true_runs = _bool_runs(np.asarray([label == "sleep" for label in truth]))
    predicted_runs = _bool_runs(np.asarray([label == "sleep" for label in predictions]))
    durations = block["duration_seconds"].to_numpy(dtype=np.float64)
    starts = pd.to_datetime(block["epoch_start"]).tolist()
    ends = pd.to_datetime(block["epoch_end"]).tolist()
    unmatched = set(range(len(predicted_runs)))
    rows: list[dict[str, object]] = []

    for episode_number, (true_start, true_end) in enumerate(true_runs, start=1):
        overlaps = []
        for prediction_index in unmatched:
            predicted_start, predicted_end = predicted_runs[prediction_index]
            overlap = max(0, min(true_end, predicted_end) - max(true_start, predicted_start))
            overlaps.append((overlap, prediction_index))
        best_overlap, match = max(overlaps, default=(0, -1))
        true_minutes = float(durations[true_start:true_end].sum() / 60.0)
        if best_overlap:
            unmatched.remove(match)
            predicted_start, predicted_end = predicted_runs[match]
            estimated_onset = starts[predicted_start]
            estimated_wake = ends[predicted_end - 1]
            estimated_minutes = float(durations[predicted_start:predicted_end].sum() / 60.0)
            onset_error = (estimated_onset - starts[true_start]).total_seconds() / 60.0
            wake_error = (estimated_wake - ends[true_end - 1]).total_seconds() / 60.0
        else:
            estimated_onset = estimated_wake = None
            estimated_minutes = 0.0
            onset_error = wake_error = None
        rows.append(
            {
                "participant_id": participant_id,
                "block_id": block_id,
                "episode_number": episode_number,
                "reference_sleep_onset_local": starts[true_start].isoformat(),
                "reference_sleep_wake_local": ends[true_end - 1].isoformat(),
                "estimated_sleep_onset_local": estimated_onset.isoformat() if estimated_onset else None,
                "estimated_sleep_wake_local": estimated_wake.isoformat() if estimated_wake else None,
                "reference_sleep_minutes": true_minutes,
                "estimated_sleep_minutes": estimated_minutes,
                "duration_error_minutes": estimated_minutes - true_minutes,
                "onset_error_minutes": onset_error,
                "wake_error_minutes": wake_error,
                "match_status": "matched" if estimated_onset else "missed",
            }
        )
    for prediction_index in sorted(unmatched):
        predicted_start, predicted_end = predicted_runs[prediction_index]
        estimated_minutes = float(durations[predicted_start:predicted_end].sum() / 60.0)
        rows.append(
            {
                "participant_id": participant_id,
                "block_id": block_id,
                "episode_number": f"estimated_{prediction_index + 1}",
                "reference_sleep_onset_local": None,
                "reference_sleep_wake_local": None,
                "estimated_sleep_onset_local": starts[predicted_start].isoformat(),
                "estimated_sleep_wake_local": ends[predicted_end - 1].isoformat(),
                "reference_sleep_minutes": 0.0,
                "estimated_sleep_minutes": estimated_minutes,
                "duration_error_minutes": estimated_minutes,
                "onset_error_minutes": None,
                "wake_error_minutes": None,
                "match_status": "unmatched_estimate",
            }
        )
    return rows


def _bool_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0:
        return []
    starts = mask & ~np.r_[False, mask[:-1]]
    ends = mask & ~np.r_[mask[1:], False]
    return list(zip(np.flatnonzero(starts), np.flatnonzero(ends) + 1))


def _simulate_gaps(
    heldout: pd.DataFrame,
    selected_predictions: dict[str, pd.DataFrame],
    participant_id: str,
    epoch_seconds: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    ordered = heldout.sort_values("epoch_start").reset_index(drop=True)
    if ordered.empty:
        return [], [], []
    starts_ns = pd.to_datetime(ordered["epoch_start"]).to_numpy(dtype="datetime64[ns]").view(np.int64)
    ends_ns = pd.to_datetime(ordered["epoch_end"]).to_numpy(dtype="datetime64[ns]").view(np.int64)
    gap_groups = _observed_gap_groups(ordered)
    pure = (
        ordered["status"].eq("reference_labeled")
        & ordered["label_quality"].eq("pure")
        & ordered["reference_label"].notna()
    ).to_numpy()
    pure_runs = _run_is_contiguous(pure, starts_ns, ends_ns)
    predictions_by_model = {
        model_name: frame.set_index("epoch_index")["predicted_label"].to_dict()
        for model_name, frame in selected_predictions.items()
    }
    availability = _availability_band(ordered)
    error_rows: list[dict[str, object]] = []
    episode_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []

    for block_number, ((duration_band, time_band), observed) in enumerate(sorted(gap_groups.items()), start=1):
        target_seconds = float(np.median([gap[2] for gap in observed]))
        block_epochs = max(1, int(np.ceil(target_seconds / epoch_seconds)))
        target_start = int(np.median([starts_ns[gap[0]] for gap in observed]))
        possible_starts: list[int] = []
        for run_start, run_end in pure_runs:
            if run_end - run_start < block_epochs:
                continue
            for candidate_start in range(run_start, run_end - block_epochs + 1):
                if _time_band(pd.Timestamp(ordered.iloc[candidate_start]["epoch_start"])) == time_band:
                    possible_starts.append(candidate_start)
        selection = {
            "participant_id": participant_id,
            "gap_duration_band": duration_band,
            "time_of_day": time_band,
            "target_gap_minutes": target_seconds / 60.0,
            "observed_gap_count": len(observed),
        }
        if not possible_starts:
            selection_rows.append({**selection, "selection_status": "skipped_no_matching_labeled_block"})
            continue
        chosen_start = min(possible_starts, key=lambda value: abs(starts_ns[value] - target_start))
        block = ordered.iloc[chosen_start : chosen_start + block_epochs].copy()
        epoch_ids = block["epoch_index"].tolist()
        missing_models = [
            model_name
            for model_name, predictions in predictions_by_model.items()
            if any(epoch_id not in predictions for epoch_id in epoch_ids)
        ]
        if missing_models:
            selection_rows.append({**selection, "selection_status": "skipped_missing_outer_prediction"})
            continue

        block_id = f"{participant_id}_gap_{block_number:03d}"
        true_labels = [_canonical_label(label) for label in block["reference_label"]]
        duration_minutes = block["duration_seconds"].to_numpy(dtype=np.float64) / 60.0
        for model_name, predictions in predictions_by_model.items():
            predicted_labels = [predictions[epoch_id] for epoch_id in epoch_ids]
            for activity_class in CLASS_LABELS:
                true_minutes = float(
                    sum(
                        value
                        for label, value in zip(true_labels, duration_minutes)
                        if label == activity_class
                    )
                )
                predicted_minutes = float(
                    sum(
                        value
                        for label, value in zip(predicted_labels, duration_minutes)
                        if label == activity_class
                    )
                )
                bias = predicted_minutes - true_minutes
                error_rows.append(
                    {
                        "participant_id": participant_id,
                        "model": model_name,
                        "block_id": block_id,
                        "activity_class": activity_class,
                        "gap_duration_band": duration_band,
                        "time_of_day": time_band,
                        "label_availability_band": availability,
                        "target_gap_minutes": target_seconds / 60.0,
                        "scored_block_minutes": float(duration_minutes.sum()),
                        "true_minutes": true_minutes,
                        "predicted_minutes": predicted_minutes,
                        "bias_minutes": bias,
                        "absolute_error_minutes": abs(bias),
                    }
                )
            episode_rows.extend(
                {
                    **row,
                    "model": model_name,
                }
                for row in _sleep_episode_comparisons(
                    block, predicted_labels, participant_id, block_id
                )
            )
        selection_rows.append(
            {
                **selection,
                "block_id": block_id,
                "models_scored": ";".join(predictions_by_model),
                "scored_block_minutes": float(duration_minutes.sum()),
                "selection_status": "scored",
            }
        )
    return error_rows, episode_rows, selection_rows


def _summarize_gap_errors(errors: pd.DataFrame) -> pd.DataFrame:
    dimensions = {
        "all_blocks": [],
        "participant": ["participant_id"],
        "gap_duration": ["gap_duration_band"],
        "label_availability": ["label_availability_band"],
        "time_of_day": ["time_of_day"],
    }
    rows: list[dict[str, object]] = []
    if errors.empty:
        return pd.DataFrame()
    for dimension, extra_columns in dimensions.items():
        keys = ["model", "activity_class", *extra_columns]
        for values, group in errors.groupby(keys, dropna=False, sort=True):
            if not isinstance(values, tuple):
                values = (values,)
            bias = group["bias_minutes"].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "grouping": dimension,
                    **dict(zip(keys, values)),
                    "block_count": int(group["block_id"].nunique()),
                    "bias_minutes": float(np.mean(bias)),
                    "mae_minutes": float(np.mean(np.abs(bias))),
                    "median_absolute_error_minutes": float(np.median(np.abs(bias))),
                    "p90_absolute_error_minutes": float(np.percentile(np.abs(bias), 90)),
                }
            )
    return pd.DataFrame(rows)


def validate_met_bounds() -> dict[str, object]:
    checks = [
        {
            "met_value": value,
            "expected_class": expected,
            "actual_class": met_category(value),
            "passed": met_category(value) == expected,
        }
        for value, expected in ((1.49, "sedentary"), (1.50, "light"), (2.99, "light"), (3.0, "moderate_vigorous"))
    ]
    return {"status": "valid" if all(check["passed"] for check in checks) else "invalid", "checks": checks}


def met_category(met_value: float) -> str:
    if not np.isfinite(met_value) or met_value < 0:
        raise ValueError("MET value must be finite and non-negative")
    if met_value < 1.5:
        return "sedentary"
    if met_value < 3.0:
        return "light"
    return "moderate_vigorous"


def evaluate_lopo(
    epochs_by_participant: dict[str, pd.DataFrame],
    config: PipelineConfig,
    *,
    progress: ProgressCallback | None = None,
) -> dict[str, pd.DataFrame]:
    """Compare fixed baselines using one outer leave-one-participant-out pass."""
    participant_ids = sorted(epochs_by_participant)
    if len(participant_ids) < 2:
        raise ValueError("LOPO validation requires at least two participants")
    normalized: dict[str, pd.DataFrame] = {}
    for participant_id, epochs in epochs_by_participant.items():
        frame = epochs.copy().reset_index(drop=True)
        if "participant_id" not in frame:
            frame["participant_id"] = participant_id
        if "epoch_index" not in frame:
            frame["epoch_index"] = np.arange(len(frame), dtype=np.int64)
        normalized[participant_id] = frame

    fold_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    learned_backends = list(config.evaluation.classifier_backends)
    model_order = [*BASELINE_MODEL_ORDER, *learned_backends]
    predictions_by_model: dict[str, list[dict[str, object]]] = {
        name: [] for name in model_order
    }
    gap_errors: list[dict[str, object]] = []
    sleep_episodes: list[dict[str, object]] = []
    gap_selection: list[dict[str, object]] = []

    for fold_number, heldout_id in enumerate(participant_ids, start=1):
        training_ids = [value for value in participant_ids if value != heldout_id]
        training = pd.concat([normalized[value] for value in training_ids], ignore_index=True)
        heldout = normalized[heldout_id]
        train_eligible = _eligible_epochs(training)
        test_eligible = _eligible_epochs(heldout)
        if test_eligible.empty:
            raise ValueError(f"held-out participant {heldout_id} has no eligible labeled epochs")
        if progress is not None:
            progress(
                f"LOPO fold {fold_number}/{len(participant_ids)}: held out {heldout_id}; "
                f"fit {len(train_eligible):,} eligible training epochs; "
                f"score {len(test_eligible):,} eligible test epochs"
            )
        training_classes = {_canonical_label(label) for label in train_eligible["reference_label"]}
        unsupported_training = [label for label in CLASS_LABELS if label not in training_classes]
        for model_name in model_order:
            if progress is not None:
                progress(f"LOPO fold {fold_number}/{len(participant_ids)}: fitting {model_name}")
            model_progress = (
                lambda message: progress(
                    f"LOPO fold {fold_number}/{len(participant_ids)}: {message}"
                )
                if progress is not None
                else None
            )
            model = _new_model(model_name, config, model_progress)
            _fit_model(model, training)
            predictions, probabilities = _predict_labels(model, test_eligible)
            if progress is not None:
                progress(f"LOPO fold {fold_number}/{len(participant_ids)}: scored {model_name}")
            metrics = _classification_metrics(test_eligible["reference_label"], predictions)
            fold_rows.append(
                {
                    "participant_id": heldout_id,
                    "model": model_name,
                    "gap_validation_model": model_name if model_name in learned_backends else None,
                    "training_participants": ";".join(training_ids),
                    "training_epoch_count": len(train_eligible),
                    "test_epoch_count": len(test_eligible),
                    "unsupported_training_classes": ";".join(unsupported_training),
                    "estimator_metadata": json.dumps(model.training_metadata, sort_keys=True),
                    **{
                        key: metrics[key]
                        for key in (
                            "accuracy",
                            "balanced_accuracy",
                            "macro_f1",
                            "balanced_accuracy_supported_classes",
                            "macro_f1_supported_classes",
                            "all_classes_supported",
                        )
                    },
                }
            )
            class_rows.extend(
                {"participant_id": heldout_id, "model": model_name, **row}
                for row in metrics["class_metrics"]
            )
            confusion_rows.extend(
                {"participant_id": heldout_id, "model": model_name, **row}
                for row in metrics["confusion"]
            )
            for index, (_, epoch) in enumerate(test_eligible.iterrows()):
                predictions_by_model[model_name].append(
                    {
                        "participant_id": heldout_id,
                        "epoch_index": int(epoch["epoch_index"]),
                        "truth": _canonical_label(epoch["reference_label"]),
                        "predicted_label": predictions[index],
                        "probabilities": probabilities[index].tolist(),
                    }
                )

        gap_predictions = {
            model_name: pd.DataFrame(
                [
                    row
                    for row in predictions_by_model[model_name]
                    if row["participant_id"] == heldout_id
                ]
            )
            for model_name in learned_backends
        }
        errors, episodes, selections = _simulate_gaps(
            heldout,
            gap_predictions,
            heldout_id,
            config.processing.epoch_seconds,
        )
        gap_errors.extend(errors)
        sleep_episodes.extend(episodes)
        gap_selection.extend(selections)

    fold_metrics = pd.DataFrame(fold_rows)
    summary_rows: list[dict[str, object]] = []
    pooled_class_rows: list[dict[str, object]] = []
    pooled_confusion_rows: list[dict[str, object]] = []
    for model_name, group in fold_metrics.groupby("model", sort=True):
        summary_rows.append(
            {
                "summary_type": "equal_participant_primary",
                "model": model_name,
                "participant_count": int(group["participant_id"].nunique()),
                "accuracy": group["accuracy"].mean(),
                "balanced_accuracy": group["balanced_accuracy"].mean(),
                "macro_f1": group["macro_f1"].mean(),
                "balanced_accuracy_supported_classes": group[
                    "balanced_accuracy_supported_classes"
                ].mean(),
                "macro_f1_supported_classes": group["macro_f1_supported_classes"].mean(),
            }
        )
        pooled = [row for row in predictions_by_model[model_name]]
        pooled_metrics = _classification_metrics(
            [row["truth"] for row in pooled], [row["predicted_label"] for row in pooled]
        )
        pooled_class_rows.extend(
            {"model": model_name, **row}
            for row in pooled_metrics["class_metrics"]
        )
        pooled_confusion_rows.extend(
            {"model": model_name, **row}
            for row in pooled_metrics["confusion"]
        )
        summary_rows.append(
            {
                "summary_type": "pooled_epochs_secondary",
                "model": model_name,
                "participant_count": int(group["participant_id"].nunique()),
                "accuracy": pooled_metrics["accuracy"],
                "balanced_accuracy": pooled_metrics["balanced_accuracy"],
                "macro_f1": pooled_metrics["macro_f1"],
                "balanced_accuracy_supported_classes": pooled_metrics[
                    "balanced_accuracy_supported_classes"
                ],
                "macro_f1_supported_classes": pooled_metrics["macro_f1_supported_classes"],
            }
        )

    error_frame = pd.DataFrame(gap_errors)
    fixed_models = [
        {"model": "majority", "role": "reference baseline", "tuning": "none"},
        {"model": "enmo_signal", "role": "signal baseline", "tuning": "none"},
    ]
    fixed_models.extend(
        {
            "model": backend,
            "role": "configured activity classifier",
            "tuning": (
                "stratified_inner_validation_early_stopping"
                if backend == "mlp"
                else "fixed_config_no_inner_folds"
            ),
        }
        for backend in learned_backends
    )
    return {
        "fold_metrics": fold_metrics,
        "equal_participant_summary": pd.DataFrame(summary_rows),
        "class_metrics": pd.DataFrame(class_rows),
        "confusion_matrices": pd.DataFrame(confusion_rows),
        "pooled_class_metrics": pd.DataFrame(pooled_class_rows),
        "pooled_confusion_matrices": pd.DataFrame(pooled_confusion_rows),
        "fixed_model_set": pd.DataFrame(fixed_models),
        "simulated_gap_block_errors": error_frame,
        "simulated_gap_error_summary": _summarize_gap_errors(error_frame),
        "simulated_gap_selection": pd.DataFrame(gap_selection),
        "sleep_episode_comparison": pd.DataFrame(sleep_episodes),
        "met_bounds_check": pd.DataFrame(validate_met_bounds()["checks"]),
    }


def run_validation(
    input_dir: str | Path,
    output_dir: str | Path,
    config: PipelineConfig,
    *,
    progress: ProgressCallback | None = None,
) -> dict[str, pd.DataFrame]:
    """Load participants sequentially, run LOPO validation, and write reports."""
    data_dir = Path(input_dir)
    report_dir = Path(output_dir)
    epochs_by_participant: dict[str, pd.DataFrame] = {}
    for number in range(1, 11):
        participant_id = f"P{number:03d}"
        path = data_dir / f"{participant_id}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"missing expected participant file: {path}")
        if progress is not None:
            progress(f"Preparing participant {number}/10: loading {participant_id}")
        participant = load_participant(path, categorize_labels=False)
        epochs = build_epochs(participant, config)
        epochs.insert(0, "participant_id", participant_id)
        epochs.insert(1, "epoch_index", np.arange(len(epochs), dtype=np.int64))
        epochs_by_participant[participant_id] = epochs
        if progress is not None:
            progress(f"Prepared {participant_id}: {len(epochs):,} epochs")
        del participant

    reports = evaluate_lopo(epochs_by_participant, config, progress=progress)
    report_dir.mkdir(parents=True, exist_ok=True)
    if progress is not None:
        progress(f"Writing {len(reports)} validation tables to {report_dir}")
    for report_name, frame in reports.items():
        frame.to_csv(report_dir / f"{report_name}.csv", index=False)
    _write_validation_note(report_dir, reports, config)
    if progress is not None:
        progress("Validation reports complete")
    return reports


def _write_validation_note(
    report_dir: Path,
    reports: dict[str, pd.DataFrame],
    config: PipelineConfig,
) -> None:
    folds = reports["fold_metrics"]
    gap_selections = reports["simulated_gap_selection"]
    if gap_selections.empty:
        scored_blocks = skipped_blocks = 0
    else:
        statuses = gap_selections["selection_status"]
        scored_blocks = int(statuses.eq("scored").sum())
        skipped_blocks = int(len(statuses) - scored_blocks)
    configured_backends = ", ".join(config.evaluation.classifier_backends)
    text = [
        "# Task 7 Validation and Caveats",
        "",
        "## Method",
        "",
        "Outer evaluation leaves one participant out. Each outer training set fits the majority baseline, ENMO-only shallow signal tree, and configured learned classifier backends. No parameter grid search or inner cross-validation is performed. The MLP uses an internal stratified 10% validation split from the outer training epochs for early stopping; the held-out participant is not used for preprocessing, class weights, stopping, or fitting. Equal-participant summaries are primary; pooled-epoch results are secondary.",
        "",
        "Simulated gaps use representative observed estimated-unlabeled run durations and local time-of-day bands. One contiguous, pure-reference block of matching duration and time band is selected from each outer held-out participant and scored for every configured learned classifier using the same blocks. That participant is excluded from all training; block labels are used only for scoring. These are validation-set errors, not personal prediction intervals, and do not prove accuracy in truly unlabeled periods.",
        "",
        "Sleep episode comparisons use the task's rounded diary-derived reference labels at epoch resolution; no independent continuous sleep measure is supplied. MET boundary checks verify sedentary <1.5, light 1.5 to <3, and moderate-vigorous >=3 METs.",
        "",
        "Non-wear outputs refer to the Task 5 SD_VM sensitivity results. They are sensitivity summaries, not detection accuracy, because independent wear-status ground truth is unavailable.",
        "",
        "## Coverage",
        "",
        f"- Outer folds: {folds['participant_id'].nunique()} participants; {len(folds)} model-by-fold results.",
        f"- Configured learned classifiers: {configured_backends}; majority and ENMO-signal baselines are also reported.",
        f"- MLP: one hidden layer of {config.estimator.mlp_hidden_layer_size} ReLU neurons, Adam, class-balanced sample weights, {config.estimator.mlp_validation_fraction:.0%} stratified inner validation, {config.estimator.mlp_max_iter}-epoch cap, and {config.estimator.mlp_n_iter_no_change}-epoch validation-accuracy patience.",
        f"- Simulated blocks scored: {scored_blocks}; skipped for insufficient matching labeled coverage: {skipped_blocks}.",
        f"- Epoch duration: {config.processing.epoch_seconds} seconds; label purity threshold: {config.labels.min_label_purity:.2f}.",
        f"- Random Forest trees per outer fold: {config.estimator.n_estimators}; no parameter grid search was performed.",
        "- Class metrics include precision, sensitivity, specificity, and F1; fold summaries also include accuracy, balanced accuracy, and macro-F1.",
        "- Per-class metrics are null when that class is absent from a test fold; unsupported training classes are listed in `fold_metrics.csv`.",
    ]
    (report_dir / "validation_methods_caveats.md").write_text("\n".join(text) + "\n", encoding="utf-8")