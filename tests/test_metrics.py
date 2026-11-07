from datetime import date
import json
from pathlib import Path

import pandas as pd
import pytest

from accelerometer_pipeline.metrics import aggregate_activity_window, met_minute_summary
from accelerometer_pipeline.serialization import (
    export_participant_windows,
    export_activity_day,
    validate_activity_day,
    validate_status_accounting,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_HASH = "a" * 64
MODEL_METADATA = {
    "backend": "random_forest",
    "model": "RandomForestClassifier",
    "model_version": "1.9.1",
    "features": ["enmo_mean_mg"],
    "random_seed": 2026,
    "class_weight": "balanced",
    "label_purity_rule": "unique_majority_at_or_above_0.50",
    "n_estimators": 10,
    "training_progress_interval_trees": 5,
}


def _epochs() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "epoch_start": pd.Timestamp("2024-01-01 23:59:55"),
                "epoch_end": pd.Timestamp("2024-01-02 00:00:05"),
                "duration_seconds": 10.0,
                "status": "reference_labeled",
                "reference_label": None,
                "label_quality": "mixed_label",
                "reference_sample_count": 1000,
                "reference_sleep_sample_count": 500,
                "reference_sedentary_sample_count": 0,
                "reference_light_sample_count": 500,
                "reference_moderate_vigorous_sample_count": 0,
                "estimated_state": None,
            },
            {
                "epoch_start": pd.Timestamp("2024-01-02 00:00:05"),
                "epoch_end": pd.Timestamp("2024-01-02 00:00:15"),
                "duration_seconds": 10.0,
                "status": "estimated_unlabeled",
                "reference_label": None,
                "label_quality": None,
                "reference_sample_count": 0,
                "reference_sleep_sample_count": 0,
                "reference_sedentary_sample_count": 0,
                "reference_light_sample_count": 0,
                "reference_moderate_vigorous_sample_count": 0,
                "estimated_state": "sedentary",
            },
            {
                "epoch_start": pd.Timestamp("2024-01-02 00:00:15"),
                "epoch_end": pd.Timestamp("2024-01-02 00:00:25"),
                "duration_seconds": 10.0,
                "status": "nonwear_candidate",
                "reference_label": None,
                "label_quality": None,
                "reference_sample_count": 0,
                "reference_sleep_sample_count": 0,
                "reference_sedentary_sample_count": 0,
                "reference_light_sample_count": 0,
                "reference_moderate_vigorous_sample_count": 0,
                "estimated_state": None,
            },
            {
                "epoch_start": pd.Timestamp("2024-01-02 00:00:25"),
                "epoch_end": pd.Timestamp("2024-01-02 00:00:35"),
                "duration_seconds": 10.0,
                "status": "invalid_or_gap",
                "reference_label": None,
                "label_quality": None,
                "reference_sample_count": 0,
                "reference_sleep_sample_count": 0,
                "reference_sedentary_sample_count": 0,
                "reference_light_sample_count": 0,
                "reference_moderate_vigorous_sample_count": 0,
                "estimated_state": None,
            },
        ]
    )


def test_calendar_window_partial_accounting_and_mixed_reference_minutes(tmp_path: Path) -> None:
    document = aggregate_activity_window(
        _epochs(),
        "P001",
        "calendar_day",
        run_id="synthetic-calendar-run",
        config_sha256=CONFIG_HASH,
        estimator_metadata=MODEL_METADATA,
        selected_date=date(2024, 1, 2),
    )

    assert document["window"]["partial_window"] is True
    assert document["reference_labeled_minutes"]["sleep"] == pytest.approx(2.5 / 60)
    assert document["reference_labeled_minutes"]["light"] == pytest.approx(2.5 / 60)
    assert document["estimated_unlabeled_minutes"]["sedentary"] == pytest.approx(10 / 60)
    assert document["data_availability_minutes"]["recorded"] == pytest.approx(35 / 60)
    assert document["data_availability_minutes"]["sensor_valid"] == pytest.approx(25 / 60)
    assert document["data_availability_minutes"]["valid_unlabeled"] == pytest.approx(20 / 60)
    assert document["combined_daily_estimate_minutes"]["light"] == pytest.approx(2.5 / 60)
    assert document["epoch_summaries"][0]["partial_window"] is True
    assert document["epoch_summaries"][0]["epoch_start_local"] == "2024-01-02T00:00:00"

    output_path = export_activity_day(document, tmp_path / "activity_day.json")
    validate_activity_day(pd.read_json(output_path, typ="series").to_dict())


def test_trailing_24_hour_window_clips_partial_epochs() -> None:
    document = aggregate_activity_window(
        _epochs(),
        "P001",
        "trailing_24_hours",
        run_id="synthetic-trailing-run",
        config_sha256=CONFIG_HASH,
        estimator_metadata=MODEL_METADATA,
        window_end="2024-01-02 00:00:10",
    )

    assert document["window"]["start_local"] == "2024-01-01T00:00:10"
    assert document["window"]["end_local"] == "2024-01-02T00:00:10"
    assert document["data_availability_minutes"]["recorded"] == pytest.approx(15 / 60)
    assert document["window"]["partial_window"] is True
    assert document["reference_labeled_minutes"]["sleep"] == pytest.approx(5 / 60)
    assert document["reference_labeled_minutes"]["light"] == pytest.approx(5 / 60)


def test_overnight_sleep_episode_is_attributed_to_wake_date() -> None:
    epochs = _epochs().iloc[:1].copy()
    epochs["epoch_start"] = pd.Timestamp("2024-01-01 23:59:50")
    epochs["epoch_end"] = pd.Timestamp("2024-01-02 00:00:00")
    epochs["reference_label"] = "sleep"
    epochs["label_quality"] = "pure"
    epochs["reference_sample_count"] = 1000
    epochs["reference_sleep_sample_count"] = 1000
    epochs["reference_light_sample_count"] = 0

    document = aggregate_activity_window(
        epochs,
        "P001",
        "calendar_day",
        run_id="synthetic-sleep-run",
        config_sha256=CONFIG_HASH,
        estimator_metadata=MODEL_METADATA,
        selected_date=date(2024, 1, 2),
    )

    assert document["sleep_episodes"][0]["wake_date"] == "2024-01-02"
    assert document["sleep_episodes"][0]["duration_minutes"] == pytest.approx(10 / 60)
    assert document["sleep_episodes"][0]["attributed_to_wake_date"] is True


def test_participant_window_export_writes_days_and_recording_end_trailing_window(
    tmp_path: Path,
) -> None:
    paths = export_participant_windows(
        _epochs(),
        "P001",
        tmp_path,
        run_id="synthetic-export-run",
        config_sha256=CONFIG_HASH,
        estimator_metadata=MODEL_METADATA,
    )

    assert len(paths) == 3
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    assert [document["window"]["mode"] for document in documents].count("calendar_day") == 2
    trailing = next(document for document in documents if document["window"]["mode"] == "trailing_24_hours")
    assert trailing["window"]["end_local"] == "2024-01-02T00:00:35"


def test_export_rechecks_status_accounting(tmp_path: Path) -> None:
    document = aggregate_activity_window(
        _epochs(),
        "P001",
        "calendar_day",
        run_id="synthetic-invalid-run",
        config_sha256=CONFIG_HASH,
        estimator_metadata=MODEL_METADATA,
        selected_date=date(2024, 1, 2),
    )
    document["data_availability_minutes"]["invalid_or_gap"] += 1.0

    with pytest.raises(ValueError, match="accounting identities"):
        validate_status_accounting(document)
    with pytest.raises(ValueError, match="accounting identities"):
        export_activity_day(document, tmp_path / "must_not_exist.json")


def test_schema_rejects_raw_samples_and_unknown_fields() -> None:
    document = aggregate_activity_window(
        _epochs(),
        "P001",
        "calendar_day",
        run_id="synthetic-schema-run",
        config_sha256=CONFIG_HASH,
        estimator_metadata=MODEL_METADATA,
        selected_date=date(2024, 1, 2),
    )
    document["raw_samples"] = [[0.0, 0.0, 1.0]]

    with pytest.raises(ValueError, match="raw_samples"):
        validate_activity_day(document)


def test_met_bounds_have_no_finite_mvpa_upper_limit() -> None:
    summary = met_minute_summary(
        {"sleep": 60.0, "sedentary": 10.0, "light": 5.0, "moderate_vigorous": 2.0}
    )

    assert summary["categories"]["sedentary"]["met_minutes_upper_exclusive"] == 15.0
    assert summary["categories"]["light"]["met_minutes_upper_exclusive"] == 15.0
    assert summary["categories"]["moderate_vigorous"]["met_minutes_lower"] == 6.0
    assert summary["categories"]["moderate_vigorous"]["met_minutes_upper_exclusive"] is None
    assert summary["upper_bound_is_finite"] is False