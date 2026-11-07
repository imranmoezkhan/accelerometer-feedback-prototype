from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from accelerometer_pipeline.config import load_pipeline_config
from accelerometer_pipeline.features.epoch_features import (
    build_epochs,
    summarize_time_accounting,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_pipeline_config(PROJECT_ROOT / "configs" / "pipeline.yaml")


def _recording(
    start: str,
    seconds: int,
    labels: list[str | None],
    z_values: list[float] | None = None,
) -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=seconds * 100, freq="10ms", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "x": np.zeros(len(timestamps)),
            "y": np.zeros(len(timestamps)),
            "z": np.repeat(z_values or [1.0] * (seconds // 10), 1000),
            "ground_truth_label": labels,
        }
    )


def test_epoch_features_label_purity_and_local_time() -> None:
    labels = (
        ["sleep"] * 600
        + ["sedentary"] * 400
        + ["light"] * 500
        + ["moderate-vigorous"] * 500
        + ["sleep"] * 501
        + ["light"] * 499
        + ["sleep"] * 500
        + ["sedentary"] * 499
        + ["light"]
        + ["sleep"] * 499
        + ["sedentary"] * 498
        + ["light"] * 3
    )
    participant = _recording("2016-11-13 23:59:50", 50, labels, [1.1, 1.0, 1.0, 1.0, 1.0])

    epochs = build_epochs(participant, CONFIG)

    assert len(epochs) == 5
    assert epochs["duration_seconds"].tolist() == [10.0] * 5
    assert epochs.loc[0, "reference_label"] == "sleep"
    assert epochs.loc[0, "label_purity"] == 0.6
    assert epochs.loc[0, "status"] == "reference_labeled"
    assert pd.isna(epochs.loc[1, "reference_label"])
    assert epochs.loc[1, "label_quality"] == "mixed_label"
    assert epochs.loc[1, "status"] == "reference_labeled"
    assert epochs.loc[1, "reference_light_sample_count"] == 500
    assert epochs.loc[1, "reference_moderate_vigorous_sample_count"] == 500
    assert epochs.loc[2, "reference_label"] == "sleep"
    assert epochs.loc[2, "label_purity"] == 0.501
    assert epochs.loc[3, "reference_label"] == "sleep"
    assert epochs.loc[3, "label_purity"] == 0.5
    assert epochs.loc[4, "label_quality"] == "mixed_label"
    assert epochs.loc[4, "label_purity"] == 0.499
    assert epochs.loc[0, "vm_mean_g"] == pytest.approx(1.1)
    assert epochs.loc[0, "enmo_mean_mg"] == pytest.approx(100.0)
    assert epochs.loc[0, "enmo_max_mg"] == pytest.approx(100.0)
    assert epochs.loc[0, "epoch_start"].tzinfo is None
    assert epochs.loc[1, "epoch_start"] == pd.Timestamp("2016-11-14 00:00:00")


def test_gap_epochs_and_time_accounting() -> None:
    first = pd.date_range("2024-01-01 12:00:00", periods=1000, freq="10ms")
    second = pd.date_range("2024-01-01 12:00:20", periods=1000, freq="10ms")
    timestamps = first.append(second)
    participant = pd.DataFrame(
        {
            "timestamp": timestamps,
            "x": 0.0,
            "y": 0.0,
            "z": 1.0,
            "ground_truth_label": ["sleep"] * 1000 + [None] * 1000,
        }
    )

    epochs = build_epochs(participant, CONFIG)
    accounting = summarize_time_accounting(epochs)

    assert len(epochs) == 3
    assert epochs["status"].tolist() == [
        "reference_labeled",
        "invalid_or_gap",
        "estimated_unlabeled",
    ]
    assert "timestamp_gap" in epochs.loc[1, "quality_flags"]
    assert accounting["recorded_seconds"] == pytest.approx(30.0)
    assert accounting["invalid_or_gap_seconds"] == pytest.approx(10.0)
    assert accounting["reference_labeled_seconds"] == pytest.approx(10.0)
    assert accounting["valid_unlabeled_seconds"] == pytest.approx(10.0)


def test_partial_epoch_and_nonwear_status_precedence() -> None:
    participant = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-01-01 00:00:00.000", "2024-01-01 00:00:00.010"], utc=True
            ),
            "x": [0.0, 0.0],
            "y": [0.0, 0.0],
            "z": [1.0, 1.0],
            "ground_truth_label": [None, None],
        }
    )

    for candidate_status in ("nonwear_candidate", "nonwear_or_sleep_ambiguous"):
        epochs = build_epochs(participant, CONFIG, nonwear_statuses=[candidate_status])

        assert len(epochs) == 1
        assert epochs.loc[0, "duration_seconds"] == pytest.approx(0.02)
        assert epochs.loc[0, "status"] == candidate_status


def test_unsorted_timestamps_fail_fast() -> None:
    participant = _recording("2024-01-01 00:00:00", 10, ["sleep"] * 1000)
    participant.loc[[0, 1], "timestamp"] = participant.loc[[1, 0], "timestamp"].to_numpy()

    with pytest.raises(ValueError, match="timestamps must be sorted"):
        build_epochs(participant, CONFIG)