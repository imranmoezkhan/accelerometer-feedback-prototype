from pathlib import Path

import pandas as pd

from accelerometer_pipeline.config import load_pipeline_config
from accelerometer_pipeline.quality.audit import audit_participant
from load_data import load_participant

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_loader_can_preserve_or_sort_source_timestamps(tmp_path: Path) -> None:
    source = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-01-01 00:00:00.010", "2024-01-01 00:00:00.000"], utc=True
            ),
            "x": [1.0, 2.0],
        }
    )
    path = tmp_path / "P001.parquet"
    source.to_parquet(path, engine="pyarrow")

    source_order = load_participant(path, columns=["timestamp"], sort_by_timestamp=False)
    sorted_order = load_participant(path, columns=["timestamp"])

    assert source_order["timestamp"].is_monotonic_decreasing
    assert sorted_order["timestamp"].is_monotonic_increasing


def test_audit_reports_source_order_gaps_ranges_and_labels(tmp_path: Path) -> None:
    timestamps = pd.to_datetime(
        [
            "2024-01-01 00:00:00.000",
            "2024-01-01 00:00:00.020",
            "2024-01-01 00:00:00.010",
            "2024-01-01 00:00:00.010",
            "2024-01-01 00:00:00.020",
            "2024-01-01 00:00:00.050",
        ],
        utc=True,
    )
    source = pd.DataFrame(
        {
            "timestamp": timestamps,
            "x": [0.0, 0.0, 0.0, 8.1, 0.0, 0.0],
            "y": [0.0, 0.0, 0.0, float("nan"), 0.0, 0.0],
            "z": [1.0] * 6,
            "ground_truth_label": ["sleep", "sleep", "sleep", None, None, "unknown"],
        }
    )
    path = tmp_path / "P004.parquet"
    source.to_parquet(path, engine="pyarrow")

    config = load_pipeline_config(PROJECT_ROOT / "configs" / "pipeline.yaml")
    row, _ = audit_participant(path, config)

    assert row["audit_status"] == "flagged"
    assert row["timestamp_order_violations"] == 1
    assert row["timestamp_duplicate_count"] == 1
    assert row["delta_count_off_nominal"] == 4
    assert row["delta_count_above_gap_threshold"] == 2
    assert row["nonfinite_axis_samples"] == 1
    assert row["axis_values_abs_gt_8g"] == 1
    assert row["unknown_label_samples"] == 1
    assert row["unlabeled_gap_count"] == 1
    assert row["unlabeled_gap_max_seconds"] == 0.02
    assert "timestamp_gaps" in row["qc_flags"]