from pathlib import Path

import numpy as np
import pandas as pd

from accelerometer_pipeline.config import load_pipeline_config
from accelerometer_pipeline.features import build_epochs, summarize_time_accounting
from accelerometer_pipeline.nonwear.sd_vm import (
    _candidate_windows,
    _short_wear_cleanup,
    _sleep_context_mask,
    detect_nonwear,
    measure_sd_vm_windows,
    nonwear_sensitivity_grid,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = load_pipeline_config(PROJECT_ROOT / "configs" / "pipeline.yaml")


def _config(**nonwear_updates: object):
    nonwear = BASE_CONFIG.nonwear.model_copy(update=nonwear_updates)
    return BASE_CONFIG.model_copy(update={"nonwear": nonwear})


def _participant(
    seconds: int,
    labels: list[str | None] | None = None,
    z_values: np.ndarray | None = None,
) -> pd.DataFrame:
    sample_count = seconds * 100
    if labels is None:
        labels = [None] * sample_count
    if z_values is None:
        z_values = np.ones(sample_count, dtype=np.float64)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2024-01-01 22:00:00", periods=sample_count, freq="10ms"
            ),
            "x": np.zeros(sample_count),
            "y": np.zeros(sample_count),
            "z": z_values,
            "ground_truth_label": labels,
        }
    )


def test_constant_and_noisy_vm_windows() -> None:
    config = _config(window_seconds=1, step_seconds=1)
    constant = measure_sd_vm_windows(_participant(3), config)
    noise = np.tile(np.array([0.9, 1.1]), 150)
    noisy = measure_sd_vm_windows(_participant(3, z_values=noise), config)

    assert constant["window_valid"].all()
    assert constant["vm_sd_mg"].tolist() == [0.0, 0.0, 0.0]
    assert (noisy["vm_sd_mg"] > 13.0).all()


def test_threshold_is_strict_and_windows_must_be_consecutive() -> None:
    sd = np.array([12.0, 12.0, 12.0, 13.0, 12.0, 12.0])
    candidate = _candidate_windows(sd, np.ones(6, dtype=bool), 13.0, 3)

    assert candidate.tolist() == [True, True, True, False, False, False]


def test_short_wear_requires_both_bordering_periods() -> None:
    def cleanup(left: int, wear: int, right: int) -> tuple[np.ndarray, np.ndarray]:
        candidate = np.r_[np.ones(left, dtype=bool), np.zeros(wear, dtype=bool), np.ones(right, dtype=bool)]
        return _short_wear_cleanup(
            candidate,
            np.ones(candidate.size, dtype=bool),
            window_seconds=1,
            step_seconds=1,
            short_wear_seconds=30,
            bordering_fraction=0.30,
        )

    cleaned, reclassified = cleanup(20, 5, 20)
    assert cleaned.all()
    assert reclassified.sum() == 5

    left_fails, left_reclassified = cleanup(10, 4, 20)
    assert not left_fails[10:14].any()
    assert left_reclassified.sum() == 0

    right_fails, right_reclassified = cleanup(20, 4, 10)
    assert not right_fails[20:24].any()
    assert right_reclassified.sum() == 0


def test_sleep_context_bridges_only_short_unlabeled_gaps() -> None:
    windows = pd.DataFrame(
        {
            "window_start": pd.date_range("2024-01-01", periods=8, freq="1s"),
            "window_end": pd.date_range("2024-01-01 00:00:01", periods=8, freq="1s"),
            "window_valid": [True] * 8,
            "reference_labeled": [True, False, False, False, False, False, True, False],
            "sleep_labeled": [True, False, False, False, False, False, True, False],
        }
    )

    bridged = _sleep_context_mask(windows, bridge_seconds=5)
    unbridged = _sleep_context_mask(windows, bridge_seconds=4)

    assert bridged[:7].all()
    assert not unbridged[3:5].any()
    assert unbridged[1] and unbridged[5]
    assert unbridged[7]


def test_reference_sleep_precedes_candidates_and_accounting_is_preserved() -> None:
    config = _config(
        window_seconds=1,
        step_seconds=1,
        min_consecutive_windows=1,
        vector_magnitude_sd_threshold_mg=13.0,
        short_wear_duration_lt_minutes=30.0,
    ).model_copy(update={"processing": BASE_CONFIG.processing.model_copy(update={"epoch_seconds": 1})})
    participant = _participant(3, labels=["sleep"] * 300)
    epochs = build_epochs(participant, config)

    result = detect_nonwear(participant, epochs, config)

    assert result.windows["candidate"].all()
    assert result.windows["status"].eq("reference_labeled_overlap").all()
    assert result.epochs["status"].eq("reference_labeled").all()
    assert summarize_time_accounting(result.epochs)["reference_labeled_seconds"] == 3.0


def test_unlabeled_candidates_map_to_nonwear_and_sleep_ambiguous() -> None:
    config = _config(
        window_seconds=1,
        step_seconds=1,
        min_consecutive_windows=1,
        vector_magnitude_sd_threshold_mg=13.0,
    ).model_copy(update={"processing": BASE_CONFIG.processing.model_copy(update={"epoch_seconds": 1})})
    participant = _participant(
        3,
        labels=["sleep"] * 100 + [None] * 200,
    )
    epochs = build_epochs(participant, config)

    result = detect_nonwear(participant, epochs, config)

    assert result.epochs["status"].tolist() == [
        "reference_labeled",
        "nonwear_or_sleep_ambiguous",
        "nonwear_candidate",
    ]


def test_sensitivity_grid_is_explicitly_not_accuracy() -> None:
    participant = _participant(3)

    report = nonwear_sensitivity_grid(participant, BASE_CONFIG, "P001")

    assert len(report) == 9
    assert set(report["sd_threshold_mg"]) == {10.0, 13.0, 16.0}
    assert set(report["min_consecutive_minutes"]) == {15.0, 30.0, 45.0}
    assert report["interpretation"].eq("sensitivity_not_accuracy").all()