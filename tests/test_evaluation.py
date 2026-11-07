from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from accelerometer_pipeline.config import load_pipeline_config
from accelerometer_pipeline.cli import _create_progress_logger
from accelerometer_pipeline.estimators import FEATURE_COLUMNS
from accelerometer_pipeline.evaluation import evaluate_lopo, met_category, validate_met_bounds

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_pipeline_config(PROJECT_ROOT / "configs" / "pipeline.yaml")
CLASS_INDEX = {
    label: index
    for index, label in enumerate(("sleep", "sedentary", "light", "moderate_vigorous"))
}


def _participant_epochs(participant_id: str, participant_index: int) -> pd.DataFrame:
    labels: list[str | None] = []
    for label in CLASS_INDEX:
        labels.extend([label] * 8)
    labels[32:34] = [None, None]
    timestamps = pd.date_range("2024-01-01 12:00:00", periods=len(labels), freq="10s")
    frame = pd.DataFrame(
        {
            column: np.asarray(
                [float(CLASS_INDEX.get(label, 0)) + participant_index * 0.01 for label in labels],
                dtype=np.float64,
            )
            for column in FEATURE_COLUMNS
        }
    )
    frame["participant_id"] = participant_id
    frame["epoch_index"] = np.arange(len(labels))
    frame["epoch_start"] = timestamps
    frame["epoch_end"] = timestamps + pd.Timedelta(seconds=10)
    frame["duration_seconds"] = 10.0
    frame["reference_label"] = labels
    frame["reference_sample_count"] = [0 if label is None else 1000 for label in labels]
    frame["label_quality"] = [None if label is None else "pure" for label in labels]
    frame["status"] = [
        "estimated_unlabeled" if label is None else "reference_labeled" for label in labels
    ]
    return frame


def test_outer_lopo_keeps_each_participant_out_of_training() -> None:
    participants = {
        f"P00{index + 1}": _participant_epochs(f"P00{index + 1}", index)
        for index in range(4)
    }
    progress_messages: list[str] = []

    reports = evaluate_lopo(participants, CONFIG, progress=progress_messages.append)

    assert len(reports["fold_metrics"]) == 4 * 3
    assert set(reports["fold_metrics"]["model"]) == {"majority", "enmo_signal", "random_forest"}
    assert reports["simulated_gap_block_errors"]["block_id"].nunique() == 4
    assert not reports["simulated_gap_error_summary"].empty
    assert reports["fixed_model_set"]["tuning"].eq("none").all()
    for _, row in reports["fold_metrics"].iterrows():
        training = set(row["training_participants"].split(";"))
        assert row["participant_id"] not in training
        assert row["gap_validation_model"] == "random_forest"
    assert any("LOPO fold 1/4" in message for message in progress_messages)
    assert any("fitting random_forest" in message for message in progress_messages)


def test_met_bounds_are_arithmetically_consistent() -> None:
    report = validate_met_bounds()

    assert report["status"] == "valid"
    assert met_category(1.5) == "light"
    assert met_category(3.0) == "moderate_vigorous"
    with pytest.raises(ValueError, match="finite and non-negative"):
        met_category(float("nan"))


def test_progress_logger_appends_flushed_timestamped_lines(tmp_path: Path) -> None:
    progress_path = tmp_path / "reports" / "validation_progress.log"
    progress_path.parent.mkdir(parents=True)
    progress_path.write_text("stale run\n", encoding="utf-8")

    log_progress = _create_progress_logger(progress_path)
    log_progress("LOPO fold 1/10: fitting random_forest")

    contents = progress_path.read_text(encoding="utf-8")
    assert "stale run" not in contents
    assert "Validation run started" in contents
    assert "LOPO fold 1/10: fitting random_forest" in contents