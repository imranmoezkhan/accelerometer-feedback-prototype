import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from accelerometer_pipeline.config import load_pipeline_config
from accelerometer_pipeline.cli import _create_progress_logger
from accelerometer_pipeline.estimators import FEATURE_COLUMNS
from accelerometer_pipeline.evaluation import evaluate_lopo, met_category, validate_met_bounds
from accelerometer_pipeline.evaluation.validation import _classification_metrics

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
    tuning = reports["fixed_model_set"].set_index("model")["tuning"]
    assert tuning["majority"] == "none"
    assert tuning["enmo_signal"] == "none"
    assert tuning["random_forest"] == "fixed_config_no_inner_folds"
    for _, row in reports["fold_metrics"].iterrows():
        training = set(row["training_participants"].split(";"))
        assert row["participant_id"] not in training
        if row["model"] == "random_forest":
            assert row["gap_validation_model"] == "random_forest"
        else:
            assert pd.isna(row["gap_validation_model"])
    assert any("LOPO fold 1/4" in message for message in progress_messages)
    assert any("fitting random_forest" in message for message in progress_messages)


def test_lopo_runs_configured_classifiers_on_same_folds_and_gap_blocks() -> None:
    participants = {
        f"P00{index + 1}": _participant_epochs(f"P00{index + 1}", index)
        for index in range(4)
    }
    estimator = CONFIG.estimator.model_copy(
        update={"mlp_max_iter": 6, "mlp_n_iter_no_change": 2}
    )
    evaluation = CONFIG.evaluation.model_copy(
        update={"classifier_backends": ["random_forest", "mlp"]}
    )
    config = CONFIG.model_copy(update={"estimator": estimator, "evaluation": evaluation})

    reports = evaluate_lopo(participants, config)

    assert len(reports["fold_metrics"]) == 4 * 4
    assert set(reports["fold_metrics"]["model"]) == {
        "majority",
        "enmo_signal",
        "random_forest",
        "mlp",
    }
    assert reports["fold_metrics"].groupby("participant_id")["model"].nunique().eq(4).all()
    assert reports["fold_metrics"].groupby("participant_id")["training_participants"].nunique().eq(1).all()
    assert {"accuracy", "balanced_accuracy", "macro_f1"}.issubset(
        reports["fold_metrics"].columns
    )
    assert {"specificity", "recall_sensitivity"}.issubset(
        reports["class_metrics"].columns
    )
    assert set(reports["pooled_class_metrics"]["model"]) == {
        "majority",
        "enmo_signal",
        "random_forest",
        "mlp",
    }
    assert len(reports["pooled_confusion_matrices"]) == 4 * 4 * 4
    mlp_metadata = json.loads(
        reports["fold_metrics"].loc[
            reports["fold_metrics"]["model"].eq("mlp"), "estimator_metadata"
        ].iloc[0]
    )
    assert mlp_metadata["backend"] == "mlp"
    assert mlp_metadata["hidden_layer_sizes"] == [50]
    assert mlp_metadata["epochs_completed"] <= estimator.mlp_max_iter
    assert mlp_metadata["training_loss_curve"]
    assert set(reports["simulated_gap_block_errors"]["model"]) == {
        "random_forest",
        "mlp",
    }
    block_ids = reports["simulated_gap_block_errors"].groupby("model")["block_id"].unique()
    assert block_ids["random_forest"].tolist() == block_ids["mlp"].tolist()
    assert set(reports["simulated_gap_selection"]["models_scored"]) == {
        "random_forest;mlp"
    }


def test_mlp_only_validation_does_not_run_random_forest() -> None:
    participants = {
        f"P00{index + 1}": _participant_epochs(f"P00{index + 1}", index)
        for index in range(4)
    }
    estimator = CONFIG.estimator.model_copy(
        update={"mlp_max_iter": 6, "mlp_n_iter_no_change": 2}
    )
    evaluation = CONFIG.evaluation.model_copy(update={"classifier_backends": ["mlp"]})
    config = CONFIG.model_copy(update={"estimator": estimator, "evaluation": evaluation})

    reports = evaluate_lopo(participants, config)

    assert set(reports["fold_metrics"]["model"]) == {"majority", "enmo_signal", "mlp"}
    assert set(reports["simulated_gap_block_errors"]["model"]) == {"mlp"}
    assert reports["fixed_model_set"].set_index("model").loc["mlp", "tuning"] == (
        "stratified_inner_validation_early_stopping"
    )


def test_lopo_runs_only_the_configured_learned_classifier() -> None:
    participants = {
        f"P00{index + 1}": _participant_epochs(f"P00{index + 1}", index)
        for index in range(4)
    }
    estimator = CONFIG.estimator.model_copy(
        update={"mlp_max_iter": 6, "mlp_n_iter_no_change": 2}
    )
    evaluation = CONFIG.evaluation.model_copy(update={"classifier_backends": ["mlp"]})
    config = CONFIG.model_copy(update={"estimator": estimator, "evaluation": evaluation})

    reports = evaluate_lopo(participants, config)

    assert set(reports["fold_metrics"]["model"]) == {"majority", "enmo_signal", "mlp"}
    assert set(reports["simulated_gap_block_errors"]["model"]) == {"mlp"}
    assert set(reports["simulated_gap_selection"]["models_scored"]) == {"mlp"}


def test_met_bounds_are_arithmetically_consistent() -> None:
    report = validate_met_bounds()

    assert report["status"] == "valid"
    assert met_category(1.5) == "light"
    assert met_category(3.0) == "moderate_vigorous"
    with pytest.raises(ValueError, match="finite and non-negative"):
        met_category(float("nan"))


def test_classification_metrics_include_accuracy_specificity_and_undefined_values() -> None:
    metrics = _classification_metrics(
        ["sleep", "sleep", "sedentary", "sedentary"],
        ["sleep", "sedentary", "sedentary", "sedentary"],
    )
    classes = {row["activity_class"]: row for row in metrics["class_metrics"]}

    assert metrics["accuracy"] == 0.75
    assert classes["sleep"]["recall_sensitivity"] == 0.5
    assert classes["sleep"]["specificity"] == 1.0
    assert classes["sedentary"]["recall_sensitivity"] == 1.0
    assert classes["sedentary"]["specificity"] == 0.5
    assert classes["light"]["recall_sensitivity"] is None
    assert classes["light"]["precision"] is None
    assert classes["light"]["f1"] is None
    assert metrics["all_classes_supported"] is False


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