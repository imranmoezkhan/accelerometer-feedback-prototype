from pathlib import Path
from types import SimpleNamespace

import json
import pandas as pd

from accelerometer_pipeline.config import load_pipeline_config
from accelerometer_pipeline.serialization import run_activity_day_export, validate_activity_day
from accelerometer_pipeline.serialization import activity_day_run as export_module

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _epochs() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "epoch_start": pd.Timestamp("2024-01-01 23:59:40"),
                "epoch_end": pd.Timestamp("2024-01-01 23:59:50"),
                "duration_seconds": 10.0,
                "status": "reference_labeled",
                "reference_label": "sleep",
                "label_quality": "pure",
                "reference_sample_count": 1000,
                "reference_sleep_sample_count": 1000,
                "reference_sedentary_sample_count": 0,
                "reference_light_sample_count": 0,
                "reference_moderate_vigorous_sample_count": 0,
                "estimated_state": None,
            },
            {
                "epoch_start": pd.Timestamp("2024-01-01 23:59:50"),
                "epoch_end": pd.Timestamp("2024-01-02 00:00:00"),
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
                "epoch_start": pd.Timestamp("2024-01-02 00:00:00"),
                "epoch_end": pd.Timestamp("2024-01-02 00:00:10"),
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
        ]
    )


def test_sequential_export_runner_writes_valid_windows(
    tmp_path: Path,
    monkeypatch,
) -> None:
    data_dir = tmp_path / "Data"
    data_dir.mkdir()
    (data_dir / "P001.parquet").touch()
    monkeypatch.setattr(export_module, "EXPECTED_PARTICIPANTS", ("P001",))
    monkeypatch.setattr(export_module, "load_participant", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(export_module, "build_epochs", lambda participant, config: _epochs())
    monkeypatch.setattr(
        export_module,
        "detect_nonwear",
        lambda participant, epochs, config: SimpleNamespace(
            epochs=epochs,
            windows=pd.DataFrame({"candidate": [False]}),
        ),
    )

    class FakeEstimator:
        metadata = {
            "backend": "mlp",
            "model": "MLPClassifier",
            "model_version": "1.9.1",
            "features": ["enmo_mean_mg"],
            "random_seed": 2026,
            "class_weight": "balanced",
            "label_purity_rule": "unique_majority_at_or_above_0.50",
        }
        training_metadata = {
            **metadata,
            "hidden_layer_sizes": [50],
            "epochs_completed": 12,
            "best_epoch": 10,
            "best_validation_accuracy": 0.75,
            "best_epoch_training_loss": 0.18,
            "last_training_loss": 0.2,
            "training_loss_curve": [0.8, 0.2],
        }

    monkeypatch.setattr(export_module, "create_estimator", lambda config, progress_callback=None: FakeEstimator())
    monkeypatch.setattr(export_module, "fit_eligible_epochs", lambda estimator, epochs: estimator)
    monkeypatch.setattr(export_module, "predict_estimable_unlabeled", lambda estimator, epochs: epochs.copy())

    config = load_pipeline_config(PROJECT_ROOT / "configs" / "pipeline.yaml")
    progress_messages: list[str] = []
    output_dir = tmp_path / "activity_days"
    result = run_activity_day_export(
        data_dir,
        output_dir,
        config,
        run_id="synthetic-export-run",
        config_sha256="a" * 64,
        progress=progress_messages.append,
    )

    files = sorted((output_dir / "participants" / "P001").glob("*.json"))
    assert result["participants"] == 1
    assert result["documents"] == 3
    assert result["estimator"]["backend"] == "mlp"
    assert result["estimator_training"]["hidden_layer_sizes"] == [50]
    assert len(files) == 3
    assert any("Prepared P001" in message for message in progress_messages)
    assert any("Exported 3 validated windows" in message for message in progress_messages)
    for path in files:
        validate_activity_day(json.loads(path.read_text(encoding="utf-8")))