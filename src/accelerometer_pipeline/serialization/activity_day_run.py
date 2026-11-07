"""Sequential deployment preparation and participant-window JSON export."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from accelerometer_pipeline.config import PipelineConfig
from accelerometer_pipeline.estimators import (
    create_estimator,
    fit_eligible_epochs,
    predict_estimable_unlabeled,
)
from accelerometer_pipeline.features import build_epochs
from accelerometer_pipeline.io.participant import load_participant
from accelerometer_pipeline.metrics.daily_metrics import aggregate_activity_window
from accelerometer_pipeline.nonwear import detect_nonwear
from accelerometer_pipeline.serialization.json_export import export_activity_day

ProgressCallback = Callable[[str], None]
EXPECTED_PARTICIPANTS = tuple(f"P{number:03d}" for number in range(1, 11))


def export_participant_windows(
    epochs: pd.DataFrame,
    participant_id: str,
    output_dir: str | Path,
    *,
    run_id: str,
    config_sha256: str,
    estimator_metadata: dict[str, object],
) -> list[Path]:
    """Write one JSON document per recording date and one trailing-24h window."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if epochs.empty:
        raise ValueError(f"cannot export empty epoch table for {participant_id}")
    ordered = epochs.sort_values("epoch_start").reset_index(drop=True)
    starts = pd.to_datetime(ordered["epoch_start"])
    ends = pd.to_datetime(ordered["epoch_end"])
    first_date = starts.iloc[0].date()
    last_instant = ends.iloc[-1] - pd.Timedelta(nanoseconds=1)
    last_date = last_instant.date()
    documents: list[Path] = []

    for selected_date in pd.date_range(first_date, last_date, freq="D"):
        day = selected_date.date()
        document = aggregate_activity_window(
            ordered,
            participant_id,
            "calendar_day",
            run_id=run_id,
            config_sha256=config_sha256,
            estimator_metadata=estimator_metadata,
            selected_date=day,
        )
        file_path = destination / f"{participant_id}_calendar_day_{day.isoformat()}.json"
        documents.append(export_activity_day(document, file_path))

    trailing_end = ends.iloc[-1]
    document = aggregate_activity_window(
        ordered,
        participant_id,
        "trailing_24_hours",
        run_id=run_id,
        config_sha256=config_sha256,
        estimator_metadata=estimator_metadata,
        window_end=trailing_end,
    )
    trailing_stamp = trailing_end.strftime("%Y%m%dT%H%M%S")
    file_path = destination / f"{participant_id}_trailing_24_hours_{trailing_stamp}.json"
    documents.append(export_activity_day(document, file_path))
    return documents


def run_activity_day_export(
    input_dir: str | Path,
    output_dir: str | Path,
    config: PipelineConfig,
    *,
    run_id: str,
    config_sha256: str,
    progress: ProgressCallback | None = None,
) -> dict[str, object]:
    """Prepare all participant epochs sequentially, fit once, and export JSON windows."""
    data_dir = Path(input_dir)
    output_path = Path(output_dir)
    participant_epochs: dict[str, pd.DataFrame] = {}
    for index, participant_id in enumerate(EXPECTED_PARTICIPANTS, start=1):
        participant_path = data_dir / f"{participant_id}.parquet"
        if not participant_path.is_file():
            raise FileNotFoundError(f"missing expected participant file: {participant_path}")
        if progress is not None:
            progress(f"Preparing participant {index}/10: loading {participant_id}")
        participant = load_participant(participant_path, categorize_labels=False)
        epochs = build_epochs(participant, config)
        detection = detect_nonwear(participant, epochs, config)
        participant_epochs[participant_id] = detection.epochs
        if progress is not None:
            progress(
                f"Prepared {participant_id}: {len(detection.epochs):,} epochs; "
                f"{int(detection.windows['candidate'].sum()):,} candidate detector windows"
            )
        del detection, epochs, participant

    if progress is not None:
        progress("Fitting configured estimator on eligible labeled epochs from all participants")
    estimator = create_estimator(
        config,
        progress_callback=(
            (lambda message: progress(f"Deployment fit: {message}"))
            if progress is not None
            else None
        ),
    )
    all_epochs = pd.concat(
        [
            frame.assign(participant_id=participant_id)
            for participant_id, frame in participant_epochs.items()
        ],
        ignore_index=True,
    )
    fit_eligible_epochs(estimator, all_epochs)
    estimator_metadata = estimator.metadata
    estimator_training_metadata = getattr(
        estimator, "training_metadata", estimator_metadata
    )
    output_path.mkdir(parents=True, exist_ok=True)
    exported_paths: list[Path] = []

    for index, (participant_id, epochs) in enumerate(participant_epochs.items(), start=1):
        if progress is not None:
            progress(f"Predicting eligible unlabeled epochs for {index}/10: {participant_id}")
        predicted = predict_estimable_unlabeled(estimator, epochs)
        participant_dir = output_path / "participants" / participant_id
        files = export_participant_windows(
            predicted,
            participant_id,
            participant_dir,
            run_id=run_id,
            config_sha256=config_sha256,
            estimator_metadata=estimator_metadata,
        )
        exported_paths.extend(files)
        if progress is not None:
            progress(f"Exported {len(files)} validated windows for {participant_id}")

    return {
        "participants": len(participant_epochs),
        "documents": len(exported_paths),
        "paths": [str(path) for path in exported_paths],
        "estimator": estimator_metadata,
        "estimator_training": estimator_training_metadata,
    }