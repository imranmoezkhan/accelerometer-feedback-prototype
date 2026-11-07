"""Source-separated metrics for participant-local calendar and rolling windows."""

from __future__ import annotations

from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from accelerometer_pipeline.features.epoch_features import summarize_time_accounting
from accelerometer_pipeline.estimators.registry import ACTIVITY_CLASSES

WindowMode = Literal["calendar_day", "trailing_24_hours"]
REFERENCE_COUNT_COLUMNS = {
    "sleep": "reference_sleep_sample_count",
    "sedentary": "reference_sedentary_sample_count",
    "light": "reference_light_sample_count",
    "moderate_vigorous": "reference_moderate_vigorous_sample_count",
}
AVAILABILITY_KEYS = (
    "recorded",
    "sensor_valid",
    "reference_labeled",
    "valid_unlabeled",
    "estimated_unlabeled",
    "invalid_or_gap",
    "nonwear_candidate",
    "nonwear_or_sleep_ambiguous",
)


def _local_timestamp(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)
    return timestamp


def _window_bounds(
    window_mode: WindowMode,
    selected_date: str | date | pd.Timestamp | None,
    window_end: str | pd.Timestamp | None,
) -> tuple[pd.Timestamp, pd.Timestamp, str | None]:
    if window_mode == "calendar_day":
        if selected_date is None:
            raise ValueError("selected_date is required for a calendar_day window")
        local_date = pd.Timestamp(selected_date).date()
        start = pd.Timestamp(local_date)
        return start, start + pd.Timedelta(days=1), local_date.isoformat()
    if window_mode == "trailing_24_hours":
        if window_end is None:
            raise ValueError("window_end is required for a trailing_24_hours window")
        end = _local_timestamp(window_end)
        return end - pd.Timedelta(hours=24), end, None
    raise ValueError(f"unsupported window mode: {window_mode}")


def _minute_map() -> dict[str, float]:
    return {activity_class: 0.0 for activity_class in ACTIVITY_CLASSES}


def _as_float(value: object) -> float:
    if value is None or pd.isna(value):
        return 0.0
    return float(value)


def _intersection_seconds(
    epoch_start: pd.Timestamp,
    epoch_end: pd.Timestamp,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> float:
    overlap_start = max(epoch_start, window_start)
    overlap_end = min(epoch_end, window_end)
    return max(0.0, (overlap_end - overlap_start).total_seconds())


def _source_minutes(reference: dict[str, float], estimate: dict[str, float]) -> dict[str, dict[str, float]]:
    combined = {
        activity_class: reference[activity_class] + estimate[activity_class]
        for activity_class in ACTIVITY_CLASSES
    }
    return {
        "reference_labeled": reference,
        "estimated_unlabeled": estimate,
        "combined_daily_estimate": combined,
    }


def met_minute_summary(activity_minutes: dict[str, float]) -> dict[str, object]:
    """Return category minutes and category-implied MET-minute bounds only."""
    sedentary = float(activity_minutes.get("sedentary", 0.0))
    light = float(activity_minutes.get("light", 0.0))
    mvpa = float(activity_minutes.get("moderate_vigorous", 0.0))
    categories = {
        "sedentary": {
            "minutes": sedentary,
            "met_minutes_lower": 0.0,
            "met_minutes_upper_exclusive": 1.5 * sedentary,
        },
        "light": {
            "minutes": light,
            "met_minutes_lower": 1.5 * light,
            "met_minutes_upper_exclusive": 3.0 * light,
        },
        "moderate_vigorous": {
            "minutes": mvpa,
            "met_minutes_lower": 3.0 * mvpa,
            "met_minutes_upper_exclusive": None,
        },
    }
    upper = None if mvpa > 0 else 1.5 * sedentary + 3.0 * light
    return {
        "categories": categories,
        "total_met_minutes_lower": 1.5 * light + 3.0 * mvpa,
        "total_met_minutes_upper_exclusive": upper,
        "upper_bound_is_finite": mvpa == 0,
    }


def _episode_rows(
    epochs: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    window_mode: WindowMode,
    wake_date: str | None,
) -> list[dict[str, object]]:
    episodes: list[dict[str, object]] = []
    if epochs.empty:
        return episodes
    ordered = epochs.sort_values("epoch_start").reset_index(drop=True)
    starts = [_local_timestamp(value) for value in ordered["epoch_start"]]
    ends = [_local_timestamp(value) for value in ordered["epoch_end"]]
    durations = ordered["duration_seconds"].to_numpy(dtype=np.float64)

    sources: list[tuple[str, np.ndarray]] = [
        (
            "reference_labeled",
            ordered["status"].eq("reference_labeled").to_numpy()
            & (ordered[REFERENCE_COUNT_COLUMNS["sleep"]].to_numpy(dtype=np.float64) > 0),
        ),
        (
            "estimated_unlabeled",
            ordered["status"].eq("estimated_unlabeled").to_numpy()
            & ordered["estimated_state"].eq("sleep").to_numpy(),
        ),
    ]
    for source, mask in sources:
        run_start: int | None = None
        for index in range(len(ordered) + 1):
            is_sleep = index < len(ordered) and bool(mask[index])
            contiguous = (
                run_start is not None
                and index < len(ordered)
                and index > 0
                and ends[index - 1] == starts[index]
            )
            if run_start is not None and (not is_sleep or not contiguous):
                run_end = index
                full_start = starts[run_start]
                full_end = ends[run_end - 1]
                if window_mode == "calendar_day":
                    include = full_end.date().isoformat() == wake_date
                    clipped_start, clipped_end = full_start, full_end
                else:
                    include = full_end > window_start and full_start < window_end
                    clipped_start = max(full_start, window_start)
                    clipped_end = min(full_end, window_end)
                if include:
                    overlap_seconds = sum(
                        _intersection_seconds(starts[pos], ends[pos], window_start, window_end)
                        for pos in range(run_start, run_end)
                    )
                    episodes.append(
                        {
                            "source": source,
                            "start_local": clipped_start.isoformat(),
                            "end_local": clipped_end.isoformat(),
                            "wake_date": full_end.date().isoformat(),
                            "duration_minutes": float(durations[run_start:run_end].sum() / 60.0),
                            "window_overlap_minutes": overlap_seconds / 60.0,
                            "attributed_to_wake_date": window_mode == "calendar_day",
                        }
                    )
                run_start = None
            if is_sleep and run_start is None:
                run_start = index
    return episodes


def _sedentary_bouts(
    selected: pd.DataFrame,
    overlap_seconds: np.ndarray,
    overlap_starts: list[pd.Timestamp],
    overlap_ends: list[pd.Timestamp],
) -> list[dict[str, object]]:
    bouts: list[dict[str, object]] = []
    ordered = selected.reset_index(drop=True)
    start_values = overlap_starts
    end_values = overlap_ends
    sources: list[tuple[str, np.ndarray]] = [
        (
            "reference_labeled",
            ordered["status"].eq("reference_labeled").to_numpy()
            & (ordered[REFERENCE_COUNT_COLUMNS["sedentary"]].to_numpy(dtype=np.float64) > 0),
        ),
        (
            "estimated_unlabeled",
            ordered["status"].eq("estimated_unlabeled").to_numpy()
            & ordered["estimated_state"].eq("sedentary").to_numpy(),
        ),
    ]
    for source, mask in sources:
        run_start: int | None = None
        for index in range(len(ordered) + 1):
            active = index < len(ordered) and bool(mask[index])
            contiguous = (
                run_start is not None
                and index < len(ordered)
                and index > 0
                and end_values[index - 1] == start_values[index]
            )
            if run_start is not None and (not active or not contiguous):
                run_end = index
                bouts.append(
                    {
                        "source": source,
                        "start_local": start_values[run_start].isoformat(),
                        "end_local": end_values[run_end - 1].isoformat(),
                        "duration_minutes": float(
                            overlap_seconds[run_start:run_end].sum() / 60.0
                        ),
                    }
                )
                run_start = None
            if active and run_start is None:
                run_start = index
    return bouts


def aggregate_activity_window(
    epochs: pd.DataFrame,
    participant_id: str,
    window_mode: WindowMode,
    *,
    run_id: str,
    config_sha256: str,
    estimator_metadata: dict[str, object],
    selected_date: str | date | pd.Timestamp | None = None,
    window_end: str | pd.Timestamp | None = None,
) -> dict[str, object]:
    """Aggregate a participant epoch table into one local-time window document."""
    required = {
        "epoch_start",
        "epoch_end",
        "duration_seconds",
        "status",
        "reference_label",
        "label_quality",
        "reference_sample_count",
        "estimated_state",
        *REFERENCE_COUNT_COLUMNS.values(),
    }
    missing_columns = required.difference(epochs.columns)
    if missing_columns:
        raise ValueError("epoch data missing metric fields: " + ", ".join(sorted(missing_columns)))
    if not participant_id or not run_id:
        raise ValueError("participant_id and run_id must be non-empty")

    window_start, window_end_local, wake_date = _window_bounds(
        window_mode, selected_date, window_end
    )
    ordered = epochs.copy().sort_values("epoch_start").reset_index(drop=True)
    starts = [_local_timestamp(value) for value in ordered["epoch_start"]]
    ends = [_local_timestamp(value) for value in ordered["epoch_end"]]
    durations = ordered["duration_seconds"].to_numpy(dtype=np.float64)
    if any(end <= start for start, end in zip(starts, ends)):
        raise ValueError("epoch_end must be after epoch_start")
    if any(ends[index] > starts[index + 1] for index in range(len(ordered) - 1)):
        raise ValueError("epoch intervals must not overlap")

    overlaps = np.asarray(
        [
            _intersection_seconds(start, end, window_start, window_end_local)
            for start, end in zip(starts, ends)
        ],
        dtype=np.float64,
    )
    selected_mask = overlaps > 0
    selected = ordered.loc[selected_mask].copy().reset_index(drop=True)
    selected_overlap = overlaps[selected_mask]
    selected_indices = np.flatnonzero(selected_mask)
    selected_starts = [max(starts[index], window_start) for index in selected_indices]
    selected_ends = [min(ends[index], window_end_local) for index in selected_indices]
    selected_durations = durations[selected_mask]
    if selected.empty:
        status_accounting = summarize_time_accounting(
            pd.DataFrame(columns=["duration_seconds", "status"])
        )
        partial_window = False
    else:
        accounting_epochs = selected[["status"]].copy()
        accounting_epochs["duration_seconds"] = selected_overlap
        status_accounting = summarize_time_accounting(accounting_epochs)
        partial_window = bool(np.any(selected_overlap < selected_durations - 1e-8))

    reference_minutes = _minute_map()
    estimated_minutes = _minute_map()
    estimated_mask = selected["status"].eq("estimated_unlabeled").to_numpy(dtype=bool)
    if estimated_mask.any() and selected.loc[estimated_mask, "estimated_state"].isna().any():
        raise ValueError("estimated_unlabeled epochs must have estimated_state before metric export")
    for selected_index, (_, epoch) in enumerate(selected.iterrows()):
        duration_minutes = float(selected_overlap[selected_index] / 60.0)
        status = epoch["status"]
        if status == "reference_labeled":
            reference_count = _as_float(epoch["reference_sample_count"])
            if reference_count > 0:
                for activity_class, count_column in REFERENCE_COUNT_COLUMNS.items():
                    count = _as_float(epoch[count_column])
                    reference_minutes[activity_class] += duration_minutes * count / reference_count
        elif status == "estimated_unlabeled":
            activity_class = str(epoch["estimated_state"])
            if activity_class not in estimated_minutes:
                raise ValueError(f"unknown estimated state: {activity_class}")
            estimated_minutes[activity_class] += duration_minutes

    source_minutes = _source_minutes(reference_minutes, estimated_minutes)
    met_sources = {
        source: met_minute_summary(values)
        for source, values in source_minutes.items()
    }
    availability_minutes = {
        key: float(status_accounting["recorded_seconds" if key == "recorded" else f"{key}_seconds"] / 60.0)
        for key in AVAILABILITY_KEYS
    }
    if not np.isclose(
        availability_minutes["recorded"],
        sum(availability_minutes[key] for key in ("sensor_valid", "invalid_or_gap")),
        atol=1e-8,
    ):
        raise ValueError("window status accounting failed recorded-time identity")
    if not np.isclose(
        availability_minutes["sensor_valid"],
        availability_minutes["reference_labeled"] + availability_minutes["valid_unlabeled"],
        atol=1e-8,
    ):
        raise ValueError("window status accounting failed sensor-valid identity")
    if not np.isclose(
        availability_minutes["valid_unlabeled"],
        availability_minutes["estimated_unlabeled"]
        + availability_minutes["nonwear_candidate"]
        + availability_minutes["nonwear_or_sleep_ambiguous"],
        atol=1e-8,
    ):
        raise ValueError("window status accounting failed unlabeled-time identity")

    epoch_summaries = []
    for index, (_, epoch) in enumerate(selected.iterrows()):
        estimated_state = epoch["estimated_state"]
        reference_label = epoch["reference_label"]
        epoch_summaries.append(
            {
                "epoch_start_local": selected_starts[index].isoformat(),
                "epoch_end_local": selected_ends[index].isoformat(),
                "duration_minutes": float(selected_overlap[index] / 60.0),
                "status": str(epoch["status"]),
                "reference_label": None if pd.isna(reference_label) else str(reference_label).replace("-", "_"),
                "estimated_state": None if pd.isna(estimated_state) else str(estimated_state),
                "label_quality": None if pd.isna(epoch["label_quality"]) else str(epoch["label_quality"]),
                "partial_window": bool(selected_overlap[index] < selected_durations[index] - 1e-8),
            }
        )

    all_starts = starts
    all_ends = ends
    recording_start = min(all_starts).isoformat() if all_starts else None
    recording_end = max(all_ends).isoformat() if all_ends else None
    sleep_episodes = _episode_rows(ordered, window_start, window_end_local, window_mode, wake_date)
    sedentary_bouts = _sedentary_bouts(
        selected, selected_overlap, selected_starts, selected_ends
    )

    return {
        "schema_version": "1.0.0",
        "metadata": {
            "run_id": run_id,
            "config_sha256": config_sha256,
            "model": estimator_metadata,
        },
        "participant_id": participant_id,
        "recording": {
            "start_local": recording_start,
            "end_local": recording_end,
        },
        "window": {
            "mode": window_mode,
            "start_local": window_start.isoformat(),
            "end_local": window_end_local.isoformat(),
            "selected_date": wake_date,
            "partial_window": partial_window,
        },
        "epoch_summaries": epoch_summaries,
        "reference_labeled_minutes": source_minutes["reference_labeled"],
        "estimated_unlabeled_minutes": source_minutes["estimated_unlabeled"],
        "combined_daily_estimate_minutes": source_minutes["combined_daily_estimate"],
        "data_availability_minutes": availability_minutes,
        "met_minute_summaries": met_sources,
        "sleep_episodes": sleep_episodes,
        "sedentary_bouts": sedentary_bouts,
        "status_accounting_valid": True,
    }