"""SD of vector magnitude non-wear candidate detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from accelerometer_pipeline.config import PipelineConfig
from accelerometer_pipeline.features.epoch_features import summarize_time_accounting
from accelerometer_pipeline.io.participant import load_participant


@dataclass(frozen=True)
class NonwearDetection:
    """Window diagnostics and epoch statuses from one detector run."""

    windows: pd.DataFrame
    epochs: pd.DataFrame


def _run_bounds(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0:
        return []
    starts = mask & np.r_[True, ~mask[:-1]]
    ends = mask & np.r_[~mask[1:], True]
    return list(zip(np.flatnonzero(starts), np.flatnonzero(ends) + 1))


def measure_sd_vm_windows(participant: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    """Calculate raw VM standard deviation for complete, cadence-valid windows."""
    required = {"timestamp", "x", "y", "z", "ground_truth_label"}
    missing_columns = required.difference(participant.columns)
    if missing_columns:
        raise ValueError("missing required columns: " + ", ".join(sorted(missing_columns)))
    if participant.empty:
        return pd.DataFrame(
            columns=[
                "window_start",
                "window_end",
                "vm_sd_mg",
                "window_valid",
                "reference_labeled",
                "sleep_labeled",
            ]
        )

    timestamps = pd.to_datetime(participant["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("timestamp contains null or invalid values")
    if timestamps.dt.tz is not None:
        timestamps = timestamps.dt.tz_localize(None)
    timestamp_ns = timestamps.to_numpy(dtype="datetime64[ns]").view(np.int64)
    if np.any(np.diff(timestamp_ns) < 0):
        raise ValueError("timestamps must be sorted; use load_participant's default ordering")

    sample_rate_hz = config.data.expected_sampling_hz
    nominal_period_ns = int(round(1_000_000_000 / sample_rate_hz))
    window_seconds = config.nonwear.window_seconds
    step_seconds = config.nonwear.step_seconds
    window_period_ns = window_seconds * 1_000_000_000
    step_period_ns = step_seconds * 1_000_000_000
    expected_samples = window_seconds * sample_rate_hz
    gap_threshold_ns = int(nominal_period_ns * config.quality.timestamp_gap_factor)

    recording_start_ns = int(timestamp_ns[0])
    timeline_end_ns = int(timestamp_ns[-1]) + nominal_period_ns
    if timeline_end_ns - recording_start_ns < window_period_ns:
        return pd.DataFrame(
            columns=[
                "window_start",
                "window_end",
                "vm_sd_mg",
                "window_valid",
                "reference_labeled",
                "sleep_labeled",
            ]
        )
    window_count = (timeline_end_ns - recording_start_ns - window_period_ns) // step_period_ns + 1
    starts_ns = recording_start_ns + np.arange(window_count, dtype=np.int64) * step_period_ns
    ends_ns = starts_ns + window_period_ns
    start_positions = np.searchsorted(timestamp_ns, starts_ns, side="left")
    end_positions = np.searchsorted(timestamp_ns, ends_ns, side="left")

    axes = [
        pd.to_numeric(participant[axis], errors="coerce").to_numpy(dtype=np.float64)
        for axis in ("x", "y", "z")
    ]
    finite_samples = np.isfinite(axes[0]) & np.isfinite(axes[1]) & np.isfinite(axes[2])
    vector_magnitude = np.sqrt(axes[0] ** 2 + axes[1] ** 2 + axes[2] ** 2)
    labels = participant["ground_truth_label"]
    reference_samples = labels.notna().to_numpy()
    sleep_samples = labels.eq("sleep").to_numpy()

    vm_sd_mg = np.full(window_count, np.nan, dtype=np.float64)
    window_valid = np.zeros(window_count, dtype=bool)
    reference_labeled = np.zeros(window_count, dtype=bool)
    sleep_labeled = np.zeros(window_count, dtype=bool)
    timestamp_gap = np.zeros(window_count, dtype=bool)
    for window_index, (start, end) in enumerate(zip(start_positions, end_positions)):
        start = int(start)
        end = int(end)
        reference_labeled[window_index] = reference_samples[start:end].any()
        sleep_labeled[window_index] = sleep_samples[start:end].any()
        if end - start != expected_samples or not finite_samples[start:end].all():
            continue
        deltas_ns = np.diff(timestamp_ns[start:end])
        if deltas_ns.size and (
            np.any(deltas_ns <= 0) or np.any(deltas_ns > gap_threshold_ns)
        ):
            timestamp_gap[window_index] = True
            continue
        vm_sd_mg[window_index] = float(np.std(vector_magnitude[start:end]) * 1000.0)
        window_valid[window_index] = True

    return pd.DataFrame(
        {
            "window_start": pd.to_datetime(starts_ns, unit="ns"),
            "window_end": pd.to_datetime(ends_ns, unit="ns"),
            "vm_sd_mg": vm_sd_mg,
            "window_valid": window_valid,
            "reference_labeled": reference_labeled,
            "sleep_labeled": sleep_labeled,
            "timestamp_gap": timestamp_gap,
        }
    )


def _candidate_windows(
    vm_sd_mg: np.ndarray,
    window_valid: np.ndarray,
    threshold_mg: float,
    min_consecutive_windows: int,
) -> np.ndarray:
    low_sd = window_valid & np.isfinite(vm_sd_mg) & (vm_sd_mg < threshold_mg)
    candidate = np.zeros(low_sd.size, dtype=bool)
    for start, end in _run_bounds(low_sd):
        if end - start >= min_consecutive_windows:
            candidate[start:end] = True
    return candidate


def _covered_run_seconds(window_count: int, window_seconds: float, step_seconds: float) -> float:
    if window_count == 0:
        return 0.0
    return window_seconds + (window_count - 1) * step_seconds


def _short_wear_cleanup(
    candidate: np.ndarray,
    window_valid: np.ndarray,
    window_seconds: float,
    step_seconds: float,
    short_wear_seconds: float,
    bordering_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reclassify only short valid wear runs flanked by two candidate runs."""
    cleaned = candidate.copy()
    reclassified = np.zeros(candidate.size, dtype=bool)
    candidate_runs = _run_bounds(candidate & window_valid)
    preceding_by_end = {end: (start, end) for start, end in candidate_runs}
    following_by_start = {start: (start, end) for start, end in candidate_runs}

    for start, end in _run_bounds(window_valid & ~candidate):
        preceding = preceding_by_end.get(start)
        following = following_by_start.get(end)
        if preceding is None or following is None:
            continue
        wear_duration = _covered_run_seconds(end - start, window_seconds, step_seconds)
        preceding_duration = _covered_run_seconds(
            preceding[1] - preceding[0], window_seconds, step_seconds
        )
        following_duration = _covered_run_seconds(
            following[1] - following[0], window_seconds, step_seconds
        )
        if (
            wear_duration < short_wear_seconds
            and wear_duration < bordering_fraction * preceding_duration
            and wear_duration < bordering_fraction * following_duration
        ):
            cleaned[start:end] = True
            reclassified[start:end] = True
    return cleaned, reclassified


def _sleep_context_mask(windows: pd.DataFrame, bridge_seconds: float) -> np.ndarray:
    """Mark sleep windows, adjacent unlabeled windows, and bridged short gaps."""
    count = len(windows)
    context = np.zeros(count, dtype=bool)
    if count == 0:
        return context
    valid = windows["window_valid"].to_numpy(dtype=bool)
    reference = windows["reference_labeled"].to_numpy(dtype=bool)
    sleep = windows["sleep_labeled"].to_numpy(dtype=bool) & valid
    sleep_runs = _run_bounds(sleep)
    if not sleep_runs:
        return context

    starts_ns = pd.to_datetime(windows["window_start"]).to_numpy(dtype="datetime64[ns]").view(np.int64)
    ends_ns = pd.to_datetime(windows["window_end"]).to_numpy(dtype="datetime64[ns]").view(np.int64)
    merged_runs: list[tuple[int, int]] = []
    for run_start, run_end in sleep_runs:
        if merged_runs:
            previous_start, previous_end = merged_runs[-1]
            gap_seconds = (starts_ns[run_start] - ends_ns[previous_end - 1]) / 1_000_000_000
            gap_is_unlabeled = (
                valid[previous_end:run_start].all()
                and not reference[previous_end:run_start].any()
            )
            if gap_seconds <= bridge_seconds and gap_is_unlabeled:
                merged_runs[-1] = (previous_start, run_end)
                continue
        merged_runs.append((run_start, run_end))

    for start, end in merged_runs:
        context[start:end] = True
        if start > 0 and valid[start - 1] and not reference[start - 1]:
            context[start - 1] = True
        if end < count and valid[end] and not reference[end]:
            context[end] = True
    return context


def _mask_duration_minutes(
    mask: np.ndarray,
    window_seconds: float,
    step_seconds: float,
) -> float:
    duration_seconds = sum(
        _covered_run_seconds(end - start, window_seconds, step_seconds)
        for start, end in _run_bounds(mask)
    )
    return duration_seconds / 60.0


def _detect_for_settings(
    windows: pd.DataFrame,
    config: PipelineConfig,
    threshold_mg: float,
    min_consecutive_windows: int,
) -> tuple[np.ndarray, np.ndarray]:
    candidate = _candidate_windows(
        windows["vm_sd_mg"].to_numpy(dtype=np.float64),
        windows["window_valid"].to_numpy(dtype=bool),
        threshold_mg,
        min_consecutive_windows,
    )
    return _short_wear_cleanup(
        candidate,
        windows["window_valid"].to_numpy(dtype=bool),
        config.nonwear.window_seconds,
        config.nonwear.step_seconds,
        config.nonwear.short_wear_duration_lt_minutes * 60.0,
        config.nonwear.short_wear_to_each_bordering_nonwear_fraction_lt,
    )


def _map_windows_to_epochs(
    windows: pd.DataFrame,
    candidate: np.ndarray,
    sleep_context: np.ndarray,
    epochs: pd.DataFrame,
) -> pd.DataFrame:
    result = epochs.copy()
    if result.empty:
        return result
    result["detected_nonwear_status"] = None
    if "status" not in result.columns:
        raise ValueError("epochs must contain primary status")

    starts_ns = pd.to_datetime(windows["window_start"]).to_numpy(dtype="datetime64[ns]").view(np.int64)
    ends_ns = pd.to_datetime(windows["window_end"]).to_numpy(dtype="datetime64[ns]").view(np.int64)
    window_valid = windows["window_valid"].to_numpy(dtype=bool)
    reference_labeled = windows["reference_labeled"].to_numpy(dtype=bool)
    eligible_candidate = candidate & window_valid & ~reference_labeled
    epoch_starts_ns = pd.to_datetime(result["epoch_start"]).to_numpy(dtype="datetime64[ns]").view(np.int64)
    epoch_ends_ns = pd.to_datetime(result["epoch_end"]).to_numpy(dtype="datetime64[ns]").view(np.int64)

    for epoch_index, (epoch_start, epoch_end) in enumerate(zip(epoch_starts_ns, epoch_ends_ns)):
        if result.iloc[epoch_index]["status"] in {"invalid_or_gap", "reference_labeled"}:
            continue
        overlapping = np.flatnonzero((ends_ns > epoch_start) & (starts_ns < epoch_end))
        if overlapping.size == 0:
            continue
        cursor = int(epoch_start)
        ambiguous = False
        covered = True
        for window_index in overlapping:
            if not eligible_candidate[window_index]:
                covered = False
                break
            overlap_start = max(int(epoch_start), int(starts_ns[window_index]))
            overlap_end = min(int(epoch_end), int(ends_ns[window_index]))
            if overlap_start > cursor:
                covered = False
                break
            cursor = max(cursor, overlap_end)
            ambiguous |= bool(sleep_context[window_index])
            if cursor >= epoch_end:
                break
        if not covered or cursor < epoch_end:
            continue
        status = "nonwear_or_sleep_ambiguous" if ambiguous else "nonwear_candidate"
        result.at[result.index[epoch_index], "status"] = status
        result.at[result.index[epoch_index], "detected_nonwear_status"] = status

    summarize_time_accounting(result)
    return result


def detect_nonwear(
    participant: pd.DataFrame,
    epochs: pd.DataFrame,
    config: PipelineConfig,
) -> NonwearDetection:
    """Detect SD_VM candidates and apply them without overriding reference labels."""
    windows = measure_sd_vm_windows(participant, config)
    candidate, reclassified = _detect_for_settings(
        windows,
        config,
        config.nonwear.vector_magnitude_sd_threshold_mg,
        config.nonwear.min_consecutive_windows,
    )
    sleep_context = _sleep_context_mask(
        windows, config.nonwear.sleep_context_bridge_seconds
    )
    reference_labeled = windows["reference_labeled"].to_numpy(dtype=bool)
    eligible_candidate = candidate & windows["window_valid"].to_numpy(dtype=bool) & ~reference_labeled
    window_status = np.full(len(windows), None, dtype=object)
    window_status[candidate & reference_labeled] = "reference_labeled_overlap"
    window_status[eligible_candidate & ~sleep_context] = "nonwear_candidate"
    window_status[eligible_candidate & sleep_context] = "nonwear_or_sleep_ambiguous"
    windows = windows.copy()
    windows["candidate_before_cleanup"] = _candidate_windows(
        windows["vm_sd_mg"].to_numpy(dtype=np.float64),
        windows["window_valid"].to_numpy(dtype=bool),
        config.nonwear.vector_magnitude_sd_threshold_mg,
        config.nonwear.min_consecutive_windows,
    )
    windows["candidate"] = candidate
    windows["short_wear_reclassified"] = reclassified
    windows["sleep_context"] = sleep_context
    windows["status"] = window_status
    output_epochs = _map_windows_to_epochs(windows, candidate, sleep_context, epochs)
    return NonwearDetection(windows=windows, epochs=output_epochs)


def nonwear_sensitivity_grid(
    participant: pd.DataFrame,
    config: PipelineConfig,
    participant_id: str = "",
) -> pd.DataFrame:
    """Summarize configured SD_VM sensitivity combinations, not accuracy."""
    windows = measure_sd_vm_windows(participant, config)
    sleep_context = _sleep_context_mask(
        windows, config.nonwear.sleep_context_bridge_seconds
    )
    reference_labeled = windows["reference_labeled"].to_numpy(dtype=bool)
    settings = config.nonwear
    rows: list[dict[str, object]] = []
    for duration_minutes in settings.sensitivity_min_consecutive_minutes:
        exact_windows = duration_minutes * 60.0 / settings.step_seconds
        min_windows = int(round(exact_windows))
        if not np.isclose(exact_windows, min_windows):
            raise ValueError("sensitivity durations must be divisible by the detector step")
        for threshold_mg in settings.sensitivity_sd_threshold_mg:
            candidate, reclassified = _detect_for_settings(
                windows, config, threshold_mg, min_windows
            )
            eligible = candidate & windows["window_valid"].to_numpy(dtype=bool) & ~reference_labeled
            ambiguous = eligible & sleep_context
            nonwear = eligible & ~sleep_context
            rows.append(
                {
                    "participant_id": participant_id,
                    "method": settings.method,
                    "source_doi": settings.source_doi,
                    "window_seconds": settings.window_seconds,
                    "step_seconds": settings.step_seconds,
                    "sd_threshold_mg": float(threshold_mg),
                    "min_consecutive_minutes": float(duration_minutes),
                    "min_consecutive_windows": min_windows,
                    "valid_windows": int(windows["window_valid"].sum()),
                    "candidate_windows_including_reference_overlap": int(candidate.sum()),
                    "reference_labeled_candidate_windows": int((candidate & reference_labeled).sum()),
                    "nonwear_candidate_minutes": _mask_duration_minutes(
                        nonwear, settings.window_seconds, settings.step_seconds
                    ),
                    "nonwear_or_sleep_ambiguous_minutes": _mask_duration_minutes(
                        ambiguous, settings.window_seconds, settings.step_seconds
                    ),
                    "short_wear_reclassified_minutes": _mask_duration_minutes(
                        reclassified, settings.window_seconds, settings.step_seconds
                    ),
                    "interpretation": "sensitivity_not_accuracy",
                }
            )
    return pd.DataFrame(rows)


def run_nonwear_sensitivity(
    input_dir: str | Path,
    output_csv: str | Path,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Process expected participant files sequentially and write sensitivity results."""
    data_dir = Path(input_dir)
    output_path = Path(output_csv)
    rows: list[pd.DataFrame] = []
    expected_ids = [f"P{number:03d}" for number in range(1, 11)]
    paths = {path.stem: path for path in data_dir.glob("P*.parquet")}
    for participant_id in expected_ids:
        path = paths.get(participant_id)
        if path is None:
            rows.append(
                pd.DataFrame(
                    [{"participant_id": participant_id, "audit_status": "missing_input"}]
                )
            )
            continue
        try:
            participant = load_participant(
                path,
                sort_by_timestamp=True,
                categorize_labels=False,
            )
            rows.append(nonwear_sensitivity_grid(participant, config, participant_id))
            del participant
        except Exception as error:
            rows.append(
                pd.DataFrame(
                    [
                        {
                            "participant_id": participant_id,
                            "audit_status": "error",
                            "audit_error": str(error),
                        }
                    ]
                )
            )
    report = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False)
    return report