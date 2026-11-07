"""Sequential participant-level input and signal-quality audit."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from accelerometer_pipeline.config import PipelineConfig
from accelerometer_pipeline.io.participant import LABELS, load_participant

REQUIRED_COLUMNS = ("timestamp", "x", "y", "z", "ground_truth_label")
AXES = ("x", "y", "z")
EXPECTED_PARTICIPANTS = tuple(f"P{number:03d}" for number in range(1, 11))
TRACE_PARTICIPANTS = ("P004", "P006", "P009")
TIME_BANDS = {
    "night": lambda hour: hour >= 22 or hour < 6,
    "morning": lambda hour: 6 <= hour < 12,
    "afternoon": lambda hour: 12 <= hour < 18,
    "evening": lambda hour: 18 <= hour < 22,
}
LABEL_COLORS = {
    "sleep": "#b8dccb",
    "sedentary": "#f2dfb6",
    "light": "#c9d9ed",
    "moderate-vigorous": "#e8c0b9",
    "unlabeled": "#e8e8e8",
    "other": "#d8c8e8",
}


def _contiguous_runs(mask: np.ndarray, continuity: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0:
        return []
    starts = mask & np.r_[True, ~(mask[:-1] & continuity)]
    ends = mask & np.r_[~(mask[1:] & continuity), True]
    return list(zip(np.flatnonzero(starts), np.flatnonzero(ends) + 1))


def _schema_summary(path: Path) -> tuple[list[str], list[str], list[str]]:
    schema = pq.read_schema(path)
    names = set(schema.names)
    missing = [column for column in REQUIRED_COLUMNS if column not in names]
    extras = [column for column in schema.names if column not in REQUIRED_COLUMNS]
    type_issues: list[str] = []
    if not missing:
        types = {field.name: field.type for field in schema}
        if not pa.types.is_timestamp(types["timestamp"]):
            type_issues.append("timestamp must be a Parquet timestamp")
        for axis in AXES:
            if not pa.types.is_floating(types[axis]):
                type_issues.append(f"{axis} must be floating point")
        label_type = types["ground_truth_label"]
        if not (pa.types.is_string(label_type) or pa.types.is_large_string(label_type)):
            type_issues.append("ground_truth_label must be a string")
    return missing, extras, type_issues


def _label_summary(labels: pd.Series, sample_rate_hz: int) -> dict[str, object]:
    sample_count = len(labels)
    missing_mask = labels.isna().to_numpy()
    result: dict[str, object] = {
        "missing_label_percent": 100.0 * float(missing_mask.sum()) / sample_count
        if sample_count
        else 0.0,
        "unknown_label_samples": int(
            (~missing_mask & ~labels.isin(LABELS).to_numpy()).sum()
        ),
    }
    for label, column in zip(LABELS, ("sleep", "sedentary", "light", "mvpa")):
        count = int(labels.eq(label).sum())
        result[f"{column}_labeled_samples"] = count
        result[f"{column}_labeled_minutes"] = count / sample_rate_hz / 60.0
    result["unlabeled_samples"] = int(missing_mask.sum())
    return result


def _gap_summary(
    labels: pd.Series,
    timestamps: np.ndarray,
    continuity: np.ndarray,
    sample_rate_hz: int,
) -> dict[str, object]:
    missing_mask = labels.isna().to_numpy()
    runs = _contiguous_runs(missing_mask, continuity)
    durations = np.asarray([(end - start) / sample_rate_hz for start, end in runs])
    result: dict[str, object] = {
        "unlabeled_gap_count": len(runs),
        "unlabeled_gap_median_seconds": float(np.median(durations)) if len(runs) else 0.0,
        "unlabeled_gap_max_seconds": float(np.max(durations)) if len(runs) else 0.0,
    }
    band_counts = {band: 0 for band in TIME_BANDS}
    band_minutes = {band: 0.0 for band in TIME_BANDS}
    for start, end in runs:
        if np.isnat(timestamps[start]):
            continue
        hour = int(pd.Timestamp(timestamps[start]).hour)
        for band, contains_hour in TIME_BANDS.items():
            if contains_hour(hour):
                band_counts[band] += 1
                band_minutes[band] += (end - start) / sample_rate_hz / 60.0
                break
    for band in TIME_BANDS:
        result[f"unlabeled_gaps_{band}"] = band_counts[band]
        result[f"unlabeled_minutes_{band}"] = band_minutes[band]
    return result


def _clipping_summary(
    frame: pd.DataFrame,
    valid_timestamps: np.ndarray,
    continuity: np.ndarray,
    config: PipelineConfig,
) -> dict[str, object]:
    sample_rate_hz = config.data.expected_sampling_hz
    window_samples = int(round(config.quality.clipping_window_seconds * sample_rate_hz))
    step_samples = int(round(config.quality.clipping_step_seconds * sample_rate_hz))
    low = config.data.axis_min_g
    high = config.data.axis_max_g
    tolerance = config.quality.clipping_rail_tolerance_g
    max_fraction = 0.0
    candidate_windows = 0
    complete_windows = 0

    if window_samples <= 0 or step_samples <= 0:
        raise ValueError("clipping window and step must span at least one sample")

    for start in range(0, len(frame) - window_samples + 1, step_samples):
        end = start + window_samples
        if not valid_timestamps[start:end].all():
            continue
        if end - start > 1 and not continuity[start : end - 1].all():
            continue
        complete_windows += 1
        window_fraction = 0.0
        for axis in AXES:
            values = frame[axis].to_numpy(dtype=np.float64, copy=False)[start:end]
            near_rail = (values <= low + tolerance) | (values >= high - tolerance)
            fraction = float(np.count_nonzero(near_rail) / window_samples)
            window_fraction = max(window_fraction, fraction)
        max_fraction = max(max_fraction, window_fraction)
        if window_fraction > config.quality.clipping_fraction_limit:
            candidate_windows += 1

    return {
        "clipping_complete_windows": complete_windows,
        "clipping_candidate_windows": candidate_windows,
        "max_near_rail_fraction": max_fraction,
    }


def _trace_data(
    frame: pd.DataFrame,
    participant_id: str,
    sleep_runs: list[tuple[int, int]],
    sample_rate_hz: int,
) -> dict[str, object] | None:
    if participant_id not in TRACE_PARTICIPANTS:
        return None
    window_samples = min(len(frame), 300 * sample_rate_hz)
    if window_samples == 0:
        return None
    selected_sleep_run = next(
        (run for run in sleep_runs if run[1] - run[0] >= window_samples), None
    )
    start = selected_sleep_run[0] if selected_sleep_run is not None else 0
    end = start + window_samples
    return {
        "participant_id": participant_id,
        "elapsed_seconds": np.arange(window_samples, dtype=np.float32) / sample_rate_hz,
        "labels": frame["ground_truth_label"].iloc[start:end].to_numpy(copy=True),
        "axes": {
            axis: frame[axis].to_numpy(dtype=np.float32, copy=False)[start:end].copy()
            for axis in AXES
        },
        "sleep_labeled": selected_sleep_run is not None,
    }


def _write_trace_plot(traces: dict[str, dict[str, object]], path: Path) -> None:
    if not traces:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    participant_ids = [pid for pid in TRACE_PARTICIPANTS if pid in traces]
    figure, axes = plt.subplots(
        len(participant_ids), 1, figsize=(13, 3.2 * len(participant_ids)), squeeze=False
    )
    for plot_axis, participant_id in zip(axes[:, 0], participant_ids):
        trace = traces[participant_id]
        times = trace["elapsed_seconds"]
        labels = trace["labels"]
        label_values = pd.Series(labels, dtype="object").fillna("unlabeled").to_numpy()
        label_changes = np.r_[True, label_values[1:] != label_values[:-1]]
        boundaries = np.flatnonzero(label_changes)
        boundaries = np.r_[boundaries, len(label_values)]
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            label = str(label_values[start])
            color = LABEL_COLORS.get(label, LABEL_COLORS["other"])
            plot_axis.axvspan(
                float(times[start]),
                float(times[end - 1]) + 0.01,
                color=color,
                alpha=0.25,
                linewidth=0,
            )
        for axis, color in zip(AXES, ("#2166ac", "#b2182b", "#1b7837")):
            plot_axis.plot(times, trace["axes"][axis], color=color, linewidth=0.45, label=axis)
        interval_description = "sleep-labeled" if trace["sleep_labeled"] else "recording start"
        plot_axis.set_title(f"{participant_id}: first 5 min from {interval_description}", loc="left")
        plot_axis.set_ylabel("Acceleration (g)")
        plot_axis.set_ylim(-2, 2)
        plot_axis.grid(axis="y", alpha=0.2)
        plot_axis.legend(loc="upper right", ncol=3, frameon=False)
    axes[-1, 0].set_xlabel("Seconds within selected interval; background shows reference label")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def audit_participant(
    path: str | Path,
    config: PipelineConfig,
) -> tuple[dict[str, object], dict[str, object] | None]:
    """Audit one Parquet file without sorting or altering its source rows."""
    participant_path = Path(path)
    participant_id = participant_path.stem
    missing_columns, extra_columns, type_issues = _schema_summary(participant_path)
    if missing_columns:
        raise ValueError("missing required columns: " + ", ".join(missing_columns))

    frame = load_participant(
        participant_path,
        columns=list(REQUIRED_COLUMNS),
        sort_by_timestamp=False,
        categorize_labels=False,
    )
    sample_count = len(frame)
    sample_rate_hz = config.data.expected_sampling_hz
    nominal_delta_ns = int(round(1_000_000_000 / sample_rate_hz))
    timestamp_values = frame["timestamp"].to_numpy(dtype="datetime64[ns]", copy=False)
    timestamp_ns = timestamp_values.view(np.int64)
    valid_timestamps = timestamp_ns != np.iinfo(np.int64).min
    delta_ns = np.diff(timestamp_ns)
    valid_pairs = valid_timestamps[:-1] & valid_timestamps[1:]
    order_violations = valid_pairs & (delta_ns < 0)
    duplicates = valid_pairs & (delta_ns == 0)
    gap_threshold_ns = int(nominal_delta_ns * config.quality.timestamp_gap_factor)
    large_gaps = valid_pairs & (delta_ns > gap_threshold_ns)
    continuity = valid_pairs & (delta_ns > 0) & (delta_ns <= gap_threshold_ns)

    nonfinite_samples = np.zeros(sample_count, dtype=bool)
    axis_nonfinite_values = 0
    out_of_range_values = 0
    near_rail_values = 0
    severe_values = 0
    axis_ranges: dict[str, float] = {}
    for axis in AXES:
        values = frame[axis].to_numpy(dtype=np.float64, copy=False)
        finite = np.isfinite(values)
        nonfinite_samples |= ~finite
        axis_nonfinite_values += int((~finite).sum())
        out_of_range_values += int(
            (finite & ((values < config.data.axis_min_g) | (values > config.data.axis_max_g))).sum()
        )
        near_rail_values += int(
            (
                finite
                & (
                    (values <= config.data.axis_min_g + config.quality.clipping_rail_tolerance_g)
                    | (values >= config.data.axis_max_g - config.quality.clipping_rail_tolerance_g)
                )
            ).sum()
        )
        severe_values += int(
            (finite & (np.abs(values) > config.quality.clipping_severe_abs_g_threshold)).sum()
        )
        axis_ranges[f"{axis}_min_g"] = float(np.nanmin(values)) if finite.any() else float("nan")
        axis_ranges[f"{axis}_max_g"] = float(np.nanmax(values)) if finite.any() else float("nan")

    labels = frame["ground_truth_label"]
    sleep_runs = _contiguous_runs(labels.eq("sleep").to_numpy(), continuity)
    valid_ns = timestamp_ns[valid_timestamps]
    if valid_ns.size:
        timestamp_min_ns = int(valid_ns.min())
        timestamp_max_ns = int(valid_ns.max())
        span_ns = timestamp_max_ns - timestamp_min_ns
        expected_sample_count = int(round(span_ns / nominal_delta_ns)) + 1
        timestamp_start = str(np.datetime64(timestamp_min_ns, "ns"))
        timestamp_end = str(np.datetime64(timestamp_max_ns, "ns"))
        duration_hours = span_ns / 3_600_000_000_000
    else:
        span_ns = 0
        expected_sample_count = 0
        timestamp_start = ""
        timestamp_end = ""
        duration_hours = 0.0

    label_summary = _label_summary(labels, sample_rate_hz)
    gap_summary = _gap_summary(labels, timestamp_values, continuity, sample_rate_hz)
    clipping_summary = _clipping_summary(frame, valid_timestamps, continuity, config)
    row: dict[str, object] = {
        "participant_id": participant_id,
        "source_file": participant_path.name,
        "audit_status": "pass",
        "schema_ok": not type_issues,
        "schema_missing_columns": ";".join(missing_columns),
        "schema_extra_columns": ";".join(extra_columns),
        "schema_type_issues": ";".join(type_issues),
        "sample_count": sample_count,
        "expected_sample_count_no_gaps": expected_sample_count,
        "sample_count_minus_expected": sample_count - expected_sample_count,
        "timestamp_start_local": timestamp_start,
        "timestamp_end_local": timestamp_end,
        "duration_hours": duration_hours,
        "sample_equivalent_hours": sample_count / sample_rate_hz / 3600,
        "timestamp_null_count": int((~valid_timestamps).sum()),
        "timestamp_order_violations": int(order_violations.sum()),
        "timestamp_duplicate_count": int(duplicates.sum()),
        "timestamp_nonpositive_delta_count": int((valid_pairs & (delta_ns <= 0)).sum()),
        "nominal_delta_ms": nominal_delta_ns / 1_000_000,
        "delta_count_off_nominal": int((valid_pairs & (delta_ns != nominal_delta_ns)).sum()),
        "delta_count_above_gap_threshold": int(large_gaps.sum()),
        "max_gap_minutes": float(delta_ns[large_gaps].max() / 60_000_000_000)
        if large_gaps.any()
        else 0.0,
        "nonfinite_axis_samples": int(nonfinite_samples.sum()),
        "nonfinite_axis_fraction": float(nonfinite_samples.sum() / sample_count)
        if sample_count
        else 0.0,
        "nonfinite_axis_values": axis_nonfinite_values,
        "axis_values_abs_gt_8g": out_of_range_values,
        "axis_values_abs_ge_7_5g": near_rail_values,
        "axis_values_abs_gt_12g": severe_values,
        **axis_ranges,
        **label_summary,
        **gap_summary,
        **clipping_summary,
    }

    flags: list[str] = []
    if type_issues:
        flags.append("schema_type_issue")
    if row["timestamp_null_count"]:
        flags.append("null_timestamps")
    if row["timestamp_order_violations"]:
        flags.append("out_of_order_timestamps")
    if row["timestamp_duplicate_count"]:
        flags.append("duplicate_timestamps")
    if row["delta_count_off_nominal"]:
        flags.append("off_nominal_cadence")
    if row["delta_count_above_gap_threshold"]:
        flags.append("timestamp_gaps")
    if row["nonfinite_axis_fraction"] > config.quality.max_nonfinite_fraction:
        flags.append("nonfinite_acceleration")
    if row["axis_values_abs_gt_8g"]:
        flags.append("axis_out_of_range")
    if row["clipping_candidate_windows"]:
        flags.append("clipping_candidate_windows")
    if row["axis_values_abs_gt_12g"]:
        flags.append("severe_axis_excursions")
    if abs(row["sample_count_minus_expected"]) > sample_rate_hz:
        flags.append("sample_count_differs_from_wall_time_expectation")
    if row["unknown_label_samples"]:
        flags.append("unknown_reference_labels")
    row["qc_flags"] = ";".join(flags)
    row["audit_status"] = "flagged" if flags else "pass"

    trace = _trace_data(frame, participant_id, sleep_runs, sample_rate_hz)
    del frame
    return row, trace


def audit_dataset(
    input_dir: str | Path,
    output_csv: str | Path,
    trace_plot: str | Path,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Process each participant file sequentially and write local QC artifacts."""
    data_dir = Path(input_dir)
    output_path = Path(output_csv)
    trace_path = Path(trace_plot)
    paths = {path.stem: path for path in data_dir.glob("P*.parquet")}
    rows: list[dict[str, object]] = []
    traces: dict[str, dict[str, object]] = {}

    for participant_id in EXPECTED_PARTICIPANTS:
        if participant_id not in paths:
            rows.append(
                {
                    "participant_id": participant_id,
                    "audit_status": "missing_input",
                    "audit_error": "expected Parquet file was not found",
                }
            )
    for participant_id, participant_path in sorted(paths.items()):
        try:
            row, trace = audit_participant(participant_path, config)
            rows.append(row)
            if trace is not None:
                traces[participant_id] = trace
        except Exception as error:
            rows.append(
                {
                    "participant_id": participant_id,
                    "source_file": participant_path.name,
                    "audit_status": "error",
                    "audit_error": str(error),
                }
            )

    report = pd.DataFrame(rows).sort_values("participant_id").reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False)
    if traces:
        _write_trace_plot(traces, trace_path)
    return report