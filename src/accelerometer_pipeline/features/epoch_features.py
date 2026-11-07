"""Recording-start-aligned epoch aggregation and feature extraction."""

from __future__ import annotations

from collections.abc import Sequence
from math import isclose

import numpy as np
import pandas as pd

from accelerometer_pipeline.config import PipelineConfig
from accelerometer_pipeline.io.participant import LABELS

PRIMARY_STATUSES = frozenset(
    {
        "invalid_or_gap",
        "reference_labeled",
        "estimated_unlabeled",
        "nonwear_candidate",
        "nonwear_or_sleep_ambiguous",
    }
)
NONWEAR_STATUSES = frozenset({"nonwear_candidate", "nonwear_or_sleep_ambiguous"})
AXES = ("x", "y", "z")


def _finite_summary(values: np.ndarray) -> tuple[float | None, float | None, float | None, float | None]:
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return None, None, None, None
    return (
        float(np.mean(finite_values)),
        float(np.std(finite_values)),
        float(np.min(finite_values)),
        float(np.max(finite_values)),
    )


def _epoch_label(labels: np.ndarray, minimum_purity: float) -> tuple[str | None, str | None, float | None, int]:
    nonnull = [label for label in labels if not pd.isna(label)]
    if not nonnull:
        return None, None, None, 0

    counts = {label: sum(value == label for value in nonnull) for label in LABELS}
    total = len(nonnull)
    max_count = max(counts.values(), default=0)
    winners = [label for label, count in counts.items() if count == max_count and count > 0]
    purity = max_count / total
    if len(winners) != 1 or purity < minimum_purity:
        return None, "mixed_label", purity, total
    return winners[0], "pure", purity, total


def build_epochs(
    participant: pd.DataFrame,
    config: PipelineConfig,
    *,
    nonwear_statuses: Sequence[str | None] | None = None,
) -> pd.DataFrame:
    """Aggregate a sorted participant recording into local-time epochs.

    Epochs are half-open intervals anchored to the first sample. Missing bins
    are emitted as ``invalid_or_gap``; the final bin is retained with its
    observed duration. A null or out-of-order timestamp is rejected because it
    cannot be placed reliably on the recording timeline.
    """
    required = {"timestamp", "x", "y", "z", "ground_truth_label"}
    missing_columns = required.difference(participant.columns)
    if missing_columns:
        raise ValueError("missing required columns: " + ", ".join(sorted(missing_columns)))
    if participant.empty:
        return pd.DataFrame()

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
    epoch_seconds = config.processing.epoch_seconds
    epoch_period_ns = epoch_seconds * 1_000_000_000
    expected_full_samples = epoch_seconds * sample_rate_hz
    gap_threshold_ns = int(nominal_period_ns * config.quality.timestamp_gap_factor)

    recording_start_ns = int(timestamp_ns[0])
    timeline_end_ns = int(timestamp_ns[-1]) + nominal_period_ns
    timeline_duration_ns = timeline_end_ns - recording_start_ns
    epoch_count = (timeline_duration_ns + epoch_period_ns - 1) // epoch_period_ns
    epoch_starts_ns = recording_start_ns + np.arange(epoch_count, dtype=np.int64) * epoch_period_ns
    epoch_ends_ns = np.minimum(epoch_starts_ns + epoch_period_ns, timeline_end_ns)
    epoch_durations_ns = epoch_ends_ns - epoch_starts_ns
    expected_samples = np.minimum(
        expected_full_samples,
        (epoch_durations_ns + nominal_period_ns - 1) // nominal_period_ns,
    ).astype(np.int64)

    epoch_indices = ((timestamp_ns - recording_start_ns) // epoch_period_ns).astype(np.int64)
    counts = np.bincount(epoch_indices, minlength=epoch_count)
    start_positions = np.searchsorted(timestamp_ns, epoch_starts_ns, side="left")
    end_positions = np.searchsorted(timestamp_ns, epoch_ends_ns, side="left")

    gap_epochs = np.zeros(epoch_count, dtype=bool)
    duplicate_epochs = np.zeros(epoch_count, dtype=bool)
    pair_deltas_ns = np.diff(timestamp_ns)
    for pair_index in np.flatnonzero(pair_deltas_ns > gap_threshold_ns):
        gap_start_ns = int(timestamp_ns[pair_index]) + nominal_period_ns
        gap_end_ns = int(timestamp_ns[pair_index + 1])
        if gap_end_ns > gap_start_ns:
            first_gap_epoch = max(0, (gap_start_ns - recording_start_ns) // epoch_period_ns)
            last_gap_epoch = min(
                epoch_count - 1,
                (gap_end_ns - 1 - recording_start_ns) // epoch_period_ns,
            )
            gap_epochs[first_gap_epoch : last_gap_epoch + 1] = True
    for duplicate_index in np.flatnonzero(pair_deltas_ns == 0):
        duplicate_epochs[epoch_indices[duplicate_index]] = True

    candidate_statuses = list(nonwear_statuses) if nonwear_statuses is not None else [None] * epoch_count
    if len(candidate_statuses) != epoch_count:
        raise ValueError(f"nonwear_statuses must contain {epoch_count} entries")
    if any(status is not None and status not in NONWEAR_STATUSES for status in candidate_statuses):
        raise ValueError("nonwear_statuses may contain only non-wear candidate states or None")

    axis_values = {
        axis: pd.to_numeric(participant[axis], errors="coerce").to_numpy(dtype=np.float64)
        for axis in AXES
    }
    reference_labels = participant["ground_truth_label"].astype("object").to_numpy()
    rows: list[dict[str, object]] = []

    for epoch_index in range(epoch_count):
        start = int(start_positions[epoch_index])
        end = int(end_positions[epoch_index])
        sample_count = int(counts[epoch_index])
        expected_count = int(expected_samples[epoch_index])
        flags: list[str] = []
        invalid = False
        if sample_count != expected_count:
            flags.append("missing_samples" if sample_count < expected_count else "unexpected_sample_count")
            invalid = True
        if gap_epochs[epoch_index]:
            flags.append("timestamp_gap")
            invalid = True
        if duplicate_epochs[epoch_index]:
            flags.append("duplicate_timestamp")
            invalid = True

        labels = reference_labels[start:end]
        reference_label, label_quality, label_purity, nonnull_label_count = _epoch_label(
            labels, config.labels.min_label_purity
        )
        reference_class_counts = {
            "sleep": int(sum(label == "sleep" for label in labels if not pd.isna(label))),
            "sedentary": int(sum(label == "sedentary" for label in labels if not pd.isna(label))),
            "light": int(sum(label == "light" for label in labels if not pd.isna(label))),
            "moderate_vigorous": int(
                sum(label == "moderate-vigorous" for label in labels if not pd.isna(label))
            ),
        }
        if any(not pd.isna(label) and label not in LABELS for label in labels):
            flags.append("unknown_reference_label")

        finite_rows = np.zeros(end - start, dtype=bool)
        nonfinite_count = 0
        per_axis: dict[str, tuple[float | None, float | None, float | None, float | None]] = {}
        for axis, values in axis_values.items():
            chunk = values[start:end]
            per_axis[axis] = _finite_summary(chunk)
        if sample_count:
            finite_rows = np.isfinite(axis_values["x"][start:end])
            finite_rows &= np.isfinite(axis_values["y"][start:end])
            finite_rows &= np.isfinite(axis_values["z"][start:end])
            nonfinite_count = sample_count - int(finite_rows.sum())
        nonfinite_fraction = nonfinite_count / sample_count if sample_count else 0.0
        if nonfinite_fraction > config.quality.max_nonfinite_fraction:
            flags.append("nonfinite_acceleration")
            invalid = True

        row: dict[str, object] = {
            "epoch_start": pd.Timestamp(epoch_starts_ns[epoch_index], unit="ns"),
            "epoch_end": pd.Timestamp(epoch_ends_ns[epoch_index], unit="ns"),
            "duration_seconds": float(epoch_durations_ns[epoch_index] / 1_000_000_000),
            "sample_count": sample_count,
            "expected_sample_count": expected_count,
            "valid_sample_fraction": float(finite_rows.sum() / sample_count) if sample_count else 0.0,
            "reference_label": reference_label,
            "label_quality": label_quality,
            "label_purity": label_purity,
            "reference_sample_count": nonnull_label_count,
            **{
                f"reference_{activity_class}_sample_count": count
                for activity_class, count in reference_class_counts.items()
            },
        }
        for axis, (mean, standard_deviation, minimum, maximum) in per_axis.items():
            row[f"{axis}_mean_g"] = mean
            row[f"{axis}_sd_g"] = standard_deviation
            row[f"{axis}_min_g"] = minimum
            row[f"{axis}_max_g"] = maximum

        if finite_rows.any():
            x = axis_values["x"][start:end][finite_rows]
            y = axis_values["y"][start:end][finite_rows]
            z = axis_values["z"][start:end][finite_rows]
            vector_magnitude = np.sqrt(x * x + y * y + z * z)
            enmo_mg = np.maximum(vector_magnitude - 1.0, 0.0) * 1000.0
            row.update(
                {
                    "vm_mean_g": float(np.mean(vector_magnitude)),
                    "vm_sd_g": float(np.std(vector_magnitude)),
                    "vm_max_g": float(np.max(vector_magnitude)),
                    "enmo_mean_mg": float(np.mean(enmo_mg)),
                    "enmo_sd_mg": float(np.std(enmo_mg)),
                    "enmo_max_mg": float(np.max(enmo_mg)),
                }
            )
        else:
            row.update(
                {
                    "vm_mean_g": None,
                    "vm_sd_g": None,
                    "vm_max_g": None,
                    "enmo_mean_mg": None,
                    "enmo_sd_mg": None,
                    "enmo_max_mg": None,
                }
            )

        if any(
            np.any(
                (np.isfinite(axis_values[axis][start:end]))
                & (
                    (axis_values[axis][start:end] < config.data.axis_min_g)
                    | (axis_values[axis][start:end] > config.data.axis_max_g)
                )
            )
            for axis in AXES
        ):
            flags.append("axis_out_of_range")

        if invalid:
            status = "invalid_or_gap"
        elif nonnull_label_count:
            status = "reference_labeled"
        else:
            status = candidate_statuses[epoch_index] or "estimated_unlabeled"
        row["status"] = status
        row["quality_flags"] = ";".join(flags)
        rows.append(row)

    epochs = pd.DataFrame(rows)
    summarize_time_accounting(epochs)
    return epochs


def summarize_time_accounting(epochs: pd.DataFrame) -> dict[str, float]:
    """Return primary-status durations and validate the time identities."""
    required = {"duration_seconds", "status"}
    if not required.issubset(epochs.columns):
        raise ValueError("epochs must contain duration_seconds and status")
    unknown_statuses = set(epochs["status"].dropna()) - PRIMARY_STATUSES
    if unknown_statuses:
        raise ValueError("unknown primary epoch statuses: " + ", ".join(sorted(unknown_statuses)))

    durations = epochs["duration_seconds"].to_numpy(dtype=np.float64)
    statuses = epochs["status"].to_numpy(dtype=object)
    recorded = float(durations.sum())
    invalid = float(durations[statuses == "invalid_or_gap"].sum())
    sensor_valid = recorded - invalid
    reference = float(durations[statuses == "reference_labeled"].sum())
    valid_unlabeled_mask = np.isin(
        statuses,
        ["estimated_unlabeled", "nonwear_candidate", "nonwear_or_sleep_ambiguous"],
    )
    valid_unlabeled = float(durations[valid_unlabeled_mask].sum())
    estimated = float(durations[statuses == "estimated_unlabeled"].sum())
    nonwear_candidate = float(durations[statuses == "nonwear_candidate"].sum())
    ambiguous = float(durations[statuses == "nonwear_or_sleep_ambiguous"].sum())

    if not isclose(recorded, sensor_valid + invalid, abs_tol=1e-8):
        raise ValueError("recorded time does not equal sensor-valid plus invalid/gap time")
    if not isclose(sensor_valid, reference + valid_unlabeled, abs_tol=1e-8):
        raise ValueError("sensor-valid time does not equal reference plus valid-unlabeled time")
    if not isclose(valid_unlabeled, estimated + nonwear_candidate + ambiguous, abs_tol=1e-8):
        raise ValueError("valid-unlabeled time does not equal its primary-status components")

    return {
        "recorded_seconds": recorded,
        "sensor_valid_seconds": sensor_valid,
        "invalid_or_gap_seconds": invalid,
        "reference_labeled_seconds": reference,
        "valid_unlabeled_seconds": valid_unlabeled,
        "estimated_unlabeled_seconds": estimated,
        "nonwear_candidate_seconds": nonwear_candidate,
        "nonwear_or_sleep_ambiguous_seconds": ambiguous,
    }