"""Schema-validated activity-day JSON export."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

ACTIVITY_DAY_SCHEMA_VERSION = "1.0.0"
DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[3] / "schemas" / "activity_day.schema.json"


def _load_schema(schema_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(schema_path) if schema_path is not None else DEFAULT_SCHEMA_PATH
    with path.open("r", encoding="utf-8") as schema_file:
        schema = json.load(schema_file)
    Draft202012Validator.check_schema(schema)
    return schema


def validate_activity_day(
    document: dict[str, object],
    schema_path: str | Path | None = None,
) -> None:
    """Validate one activity-day document against the versioned schema."""
    validate_status_accounting(document)
    schema = _load_schema(schema_path)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(document), key=lambda error: list(error.absolute_path))
    if errors:
        details = []
        for error in errors:
            location = ".".join(str(part) for part in error.absolute_path) or "<root>"
            details.append(f"{location}: {error.message}")
        raise ValueError("Activity-day JSON failed schema validation:\n- " + "\n- ".join(details))


def validate_status_accounting(document: dict[str, object]) -> None:
    """Recheck status identities so modified documents cannot bypass accounting."""
    availability = document.get("data_availability_minutes")
    if not isinstance(availability, dict):
        raise ValueError("activity-day document is missing data_availability_minutes")
    recorded = float(availability["recorded"])
    sensor_valid = float(availability["sensor_valid"])
    reference = float(availability["reference_labeled"])
    valid_unlabeled = float(availability["valid_unlabeled"])
    invalid = float(availability["invalid_or_gap"])
    estimated = float(availability["estimated_unlabeled"])
    candidate = float(availability["nonwear_candidate"])
    ambiguous = float(availability["nonwear_or_sleep_ambiguous"])
    identities = (
        math.isclose(recorded, sensor_valid + invalid, abs_tol=1e-8),
        math.isclose(sensor_valid, reference + valid_unlabeled, abs_tol=1e-8),
        math.isclose(valid_unlabeled, estimated + candidate + ambiguous, abs_tol=1e-8),
    )
    if not all(identities) or document.get("status_accounting_valid") is not True:
        raise ValueError("activity-day status accounting identities do not hold")


def export_activity_day(
    document: dict[str, object],
    output_path: str | Path,
    schema_path: str | Path | None = None,
) -> Path:
    """Validate, atomically write, and revalidate an activity-day JSON file."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    validate_activity_day(document, schema_path)
    serialized = json.dumps(document, indent=2, allow_nan=False) + "\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_file.write(serialized)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
            temporary_path = Path(temporary_file.name)
        with temporary_path.open("r", encoding="utf-8") as temporary_file:
            generated_document = json.load(temporary_file)
        validate_activity_day(generated_document, schema_path)
        temporary_path.replace(destination)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return destination