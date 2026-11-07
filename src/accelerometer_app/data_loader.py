"""Load only schema-validated activity-day JSON documents for the app."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from accelerometer_pipeline.serialization import validate_activity_day


@dataclass(frozen=True)
class ActivityDayFile:
    name: str
    document: dict[str, Any]


def load_activity_documents(
    files: list[tuple[str, bytes]],
) -> tuple[list[ActivityDayFile], list[str]]:
    """Parse and validate uploaded JSON files, returning usable docs and issues."""
    documents: list[ActivityDayFile] = []
    issues: list[str] = []
    for name, contents in files:
        try:
            document = json.loads(contents)
            if not isinstance(document, dict):
                raise ValueError("JSON root must be an object")
            validate_activity_day(document)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError, OSError, KeyError, TypeError) as error:
            issues.append(f"{name}: {error}")
            continue
        documents.append(ActivityDayFile(name=name, document=document))
    return documents, issues


def window_option_label(activity_file: ActivityDayFile) -> str:
    """Build a stable, readable selector label for one saved window document."""
    document = activity_file.document
    window = document["window"]
    selected_date = window.get("selected_date")
    period = selected_date or f"{window['start_local']} to {window['end_local']}"
    run_id = document["metadata"].get("run_id", "unknown-run")
    return f"{window['mode']} | {period} | run {run_id} | {activity_file.name}"