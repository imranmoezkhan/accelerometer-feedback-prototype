"""Shared Parquet participant loader used by the CLI and starter script."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

LABELS = ["sleep", "sedentary", "light", "moderate-vigorous"]


def load_participant(
    path: str | Path,
    columns: Sequence[str] | None = None,
    sort_by_timestamp: bool = True,
    categorize_labels: bool = True,
) -> pd.DataFrame:
    """Load one participant file while preserving local-clock timestamps.

    Set ``sort_by_timestamp=False`` to inspect original Parquet row order.
    Set ``categorize_labels=False`` to retain and audit unexpected labels.
    """
    frame = pd.read_parquet(path, columns=columns, engine="pyarrow")
    if "timestamp" in frame.columns:
        frame["timestamp"] = frame["timestamp"].dt.tz_localize(None)
        if sort_by_timestamp:
            frame = frame.sort_values("timestamp")
        frame = frame.reset_index(drop=True)
    if categorize_labels and "ground_truth_label" in frame.columns:
        frame["ground_truth_label"] = pd.Categorical(
            frame["ground_truth_label"], categories=LABELS
        )
    return frame