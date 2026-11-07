"""
Starter data loader for the pre-interview technical task.

Reads one participant's Parquet file (raw 100 Hz wrist accelerometer
signal plus reference labels) into a pandas DataFrame.

Requirements:  pip install pandas pyarrow

Usage:
    python load_data.py P001.parquet          # print a summary
    from load_data import load_participant    # use in your own code
"""
import sys
from pathlib import Path

from accelerometer_pipeline.io.participant import LABELS, load_participant


def summarise(df, name=""):
    """Print a short summary of a loaded participant."""
    ts = df["timestamp"]
    hours = (ts.iloc[-1] - ts.iloc[0]).total_seconds() / 3600
    print(f"{name}: {len(df):,} samples, {ts.iloc[0]} to {ts.iloc[-1]} ({hours:.1f} h)")
    if "ground_truth_label" in df.columns:
        minutes = df["ground_truth_label"].value_counts(dropna=False).sort_index() / 100 / 60
        print("Minutes per label (NaN = no label):")
        print(minutes.round(1).to_string())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python load_data.py P001.parquet [P002.parquet ...]")
    for f in sys.argv[1:]:
        summarise(load_participant(f), Path(f).stem)
        print()
