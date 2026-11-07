# Task 3 Input Audit and Signal Review

## Method

Run `accelerometer-pipeline audit-data` to process the ten Parquet files sequentially through the shared `load_participant` loader. The audit preserves source row order, checks schema and timestamp cadence before summarizing acceleration and labels, and writes the participant table to `data_availability_by_participant.csv`. The supplied Parquet files were read only and were not modified.

## Findings

- All ten expected participant files were readable and had the required timestamp, three acceleration axes, and reference-label columns. There were no null timestamps, timestamp-order violations, duplicate timestamps, or non-finite acceleration samples.
- All intervals followed the nominal 10 ms cadence except one 6,744.14-second interval in P008. P008 contains 9,585,588 samples versus 10,260,001 expected from its wall-clock span, a difference of 674,413 samples. Keep this interval as a gap; do not impute it.
- There were 1,176 axis values outside ±8 g and none above 12 g. The configured 15-minute clipping check found no candidate windows. Out-of-range values are QC flags only and do not exclude epochs.
- All ten participants remain included. P009 has 69.0% missing reference labels and about 378 labeled minutes; sleep support ranges from 120 minutes in P004 to 800 minutes in P006.
- `signal_trace_review.png` shows the first five-minute sleep-labeled interval for P004, P006, and P009, with reference-label periods shaded behind the three acceleration axes. The plot is a visual check, not an independent sleep or wear-status validation.

The full participant-level counts, label support, missing-label gap length/time-of-day summaries, and QC flags are in `data_availability_by_participant.csv`.